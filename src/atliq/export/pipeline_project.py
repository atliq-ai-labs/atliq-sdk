"""Render a complete pipeline project repository from a pipeline spec.

``render_pipeline_project(spec, settings)`` is the single implementation used by the platform's Export endpoint and
by the CLI. Rendering is deterministic: the same spec and settings give the same bytes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import jinja2
import yaml

from atliq.errors import ConfigurationError
from atliq.export._files import ProjectFiles
from atliq.rag.spec import validate_pipeline_spec
from atliq.version import SPEC_VERSION, __version__

__all__ = ["render_pipeline_project", "sample_pipeline_spec"]

TEMPLATES = Path(__file__).parent / "templates" / "pipeline"

#: file in the project -> template (all rendered with the same context)
_FILES: dict[str, str] = {
    "atliq.toml": "atliq.toml.j2",
    "pyproject.toml": "pyproject.toml.j2",
    "requirements.lock": "requirements.lock.j2",
    "Dockerfile": "Dockerfile.j2",
    "compose.yml": "compose.yml.j2",
    ".env.example": "env.example.j2",
    "Makefile": "Makefile.j2",
    "README.md": "README.md.j2",
    ".github/workflows/ci.yml": "ci.yml.j2",
    ".gitignore": "gitignore.j2",
    ".dockerignore": "dockerignore.j2",
    "tests/test_pipeline.py": "test_pipeline.py.j2",
}
_PACKAGE_FILES = {
    "__init__.py": "package_init.py.j2",
    "pipeline.py": "pipeline.py.j2",
    "hooks.py": "hooks.py.j2",
    "settings.py": "settings.py.j2",
    "serve.py": "serve.py.j2",
    "ingest.py": "ingest.py.j2",
}
_TEXT_EXTENSIONS = (".md", ".markdown", ".txt")
#: the most query texts a project carries in ``tests/queries.jsonl`` when the caller supplies them
MAX_QUERIES = 20

_DATA_README = """# Documents

This project was exported without its documents. Put the files to index in this folder (PDF, DOCX, HTML,
Markdown, plain text and XLSX are supported), or point the `folder` source in `spec/pipeline.yaml` at another
path, then run:

    make ingest

Re-ingesting a changed file replaces its earlier version; unchanged files are skipped. This file is not indexed.
"""

_SAMPLE_SPEC = """
apiVersion: atliq.rag/v1
kind: Pipeline
metadata: {name: handbook, description: Employee handbook}
spec:
  chunker:   {type: structure, max_tokens: 480, overlap: 64}
  embedder:  {type: fastembed, model: BAAI/bge-small-en-v1.5}
  index:     {type: pgvector, collection: handbook}
  retriever: {type: hybrid, mode: hybrid, top_k: 8, fusion: {type: rrf, k: 60}}
  transforms: []
  rerank:    {type: none}
  answer:    {model: default, instructions: "", citations: numbered}
  metadata_rules: [{path_regex: "/policies/([^/]+)/", set: {doc_type: "$1"}}]
  filters:   {mandatory: {}}
  sources:   [{type: folder, name: docs, config: {path: ./data, exclude: [README.md]}, metadata_defaults: {team: hr}}]
"""


def sample_pipeline_spec() -> dict[str, Any]:
    """A small valid pipeline spec (the one scaffolded by ``atliq init pipeline``)."""
    loaded: dict[str, Any] = yaml.safe_load(_SAMPLE_SPEC)
    return loaded


def _package_name(name: str) -> str:
    package = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "pipeline_project"
    return "p_" + package if package[0].isdigit() else package


def _env() -> jinja2.Environment:
    # custom delimiters: the generated files contain `{{ }}` (GitHub Actions) and braces (Python, YAML)
    return jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATES)),
        variable_start_string="<<",
        variable_end_string=">>",
        block_start_string="<%",
        block_end_string="%>",
        comment_start_string="<#",
        comment_end_string="#>",
        undefined=jinja2.StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=True,
        lstrip_blocks=True,
        autoescape=False,
    )


def _sample_queries(documents: Mapping[str, bytes | str]) -> list[dict[str, str]]:
    """One query per text document, built from its first body line, so the generated tests have something real."""
    queries: list[dict[str, str]] = []
    for path in sorted(documents):
        if not path.lower().endswith(_TEXT_EXTENSIONS):
            continue
        raw = documents[path]
        text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        for line in text.splitlines():
            line = line.strip()
            if line and not line.startswith(("#", "-", "*", ">", "|", "`")) and len(line.split()) >= 4:
                words = line.split()
                queries.append({"query": " ".join(words[:10]), "expect": " ".join(words[:3])})
                break
        if len(queries) >= 5:
            break
    return queries


def _query_lines(queries: Sequence[str] | None, documents: Mapping[str, bytes | str]) -> list[dict[str, str]]:
    """The lines of ``tests/queries.jsonl``: the caller's query texts (distinct, at most ``MAX_QUERIES``, no
    expectations: nothing about results or callers is ever written), else queries derived from the documents."""
    given = list(dict.fromkeys(q.strip() for q in (queries or []) if isinstance(q, str) and q.strip()))[:MAX_QUERIES]
    if given:
        return [{"query": q} for q in given]
    derived = _sample_queries(documents)
    if derived:
        return derived
    if documents:  # documents of a kind the generator cannot read (PDF, XLSX...): ask for the first by name
        stem = PurePosixPath(sorted(documents)[0]).stem
        return [{"query": " ".join(re.split(r"[-_.\s]+", stem)).strip() or "overview"}]
    return [{"query": "What is the refund window for annual plans?", "expect": "refunded"}]


def render_pipeline_project(spec: dict[str, Any], settings: Mapping[str, Any] | None = None) -> ProjectFiles:
    """Render the project for ``spec`` (a pipeline spec document).

    ``settings`` (all optional): ``documents`` (``{relative path: bytes | str}`` written under ``data/``, for
    exports that include the original documents; without them ``data/README.md`` says where to put them),
    ``queries`` (recent query texts for ``tests/queries.jsonl``: distinct, at most 20, texts only),
    ``sdk_version`` (defaults to this SDK's), ``python`` (``">=3.10"``), ``memory_mb`` (512), ``timeout_s`` (600),
    ``package`` (the Python package name). API keys are not an input and never appear in the output: the project
    reads its database URL and model endpoint from the environment.
    """
    settings = dict(settings or {})
    validate_pipeline_spec(spec).raise_if_invalid()
    name = spec["metadata"]["name"]
    package = settings.get("package") or _package_name(name)
    if not package.isidentifier():
        raise ConfigurationError(f"'{package}' is not a valid Python package name", "INVALID_PACKAGE_NAME")
    documents: dict[str, bytes | str] = dict(settings.get("documents") or {})
    queries = _query_lines(settings.get("queries"), documents)
    context: dict[str, Any] = {
        "name": name,
        "package": package,
        "description": spec["metadata"].get("description", ""),
        "sdk_version": settings.get("sdk_version", __version__),
        "sdk_minor": SPEC_VERSION,
        "python": settings.get("python", ">=3.10"),
        "memory_mb": int(settings.get("memory_mb", 512)),
        "timeout_s": int(settings.get("timeout_s", 600)),
        "db_name": package,
        "has_documents": bool(documents),
    }
    env = _env()
    files = ProjectFiles()
    for path, template in _FILES.items():
        files.add(path, env.get_template(template).render(**context))
    for filename, template in _PACKAGE_FILES.items():
        files.add(f"src/{package}/{filename}", env.get_template(template).render(**context))
    files.add("spec/pipeline.yaml", yaml.safe_dump(spec, sort_keys=True, default_flow_style=False, allow_unicode=True))
    files.add("tests/queries.jsonl", "".join(json.dumps(q, ensure_ascii=False, sort_keys=True) + "\n" for q in queries))
    for doc_path, content in sorted(documents.items()):
        files.add(f"data/{doc_path}", content)
    if not documents:
        files.add("data/README.md", _DATA_README)
    return files
