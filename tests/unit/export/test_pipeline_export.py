from __future__ import annotations

import ast
import copy
import importlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from atliq.agents.context import Principal
from atliq.agents.principal import PrincipalSigner
from atliq.errors import ConfigurationError
from atliq.export import ProjectFiles, render_pipeline_project, sample_pipeline_spec
from atliq.rag import HashEmbedder, InMemoryIndex, MandatoryFilters, NumberedCitationAnswerer, Pipeline
from atliq.rag.spec import validate_pipeline_spec
from atliq.testing import MockModel, text
from atliq.version import __version__

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

DOCS: dict[str, bytes | str] = {
    "policies/refunds.md": "# Refunds\n\nAnnual plans can be refunded within thirty days of purchase.\n",
    "faq/accounts.txt": "Reset your password from the login page using your email address.\n",
    "binary.pdf": b"%PDF-1.4 not used for queries",
}


def spec_with(**spec_overrides: Any) -> dict[str, Any]:
    doc = sample_pipeline_spec()
    doc["spec"].update(spec_overrides)
    return doc


# --------------------------------------------------------------------------- ProjectFiles


def test_project_files_paths_zip_and_round_trip(tmp_path: Path) -> None:
    f = ProjectFiles()
    f.add("a/b.txt", "line1\r\nline2")
    f.add("run.sh", "#!/bin/sh\n")
    f.add("blob.bin", b"\x00\x01")
    assert f.text("a/b.txt") == "line1\nline2" and f.paths() == ["a/b.txt", "blob.bin", "run.sh"]
    for bad in ("/abs", "../up", "a/../../up", "", "."):
        with pytest.raises(ValueError):
            f.add(bad, "x")
    data = f.to_zip_bytes()
    assert data == f.to_zip_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        assert [i.filename for i in zf.infolist()] == ["a/b.txt", "blob.bin", "run.sh"]  # sorted
        assert {i.date_time for i in zf.infolist()} == {(1980, 1, 1, 0, 0, 0)}
        assert zf.getinfo("run.sh").external_attr >> 16 == 0o100755 and zf.getinfo("a/b.txt").external_attr >> 16 == 0o100644
    assert ProjectFiles.from_zip_bytes(data) == f
    written = f.write_to(tmp_path / "out")
    assert [p.name for p in written] == ["b.txt", "blob.bin", "run.sh"] and (tmp_path / "out" / "a" / "b.txt").read_text() == "line1\nline2"
    assert ProjectFiles.from_directory(tmp_path / "out") == f
    evil = ProjectFiles({"../escape.txt": b"x"})
    with pytest.raises(ValueError, match="outside"):
        evil.write_to(tmp_path / "safe")


def test_zip_bytes_do_not_depend_on_insertion_order() -> None:
    a, b = ProjectFiles(), ProjectFiles()
    for p in ("z.txt", "a.txt", "m/n.txt"):
        a.add(p, p)
    for p in ("m/n.txt", "z.txt", "a.txt"):
        b.add(p, p)
    assert a.to_zip_bytes() == b.to_zip_bytes()


# --------------------------------------------------------------------------- rendering


def test_rendering_is_deterministic() -> None:
    spec = sample_pipeline_spec()
    one, two = render_pipeline_project(spec), render_pipeline_project(copy.deepcopy(spec))
    assert one == two and one.to_zip_bytes() == two.to_zip_bytes()
    reordered = {k: spec[k] for k in reversed(list(spec))}  # same document, other key order
    assert render_pipeline_project(reordered).to_zip_bytes() == one.to_zip_bytes()
    with_docs = {"documents": DOCS}
    assert render_pipeline_project(spec, with_docs).to_zip_bytes() == render_pipeline_project(spec, with_docs).to_zip_bytes()


def test_layout_manifest_and_pins() -> None:
    files = render_pipeline_project(sample_pipeline_spec())
    expected = {
        "atliq.toml", "pyproject.toml", "requirements.lock", "Dockerfile", "compose.yml", ".env.example", "Makefile",
        "README.md", ".github/workflows/ci.yml", "spec/pipeline.yaml", "tests/test_pipeline.py", "tests/queries.jsonl",
        "src/handbook/__init__.py", "src/handbook/pipeline.py", "src/handbook/hooks.py", "src/handbook/settings.py",
        "src/handbook/serve.py", "src/handbook/ingest.py",
    }
    assert expected <= set(files) and "data/README.md" in files and "data/.gitkeep" not in files
    assert "make ingest" in files.text("data/README.md") and "put the files to index" in files.text("data/README.md").lower()
    manifest = tomllib.loads(files.text("atliq.toml"))
    assert manifest["project"] == {
        "kind": "pipeline", "name": "handbook", "entrypoint": "handbook.pipeline:pipeline", "description": "Employee handbook",
    }
    assert manifest["sdk"] == {"version": "1.0"} and manifest["runtime"]["env"] == ["DATABASE_URL", "ATLIQ_MODEL_BASE_URL", "ATLIQ_MODEL_API_KEY"]
    project = tomllib.loads(files.text("pyproject.toml"))["project"]
    assert f"atliq-sdk[rag]=={__version__}" in project["dependencies"] and any(d.startswith("fastapi") for d in project["dependencies"])
    assert f"atliq-sdk[rag]=={__version__}" in files.text("requirements.lock")
    assert "${{ matrix.python }}" in files.text(".github/workflows/ci.yml")  # GitHub expressions survive templating
    assert "\tpython -m pytest" in files.text("Makefile")
    compose = yaml.safe_load(files.text("compose.yml"))
    assert compose["services"]["db"]["image"].startswith("pgvector/pgvector") and "ingest" in compose["services"]
    assert "pgvector" in files.text("README.md")


def test_exported_spec_is_the_input_spec_and_valid() -> None:
    spec = spec_with(filters={"mandatory": {"tenant": "meridian"}})
    files = render_pipeline_project(spec)
    exported = yaml.safe_load(files.text("spec/pipeline.yaml"))
    assert exported == spec and validate_pipeline_spec(exported).ok


def test_settings_documents_and_names() -> None:
    files = render_pipeline_project(
        spec_with(), {"documents": DOCS, "sdk_version": "1.2.3", "python": ">=3.11", "memory_mb": 1024, "package": "hb"}
    )
    assert files.text("data/policies/refunds.md").startswith("# Refunds") and files["data/binary.pdf"] == DOCS["binary.pdf"]
    assert "data/README.md" not in files and "data/.gitkeep" not in files and "src/hb/pipeline.py" in files
    assert "atliq-sdk[rag]==1.2.3" in files.text("pyproject.toml") and 'python = ">=3.11"' in files.text("atliq.toml")
    assert tomllib.loads(files.text("atliq.toml"))["runtime"]["memory_mb"] == 1024
    queries = [yaml.safe_load(line) for line in files.text("tests/queries.jsonl").splitlines()]
    assert [q["expect"] for q in queries] == ["Reset your password", "Annual plans can"]
    hyphenated = {**sample_pipeline_spec(), "metadata": {"name": "hr-docs"}}
    assert "src/hr_docs/pipeline.py" in render_pipeline_project(hyphenated)
    with pytest.raises(ConfigurationError, match="valid Python package"):
        render_pipeline_project(sample_pipeline_spec(), {"package": "not valid"})


def test_invalid_spec_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="invalid spec"):
        render_pipeline_project({"apiVersion": "atliq.rag/v1", "kind": "Pipeline", "metadata": {"name": "x"}, "spec": {"chunker": {"type": "nope"}}})


def test_generated_python_compiles() -> None:
    files = render_pipeline_project(sample_pipeline_spec(), {"documents": DOCS})
    py = [p for p in files if p.endswith(".py")]
    assert len(py) == 7  # six package modules and the test module
    for path in py:
        compile(files.text(path), path, "exec")


# --------------------------------------------------------------------------- what the hosted service passes in


def service_spec(**overrides: Any) -> dict[str, Any]:
    """The spec the Enterprise RAG service builds from a collection: the chunker with the collection's
    sizes, the local embedding model, the pgvector index, retrieve and answer defaults from its settings, the
    metadata rules of its sources and the sources themselves (folder and crawl, with their configs)."""
    spec: dict[str, Any] = {
        "apiVersion": "atliq.rag/v1",
        "kind": "Pipeline",
        "metadata": {"name": "northwind-handbook", "description": "Northwind Outfitters handbook"},
        "spec": {
            "chunker": {"type": "structure", "max_tokens": 480, "overlap": 64},
            "embedder": {"type": "fastembed", "model": "BAAI/bge-small-en-v1.5"},
            "index": {"type": "pgvector", "collection": "northwind-handbook"},
            "retriever": {"type": "hybrid", "mode": "hybrid", "top_k": 8},
            "answer": {"model": "default", "instructions": ""},
            "metadata_rules": [{"path_regex": "/policies/([^/]+)/", "set": {"doc_type": "$1"}}],
            "sources": [
                {"type": "folder", "name": "corpus", "config": {"path": "./data", "include": ["*.md"], "exclude": ["README.md"]}},
                {"type": "crawl", "name": "site", "config": {"base_url": "http://sample-site", "max_pages": 200, "max_depth": 3, "include": [r"\.html$"]}},
            ],
        },
    }
    spec["spec"].update(overrides)
    return spec


def test_service_style_spec_validates_renders_and_keeps_every_stage() -> None:
    spec = service_spec()
    report = validate_pipeline_spec(spec)
    assert report.ok, report.errors
    files = render_pipeline_project(spec, {"documents": {"policies/travel/rules.md": "# Travel\n\nBook flights through the portal.\n"}})
    exported = yaml.safe_load(files.text("spec/pipeline.yaml"))
    assert exported == spec
    assert exported["spec"]["index"]["type"] == "pgvector" and exported["spec"]["embedder"]["type"] == "fastembed"
    assert files.text("atliq.toml").count("northwind-handbook") == 1 and "src/northwind_handbook/serve.py" in files
    serve = files.text("src/northwind_handbook/serve.py")
    assert '@app.post("/query")' in serve and '@app.post("/answer")' in serve
    assert "image: pgvector/pgvector" in files.text("compose.yml")


def test_recorded_queries_are_texts_only_distinct_and_capped() -> None:
    texts = ["  refund window  ", "refund window", "", "   ", *[f"question number {i}" for i in range(30)]]
    files = render_pipeline_project(sample_pipeline_spec(), {"queries": texts})
    lines = [json.loads(line) for line in files.text("tests/queries.jsonl").splitlines()]
    assert len(lines) == 20 and lines[0] == {"query": "refund window"} and lines[1] == {"query": "question number 0"}
    assert all(set(line) == {"query"} for line in lines)  # no expectations, results or caller names
    assert len({line["query"] for line in lines}) == 20
    assert files.to_zip_bytes() == render_pipeline_project(sample_pipeline_spec(), {"queries": texts}).to_zip_bytes()
    empty = render_pipeline_project(sample_pipeline_spec(), {"queries": []})
    assert "expect" in empty.text("tests/queries.jsonl")  # no recorded queries: the derived default stays


def test_documents_the_generator_cannot_read_still_get_a_query() -> None:
    files = render_pipeline_project(sample_pipeline_spec(), {"documents": {"manuals/expense-policy.docx": b"PK", "parts.xlsx": b"PK"}})
    assert [json.loads(line) for line in files.text("tests/queries.jsonl").splitlines()] == [{"query": "expense policy"}]


def test_nothing_secret_reaches_the_export(monkeypatch: pytest.MonkeyPatch) -> None:
    planted = {"ATLIQ_MODEL_API_KEY": "sk-planted-model-key", "LLM_API_KEY": "sk-planted-llm-key", "ATLIQ_RAG_KEY": "rk-planted"}
    for name, value in planted.items():
        monkeypatch.setenv(name, value)
    files = render_pipeline_project(
        service_spec(),
        {"documents": {"a.md": "# A\n\nsome words about refunds\n"}, "queries": ["refund"], "api_key": "sk-in-settings", "model_api_key": "sk-in-settings"},
    )
    blob = b"".join(files[path] for path in files.paths())
    for secret in (*planted.values(), "sk-in-settings"):
        assert secret.encode() not in blob
    env_example = files.text(".env.example")
    assert "ATLIQ_MODEL_API_KEY=\n" in env_example and "sk-" not in env_example
    spec_text = files.text("spec/pipeline.yaml")
    assert "api_key" not in spec_text and "password" not in spec_text.lower()
    assert "DATABASE_URL" in tomllib.loads(files.text("atliq.toml"))["runtime"]["env"]


def test_hooks_module_registers_nothing_and_shows_both_policies() -> None:
    hooks = render_pipeline_project(sample_pipeline_spec()).text("src/handbook/hooks.py")
    assert "MandatoryFilters" in hooks and "PostFilter" in hooks  # the examples, in the docstring
    (register,) = [n for n in ast.parse(hooks).body if isinstance(n, ast.FunctionDef) and n.name == "register_hooks"]
    assert len(register.body) == 1 and isinstance(register.body[0], ast.Expr)  # only the docstring: nothing is registered


async def test_the_data_readme_is_not_indexed_by_the_sample_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    render_pipeline_project(sample_pipeline_spec()).write_to(tmp_path)
    (tmp_path / "data" / "policy.md").write_text("# Policy\n\nAnnual plans can be refunded within thirty days.\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    spec = yaml.safe_load((tmp_path / "spec" / "pipeline.yaml").read_text(encoding="utf-8"))
    pipeline = Pipeline.from_spec(spec, overrides={"index": InMemoryIndex(), "embedder": HashEmbedder()})
    report = await pipeline.ingest_sources()
    assert report.documents == 1 and not report.failed  # policy.md only


# --------------------------------------------------------------------------- the generated project works


def run_generated_tests(directory: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(directory)],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=240,
    )


def test_generated_project_tests_pass_offline_without_documents(tmp_path: Path) -> None:
    render_pipeline_project(spec_with(filters={"mandatory": {"tenant": "meridian"}}, transforms=[{"type": "rewrite", "model": "default"}])).write_to(tmp_path)
    result = run_generated_tests(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "4 passed" in result.stdout


def test_generated_project_tests_pass_with_recorded_queries_and_service_style_spec(tmp_path: Path) -> None:
    render_pipeline_project(service_spec(), {"queries": ["What is the refund window?", "How do I book travel?"]}).write_to(tmp_path)
    result = run_generated_tests(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "5 passed" in result.stdout  # spec valid, round trip, two recorded queries, one answer


def test_generated_project_tests_pass_offline_with_documents(tmp_path: Path) -> None:
    parseable = {k: v for k, v in DOCS.items() if not k.endswith(".pdf")}  # the .pdf fixture is not a real PDF
    render_pipeline_project(sample_pipeline_spec(), {"documents": parseable}).write_to(tmp_path)
    result = run_generated_tests(tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "5 passed" in result.stdout  # spec valid, round trip, two queries, one answer


@pytest.fixture
def served(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    render_pipeline_project(sample_pipeline_spec()).write_to(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path / "src"))
    monkeypatch.delenv("ATLIQ_PRINCIPAL_KEY", raising=False)
    for mod in [m for m in sys.modules if m == "handbook" or m.startswith("handbook.")]:
        del sys.modules[mod]
    serve = importlib.import_module("handbook.serve")
    yield serve
    for mod in [m for m in sys.modules if m == "handbook" or m.startswith("handbook.")]:
        del sys.modules[mod]


async def offline(serve: Any, hooks: Any = None) -> None:
    p = Pipeline(
        "handbook",
        embedder=HashEmbedder(),
        index=InMemoryIndex(),
        answerer=NumberedCitationAnswerer(MockModel([text("Thirty days [1].")] * 3)),
        hooks=hooks,
    )
    await p.ingest(b"# Refunds\n\nAnnual plans can be refunded within thirty days.", filename="r.md", metadata={"tenant": "meridian"})
    serve.pipeline = p


async def test_generated_service_endpoints(served: Any) -> None:
    from fastapi.testclient import TestClient

    await offline(served)
    client = TestClient(served.app)
    assert client.get("/health").json() == {"status": "ok", "pipeline": "handbook"}
    res = client.post("/query", json={"query": "annual refund thirty days", "top_k": 3})
    assert res.status_code == 200 and res.json()["hits"][0]["text"].startswith("Annual plans")
    res = client.post("/answer", json={"question": "refund window?"})
    assert res.status_code == 200 and res.json()["citations"][0]["marker"] == 1
    bad = client.post("/query", json={"query": "x", "filters": {"a": {"nope": 1}}})
    assert bad.status_code == 400 and "invalid filter" in bad.json()["detail"]


async def test_generated_service_verifies_signed_principals(served: Any) -> None:
    import dataclasses

    from fastapi.testclient import TestClient

    key = b"k" * 32
    served.settings = dataclasses.replace(served.settings, principal_key=key.decode())
    await offline(served, hooks={"pre_query": [MandatoryFilters(lambda ctx: {"tenant": ctx.principal.claims["tenant"]})]})  # type: ignore[union-attr]
    client = TestClient(served.app)
    assert client.post("/query", json={"query": "refund"}).status_code == 401
    assert client.post("/query", json={"query": "refund"}, headers={"X-Atliq-Principal": "garbage"}).status_code == 401
    signer = PrincipalSigner(key)
    mine = signer.sign(Principal("u1", claims={"tenant": "meridian"}), run_id="r", agent="svc")
    other = signer.sign(Principal("u2", claims={"tenant": "other"}), run_id="r", agent="svc")
    ok = client.post("/query", json={"query": "annual refund"}, headers={"X-Atliq-Principal": mine})
    assert ok.status_code == 200 and ok.json()["hits"]
    assert client.post("/query", json={"query": "annual refund"}, headers={"X-Atliq-Principal": other}).json()["hits"] == []
    overriding = client.post("/query", json={"query": "x", "filters": {"tenant": "other"}}, headers={"X-Atliq-Principal": mine})
    assert overriding.status_code == 403
