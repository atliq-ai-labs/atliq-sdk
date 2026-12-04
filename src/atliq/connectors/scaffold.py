"""``atliq init connector <kind> <dir>``: scaffold a connector package.

The generated package is named ``atliq-<name>`` (import name ``atliq_<name>``), depends on
``atliq-sdk>=1.0,<2``, ships ``py.typed``, registers itself in the ``atliq.connectors`` entry-point group,
contains a working stub for its kind and tests that use the conformance suite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from atliq.connectors import kinds
from atliq.errors import ConfigurationError, ConnectorNotFound

__all__ = ["scaffold_connector"]


@dataclass(frozen=True)
class _Field:
    name: str
    annotation: str
    default: str
    description: str


@dataclass(frozen=True)
class _Stub:
    suite: str
    base: str
    summary: str
    fields: list[_Field]
    imports: str
    methods: str
    extras: str = ""
    init: str = ""
    capabilities: str = ""
    factory_kwargs: str = ""
    test_fixtures: str = ""
    usage_config: str = ""
    extra_dependencies: list[str] = field(default_factory=list)


_API_KEY = _Field("api_key", "SecretStr | None", "None", "Secret for the service. In specs write `${ENV_VAR}`, never the value.")
_TIMEOUT = _Field("timeout_s", "float", "10.0", "Timeout of every call to the service, in seconds.")
_BASE_URL = _Field("base_url", "str", '"https://example.invalid/api"', "Where the service lives.")

_STUBS: dict[str, _Stub] = {
    "source": _Stub(
        suite="SourceConnectorTests",
        base="SourceConnector",
        summary="Yields documents to ingest.",
        fields=[_BASE_URL, _API_KEY, _TIMEOUT],
        imports="from collections.abc import AsyncIterator\n\nfrom atliq.rag.protocols import Document",
        extras='SAMPLE_TEXTS = ["First example document.", "Second example document."]\n',
        methods='''    async def items(self) -> AsyncIterator[Document]:
        """Yield one ``Document`` per item. Replace the sample data with calls to your service: page through
        the results and yield as you go, so memory stays flat."""
        for i, text in enumerate(SAMPLE_TEXTS):
            yield Document(id=f"doc-{i}", external_id=f"example-{i}", title=f"Example {i}", content=text)
''',
        factory_kwargs='"api_key": "test-secret-key-123456"',
        usage_config='{"base_url": "https://docs.example/api", "api_key": "${DOCS_API_KEY}"}',
    ),
    "parser": _Stub(
        suite="ParserConnectorTests",
        base="ParserConnector",
        summary="Turns file content into structural blocks.",
        fields=[_Field("encoding", "str", '"utf-8"', "Text encoding of the input.")],
        imports="from atliq.rag.protocols import Block",
        methods='''    def parse(self, content: bytes, content_type: str, filename: str) -> list[Block]:
        """Turn raw content into ``Block``s (headings, paragraphs, lists, tables)."""
        text = content.decode(self.config.encoding, errors="replace")  # type: ignore[attr-defined]
        blocks: list[Block] = []
        for para in (p.strip() for p in text.split("\\n\\n")):
            if para.startswith("#"):
                level = len(para) - len(para.lstrip("#"))
                blocks.append(Block(type="heading", text=para.lstrip("# ").strip(), level=level))
            elif para:
                blocks.append(Block(type="paragraph", text=para))
        return blocks
''',
        usage_config='{"encoding": "utf-8"}',
    ),
    "chunker": _Stub(
        suite="ChunkerConnectorTests",
        base="ChunkerConnector",
        summary="Splits blocks into chunks.",
        fields=[_Field("max_words", "int", "120", "Largest chunk, in words.")],
        imports="from typing import Any\n\nfrom atliq.rag.protocols import Block, Chunk",
        methods='''    def chunk(self, blocks: list[Block], settings: dict[str, Any] | None = None) -> list[Chunk]:
        """Turn blocks into ``Chunk``s. ``settings`` are per-call overrides (for example ``max_words``)."""
        size = int((settings or {}).get("max_words", self.config.max_words))  # type: ignore[attr-defined]
        chunks: list[Chunk] = []
        for block in blocks:
            words = block.text.split()
            for start in range(0, len(words), size):
                chunks.append(Chunk(index=len(chunks), text=" ".join(words[start : start + size]), page=block.page))
        return chunks
''',
        usage_config='{"max_words": 120}',
    ),
    "embedder": _Stub(
        suite="EmbedderConnectorTests",
        base="EmbedderConnector",
        summary="Turns text into vectors.",
        fields=[_Field("dims", "int", "8", "Size of the vectors."), _API_KEY],
        imports="import hashlib\nimport math",
        init='''    def __init__(self, config: Any = None, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self.dimensions = self.config.dims  # type: ignore[attr-defined]

''',
        methods='''    def _vector(self, text: str) -> list[float]:
        # Replace with a call to your embedding model. This stub hashes words into a normalised vector.
        vec = [0.0] * self.dimensions
        for word in text.lower().split():
            vec[int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vector(text)
''',
        factory_kwargs='"api_key": "test-secret-key-123456"',
        usage_config='{"dims": 384}',
    ),
    "index": _Stub(
        suite="IndexConnectorTests",
        base="IndexConnector",
        summary="Stores chunks with their embeddings and searches them.",
        fields=[_Field("collection", "str", '"default"', "Name of the collection.")],
        imports="from typing import Any\n\nfrom atliq.errors import ConnectorError\nfrom atliq.rag.protocols import Chunk, Document, Hit",
        capabilities='    capabilities = {"filters": {"eq"}}\n',
        init='''    def __init__(self, config: Any = None, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._rows: dict[str, tuple[Chunk, list[float], str | None]] = {}

''',
        extras='''

def _matches(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    for key, condition in (filters or {}).items():
        if isinstance(condition, dict):  # a condition this index cannot honour is an error, never ignored
            raise ConnectorError(f"filter on '{key}' uses {sorted(condition)}; this index supports: eq")
        if metadata.get(key) != condition:
            return False
    return True
''',
        methods='''    # Replace the in-memory dict with your store.
    async def upsert(self, document: Document, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for chunk, embedding in zip(chunks, embeddings, strict=True):
            self._rows[chunk.id or f"{document.id}:{chunk.index}"] = (chunk, embedding, document.title)

    async def delete(self, document_id: str) -> None:
        for chunk_id in [k for k, (c, _, _) in self._rows.items() if c.document_id == document_id]:
            del self._rows[chunk_id]

    def _hit(self, chunk_id: str, score: float) -> Hit:
        chunk, _, title = self._rows[chunk_id]
        return Hit(
            chunk_id=chunk_id,
            document_id=chunk.document_id or "",
            text=chunk.text,
            score=score,
            document_title=title,
            metadata=dict(chunk.metadata),
        )

    async def vector_search(
        self, embedding: list[float], top_k: int, filters: dict[str, Any] | None = None
    ) -> list[Hit]:
        scored = [
            (sum(a * b for a, b in zip(embedding, vec, strict=False)), chunk_id)
            for chunk_id, (chunk, vec, _) in self._rows.items()
            if _matches(chunk.metadata, filters)
        ]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [self._hit(chunk_id, score) for score, chunk_id in scored[:top_k]]

    async def keyword_search(self, query: str, top_k: int, filters: dict[str, Any] | None = None) -> list[Hit]:
        words = set(query.lower().split())
        scored = [
            (float(len(words & set(chunk.text.lower().split()))), chunk_id)
            for chunk_id, (chunk, _, _) in self._rows.items()
            if _matches(chunk.metadata, filters)
        ]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: (-s[0], s[1]))
        return [self._hit(chunk_id, score) for score, chunk_id in scored[:top_k]]

    async def get(self, chunk_id: str) -> Hit | None:
        return self._hit(chunk_id, 1.0) if chunk_id in self._rows else None
''',
        test_fixtures='''
    @pytest.fixture
    def filter_case(self) -> Any:
        return ({"doc_type": "policy"}, lambda hit: hit.metadata.get("doc_type") == "policy")

    @pytest.fixture
    def unsupported_filter(self) -> dict[str, Any]:
        return {"doc_type": {"any_of": ["policy"]}}
''',
        usage_config='{"collection": "handbook"}',
    ),
    "retriever": _Stub(
        suite="RetrieverConnectorTests",
        base="RetrieverConnector",
        summary="Retrieves passages for queries.",
        fields=[_BASE_URL, _API_KEY, _TIMEOUT],
        imports="from typing import Any\n\nfrom atliq.errors import ConnectorError\nfrom atliq.rag.protocols import Hit, PipelineContext",
        capabilities='    capabilities = {"filters": {"eq"}}\n',
        extras='''CORPUS = [
    ("c1", "d1", "Refund policy: annual plans can be refunded within thirty days.", {"doc_type": "policy"}),
    ("c2", "d1", "Refund policy: monthly plans are not refundable after a week.", {"doc_type": "policy"}),
    ("c3", "d2", "Invoices are emailed on the first day of every month.", {"doc_type": "billing"}),
]
''',
        methods='''    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: PipelineContext | None
    ) -> list[Hit]:
        """Return at most ``top_k`` hits, best first. Replace the sample corpus with a call to your service
        (``httpx.AsyncClient`` with ``self.config.timeout_s``). Filters you declared in ``capabilities`` must be
        applied; filters you cannot honour must raise ``ConnectorError``."""
        for key, condition in (filters or {}).items():
            if isinstance(condition, dict):
                raise ConnectorError(f"filter on '{key}' uses {sorted(condition)}; this retriever supports: eq")
        words = {w.strip(".,:").lower() for q in queries for w in q.split()}
        hits = []
        for chunk_id, doc_id, text, meta in CORPUS:
            if any(meta.get(k) != v for k, v in (filters or {}).items()):
                continue
            overlap = len(words & {w.strip(".,:").lower() for w in text.split()})
            if overlap:
                hits.append(Hit(chunk_id=chunk_id, document_id=doc_id, text=text, score=float(overlap), metadata=dict(meta)))
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]
''',
        factory_kwargs='"api_key": "test-secret-key-123456"',
        test_fixtures='''
    @pytest.fixture
    def filter_case(self) -> Any:
        return ({"doc_type": "policy"}, lambda hit: hit.metadata.get("doc_type") == "policy")
''',
        usage_config='{"base_url": "https://search.example/api", "api_key": "${SEARCH_API_KEY}"}',
    ),
    "reranker": _Stub(
        suite="RerankerConnectorTests",
        base="RerankerConnector",
        summary="Reorders hits by relevance to the query.",
        fields=[_Field("keep", "int", "10", "How many hits to keep.")],
        imports="from atliq.rag.protocols import Hit, PipelineContext",
        methods='''    async def rerank(self, query: str, hits: list[Hit], ctx: PipelineContext | None) -> list[Hit]:
        """Return the hits reordered (and possibly trimmed). Never invent hits. Replace the word-overlap score
        with your model."""
        words = set(query.lower().split())

        def score(hit: Hit) -> float:
            return float(len(words & set(hit.text.lower().split())))

        ranked = sorted(hits, key=lambda h: (-score(h), h.chunk_id))
        return [h.model_copy(update={"score": score(h)}) for h in ranked[: self.config.keep]]  # type: ignore[attr-defined]
''',
        usage_config='{"keep": 5}',
    ),
    "model": _Stub(
        suite="ModelConnectorTests",
        base="ModelConnector",
        summary="A chat model.",
        fields=[_BASE_URL, _API_KEY, _TIMEOUT],
        imports="from collections.abc import AsyncIterator\n\nfrom atliq.agents.models.base import (\n    Message,\n    ModelDelta,\n    ModelResponse,\n    ModelSettings,\n    ToolSpec,\n    Usage,\n)",
        methods='''    async def request(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse:
        """Call your model. This stub echoes the last user message."""
        last = next((m.text for m in reversed(messages) if m.role == "user"), "")
        usage = Usage(input_tokens=len(last.split()), output_tokens=len(last.split()) + 1, model_calls=1)
        return ModelResponse(text=f"echo: {last}", usage=usage, model=self.name, finish_reason="stop")

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> AsyncIterator[ModelDelta]:
        response = await self.request(messages, tools, settings)
        for word in (response.text or "").split(" "):
            yield ModelDelta(text=word + " ")
        yield ModelDelta(usage=response.usage, finish_reason="stop")
''',
        factory_kwargs='"api_key": "test-secret-key-123456"',
        usage_config='{"base_url": "https://llm.example/v1", "api_key": "${LLM_API_KEY}"}',
    ),
    "toolkit": _Stub(
        suite="ToolkitTests",
        base="Toolkit",
        summary="Provides tools to agents.",
        fields=[_Field("prefix", "str", '""', "Prefix added to every tool name."), _API_KEY],
        imports="from collections.abc import Sequence\nfrom typing import Any\n\nfrom atliq.agents.tools import FunctionTool, Tool",
        methods='''    def tools(self) -> Sequence[Tool]:
        """The tools this toolkit offers. Every tool needs a description, a JSON schema (taken from the type
        hints) and a declared ``side_effects``: ``"none"``, ``"read"`` or ``"write"``."""
        prefix = self.config.prefix  # type: ignore[attr-defined]

        def lookup_order(order_id: str) -> dict[str, Any]:
            """Look up an order by id."""
            return {"order_id": order_id, "status": "shipped"}

        def cancel_order(order_id: str) -> dict[str, Any]:
            """Cancel an order. The idempotency key (ctx.idempotency_key) makes retries safe."""
            return {"order_id": order_id, "status": "cancelled"}

        return [
            FunctionTool(lookup_order, name=f"{prefix}lookup_order", side_effects="read"),
            FunctionTool(cancel_order, name=f"{prefix}cancel_order", side_effects="write"),
        ]
''',
        factory_kwargs='"api_key": "test-secret-key-123456"',
        usage_config='{"prefix": "orders_"}',
    ),
    "guardrail": _Stub(
        suite="GuardrailConnectorTests",
        base="GuardrailConnector",
        summary="Checks payloads and allows, blocks or rewrites them.",
        fields=[_Field("deny", "list[str]", '["forbidden"]', "Words that make the guardrail block.")],
        imports="from typing import Any\n\nfrom atliq.guardrails.base import GuardrailResult\nfrom atliq.guardrails.context import GuardrailContext",
        methods='''    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        """Return ``GuardrailResult.allow()``, ``.block(reason)``, ``.redact(new_payload)`` or ``.replace(...)``."""
        text = str(payload).lower()
        for word in self.config.deny:  # type: ignore[attr-defined]
            if word.lower() in text:
                return GuardrailResult.block(f"mentions '{word}'", matched=word)
        return GuardrailResult.allow()
''',
        test_fixtures='''
    @pytest.fixture
    def blocked_payload(self) -> str:
        return "this text is forbidden"
''',
        usage_config='{"deny": ["forbidden"]}',
    ),
}


def _words(name: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w]


def _normalise(name: str) -> str:
    words = _words(name)
    if words and words[0] == "atliq":
        words = words[1:]
    if not words:
        raise ConfigurationError(f"cannot derive a connector name from {name!r}", "INVALID_CONNECTOR_NAME")
    return "-".join(words)


def _config_class(stub: _Stub) -> str:
    lines = ["    class Config(ConnectorConfig):"]
    for f in stub.fields:
        lines.append(f"        {f.name}: {f.annotation} = {f.default}  # {f.description}")
    return "\n".join(lines)


def _connector_module(stub: _Stub, class_name: str, name: str) -> str:
    uses_secret = any("SecretStr" in f.annotation for f in stub.fields)
    stdlib_and_typing = stub.imports
    needs_any = "Any" in stub.init or "Any" in stub.methods
    if needs_any and "from typing import" not in stdlib_and_typing:
        stdlib_and_typing = "from typing import Any\n\n" + stdlib_and_typing if stdlib_and_typing else "from typing import Any"
    third_party = "from pydantic import SecretStr\n\n" if uses_secret else ""
    head = f'"""{stub.summary} Generated by ``atliq init connector {_kind_of(stub)} <dir>``; replace the stub."""\n\nfrom __future__ import annotations\n\n'
    # imports: std + third party first, then atliq
    std_lines = [ln for ln in stdlib_and_typing.split("\n")]
    atliq_idx = next((i for i, ln in enumerate(std_lines) if ln.startswith("from atliq")), len(std_lines))
    std_part = "\n".join(std_lines[:atliq_idx]).strip("\n")
    atliq_part = "\n".join(std_lines[atliq_idx:]).strip("\n")
    base_import = f"from atliq.connectors import ConnectorConfig, {stub.base}"
    atliq_lines = sorted({*(atliq_part.split("\n") if atliq_part else []), base_import}, key=lambda s: s.split(" import ")[0])
    # keep multi-line imports intact: they were provided as one block, so do not sort them apart
    if "(" in atliq_part:
        atliq_lines = [*atliq_part.split("\n"), base_import]
    sections = [s for s in (std_part, third_party.strip("\n")) if s]
    import_block = "\n\n".join([*sections, "\n".join(atliq_lines)]) + "\n"
    return (
        head
        + import_block
        + (f"\n{stub.extras}" if stub.extras else "")
        + f'''

class {class_name}({stub.base}):
    """{stub.summary}"""

    name = "{name}"
    version = "0.1.0"
    sdk_compat = ">=1.0,<2"
{stub.capabilities}
{_config_class(stub)}

{stub.init}{stub.methods}'''
    )


def _kind_of(stub: _Stub) -> str:
    for kind, s in _STUBS.items():
        if s is stub:
            return kind
    return "?"


def _readme(kind: str, stub: _Stub, class_name: str, name: str, import_name: str) -> str:
    rows = "\n".join(f"| `{f.name}` | `{f.annotation}` | `{f.default}` | {f.description} |" for f in stub.fields)
    return f"""# atliq-{name}

A `{kind}` connector for the [Atliq SDK](https://pypi.org/project/atliq-sdk/): {stub.summary.lower()}

Registered as `{kind}` / `{name}` in the `atliq.connectors` entry-point group.

## Install

```bash
pip install atliq-{name}
```

## Configuration

| Option | Type | Default | Description |
|---|---|---|---|
{rows}

Secrets are `SecretStr` values: they never appear in `repr`, logs or spans. In specs write `${{ENV_VAR}}` instead of the value.

## Use

```python
from atliq.connectors import registry

connector = registry.create("{kind}", "{name}", {stub.usage_config})
```

or in a spec: `{{type: {name}, config: {stub.usage_config}}}` (toolkits use `toolkit:`, guardrails `name:`).

Custom connectors run in your own application, in exported projects and in AgentBuilder code projects. Hosted
Enterprise RAG and spec agents run built-in connectors only (`CONNECTOR_NOT_AVAILABLE`).

## Test

```bash
pip install -e ".[dev]"
pytest
```

The tests subclass `atliq.testing.{stub.suite}`, which checks the connector contract: configuration validation, secret
redaction, lifecycle, the contract of a `{kind}`, cancellation, spans and registration.

## Versioning

Semantic versioning. `{class_name}.sdk_compat` says which SDK versions the connector works with (`>=1.0,<2`).
Import name: `{import_name}`.
"""


def _pyproject(name: str, import_name: str, class_name: str, stub: _Stub) -> str:
    deps = ", ".join(f'"{d}"' for d in ["atliq-sdk>=1.0,<2", *stub.extra_dependencies])
    return f"""[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[project]
name = "atliq-{name}"
version = "0.1.0"
description = "{stub.summary}"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [{deps}]

[project.optional-dependencies]
dev = ["pytest>=8"]

[project.entry-points."atliq.connectors"]
{name} = "{import_name}:{class_name}"

[tool.hatch.build.targets.wheel]
packages = ["src/{import_name}"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
"""


def _tests(stub: _Stub, class_name: str, import_name: str) -> str:
    needs_any = "Any" in stub.test_fixtures
    typing_import = "from typing import Any\n\n" if needs_any else ""
    kwargs = stub.factory_kwargs
    return f'''"""Conformance tests: the connector contract of the Atliq SDK (``atliq.testing.{stub.suite}``)."""

from __future__ import annotations

{typing_import}import pytest
from atliq.testing import {stub.suite}

from {import_name} import {class_name}


class Test{class_name}({stub.suite}):
    @pytest.fixture
    def connector_factory(self):  # type: ignore[no-untyped-def]
        def build(overrides=None):  # type: ignore[no-untyped-def]
            return {class_name}(**{{{kwargs}{", " if kwargs else ""}**(overrides or {{}})}})

        return build

    @pytest.fixture
    def invalid_config(self) -> dict[str, object]:
        return {{"definitely_invalid_type": object()}}
{stub.test_fixtures}'''


def scaffold_connector(kind: str, directory: str | Path, *, name: str | None = None) -> list[Path]:
    """Create a connector package for ``kind`` in ``directory`` and return the files written.

    The connector name comes from the directory name (``my-search`` gives package ``atliq-my-search``, import
    name ``atliq_my_search``) unless ``name`` is given. Refuses to write into a non-empty directory.
    """
    if kind not in _STUBS:
        raise ConnectorNotFound(f"unknown connector kind '{kind}'; kinds: {', '.join(kinds.KINDS)}")
    target = Path(directory)
    if target.exists() and any(target.iterdir()):
        raise ConfigurationError(f"{target} exists and is not empty", "DIRECTORY_NOT_EMPTY")
    connector_name = _normalise(name or target.resolve().name)
    import_name = "atliq_" + connector_name.replace("-", "_")
    class_name = "".join(w.capitalize() for w in _words(connector_name)) + kind.capitalize()
    stub = _STUBS[kind]

    files: dict[str, str] = {
        "pyproject.toml": _pyproject(connector_name, import_name, class_name, stub),
        "README.md": _readme(kind, stub, class_name, connector_name, import_name),
        "CHANGELOG.md": "# Changelog\n\n## 0.1.0\n\nInitial scaffold.\n",
        ".gitignore": "__pycache__/\n*.pyc\n.venv/\ndist/\n.pytest_cache/\n",
        f"src/{import_name}/__init__.py": f'"""{stub.summary}"""\n\nfrom {import_name}.connector import {class_name}\n\n__all__ = ["{class_name}"]\n',
        f"src/{import_name}/connector.py": _connector_module(stub, class_name, connector_name),
        f"src/{import_name}/py.typed": "",
        "tests/test_connector.py": _tests(stub, class_name, import_name),
    }
    written: list[Path] = []
    for rel, text in files.items():
        path = target / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    return written
