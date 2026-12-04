"""The conformance suites run against valid example connectors (they must pass) and against broken ones
(they must catch the breakage)."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable
from typing import Any

import pytest
from connector_examples import (
    SECRET,
    CorpusRetriever,
    DemoToolkit,
    EchoModel,
    ForbiddenWordGuardrail,
    HashEmbedder,
    LineParser,
    MemIndex,
    MemSource,
    OverlapReranker,
    WordChunker,
)
from pydantic import SecretStr

from atliq.connectors import ConnectorConfig, RetrieverConnector, registry
from atliq.rag.protocols import Hit
from atliq.testing import (
    ChunkerConnectorTests,
    EmbedderConnectorTests,
    GuardrailConnectorTests,
    IndexConnectorTests,
    ModelConnectorTests,
    ParserConnectorTests,
    RerankerConnectorTests,
    RetrieverConnectorTests,
    SourceConnectorTests,
    ToolkitTests,
)

EXAMPLES = [
    MemSource, LineParser, WordChunker, HashEmbedder, MemIndex, CorpusRetriever,
    OverlapReranker, EchoModel, DemoToolkit, ForbiddenWordGuardrail,
]  # fmt: skip


@pytest.fixture(autouse=True)
def _register_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    """Register the examples as if their package were installed."""
    eps = [
        importlib.metadata.EntryPoint(name=cls.name, value=f"connector_examples:{cls.__name__}", group="atliq.connectors")
        for cls in EXAMPLES
    ]
    monkeypatch.setattr(registry, "_default_entry_points", lambda group: eps)


def factory_for(cls: type, **base: Any) -> Callable[..., Any]:
    return lambda overrides=None: cls(**{**base, **(overrides or {})})


class TestMemSource(SourceConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(MemSource)

    @pytest.fixture
    def invalid_config(self) -> dict[str, Any]:
        return {"texts": "not a list"}


class TestLineParser(ParserConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(LineParser)

    @pytest.fixture
    def invalid_config(self) -> dict[str, Any]:
        return {"encoding": 12}


class TestWordChunker(ChunkerConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(WordChunker)

    @pytest.fixture
    def invalid_config(self) -> dict[str, Any]:
        return {"max_words": "many"}


class TestHashEmbedder(EmbedderConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(HashEmbedder)

    @pytest.fixture
    def invalid_config(self) -> dict[str, Any]:
        return {"dims": "wide"}


class TestMemIndex(IndexConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(MemIndex)

    @pytest.fixture
    def filter_case(self) -> Any:
        return ({"doc_type": "policy"}, lambda h: h.metadata.get("doc_type") == "policy")

    @pytest.fixture
    def unsupported_filter(self) -> dict[str, Any]:
        return {"doc_type": {"any_of": ["policy"]}}


class TestCorpusRetriever(RetrieverConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(CorpusRetriever)

    @pytest.fixture
    def filter_case(self) -> Any:
        return ({"doc_type": "policy"}, lambda h: h.metadata.get("doc_type") == "policy")

    @pytest.fixture
    def invalid_config(self) -> dict[str, Any]:
        return {"api_key": ["not", "a", "secret"]}


class TestOverlapReranker(RerankerConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(OverlapReranker)

    @pytest.fixture
    def invalid_config(self) -> dict[str, Any]:
        return {"keep": "some"}


class TestEchoModel(ModelConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(EchoModel)


class TestDemoToolkit(ToolkitTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(DemoToolkit)


class TestForbiddenWord(GuardrailConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        return factory_for(ForbiddenWordGuardrail)

    @pytest.fixture
    def blocked_payload(self) -> str:
        return "this is Forbidden content"


# ---------------------------------------------------------------------------------------- the suites catch bugs


class _Broken(RetrieverConnector):
    """Configurable bad retriever."""

    name = "broken"
    version = "1.0.0"
    capabilities = {"filters": {"eq"}}
    mode = "unsorted"

    class Config(ConnectorConfig):
        api_key: str = SECRET  # a plain str: leaks, unlike SecretStr

    async def retrieve(self, queries: list[str], filters: Any, top_k: int, ctx: Any) -> list[Hit]:
        hits = [Hit(chunk_id=f"c{i}", document_id="d", text="t", score=float(i)) for i in range(5)]  # ascending: wrong
        if self.mode == "sorted_no_top_k":
            return sorted(hits, key=lambda h: -h.score)
        if self.mode == "ignores_filters":
            return sorted(hits, key=lambda h: -h.score)[:top_k]
        return hits[:top_k]


def _make(mode: str) -> Callable[..., Any]:
    cls = type("B", (_Broken,), {"mode": mode})
    return lambda overrides=None: cls(**(overrides or {}))


FAILS = (AssertionError, pytest.fail.Exception)


def test_suite_catches_unsorted_hits() -> None:
    with pytest.raises(FAILS, match="descending"):
        RetrieverConnectorTests().test_hits_are_ordered_and_bounded(_make("unsorted"), ["q"], 3)


def test_suite_catches_ignored_top_k() -> None:
    with pytest.raises(FAILS, match="top_k"):
        RetrieverConnectorTests().test_hits_are_ordered_and_bounded(_make("sorted_no_top_k"), ["q"], 3)


def test_suite_catches_silently_ignored_filters() -> None:
    suite = RetrieverConnectorTests()
    with pytest.raises(FAILS):
        suite.test_unsupported_filters_are_rejected_not_ignored(_make("ignores_filters"), ["q"], 3, "auto")


def test_suite_catches_leaking_secrets() -> None:
    with pytest.raises(FAILS, match="leaks"):
        RetrieverConnectorTests().test_secrets_are_redacted(_make("unsorted"), [SECRET])


def test_suite_checks_embedder_dimensions() -> None:
    class Wrong(HashEmbedder):
        name = "wrong-dims"

        async def embed_query(self, text: str) -> list[float]:
            return [0.0, 1.0]

    suite = EmbedderConnectorTests()
    with pytest.raises(FAILS, match="dimensions"):
        suite.test_dimensions_and_shapes(factory_for(Wrong), ["a b", "c d"])


def test_suite_checks_toolkit_descriptions_and_schemas() -> None:
    from atliq.agents.tools import Tool

    class NoDescription(Tool):
        async def call(self, ctx: Any, arguments: dict[str, Any]) -> Any:
            return None

    class BadToolkit(DemoToolkit):
        name = "bad-toolkit"

        def tools(self) -> list[Tool]:  # type: ignore[override]
            return [NoDescription("thing", "", {"type": "object", "properties": {}})]

    with pytest.raises(FAILS, match="description"):
        ToolkitTests().test_tools_are_valid(factory_for(BadToolkit), False)


def test_suite_checks_write_tools_send_idempotency_key() -> None:
    from atliq.agents.tools import Tool

    class W(Tool):
        @property
        def sends_idempotency_key(self) -> bool:
            return False

        async def call(self, ctx: Any, arguments: dict[str, Any]) -> Any:
            return None

    class T(DemoToolkit):
        name = "w-toolkit"

        def tools(self) -> list[Tool]:  # type: ignore[override]
            return [W("write_thing", "Writes.", {"type": "object", "properties": {}}, side_effects="write")]

    with pytest.raises(FAILS, match="idempotency"):
        ToolkitTests().test_tools_are_valid(factory_for(T), False)


def test_suite_checks_index_delete() -> None:
    class Forgetful(MemIndex):
        name = "forgetful"

        async def delete(self, document_id: str) -> None:
            return None

    suite = IndexConnectorTests()
    from atliq.rag.protocols import Chunk, Document

    doc = Document(id="doc-1", content="x")
    chunks = [Chunk(id="doc-1:0", document_id="doc-1", index=0, text="hello world")]
    with pytest.raises(FAILS):
        suite.test_delete_removes_the_document(factory_for(Forgetful), doc, chunks, [[1.0, 0.0, 0.0, 0.0]])


def test_secret_detection_walks_nested_configs() -> None:
    from pydantic import BaseModel

    from atliq.testing.connectors import collect_secrets

    class Inner(BaseModel):
        tokens: dict[str, SecretStr]

    class Outer(ConnectorConfig):
        inner: Inner
        keys: list[SecretStr]

    cfg = Outer(inner=Inner(tokens={"a": SecretStr("alpha-secret")}), keys=[SecretStr("beta-secret"), SecretStr("")])
    assert sorted(collect_secrets(cfg)) == ["alpha-secret", "beta-secret"]
