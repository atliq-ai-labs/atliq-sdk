"""Conformance test suites for connectors.

A connector package subclasses the suite of its kind, supplies a factory and fixtures, and gets the
behaviour contract checked::

    from atliq.testing import RetrieverConnectorTests

    class TestExampleSearch(RetrieverConnectorTests):
        @pytest.fixture
        def connector_factory(self):
            return lambda overrides=None: ExampleSearchRetriever(**{"base_url": "http://x", **(overrides or {})})

Fixtures every suite understands:

* ``connector_factory``: ``callable(config_overrides: dict | None) -> connector``. Each call returns a *fresh*
  connector built from a valid configuration plus the overrides.
* ``invalid_config``: overrides that make the configuration invalid (``None`` skips that check).
* ``secret_values``: extra secret strings that must never appear in ``repr``, logs or spans. Values of
  ``SecretStr`` fields of the configuration are found automatically.

Each suite adds fixtures for its kind (sample documents, queries, payloads) with sensible defaults where
possible. The suites checks are sync test methods (they run the connector with ``asyncio.run``), so they
work with or without ``pytest-asyncio``.
"""

from __future__ import annotations

import asyncio
import contextlib
import math
import re
from collections.abc import Callable, Iterator
from typing import Any, ClassVar
from unittest import mock

import pytest
from pydantic import BaseModel, SecretStr

from atliq import __version__
from atliq.connectors.base import Connector
from atliq.connectors.config import ConnectorConfig, HealthStatus
from atliq.errors import ConnectorError, ConnectorNotFound
from atliq.rag.protocols import Block, Chunk, Document, Hit

__all__ = [
    "SUITES",
    "ChunkerConnectorTests",
    "ConnectorTests",
    "EmbedderConnectorTests",
    "GuardrailConnectorTests",
    "IndexConnectorTests",
    "ModelConnectorTests",
    "ParserConnectorTests",
    "RerankerConnectorTests",
    "RetrieverConnectorTests",
    "SourceConnectorTests",
    "ToolkitTests",
    "capture_connector_spans",
    "collect_secrets",
]

Factory = Callable[..., Connector]

MIN_SECRET_LEN = 6  # shorter strings would match by chance in a repr


def run(coro: Any) -> Any:
    """Run a coroutine to completion in a fresh event loop."""
    return asyncio.run(coro)


def collect_secrets(value: Any) -> list[str]:
    """Every ``SecretStr`` value reachable from ``value`` (a config, a dict, a list...)."""
    if isinstance(value, SecretStr):
        s = value.get_secret_value()
        return [s] if s else []
    if isinstance(value, BaseModel):
        out: list[str] = []
        for name in type(value).model_fields:
            out.extend(collect_secrets(getattr(value, name, None)))
        return out
    if isinstance(value, dict):
        return [s for v in value.values() for s in collect_secrets(v)]
    if isinstance(value, (list, tuple, set, frozenset)):
        return [s for v in value for s in collect_secrets(v)]
    return []


def _dump_json(config: BaseModel) -> str:
    """``model_dump_json()``, or the python dump when the config holds objects JSON cannot express (a model
    object, a Pydantic class)."""
    try:
        return config.model_dump_json()
    except (ValueError, TypeError):  # PydanticSerializationError is a ValueError
        return str(config.model_dump())


@contextlib.contextmanager
def capture_connector_spans() -> Iterator[Any]:
    """Capture connector spans in memory: yields an ``InMemorySpanExporter`` (skips the test when
    ``opentelemetry-sdk`` is not installed)."""
    sdk_trace = pytest.importorskip("opentelemetry.sdk.trace")
    export = pytest.importorskip("opentelemetry.sdk.trace.export")
    memory = pytest.importorskip("opentelemetry.sdk.trace.export.in_memory_span_exporter")
    exporter = memory.InMemorySpanExporter()
    provider = sdk_trace.TracerProvider()
    provider.add_span_processor(export.SimpleSpanProcessor(exporter))
    with mock.patch("atliq.connectors.base._tracer", lambda: provider.get_tracer("atliq.connectors")):
        yield exporter


class ConnectorTests:
    """Checks every connector has to pass, whatever its kind. Use a kind specific subclass."""

    kind: ClassVar[str] = ""
    #: ``False`` for kinds whose methods are synchronous (parser, chunker, toolkit).
    async_methods: ClassVar[bool] = True

    # ---- fixtures a package provides ------------------------------------------------------------

    @pytest.fixture
    def connector_factory(self) -> Factory:
        raise NotImplementedError(
            "provide a `connector_factory` fixture: callable(config_overrides: dict | None) -> connector"
        )

    @pytest.fixture
    def invalid_config(self) -> dict[str, Any] | None:
        """Overrides that make the configuration invalid, for example ``{"timeout_s": "soon"}``."""
        return None

    @pytest.fixture
    def secret_values(self) -> list[str]:
        """Extra secrets that must never leak (``SecretStr`` config fields are detected automatically)."""
        return []

    # ---- helpers -------------------------------------------------------------------------------------

    @pytest.fixture
    def make(self, connector_factory: Factory) -> Iterator[Factory]:
        """``make(overrides)``: like the factory, but closes every connector at the end of the test."""
        created: list[Connector] = []

        def build(overrides: dict[str, Any] | None = None) -> Connector:
            c = connector_factory(overrides)
            created.append(c)
            return c

        yield build
        for c in created:
            with contextlib.suppress(Exception):
                run(c.close())

    async def exercise_async(self, connector: Any, request: pytest.FixtureRequest) -> None:
        """One representative call of the kind's main method (override in async kinds)."""
        await connector.health()

    def exercise_sync(self, connector: Any, request: pytest.FixtureRequest) -> None:
        """One representative call of the kind's main method (override in sync kinds)."""

    def _exercise(self, connector: Any, request: pytest.FixtureRequest) -> None:
        if self.async_methods:
            run(self.exercise_async(connector, request))
        else:
            self.exercise_sync(connector, request)

    def _all_secrets(self, connector: Connector, secret_values: list[str]) -> list[str]:
        found = [*collect_secrets(connector.config), *secret_values]
        return [s for s in dict.fromkeys(found) if len(s) >= MIN_SECRET_LEN]

    # ---- identity ---------------------------------------------------------------------------------------

    def test_identity(self, make: Factory) -> None:
        c = make()
        cls = type(c)
        assert cls.kind == self.kind, f"kind is {cls.kind!r}, the suite is for {self.kind!r}"
        assert isinstance(cls.identity(), str) and cls.identity(), "connector needs a non-empty `name`"
        assert re.match(r"^\d+\.\d+", cls.version), f"version {cls.version!r} is not like 1.2.3"
        from atliq.connectors.registry import satisfies

        assert satisfies(__version__, cls.sdk_compat), f"sdk_compat {cls.sdk_compat!r} excludes SDK {__version__}"
        assert issubclass(cls.Config, ConnectorConfig), "Config must subclass ConnectorConfig"
        assert isinstance(cls.capabilities, dict), "capabilities must be a dict"
        assert isinstance(c.config, cls.Config)

    # ---- configuration ------------------------------------------------------------------------------

    def test_configuration_validated(self, make: Factory, invalid_config: dict[str, Any] | None) -> None:
        with pytest.raises((ValueError, TypeError)):  # pydantic ValidationError and ConfigurationError qualify
            make({"definitely_not_a_config_field": 1})
        if invalid_config is None:
            pytest.skip("no `invalid_config` fixture: only unknown fields were checked")
        with pytest.raises((ValueError, TypeError)):
            make(invalid_config)

    def test_secrets_are_redacted(self, make: Factory, secret_values: list[str]) -> None:
        c = make()
        secrets = self._all_secrets(c, secret_values)
        views = {
            "repr(connector)": repr(c),
            "str(connector)": str(c),
            "repr(config)": repr(c.config),
            "str(config)": str(c.config),
            "config.model_dump_json()": _dump_json(c.config),
            "config.model_dump()": str(c.config.model_dump()),
        }
        for secret in secrets:
            for label, text in views.items():
                assert secret not in text, f"a secret leaks through {label}: use pydantic.SecretStr"

    # ---- lifecycle -------------------------------------------------------------------------------------

    def test_lifecycle(self, make: Factory) -> None:
        c = make()

        async def go() -> None:
            await c.setup()
            await c.setup()  # idempotent
            status = await c.health()
            assert isinstance(status, HealthStatus)
            await c.close()
            await c.close()  # safe to call twice
            await c.setup()  # a closed connector can be set up again
            await c.close()

        run(go())

    # ---- spans -----------------------------------------------------------------------------------------

    def test_spans(self, make: Factory, secret_values: list[str], request: pytest.FixtureRequest) -> None:
        with capture_connector_spans() as exporter:
            c = make()
            self._exercise(c, request)
        cls = type(c)
        name = f"atliq.connector {cls.kind}.{cls.identity()}"
        spans = [s for s in exporter.get_finished_spans() if s.name == name]
        assert spans, f"no span named {name!r} was produced by the kind's main method"
        attrs = dict(spans[0].attributes or {})
        assert attrs.get("atliq.connector.kind") == cls.kind
        assert attrs.get("atliq.connector.name") == cls.identity()
        assert attrs.get("atliq.connector.version") == cls.version
        assert attrs.get("atliq.connector.outcome") == "ok"
        everything = " ".join(
            str(dict(s.attributes or {})) + " ".join(str(dict(e.attributes or {})) for e in s.events)
            for s in exporter.get_finished_spans()
        )
        for secret in self._all_secrets(c, secret_values):
            assert secret not in everything, "a secret appears in a span"

    # ---- cancellation ----------------------------------------------------------------------------------

    def test_cancellation_leaves_connector_usable(self, make: Factory, request: pytest.FixtureRequest) -> None:
        if not self.async_methods:
            pytest.skip("synchronous kind")
        c = make()

        async def go() -> None:
            await self.exercise_async(c, request)
            task = asyncio.ensure_future(self.exercise_async(c, request))
            await asyncio.sleep(0)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await self.exercise_async(c, request)  # still works

        run(go())

    # ---- registration ----------------------------------------------------------------------------------

    def test_registered_through_entry_point(self, make: Factory) -> None:
        from atliq.connectors.registry import ConnectorRegistry

        cls = type(make())
        try:
            found = ConnectorRegistry().get(cls.kind, cls.identity())
        except ConnectorNotFound as exc:
            pytest.skip(
                f"{cls.__name__} is not registered under the 'atliq.connectors' entry-point group "
                f"(install the package, for example `pip install -e .`): {exc}"
            )
        assert found is cls, f"the registry resolves {cls.kind}.{cls.identity()} to {found!r}, not {cls!r}"


# --------------------------------------------------------------------------- source


class SourceConnectorTests(ConnectorTests):
    """``SourceConnector``: ``items()`` yields ``Document``s."""

    kind = "source"

    @pytest.fixture
    def allow_empty(self) -> bool:
        """``True`` when the factory's source may legitimately yield nothing."""
        return False

    async def exercise_async(self, connector: Any, request: pytest.FixtureRequest) -> None:
        _ = [d async for d in connector.items()]

    def test_items_are_documents(self, make: Factory, allow_empty: bool) -> None:
        c = make()

        async def go() -> list[Any]:
            return [d async for d in c.items()]

        docs = run(go())
        if not allow_empty:
            assert docs, "the source yielded no documents"
        for d in docs:
            assert isinstance(d, Document), f"items() must yield Document, got {type(d).__name__}"
            assert d.content is not None
            assert d.external_id or d.id or d.filename or d.title or d.source, "a document needs some identity"

    def test_can_be_iterated_again_and_concurrently(self, make: Factory) -> None:
        c = make()

        async def go() -> tuple[int, int, int]:
            first = [d async for d in c.items()]

            async def collect() -> int:
                return len([d async for d in c.items()])

            a, b = await asyncio.gather(collect(), collect())
            return len(first), a, b

        first, a, b = run(go())
        assert first == a == b, f"iteration is not repeatable: {first}, {a}, {b} documents"

    def test_sync_wrapper(self, make: Factory) -> None:
        c = make()

        async def go() -> int:
            return len([d async for d in c.items()])

        assert len(c.items_sync()) == run(go())


# --------------------------------------------------------------------------- parser


class ParserConnectorTests(ConnectorTests):
    """``ParserConnector``: ``parse(content, content_type, filename)`` returns ``Block``s."""

    kind = "parser"
    async_methods = False

    @pytest.fixture
    def sample_content(self) -> tuple[bytes, str, str]:
        """``(content, content_type, filename)`` the parser must be able to read."""
        return (b"# Refunds\n\nAnnual plans can be refunded within 30 days.\n", "text/markdown", "refunds.md")

    def exercise_sync(self, connector: Any, request: pytest.FixtureRequest) -> None:
        connector.parse(*request.getfixturevalue("sample_content"))

    def test_parse_returns_blocks(self, make: Factory, sample_content: tuple[bytes, str, str]) -> None:
        blocks = make().parse(*sample_content)
        assert isinstance(blocks, list) and blocks, "parse() must return a non-empty list of Block"
        for b in blocks:
            assert isinstance(b, Block)
            assert isinstance(b.text, str)
        assert any(b.text.strip() for b in blocks), "all blocks are empty"

    def test_parse_is_deterministic(self, make: Factory, sample_content: tuple[bytes, str, str]) -> None:
        c = make()
        first = [b.model_dump() for b in c.parse(*sample_content)]
        second = [b.model_dump() for b in c.parse(*sample_content)]
        assert first == second

    def test_empty_content_does_not_crash(self, make: Factory, sample_content: tuple[bytes, str, str]) -> None:
        _, content_type, filename = sample_content
        try:
            out = make().parse(b"", content_type, filename)
        except ConnectorError:
            return  # refusing empty input with a ConnectorError is fine
        assert isinstance(out, list)


# --------------------------------------------------------------------------- chunker


class ChunkerConnectorTests(ConnectorTests):
    """``ChunkerConnector``: ``chunk(blocks, settings)`` returns ``Chunk``s."""

    kind = "chunker"
    async_methods = False

    @pytest.fixture
    def sample_blocks(self) -> list[Block]:
        words = " ".join(f"word{i}" for i in range(120))
        return [
            Block(type="heading", text="Refund policy", level=1),
            Block(type="paragraph", text="Annual plans can be refunded within thirty days of purchase."),
            Block(type="paragraph", text=words),
            Block(type="paragraph", text="Monthly plans are not refundable after the first week."),
        ]

    @pytest.fixture
    def chunk_settings(self) -> dict[str, Any] | None:
        return None

    @pytest.fixture
    def check_coverage(self) -> bool:
        """Every word of the blocks must show up in some chunk (set ``False`` for lossy chunkers)."""
        return True

    def exercise_sync(self, connector: Any, request: pytest.FixtureRequest) -> None:
        connector.chunk(request.getfixturevalue("sample_blocks"), request.getfixturevalue("chunk_settings"))

    def test_chunks_are_well_formed(
        self, make: Factory, sample_blocks: list[Block], chunk_settings: dict[str, Any] | None
    ) -> None:
        chunks = make().chunk(sample_blocks, chunk_settings)
        assert isinstance(chunks, list) and chunks, "chunk() must return a non-empty list of Chunk"
        indexes = []
        for ch in chunks:
            assert isinstance(ch, Chunk)
            assert ch.text.strip(), "empty chunk"
            indexes.append(ch.index)
        assert indexes == sorted(indexes), "chunk indexes must not go backwards"

    def test_chunking_is_deterministic(
        self, make: Factory, sample_blocks: list[Block], chunk_settings: dict[str, Any] | None
    ) -> None:
        c = make()
        a = [(x.text, x.index) for x in c.chunk(sample_blocks, chunk_settings)]
        b = [(x.text, x.index) for x in c.chunk(sample_blocks, chunk_settings)]
        assert a == b

    def test_nothing_in_nothing_out(self, make: Factory, chunk_settings: dict[str, Any] | None) -> None:
        assert make().chunk([], chunk_settings) == []

    def test_no_text_is_lost(
        self, make: Factory, sample_blocks: list[Block], chunk_settings: dict[str, Any] | None, check_coverage: bool
    ) -> None:
        if not check_coverage:
            pytest.skip("lossy chunker")
        chunks = make().chunk(sample_blocks, chunk_settings)
        have = {w for ch in chunks for w in (ch.text + " " + " ".join(ch.heading_path)).split()}
        want = {w for b in sample_blocks for w in b.text.split()}
        assert want <= have, f"words missing from the chunks: {sorted(want - have)[:5]}"


# --------------------------------------------------------------------------- embedder


class EmbedderConnectorTests(ConnectorTests):
    """``EmbedderConnector``: ``embed_passages``, ``embed_query`` and ``dimensions``."""

    kind = "embedder"

    @pytest.fixture
    def sample_texts(self) -> list[str]:
        return ["refund policy for annual plans", "how to reset a password"]

    @pytest.fixture
    def deterministic(self) -> bool:
        return True

    async def exercise_async(self, connector: Any, request: pytest.FixtureRequest) -> None:
        await connector.embed_query(request.getfixturevalue("sample_texts")[0])

    def test_dimensions_and_shapes(self, make: Factory, sample_texts: list[str]) -> None:
        c = make()

        async def go() -> tuple[list[list[float]], list[float]]:
            await c.setup()
            return await c.embed_passages(sample_texts), await c.embed_query(sample_texts[0])

        passages, query = run(go())
        dims = c.dimensions
        assert isinstance(dims, int) and dims > 0, "`dimensions` must be a positive int after setup"
        assert len(passages) == len(sample_texts)
        for vec in [*passages, query]:
            assert len(vec) == dims, f"vector has {len(vec)} dimensions, `dimensions` says {dims}"
            assert all(isinstance(x, float) and math.isfinite(x) for x in vec)

    def test_deterministic(self, make: Factory, sample_texts: list[str], deterministic: bool) -> None:
        if not deterministic:
            pytest.skip("embedder is not deterministic")
        c = make()

        async def go() -> tuple[list[float], list[float]]:
            return await c.embed_query(sample_texts[0]), await c.embed_query(sample_texts[0])

        a, b = run(go())
        assert all(abs(x - y) < 1e-6 for x, y in zip(a, b, strict=True))

    def test_no_texts_no_vectors(self, make: Factory) -> None:
        c = make()

        async def go() -> list[list[float]]:
            return await c.embed_passages([])  # type: ignore[no-any-return]

        assert run(go()) == []

    def test_sync_wrapper(self, make: Factory, sample_texts: list[str]) -> None:
        c = make()
        vec = c.embed_query_sync(sample_texts[0])
        assert len(vec) == c.dimensions


# --------------------------------------------------------------------------- index


class IndexConnectorTests(ConnectorTests):
    """``IndexConnector``: ``upsert``, ``delete``, ``vector_search``, ``keyword_search``, ``get``.

    The factory must return a *fresh, empty, isolated* index (a new collection, a new in-memory store).
    Override ``embedding_dimensions`` when the index is configured for another size than 4.
    """

    kind = "index"

    @pytest.fixture
    def embedding_dimensions(self) -> int:
        return 4

    @pytest.fixture
    def sample_document(self) -> Document:
        return Document(id="doc-1", content="refund policy", title="Refund policy", metadata={"doc_type": "policy"})

    @pytest.fixture
    def sample_chunks(self) -> list[Chunk]:
        texts = [
            "Annual plans can be refunded within thirty days of purchase.",
            "Monthly plans are not refundable after the first week.",
            "Invoices are emailed on the first day of every month.",
        ]
        return [
            Chunk(id=f"doc-1:{i}", document_id="doc-1", index=i, text=t, metadata={"doc_type": "policy"})
            for i, t in enumerate(texts)
        ]

    @pytest.fixture
    def sample_embeddings(self, embedding_dimensions: int) -> list[list[float]]:
        out = []
        for i in range(3):
            vec = [0.0] * embedding_dimensions
            vec[i % embedding_dimensions] = 1.0
            out.append(vec)
        return out

    @pytest.fixture
    def keyword_query(self) -> str:
        return "invoices"

    @pytest.fixture
    def filter_case(self) -> tuple[dict[str, Any], Callable[[Hit], bool]] | None:
        """A filter the index declares in ``capabilities["filters"]`` and a predicate every hit must satisfy,
        for example ``({"doc_type": "policy"}, lambda hit: hit.metadata.get("doc_type") == "policy")``."""
        return None

    @pytest.fixture
    def unsupported_filter(self) -> dict[str, Any] | None:
        """A filter the index cannot honour (it must raise ``ConnectorError`` instead of ignoring it)."""
        return None

    async def exercise_async(self, connector: Any, request: pytest.FixtureRequest) -> None:
        doc = request.getfixturevalue("sample_document")
        chunks = request.getfixturevalue("sample_chunks")
        embs = request.getfixturevalue("sample_embeddings")
        await connector.upsert(doc, chunks, embs)
        await connector.vector_search(embs[0], 2, None)

    def _load(self, c: Any, doc: Document, chunks: list[Chunk], embs: list[list[float]]) -> None:
        async def go() -> None:
            await c.upsert(doc, chunks, embs)

        run(go())

    def test_upsert_then_get(
        self, make: Factory, sample_document: Document, sample_chunks: list[Chunk], sample_embeddings: list[list[float]]
    ) -> None:
        c = make()

        async def go() -> Any:
            await c.upsert(sample_document, sample_chunks, sample_embeddings)
            return await c.get(sample_chunks[1].id or "")

        hit = run(go())
        assert isinstance(hit, Hit), "get() must return the stored chunk as a Hit"
        assert hit.text == sample_chunks[1].text
        assert hit.document_id == "doc-1"

        async def missing() -> Any:
            return await c.get("no-such-chunk")

        assert run(missing()) is None

    def test_vector_search_orders_by_score_and_honours_top_k(
        self, make: Factory, sample_document: Document, sample_chunks: list[Chunk], sample_embeddings: list[list[float]]
    ) -> None:
        c = make()

        async def go() -> tuple[list[Hit], list[Hit]]:
            await c.upsert(sample_document, sample_chunks, sample_embeddings)
            return (
                await c.vector_search(sample_embeddings[0], 2, None),
                await c.vector_search(sample_embeddings[0], 10, None),
            )

        two, many = run(go())
        assert 1 <= len(two) <= 2, "top_k=2 must return at most 2 hits"
        assert two[0].chunk_id == sample_chunks[0].id, "the closest vector must come first"
        for hits in (two, many):
            scores = [h.score for h in hits]
            assert scores == sorted(scores, reverse=True), "hits must be ordered by descending score"

    def test_keyword_search(
        self,
        make: Factory,
        sample_document: Document,
        sample_chunks: list[Chunk],
        sample_embeddings: list[list[float]],
        keyword_query: str,
    ) -> None:
        c = make()

        async def go() -> list[Hit]:
            await c.upsert(sample_document, sample_chunks, sample_embeddings)
            return await c.keyword_search(keyword_query, 5, None)  # type: ignore[no-any-return]

        hits = run(go())
        assert any(h.chunk_id == sample_chunks[2].id for h in hits), "keyword search missed the matching chunk"
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True)

    def test_upsert_twice_does_not_duplicate(
        self, make: Factory, sample_document: Document, sample_chunks: list[Chunk], sample_embeddings: list[list[float]]
    ) -> None:
        c = make()

        async def go() -> list[Hit]:
            await c.upsert(sample_document, sample_chunks, sample_embeddings)
            await c.upsert(sample_document, sample_chunks, sample_embeddings)
            return await c.vector_search(sample_embeddings[0], 50, None)  # type: ignore[no-any-return]

        ids = [h.chunk_id for h in run(go())]
        assert len(ids) == len(set(ids)) <= len(sample_chunks)

    def test_delete_removes_the_document(
        self, make: Factory, sample_document: Document, sample_chunks: list[Chunk], sample_embeddings: list[list[float]]
    ) -> None:
        c = make()

        async def go() -> tuple[Any, list[Hit]]:
            await c.upsert(sample_document, sample_chunks, sample_embeddings)
            await c.delete(sample_document.id or "")
            await c.delete(sample_document.id or "")  # deleting twice is not an error  # type: ignore[attr-defined]
            return await c.get(sample_chunks[0].id or ""), await c.vector_search(sample_embeddings[0], 10, None)

        got, hits = run(go())
        assert got is None and hits == []

    def test_declared_filters_are_honoured(
        self,
        make: Factory,
        sample_document: Document,
        sample_chunks: list[Chunk],
        sample_embeddings: list[list[float]],
        filter_case: tuple[dict[str, Any], Callable[[Hit], bool]] | None,
    ) -> None:
        if filter_case is None:
            pytest.skip("no `filter_case` fixture")
        filters, predicate = filter_case
        c = make()

        async def go() -> list[Hit]:
            await c.upsert(sample_document, sample_chunks, sample_embeddings)
            return await c.vector_search(sample_embeddings[0], 10, filters)  # type: ignore[no-any-return]

        hits = run(go())
        assert hits, "the filter removed every hit"
        assert all(predicate(h) for h in hits), "a hit violates the filter"

    def test_unsupported_filter_is_rejected(
        self,
        make: Factory,
        sample_document: Document,
        sample_chunks: list[Chunk],
        sample_embeddings: list[list[float]],
        unsupported_filter: dict[str, Any] | None,
    ) -> None:
        if unsupported_filter is None:
            pytest.skip("no `unsupported_filter` fixture")
        c = make()

        async def go() -> None:
            await c.upsert(sample_document, sample_chunks, sample_embeddings)
            await c.vector_search(sample_embeddings[0], 3, unsupported_filter)

        with pytest.raises(ConnectorError):
            run(go())


# --------------------------------------------------------------------------- retriever


class RetrieverConnectorTests(ConnectorTests):
    """``RetrieverConnector``: ``retrieve(queries, filters, top_k, ctx)``.

    The factory must return a retriever over some data (populate it in the factory). Retrievers return
    ``Hit``s ordered by descending score, honour ``top_k``, apply the filter conditions they declare in
    ``capabilities["filters"]``, and reject filters they cannot honour with ``ConnectorError``.
    """

    kind = "retriever"

    @pytest.fixture
    def sample_queries(self) -> list[str]:
        return ["refund policy"]

    @pytest.fixture
    def top_k(self) -> int:
        return 3

    @pytest.fixture
    def filter_case(self) -> tuple[dict[str, Any], Callable[[Hit], bool]] | None:
        """A filter declared in ``capabilities["filters"]`` plus a predicate every returned hit must satisfy."""
        return None

    @pytest.fixture
    def unsupported_filter(self) -> dict[str, Any] | str | None:
        """A filter the retriever cannot honour. Default ``"auto"`` derives one from the declared
        capabilities; ``None`` skips the check."""
        return "auto"

    async def exercise_async(self, connector: Any, request: pytest.FixtureRequest) -> None:
        await connector.retrieve(
            request.getfixturevalue("sample_queries"), None, request.getfixturevalue("top_k"), None
        )

    def test_hits_are_ordered_and_bounded(self, make: Factory, sample_queries: list[str], top_k: int) -> None:
        c = make()

        async def go() -> list[Hit]:
            return await c.retrieve(sample_queries, None, top_k, None)  # type: ignore[no-any-return]

        hits = run(go())
        assert all(isinstance(h, Hit) for h in hits)
        assert len(hits) <= top_k, f"asked for top_k={top_k}, got {len(hits)} hits"
        scores = [h.score for h in hits]
        assert scores == sorted(scores, reverse=True), "hits must be ordered by descending score"
        ids = [h.chunk_id for h in hits]
        assert len(ids) == len(set(ids)), "a chunk must not be returned twice"

    def test_top_k_one(self, make: Factory, sample_queries: list[str]) -> None:
        c = make()

        async def go() -> list[Hit]:
            return await c.retrieve(sample_queries, None, 1, None)  # type: ignore[no-any-return]

        assert len(run(go())) <= 1

    def test_capabilities_shape(self, make: Factory) -> None:
        declared = type(make()).capabilities.get("filters")
        if declared is not None:
            assert isinstance(declared, (set, frozenset, list, tuple, dict))
            assert all(isinstance(x, str) for x in declared), "capabilities['filters'] lists condition names"

    def test_declared_filters_are_honoured(
        self,
        make: Factory,
        sample_queries: list[str],
        top_k: int,
        filter_case: tuple[dict[str, Any], Callable[[Hit], bool]] | None,
    ) -> None:
        if filter_case is None:
            pytest.skip("no `filter_case` fixture")
        filters, predicate = filter_case
        c = make()

        async def go() -> list[Hit]:
            return await c.retrieve(sample_queries, filters, top_k, None)  # type: ignore[no-any-return]

        hits = run(go())
        assert hits, "the filter removed every hit"
        assert all(predicate(h) for h in hits), "a hit violates the filter"

    def test_unsupported_filters_are_rejected_not_ignored(
        self, make: Factory, sample_queries: list[str], top_k: int, unsupported_filter: Any
    ) -> None:
        c = make()
        if unsupported_filter == "auto":
            declared = set(type(c).capabilities.get("filters") or ())
            if "any_of" not in declared:
                unsupported_filter = {"_conformance_field": {"any_of": ["x"]}}
            elif "eq" not in declared:
                unsupported_filter = {"_conformance_field": "x"}
            else:
                pytest.skip("the retriever declares eq and any_of; supply `unsupported_filter`")
        if unsupported_filter is None:
            pytest.skip("`unsupported_filter` is None")

        async def go() -> None:
            await c.retrieve(sample_queries, unsupported_filter, top_k, None)

        with pytest.raises(ConnectorError):
            run(go())

    def test_sync_wrapper(self, make: Factory, sample_queries: list[str], top_k: int) -> None:
        hits = make().retrieve_sync(sample_queries, None, top_k, None)
        assert len(hits) <= top_k


# --------------------------------------------------------------------------- reranker


class RerankerConnectorTests(ConnectorTests):
    """``RerankerConnector``: ``rerank(query, hits, ctx)`` returns the hits reordered (or trimmed)."""

    kind = "reranker"

    @pytest.fixture
    def query(self) -> str:
        return "refund policy"

    @pytest.fixture
    def sample_hits(self) -> list[Hit]:
        texts = [
            "Invoices are emailed on the first day of every month.",
            "Annual plans can be refunded within thirty days of purchase.",
            "Monthly plans are not refundable after the first week.",
            "The office is closed on public holidays.",
        ]
        return [
            Hit(chunk_id=f"c{i}", document_id="d1", text=t, score=1.0 - i * 0.1) for i, t in enumerate(texts)
        ]

    async def exercise_async(self, connector: Any, request: pytest.FixtureRequest) -> None:
        await connector.rerank(request.getfixturevalue("query"), request.getfixturevalue("sample_hits"), None)

    def test_reranks_without_inventing_hits(self, make: Factory, query: str, sample_hits: list[Hit]) -> None:
        c = make()
        before = [h.chunk_id for h in sample_hits]

        async def go() -> list[Hit]:
            return await c.rerank(query, list(sample_hits), None)  # type: ignore[no-any-return]

        out = run(go())
        ids = [h.chunk_id for h in out]
        assert all(isinstance(h, Hit) for h in out)
        assert set(ids) <= set(before), "a reranker may only return the hits it was given"
        assert len(ids) == len(set(ids)), "duplicate hits"
        assert [h.chunk_id for h in sample_hits] == before, "the input list was modified"

    def test_nothing_in_nothing_out(self, make: Factory, query: str) -> None:
        c = make()

        async def go() -> list[Hit]:
            return await c.rerank(query, [], None)  # type: ignore[no-any-return]

        assert run(go()) == []


# --------------------------------------------------------------------------- model


class ModelConnectorTests(ConnectorTests):
    """``ModelConnector``: the ``Model`` protocol (``request`` and ``stream``).

    The factory must return a model wired to a fake backend (``respx`` or a stub transport): the suite
    makes real calls through it.
    """

    kind = "model"

    @pytest.fixture
    def sample_messages(self) -> list[Any]:
        from atliq.agents.models.base import Message

        return [Message.system("You are terse."), Message.user("Say hi.")]

    @pytest.fixture
    def supports_streaming(self) -> bool:
        return True

    async def exercise_async(self, connector: Any, request: pytest.FixtureRequest) -> None:
        from atliq.agents.models.base import ModelSettings

        await connector.request(request.getfixturevalue("sample_messages"), [], ModelSettings())

    def test_model_protocol_name(self, make: Factory) -> None:
        c = make()
        assert isinstance(c.name, str) and c.name, "a model needs a non-empty `name`"

    def test_request(self, make: Factory, sample_messages: list[Any]) -> None:
        from atliq.agents.models.base import ModelResponse, ModelSettings

        c = make()

        async def go() -> Any:
            return await c.request(sample_messages, [], ModelSettings())

        response = run(go())
        assert isinstance(response, ModelResponse)
        assert response.text or response.tool_calls, "the response has neither text nor tool calls"
        assert response.usage.input_tokens >= 0 and response.usage.output_tokens >= 0

    def test_stream(self, make: Factory, sample_messages: list[Any], supports_streaming: bool) -> None:
        if not supports_streaming:
            pytest.skip("model does not stream")
        from atliq.agents.models.base import ModelDelta, ModelSettings

        c = make()

        async def go() -> list[Any]:
            return [d async for d in c.stream(sample_messages, [], ModelSettings())]

        deltas = run(go())
        assert deltas and all(isinstance(d, ModelDelta) for d in deltas)
        assert any(d.text or d.tool_call_name for d in deltas), "the stream carried neither text nor tool calls"


# --------------------------------------------------------------------------- toolkit


class ToolkitTests(ConnectorTests):
    """``Toolkit``: ``tools()`` returns valid tools. Every tool needs a valid JSON schema, a description and a
    declared ``side_effects``."""

    kind = "toolkit"
    async_methods = False

    @pytest.fixture
    def allow_empty(self) -> bool:
        return False

    def exercise_sync(self, connector: Any, request: pytest.FixtureRequest) -> None:
        run(connector.ensure_setup())
        connector.tools()

    def _tools(self, c: Any) -> list[Any]:
        run(c.ensure_setup())
        return list(c.tools())

    def test_tools_are_valid(self, make: Factory, allow_empty: bool) -> None:
        import jsonschema

        from atliq.agents.tools import Tool

        tools = self._tools(make())
        if not allow_empty:
            assert tools, "the toolkit offers no tools"
        names = [t.name for t in tools]
        assert len(names) == len(set(names)), "tool names must be unique"
        for t in tools:
            assert isinstance(t, Tool), f"{t!r} is not an atliq.agents.tools.Tool"
            assert re.match(r"^[A-Za-z0-9_.-]{1,64}$", t.name), f"tool name {t.name!r} is not usable by models"
            assert isinstance(t.description, str) and t.description.strip(), f"tool {t.name} has no description"
            assert t.side_effects in ("none", "read", "write"), f"tool {t.name} has no declared side_effects"
            assert t.parameters.get("type") == "object", f"tool {t.name}: parameters must be an object schema"
            jsonschema.Draft202012Validator.check_schema(t.parameters)
            if t.side_effects == "write":
                assert t.sends_idempotency_key, f"write tool {t.name} must send its idempotency key"

    def test_tools_can_be_listed_twice(self, make: Factory) -> None:
        c = make()
        assert [t.name for t in self._tools(c)] == [t.name for t in self._tools(c)]


# --------------------------------------------------------------------------- guardrail


class GuardrailConnectorTests(ConnectorTests):
    """``GuardrailConnector``: ``check(ctx, payload)`` returns a ``GuardrailResult``."""

    kind = "guardrail"

    @pytest.fixture
    def placement(self) -> str:
        return "input"

    @pytest.fixture
    def allowed_payload(self) -> Any:
        return "What is the refund window for annual plans?"

    @pytest.fixture
    def blocked_payload(self) -> Any | None:
        """A payload the guardrail must not simply allow (block, redact or replace). ``None`` skips."""
        return None

    @pytest.fixture
    def guardrail_context(self, placement: str) -> Any:
        from atliq.agents.context import RunContext
        from atliq.guardrails.context import GuardrailContext

        return GuardrailContext(run=RunContext(deps=None, run_id="conformance"), placement=placement)  # type: ignore[arg-type]

    async def exercise_async(self, connector: Any, request: pytest.FixtureRequest) -> None:
        await connector.check(request.getfixturevalue("guardrail_context"), request.getfixturevalue("allowed_payload"))

    def test_allows_ordinary_payloads(self, make: Factory, guardrail_context: Any, allowed_payload: Any) -> None:
        from atliq.guardrails.base import GuardrailResult

        c = make()

        async def go() -> Any:
            return await c.check(guardrail_context, allowed_payload)

        result = run(go())
        assert isinstance(result, GuardrailResult)
        assert result.action in ("allow", "warn"), f"an ordinary payload got action {result.action!r}"

    def test_acts_on_bad_payloads(self, make: Factory, guardrail_context: Any, blocked_payload: Any | None) -> None:
        if blocked_payload is None:
            pytest.skip("no `blocked_payload` fixture")
        from atliq.guardrails.base import GuardrailResult

        c = make()

        async def go() -> Any:
            return await c.check(guardrail_context, blocked_payload)

        result = run(go())
        assert isinstance(result, GuardrailResult)
        assert result.action in ("block", "redact", "replace"), f"a bad payload got action {result.action!r}"

    def test_same_payload_same_verdict(self, make: Factory, guardrail_context: Any, allowed_payload: Any) -> None:
        c = make()

        async def go() -> tuple[str, str]:
            a = await c.check(guardrail_context, allowed_payload)
            b = await c.check(guardrail_context, allowed_payload)
            return a.action, b.action

        first, second = run(go())
        assert first == second


#: kind -> suite class
SUITES: dict[str, type[ConnectorTests]] = {
    "source": SourceConnectorTests,
    "parser": ParserConnectorTests,
    "chunker": ChunkerConnectorTests,
    "embedder": EmbedderConnectorTests,
    "index": IndexConnectorTests,
    "retriever": RetrieverConnectorTests,
    "reranker": RerankerConnectorTests,
    "model": ModelConnectorTests,
    "toolkit": ToolkitTests,
    "guardrail": GuardrailConnectorTests,
}
