"""Retrievers: queries in, ranked hits out.

Contract (10.4.7): hits come back ordered by descending score, at most ``top_k`` of them, and the retriever
applies the filter operators it declares in ``capabilities["filters"]``; a filter it cannot honour raises
``ConnectorError`` instead of being ignored.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import Field

from atliq.connectors.base import RetrieverConnector
from atliq.connectors.config import ConnectorConfig
from atliq.errors import ConfigurationError, ConnectorError, NotSpecCompatible
from atliq.rag import filters as flt
from atliq.rag.engine import telemetry
from atliq.rag.engine.query import DEFAULT_RRF_K, RRF, candidate_count
from atliq.rag.protocols import Hit, PipelineContext, PipelineLike
from atliq.rag.stages._base import StageMixin

__all__ = [
    "RRF",
    "FusionRetriever",
    "HOSTED_FILTER_OPS",
    "HostedRetriever",
    "HybridRetriever",
    "KeywordRetriever",
    "VectorRetriever",
    "check_filters",
]

#: operators the hosted Enterprise RAG service evaluates: a string (``eq``) and ``any_of`` (``in`` is
#: its alias), per key, ANDed. Everything else needs a ``PostFilter``; see ``filters.to_service_filters``.
HOSTED_FILTER_OPS = frozenset({"eq", "any_of"})

Mode = Literal["hybrid", "vector", "keyword"]


def check_filters(filters: Mapping[str, Any] | None, supported: Sequence[str] | frozenset[str] | set[str], who: str) -> None:
    """Raise ``ConnectorError`` for a malformed filter or one that uses an unsupported operator."""
    try:
        flt.validate_filters(filters)
    except flt.FilterError as exc:
        raise ConnectorError(f"{who}: invalid filter: {exc}") from exc
    missing = flt.required_ops(filters) - set(supported)
    if missing:
        raise ConnectorError(f"{who} does not support the filter operator(s) {sorted(missing)}; supported: {sorted(supported)}")


class _IndexRetriever(StageMixin, RetrieverConnector):
    """Retrievers that search the pipeline's index; the pipeline binds the index and embedder."""

    capabilities = {"filters": sorted(flt.ALL_OPS)}
    top_k: int
    candidates: int | None
    index: Any
    embedder: Any

    def bind(self, index: Any, embedder: Any) -> None:
        if self.index is None:
            self.index = index
        if self.embedder is None:
            self.embedder = embedder

    def _need(self) -> None:
        if self.index is None or (self.embedder is None and self.mode_uses_vectors()):
            raise ConfigurationError(
                f"{type(self).__name__} is not bound to an index and embedder: use it in a Pipeline or pass index=..., embedder=..."
            )

    def mode_uses_vectors(self) -> bool:
        return True

    def _fetch_size(self, top_k: int) -> int:
        """Rows each branch fetches before fusion: ``max(50, 4 * top_k)`` unless
        ``candidates`` is set."""
        return candidate_count(top_k) if self.candidates is None else max(self.candidates, top_k)

    async def _embed(self, text: str, ctx: PipelineContext | None) -> list[float]:
        with telemetry.span("embed", None, ctx):
            vec: list[float] = await self.embedder.embed_query(text)
        return vec

    async def _search(self, kind: str, ctx: PipelineContext | None, *args: Any) -> list[Hit]:
        """``index.vector_search`` / ``keyword_search`` inside a ``db.query`` span."""
        attrs = {"db.operation.name": kind, "db.system.name": getattr(self.index, "name", None)}
        with telemetry.span("db.query", attrs, ctx):
            hits: list[Hit] = await getattr(self.index, f"{kind}_search")(*args)
        return hits


class VectorRetriever(_IndexRetriever):
    name = "vector"
    version = "1.0.0"

    class Config(ConnectorConfig):
        top_k: int = Field(default=8, ge=1, le=200)
        candidates: int | None = Field(default=None, ge=1, le=1000)

    def __init__(
        self,
        top_k: int = 8,
        candidates: int | None = None,
        *,
        index: Any = None,
        embedder: Any = None,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        cfg = self._make_config(config, top_k=top_k, candidates=candidates)
        super().__init__(cfg)
        self.top_k = cfg.top_k
        self.candidates = cfg.candidates
        self.index, self.embedder = index, embedder

    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: PipelineContext | None
    ) -> list[Hit]:
        check_filters(filters, self.capabilities["filters"], "VectorRetriever")
        self._need()
        k = top_k or self.top_k
        rankings: list[list[Hit]] = []
        for q in queries:
            emb = await self._embed(q, ctx)
            rankings.append(await self._search("vector", ctx, emb, self._fetch_size(k), filters))
        return _fuse(rankings, k, "vector")


class KeywordRetriever(_IndexRetriever):
    name = "keyword"
    version = "1.0.0"

    class Config(ConnectorConfig):
        top_k: int = Field(default=8, ge=1, le=200)
        candidates: int | None = Field(default=None, ge=1, le=1000)

    def __init__(
        self,
        top_k: int = 8,
        candidates: int | None = None,
        *,
        index: Any = None,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        cfg = self._make_config(config, top_k=top_k, candidates=candidates)
        super().__init__(cfg)
        self.top_k = cfg.top_k
        self.candidates = cfg.candidates
        self.index, self.embedder = index, None

    def mode_uses_vectors(self) -> bool:
        return False

    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: PipelineContext | None
    ) -> list[Hit]:
        check_filters(filters, self.capabilities["filters"], "KeywordRetriever")
        self._need()
        k = top_k or self.top_k
        rankings = [await self._search("keyword", ctx, q, self._fetch_size(k), filters) for q in queries]
        return _fuse(rankings, k, "keyword")


class HybridRetriever(_IndexRetriever):
    """Vector and keyword search fused with reciprocal rank fusion. ``mode`` can narrow it to one side."""

    name = "hybrid"
    version = "1.0.0"

    class Config(ConnectorConfig):
        top_k: int = Field(default=8, ge=1, le=200)
        mode: Mode = "hybrid"
        candidates: int | None = Field(default=None, ge=1, le=1000)
        fusion: dict[str, Any] = Field(default_factory=lambda: {"type": "rrf", "k": DEFAULT_RRF_K})

    def __init__(
        self,
        top_k: int = 8,
        fusion: RRF | None = None,
        *,
        mode: Mode = "hybrid",
        candidates: int | None = None,
        index: Any = None,
        embedder: Any = None,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        fusion = fusion or RRF()
        cfg = self._make_config(config, top_k=top_k, mode=mode, candidates=candidates, fusion=fusion.to_spec())
        super().__init__(cfg)
        self.top_k = cfg.top_k
        self.mode: Mode = cfg.mode
        self.candidates = cfg.candidates
        spec = dict(cfg.fusion)
        self.fusion = RRF(k=int(spec.get("k", DEFAULT_RRF_K)), key=spec.get("key", "chunk_id"))
        self.index, self.embedder = index, embedder

    def with_mode(self, mode: str) -> HybridRetriever:
        """A copy restricted to ``mode`` (``"hybrid"``, ``"vector"`` or ``"keyword"``), same bindings."""
        if mode not in ("hybrid", "vector", "keyword"):
            raise ConfigurationError(f"unknown retrieval mode '{mode}'; use hybrid, vector or keyword")
        clone = HybridRetriever(self.top_k, self.fusion, mode=mode, candidates=self.candidates, index=self.index, embedder=self.embedder)  # type: ignore[arg-type]
        return clone

    def mode_uses_vectors(self) -> bool:
        return self.mode != "keyword"

    def to_spec(self) -> dict[str, Any]:
        out = super().to_spec()
        out["fusion"] = self.fusion.to_spec()
        return out

    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: PipelineContext | None
    ) -> list[Hit]:
        check_filters(filters, self.capabilities["filters"], "HybridRetriever")
        self._need()
        k = top_k or self.top_k
        n = self._fetch_size(k)
        rankings: list[list[Hit]] = []
        names: list[str] = []
        for q in queries:
            if self.mode in ("hybrid", "vector"):
                emb = await self._embed(q, ctx)
                rankings.append(await self._search("vector", ctx, emb, n, filters))
                names.append("vector")
            if self.mode in ("hybrid", "keyword"):
                rankings.append(await self._search("keyword", ctx, q, n, filters))
                names.append("keyword")
        if len(rankings) == 1:
            return _annotate(rankings[0], names[0])[:k]
        return self.fusion.fuse(rankings, names=names)[:k]


def _annotate(hits: list[Hit], branch: str) -> list[Hit]:
    """Hits of a single branch carry their rank in it (``ranks={"vector": 1}``)."""
    return [h.model_copy(update={"ranks": {branch: i}}) for i, h in enumerate(hits, start=1)]


def _fuse(rankings: list[list[Hit]], k: int, branch: str | None = None) -> list[Hit]:
    if len(rankings) == 1:
        return (_annotate(rankings[0], branch) if branch else rankings[0])[:k]
    if branch:
        return RRF().fuse(rankings, names=[branch] * len(rankings))[:k]
    return RRF().fuse(rankings)[:k]


class HostedRetriever(StageMixin, RetrieverConnector):
    """A hosted collection (``HostedPipeline``) as a retriever. Hooks configured on the hosted pipeline still
    run. ``capabilities["filters"]`` lists what the hosted service filters on; use ``PostFilter`` for the rest."""

    name = "hosted"
    version = "1.0.0"
    capabilities = {"filters": sorted(HOSTED_FILTER_OPS)}

    class Config(ConnectorConfig):
        base_url: str | None = None
        api_key: Any = None
        pipeline: str | None = None
        top_k: int = Field(default=8, ge=1, le=200)
        mode: str | None = None
        timeout_s: float = 30.0

    def __init__(
        self,
        pipeline: PipelineLike | str | None = None,
        top_k: int = 8,
        mode: str | None = None,
        *,
        base_url: str | None = None,
        api_key: Any = None,
        timeout_s: float = 30.0,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        name = pipeline if isinstance(pipeline, str) else None
        cfg = self._make_config(
            config, base_url=base_url, api_key=api_key, pipeline=name, top_k=top_k, mode=mode, timeout_s=timeout_s
        )
        super().__init__(cfg)
        self.top_k: int = cfg.top_k
        self.mode: str | None = cfg.mode
        self.pipeline: PipelineLike | None = pipeline if (pipeline is not None and not isinstance(pipeline, str)) else None

    async def setup(self) -> None:
        if self.pipeline is not None:
            return
        cfg: Any = self.config
        if not (cfg.base_url and cfg.api_key and cfg.pipeline):
            raise ConfigurationError("HostedRetriever needs a HostedPipeline, or base_url, api_key and pipeline")
        from atliq.rag.client import Client

        key = cfg.api_key.get_secret_value() if hasattr(cfg.api_key, "get_secret_value") else str(cfg.api_key)
        self._client = Client(base_url=cfg.base_url, api_key=key, timeout_s=cfg.timeout_s)
        self.pipeline = self._client.pipeline(cfg.pipeline)

    async def close(self) -> None:
        client = getattr(self, "_client", None)
        if client is not None:
            await client.aclose()

    def to_spec(self) -> dict[str, Any]:
        raise NotSpecCompatible("retriever", "a hosted retriever cannot be written to a pipeline spec")

    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: PipelineContext | None
    ) -> list[Hit]:
        check_filters(filters, self.capabilities["filters"], "HostedRetriever")
        assert self.pipeline is not None
        k = top_k or self.top_k
        results = await asyncio.gather(
            *(self.pipeline.query(q, top_k=k, mode=self.mode, filters=filters, ctx=ctx) for q in queries)
        )
        rankings = [r.hits for r in results]
        return _fuse(rankings, k)


class FusionRetriever(StageMixin, RetrieverConnector):
    """Combines any retrievers (local, hosted, custom connectors) with fusion: ``FusionRetriever([a, b],
    fusion=RRF(k=60), weights=None)``. Retrievers from different systems should be fused with ``RRF(key="text")``
    because their chunk ids are unrelated. The declared filter capability is what *every* member supports."""

    name = "fusion"
    version = "1.0.0"
    capabilities = {"filters": sorted(flt.ALL_OPS)}

    class Config(ConnectorConfig):
        retrievers: list[dict[str, Any]] = Field(default_factory=list)
        fusion: dict[str, Any] = Field(default_factory=lambda: {"type": "rrf", "k": DEFAULT_RRF_K})
        weights: list[float] | None = None
        top_k: int = Field(default=8, ge=1, le=200)

    def __init__(
        self,
        retrievers: Sequence[Any] | None = None,
        fusion: RRF | None = None,
        weights: Sequence[float] | None = None,
        top_k: int = 8,
        *,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        fusion = fusion or RRF()
        specs = [r for r in (retrievers or []) if isinstance(r, dict)]
        cfg = self._make_config(
            config, retrievers=specs, fusion=fusion.to_spec(), weights=list(weights) if weights else None, top_k=top_k
        )
        super().__init__(cfg)
        self.retrievers: list[Any] = [r for r in (retrievers or []) if not isinstance(r, dict)]
        self._pending_specs: list[dict[str, Any]] = list(cfg.retrievers)
        spec = dict(cfg.fusion)
        self.fusion = RRF(k=int(spec.get("k", DEFAULT_RRF_K)), key=spec.get("key", "chunk_id"))
        self.weights: list[float] | None = cfg.weights
        self.top_k = cfg.top_k

    async def setup(self) -> None:
        if self._pending_specs:
            from atliq.rag.spec import build_stage

            for entry in self._pending_specs:
                self.retrievers.append(build_stage("retriever", entry))
            self._pending_specs = []
        if not self.retrievers:
            raise ConfigurationError("FusionRetriever needs at least one retriever")
        if self.weights is not None and len(self.weights) != len(self.retrievers):
            raise ConfigurationError("FusionRetriever weights must have one entry per retriever")
        for r in self.retrievers:
            ensure = getattr(r, "ensure_setup", None)
            if ensure is not None:
                await ensure()

    def bind(self, index: Any, embedder: Any) -> None:
        for r in self.retrievers:
            if hasattr(r, "bind"):
                r.bind(index, embedder)

    def _supported(self) -> set[str]:
        ops: set[str] | None = None
        for r in self.retrievers:
            caps = getattr(r, "capabilities", {}).get("filters")
            if caps is not None:
                ops = set(caps) if ops is None else ops & set(caps)
        return ops if ops is not None else set(flt.ALL_OPS)

    def to_spec(self) -> dict[str, Any]:
        members = []
        for i, r in enumerate(self.retrievers):
            to_spec = getattr(r, "to_spec", None)
            if to_spec is None:
                raise NotSpecCompatible(f"retriever.retrievers[{i}]")
            members.append(to_spec())
        out: dict[str, Any] = {"type": "fusion", "retrievers": members, "fusion": self.fusion.to_spec(), "top_k": self.top_k}
        if self.weights:
            out["weights"] = self.weights
        return out

    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: PipelineContext | None
    ) -> list[Hit]:
        await self.ensure_setup()
        check_filters(filters, self._supported(), "FusionRetriever")
        k = top_k or self.top_k
        rankings = await asyncio.gather(*(r.retrieve(queries, filters, max(k, 20), ctx) for r in self.retrievers))
        return self.fusion.fuse(list(rankings), self.weights)[:k]
