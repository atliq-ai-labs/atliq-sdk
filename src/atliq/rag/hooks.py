"""Pipeline hooks and the ready-made policies built on them.

Hooks are plain functions (sync or async) registered on a pipeline: ``pipeline.hooks.pre_query.append(fn)``.
They run client-side, in your process: custom code never runs inside the hosted Enterprise RAG service.

==============  ==========================================  ==============================
hook            signature                                   typical use
==============  ==========================================  ==============================
pre_ingest      ``(document) -> document | None``           skip or rewrite documents
post_parse      ``(document, blocks) -> blocks``            clean up extracted text
post_chunk      ``(document, chunks) -> chunks``            split rules, add metadata
pre_query       ``(ctx, query, filters) -> (query, filters)``  mandatory filters, normalizing
post_retrieve   ``(ctx, hits) -> hits``                     drop, reorder or annotate hits
post_answer     ``(ctx, answer) -> answer``                 redact or validate answers
==============  ==========================================  ==============================
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from atliq.errors import AtliqError, NotSpecCompatible
from atliq.rag import filters as flt
from atliq.rag.protocols import Answer, Block, Chunk, Document, Hit, PipelineContext
from atliq.rag.util import call_maybe_async

__all__ = [
    "Dedupe",
    "MandatoryFilterViolation",
    "MandatoryFilters",
    "PipelineContext",
    "PipelineHooks",
    "PostFilter",
    "ResultLimit",
    "run_post_answer",
    "run_post_chunk",
    "run_post_parse",
    "run_post_retrieve",
    "run_pre_ingest",
    "run_pre_query",
]

Filters = dict[str, Any]


class MandatoryFilterViolation(AtliqError):
    """A query tried to override a mandatory filter."""


@dataclass
class PipelineHooks:
    """The hook lists of a pipeline. Each list runs in order."""

    pre_ingest: list[Callable[[Document], Any]] = field(default_factory=list)
    post_parse: list[Callable[[Document, list[Block]], Any]] = field(default_factory=list)
    post_chunk: list[Callable[[Document, list[Chunk]], Any]] = field(default_factory=list)
    pre_query: list[Callable[[PipelineContext, str, Filters], Any]] = field(default_factory=list)
    post_retrieve: list[Callable[[PipelineContext, list[Hit]], Any]] = field(default_factory=list)
    post_answer: list[Callable[[PipelineContext, Answer], Any]] = field(default_factory=list)

    @classmethod
    def coerce(cls, value: PipelineHooks | Mapping[str, Any] | None) -> PipelineHooks:
        if value is None:
            return cls()
        if isinstance(value, PipelineHooks):
            return value
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown hook names: {sorted(unknown)}")
        hooks = cls()
        for name, fns in value.items():
            getattr(hooks, name).extend(fns if isinstance(fns, (list, tuple)) else [fns])
        return hooks

    def is_empty(self) -> bool:
        return not any(getattr(self, n) for n in self.__dataclass_fields__)


async def run_pre_ingest(hooks: PipelineHooks, document: Document) -> Document | None:
    doc: Document | None = document
    for fn in hooks.pre_ingest:
        if doc is None:
            return None
        doc = await call_maybe_async(fn, doc)
    return doc


async def run_post_parse(hooks: PipelineHooks, document: Document, blocks: list[Block]) -> list[Block]:
    for fn in hooks.post_parse:
        blocks = await call_maybe_async(fn, document, blocks)
    return blocks


async def run_post_chunk(hooks: PipelineHooks, document: Document, chunks: list[Chunk]) -> list[Chunk]:
    for fn in hooks.post_chunk:
        chunks = await call_maybe_async(fn, document, chunks)
    return chunks


async def run_pre_query(
    hooks: PipelineHooks, ctx: PipelineContext, query: str, filters: Filters | None
) -> tuple[str, Filters]:
    current: Filters = dict(filters or {})
    for fn in hooks.pre_query:
        query, current = await call_maybe_async(fn, ctx, query, current)
        current = dict(current or {})
    return query, current


async def run_post_retrieve(hooks: PipelineHooks, ctx: PipelineContext, hits: list[Hit]) -> list[Hit]:
    for fn in hooks.post_retrieve:
        hits = await call_maybe_async(fn, ctx, hits)
    return hits


async def run_post_answer(hooks: PipelineHooks, ctx: PipelineContext, answer: Answer) -> Answer:
    for fn in hooks.post_answer:
        answer = await call_maybe_async(fn, ctx, answer)
    return answer


# --------------------------------------------------------------------------- ready-made policies


class MandatoryFilters:
    """A ``pre_query`` hook that merges ``fn(ctx)`` into every query's filters and refuses queries that try to
    override them.

    ``MandatoryFilters(lambda ctx: {"tenant": ctx.principal.claims["tenant"]})``. A caller filter on the same
    key must be identical to the mandatory condition, otherwise :class:`MandatoryFilterViolation` is raised;
    other keys pass through and are ANDed with the mandatory ones. If ``fn`` raises (no principal, no claim),
    the query fails: it never runs unfiltered. For a fixed filter pass a dict (or use ``MandatoryFilters.static``),
    which can also be written to a pipeline spec.
    """

    def __init__(self, fn: Callable[[PipelineContext], Mapping[str, Any] | Awaitable[Mapping[str, Any]]] | Mapping[str, Any]) -> None:
        self._static: dict[str, Any] | None = None
        if isinstance(fn, Mapping):
            self._static = dict(fn)
            static = self._static
            self._fn: Callable[[PipelineContext], Any] = lambda ctx: static
        else:
            self._fn = fn
        if self._static is not None:
            flt.validate_filters(self._static, "mandatory filters")

    @classmethod
    def static(cls, filters: Mapping[str, Any]) -> MandatoryFilters:
        return cls(filters)

    @property
    def static_filters(self) -> dict[str, Any] | None:
        return dict(self._static) if self._static is not None else None

    def to_spec(self) -> dict[str, Any]:
        if self._static is None:
            raise NotSpecCompatible("filters.mandatory", "mandatory filters computed by a function cannot be written to a spec")
        return dict(self._static)

    async def __call__(self, ctx: PipelineContext, query: str, filters: Filters | None) -> tuple[str, Filters]:
        mandatory = dict(await call_maybe_async(self._fn, ctx) or {})
        flt.validate_filters(mandatory, "mandatory filters")
        caller = dict(filters or {})
        for key, cond in mandatory.items():
            if key in caller and flt.normalize(caller[key]) != flt.normalize(cond):
                raise MandatoryFilterViolation(
                    f"the query tries to override the mandatory filter on '{key}': "
                    f"got {caller[key]!r}, required {cond!r}"
                )
        return query, {**caller, **mandatory}


class PostFilter:
    """A ``post_retrieve`` hook that keeps hits whose metadata satisfies ``predicate``: a function of the
    metadata dict, or a filter dict (see ``atliq.rag.filters``). For conditions a hosted service cannot filter
    on; note it runs after retrieval, so it can leave fewer than ``top_k`` hits."""

    def __init__(self, predicate: Callable[[dict[str, Any]], Any] | Mapping[str, Any]) -> None:
        if isinstance(predicate, Mapping):
            flt.validate_filters(predicate)
            spec = dict(predicate)
            self._pred: Callable[[dict[str, Any]], Any] = lambda md: flt.matches(md, spec)
        else:
            self._pred = predicate

    async def __call__(self, ctx: PipelineContext, hits: list[Hit]) -> list[Hit]:
        out: list[Hit] = []
        for hit in hits:
            if await call_maybe_async(self._pred, hit.metadata):
                out.append(hit)
        return out


class ResultLimit:
    """A ``post_retrieve`` hook that keeps at most ``per_document`` hits of each document (and optionally
    ``total`` hits overall), preserving order."""

    def __init__(self, per_document: int = 2, total: int | None = None) -> None:
        if per_document < 1 or (total is not None and total < 1):
            raise ValueError("limits must be at least 1")
        self.per_document = per_document
        self.total = total

    def __call__(self, ctx: PipelineContext, hits: list[Hit]) -> list[Hit]:
        counts: dict[str, int] = {}
        out: list[Hit] = []
        for hit in hits:
            if counts.get(hit.document_id, 0) >= self.per_document:
                continue
            counts[hit.document_id] = counts.get(hit.document_id, 0) + 1
            out.append(hit)
            if self.total is not None and len(out) >= self.total:
                break
        return out


class Dedupe:
    """A ``post_retrieve`` hook that keeps the first hit for each value of ``by``: ``"document_id"``,
    ``"chunk_id"``, ``"text"`` or ``"metadata.<key>"``."""

    def __init__(self, by: str = "document_id") -> None:
        if by not in ("document_id", "chunk_id", "text") and not by.startswith("metadata."):
            raise ValueError("by must be 'document_id', 'chunk_id', 'text' or 'metadata.<key>'")
        self.by = by

    def _key(self, hit: Hit) -> Any:
        if self.by.startswith("metadata."):
            value = hit.metadata.get(self.by.split(".", 1)[1])
            return repr(value) if isinstance(value, (list, dict)) else value
        if self.by == "text":
            return " ".join(hit.text.split()).lower()
        return getattr(hit, self.by)

    def __call__(self, ctx: PipelineContext, hits: list[Hit]) -> list[Hit]:
        seen: set[Any] = set()
        out: list[Hit] = []
        for hit in hits:
            key = self._key(hit)
            if key in seen:
                continue
            seen.add(key)
            out.append(hit)
        return out
