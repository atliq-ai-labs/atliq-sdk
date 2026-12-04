"""``HostedPipeline``: a collection on Atliq Enterprise RAG as a ``PipelineLike``.

Hooks run in your process around the raw API calls. Query-side hooks (``pre_query``, ``post_retrieve``,
``post_answer``) and ``pre_ingest`` work exactly as on a local ``Pipeline``; ``post_parse`` and ``post_chunk``
cannot run because the service parses and chunks documents, and configuring them raises an error at ingest.

The service filters on metadata with a string, ``{"any_of": [...]}`` or ``{"in": [...]}`` per key (all ANDed).
Filters are checked against that before anything is sent (``atliq.rag.filters.to_service_filters``): a condition
the service cannot evaluate raises instead of being dropped, so write it as a ``PostFilter`` hook.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from atliq.agents.models.base import Model, ModelRegistry
from atliq.errors import ConfigurationError
from atliq.rag.filters import to_service_filters
from atliq.rag.hooks import (
    PipelineHooks,
    run_post_answer,
    run_post_retrieve,
    run_pre_ingest,
    run_pre_query,
)
from atliq.rag.protocols import Answer, Document, IngestReport, PipelineContext, QueryResult
from atliq.rag.stages.answer import NumberedCitationAnswerer

if TYPE_CHECKING:
    from atliq.rag.client import Client

__all__ = ["HostedPipeline"]


class HostedPipeline:
    """``name_or_id`` is the collection's name or its ID (``col_...``); a name is resolved once by the client.

    >>> pipe = rag.pipeline("handbook")
    >>> pipe.hooks.pre_query.append(MandatoryFilters(lambda ctx: {"tenant": ctx.principal.claims["tenant"]}))
    >>> hits = await pipe.query("refund window", ctx=PipelineContext(principal=Principal("u7", claims={"tenant": "meridian"})))

    ``answerer`` is only needed for ``answer()`` when ``post_retrieve`` hooks are configured: the service writes
    answers from the hits *it* retrieved, so a client-side hit filter could not change what the answer says. In
    that case the hosted ``query`` runs (hooks included) and the answer is written locally from the filtered hits.
    """

    def __init__(
        self,
        client: Client,
        name_or_id: str,
        *,
        hooks: PipelineHooks | Mapping[str, Any] | None = None,
        answerer: NumberedCitationAnswerer | None = None,
        models: ModelRegistry | None = None,
        top_k: int | None = None,
    ) -> None:
        self.client = client
        self.name = name_or_id
        self.hooks = PipelineHooks.coerce(hooks)
        self.answerer = answerer
        self.models = models
        self.top_k = top_k

    def __repr__(self) -> str:
        return f"HostedPipeline(name={self.name!r})"

    # ------------------------------------------------------------------------------ ingest

    async def ingest(self, source: Any, /, *, wait: bool = False, timeout: float = 300.0, **kw: Any) -> IngestReport:
        """Upload documents (a source, ``Document``, ``bytes`` with ``filename=``, or a path). ``wait=True`` waits
        for the ingestion jobs."""
        if self.hooks.post_parse or self.hooks.post_chunk:
            raise ConfigurationError(
                "post_parse and post_chunk hooks cannot run on a hosted pipeline: the service parses and chunks documents",
                "HOOK_NOT_SUPPORTED",
            )
        from atliq.rag.pipeline import Pipeline

        docs = Pipeline._as_documents(source, kw)
        report = IngestReport()
        jobs: list[str] = []

        async def upload(doc: Document) -> None:
            doc2 = await run_pre_ingest(self.hooks, doc)
            if doc2 is None:
                report.skipped += 1
                return
            name = doc2.filename or doc2.source or "document"
            try:
                content = doc2.content if isinstance(doc2.content, bytes) else doc2.content.encode("utf-8")
                result = await self.client.documents.upload(
                    self.name,
                    content,
                    filename=name,
                    title=doc2.title,
                    metadata=doc2.metadata or None,
                    external_id=doc2.external_id,
                )
            except Exception as exc:
                report.failed.append({"document": name, "error": f"{type(exc).__name__}: {exc}"})
                return
            report.document_ids.append(result.document.id)
            if result.duplicate:
                report.duplicates += 1
            else:
                report.documents += 1
                if result.job is not None:
                    jobs.append(result.job.id)

        if hasattr(docs, "__aiter__"):
            async for doc in docs:
                await upload(doc)
        else:
            for doc in docs:
                await upload(doc)
        if wait:
            for job_id in jobs:
                await self.client.jobs.wait(job_id, timeout=timeout)
        return report

    # ------------------------------------------------------------------------------ query

    async def query(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
        ctx: PipelineContext | None = None,
    ) -> QueryResult:
        ctx = ctx or PipelineContext()
        started = time.perf_counter()
        q, merged = await run_pre_query(self.hooks, ctx, query, filters)
        k = top_k or self.top_k
        result = await self.client.query(self.name, q, top_k=k, mode=mode, filters=to_service_filters(merged), include_text=True, traceparent=ctx.traceparent)
        hits = await run_post_retrieve(self.hooks, ctx, result.hits)
        if k:
            hits = hits[:k]
        return result.model_copy(
            update={"query": query, "hits": hits, "took_ms": result.took_ms or (time.perf_counter() - started) * 1000}
        )

    async def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
        model: Model | str | None = None,
        instructions: str | None = None,
        ctx: PipelineContext | None = None,
    ) -> Answer:
        ctx = ctx or PipelineContext()
        if self.hooks.post_retrieve:
            if self.answerer is None:
                raise ConfigurationError(
                    "post_retrieve hooks on a hosted pipeline need a local answerer for answer(): the service writes "
                    "answers from its own hits. Pass answerer=NumberedCitationAnswerer(model) or move the rule to "
                    "pre_query (MandatoryFilters) so it applies before retrieval.",
                    "ANSWERER_REQUIRED",
                )
            result = await self.query(question, top_k=top_k, mode=mode, filters=filters, ctx=ctx)
            llm: Model | None = None
            if isinstance(model, str):
                if self.models is None or model not in self.models:
                    raise ConfigurationError(f"unknown model alias '{model}': pass models=ModelRegistry(...)")
                llm = self.models.resolve(model)
            elif model is not None:
                llm = model
            answer = await self.answerer.answer(question, result.hits, ctx, instructions=instructions, model=llm)
            return await run_post_answer(self.hooks, ctx, answer)
        q, merged = await run_pre_query(self.hooks, ctx, question, filters)
        alias = model if isinstance(model, str) else None
        answer = await self.client.answer(
            self.name,
            q,
            top_k=top_k or self.top_k,
            mode=mode,
            filters=to_service_filters(merged),
            model=alias,
            instructions=instructions,
            traceparent=ctx.traceparent,
        )
        answer = answer.model_copy(update={"question": question})
        return await run_post_answer(self.hooks, ctx, answer)

