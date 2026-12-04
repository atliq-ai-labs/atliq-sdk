"""``Pipeline``: a configured set of stages plus an index, run in your process."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from atliq.agents.models.base import Model, ModelRegistry
from atliq.errors import ConfigurationError, NotSpecCompatible
from atliq.rag.engine import telemetry
from atliq.rag.engine.chunking import validate_chunk_settings
from atliq.rag.engine.ingest import ingest_document
from atliq.rag.hooks import (
    PipelineHooks,
    run_post_answer,
    run_post_retrieve,
    run_pre_query,
)
from atliq.rag.protocols import Answer, Document, IngestReport, PipelineContext, QueryResult
from atliq.rag.stages.answer import NumberedCitationAnswerer
from atliq.rag.stages.chunkers import StructureChunker
from atliq.rag.stages.enrichers import MetadataFromPath
from atliq.rag.stages.parsers import LightParser
from atliq.rag.stages.rerankers import NoRerank
from atliq.rag.stages.retrievers import HybridRetriever
from atliq.rag.stages.sources import FolderSource, guess_content_type
from atliq.rag.stages.transforms import Identity
from atliq.tracing import attributes as attr

__all__ = ["Pipeline", "SourceEntry"]


@dataclass
class SourceEntry:
    """A named, configured source (the ``sources`` of a pipeline spec)."""

    name: str
    source: Any
    metadata_defaults: dict[str, Any] = field(default_factory=dict)
    #: ``[{"path_regex": "...", "set": {"key": "value or $1"}}]`` evaluated against each item's path
    metadata_rules: list[dict[str, Any]] = field(default_factory=list)
    #: delete the documents of this source that a sync did not see
    delete_missing: bool = False


async def _ensure_setup(stage: Any) -> None:
    ensure = getattr(stage, "ensure_setup", None)
    if ensure is not None:
        await ensure()


class Pipeline:
    """Parser, chunker, enrichers, embedder, index, query transforms, retriever, reranker and answerer.

    >>> pipeline = Pipeline(
    ...     name="handbook",
    ...     chunker=StructureChunker(max_tokens=480, overlap=64),
    ...     embedder=HashEmbedder(),
    ...     index=InMemoryIndex(),
    ...     retriever=HybridRetriever(top_k=8),
    ... )
    >>> await pipeline.ingest(FolderSource("./docs"))
    >>> result = await pipeline.query("refund window", filters={"doc_type": "policy"})

    It implements ``PipelineLike`` and works the same as a ``HostedPipeline``. Stages not given use defaults
    (``LightParser``, ``StructureChunker``, ``HybridRetriever(top_k=8)``, no rerank); ``embedder`` and ``index``
    are required.
    """

    def __init__(
        self,
        name: str,
        *,
        embedder: Any,
        index: Any,
        parser: Any = None,
        chunker: Any = None,
        enrichers: Sequence[Any] = (),
        transforms: Sequence[Any] = (),
        retriever: Any = None,
        reranker: Any = None,
        answerer: NumberedCitationAnswerer | Any = None,
        hooks: PipelineHooks | Mapping[str, Any] | None = None,
        models: ModelRegistry | None = None,
        sources: Sequence[SourceEntry] = (),
        top_k: int | None = None,
        description: str = "",
        chunk_settings: dict[str, Any] | None = None,
        capture_content: bool = False,
    ) -> None:
        if embedder is None or index is None:
            raise ConfigurationError("Pipeline needs an embedder and an index", "PIPELINE_INCOMPLETE")
        self.name = name
        self.description = description
        self.embedder = embedder
        self.index = index
        self.parser = parser or LightParser()
        self.chunker = chunker or StructureChunker()
        self.enrichers = list(enrichers)
        self.transforms = list(transforms) or [Identity()]
        self.retriever = retriever or HybridRetriever(top_k=8)
        self.reranker = reranker or NoRerank()
        self.answerer = answerer or NumberedCitationAnswerer()
        self.hooks = PipelineHooks.coerce(hooks)
        self.models = models
        self.sources = list(sources)
        self.top_k = top_k
        self.chunk_settings = chunk_settings
        #: attach the query text to the ``retrieval`` span (a tracer in ``PipelineContext.trace`` can turn it on too)
        self.capture_content = capture_content
        self._ready = False
        self._setup_lock: asyncio.Lock | None = None

    # ------------------------------------------------------------------------------ lifecycle

    async def setup(self) -> None:
        """Set the stages up (idempotent; called automatically on first use)."""
        if self._ready:
            return
        if self._setup_lock is None:
            self._setup_lock = asyncio.Lock()
        async with self._setup_lock:
            if self._ready:
                return
            for stage in (*self.transforms, self.reranker, self.answerer):
                bind = getattr(stage, "bind_models", None)
                if bind is not None:
                    bind(self.models)
            await _ensure_setup(self.embedder)
            for stage in (self.index, self.chunker):
                bind_embedder = getattr(stage, "bind_embedder", None)  # dimensions, model name, tokenizer
                if bind_embedder is not None:
                    bind_embedder(self.embedder)
            bind_chunker = getattr(self.index, "bind_chunker", None)
            if bind_chunker is not None:
                bind_chunker(self.chunker)
            self._validate_chunk_settings()
            for stage in (self.index, self.parser, self.chunker, self.reranker):
                await _ensure_setup(stage)
            if hasattr(self.retriever, "bind"):
                self.retriever.bind(self.index, self.embedder)
            await _ensure_setup(self.retriever)
            self._ready = True

    def _validate_chunk_settings(self) -> None:
        """Chunk size plus 32 tokens of heading headroom must fit the embedding model's input limit."""
        limit = getattr(self.embedder, "max_input_tokens", None)
        settings = self.chunk_settings or {}
        size = settings.get("max_tokens", getattr(self.chunker, "max_tokens", None))
        overlap = settings.get("overlap", getattr(self.chunker, "overlap", 0))
        if isinstance(limit, int) and isinstance(size, int):
            validate_chunk_settings(size, overlap if isinstance(overlap, int) else 0, limit)

    async def close(self) -> None:
        for stage in (self.retriever, self.index, self.embedder, self.reranker, self.chunker, self.parser):
            close = getattr(stage, "close", None)
            if close is not None:
                await close()
        self._ready = False

    async def __aenter__(self) -> Pipeline:
        await self.setup()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------------------ ingest

    async def _ingest_one(
        self,
        document: Document,
        defaults: Mapping[str, Any] | None,
        force: bool,
        enrichers: Sequence[Any] = (),
        source_name: str | None = None,
    ) -> Any:
        if defaults:
            document = document.model_copy(update={"metadata": {**defaults, **document.metadata}})
        return await ingest_document(
            document,
            parser=self.parser,
            chunker=self.chunker,
            enrichers=[*self.enrichers, *enrichers],
            embedder=self.embedder,
            index=self.index,
            hooks=self.hooks,
            chunk_settings=self.chunk_settings,
            force=force,
            source_name=source_name,
        )

    @staticmethod
    def _as_documents(source: Any, kw: dict[str, Any]) -> Any:
        if isinstance(source, Document):
            return [source]
        if isinstance(source, (bytes, bytearray)):
            filename = kw.get("filename") or "document.txt"
            return [
                Document(
                    content=bytes(source),
                    content_type=kw.get("content_type") or guess_content_type(filename, "text/plain"),
                    filename=filename,
                    title=kw.get("title"),
                    metadata=dict(kw.get("metadata") or {}),
                    external_id=kw.get("external_id"),
                    source=kw.get("source"),
                )
            ]
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.is_dir():
                return FolderSource(path).items()
            if path.is_file():
                return [
                    Document(
                        content=path.read_bytes(),
                        content_type=guess_content_type(path.name),
                        filename=path.name,
                        source=path.name,
                        external_id=kw.get("external_id") or path.name,
                        title=kw.get("title"),
                        metadata=dict(kw.get("metadata") or {}),
                    )
                ]
            raise ConfigurationError(f"ingest: {source!r} is not a file or folder (pass bytes or a Document for content)")
        if hasattr(source, "items"):
            return source.items()
        raise TypeError(f"cannot ingest {type(source).__name__}: pass a source, a Document, bytes or a path")

    async def _register_source(self, source: Any, source_name: str) -> None:
        register = getattr(self.index, "register_source", None)
        if register is None:
            return
        try:
            config = {k: v for k, v in source.to_spec().items() if k != "type"}
        except (AttributeError, NotSpecCompatible):
            config = {}
        await register(source_name, type=getattr(source, "name", "custom"), config=config)

    async def ingest(
        self,
        source: Any,
        /,
        *,
        concurrency: int = 1,
        force: bool = False,
        source_name: str | None = None,
        delete_missing: bool = False,
        enrichers: Sequence[Any] = (),
        **kw: Any,
    ) -> IngestReport:
        """Ingest a source (``FolderSource``...), a ``Document``, ``bytes`` (with ``filename=``, ``metadata=``,
        ``title=``, ``external_id=``) or a path. One failing document does not stop the others: it is listed in
        ``IngestReport.failed``. ``force=True`` re-ingests documents whose content did not change.

        ``source_name`` records which source the documents came from; with ``delete_missing=True`` the
        documents of that source that this run did not see are deleted afterwards (``IngestReport.deleted``).
        ``enrichers`` are applied to these documents in addition to the pipeline's own."""
        await self.setup()
        defaults: Mapping[str, Any] | None = kw.pop("metadata_defaults", None)
        docs = self._as_documents(source, kw)
        if source_name:
            await self._register_source(source, source_name)
        seen: set[str] = set()
        report = IngestReport()
        sem = asyncio.Semaphore(max(concurrency, 1))
        tasks: list[asyncio.Task[Any]] = []
        names: list[str] = []

        async def run(doc: Document) -> Any:
            async with sem:
                return await self._ingest_one(doc, defaults, force, enrichers, source_name)

        def start(doc: Document) -> None:
            names.append(doc.filename or doc.source or "document")
            if doc.external_id:
                seen.add(doc.external_id)
            tasks.append(asyncio.ensure_future(run(doc)))

        async def consume() -> None:
            if hasattr(docs, "__aiter__"):
                async for doc in docs:
                    start(doc)
            else:
                for doc in docs:
                    start(doc)

        try:
            await consume()
        finally:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        for name, result in zip(names, results, strict=True):
            if isinstance(result, BaseException):
                if isinstance(result, asyncio.CancelledError):
                    raise result
                report.failed.append({"document": name, "error": f"{type(result).__name__}: {result}"})
                continue
            if result.duplicate:
                report.duplicates += 1
            elif result.skipped:
                report.skipped += 1
            else:
                report.documents += 1
                report.chunks += result.chunks
            if result.document_id:
                report.document_ids.append(result.document_id)
        if delete_missing and source_name:
            report.deleted = await self._delete_missing(source_name, seen)
        return report

    async def _delete_missing(self, source_name: str, seen: set[str]) -> int:
        """Delete the documents recorded for ``source_name`` whose ``external_id`` the sync did not see."""
        lister = getattr(self.index, "list_documents", None)
        if lister is None:
            raise ConfigurationError("delete_missing needs an index that lists the documents of a source", "DELETE_MISSING_UNSUPPORTED")
        deleted = 0
        for info in await lister(source_name=source_name):
            if info.get("external_id") not in seen:
                await self.index.delete(info["id"])
                deleted += 1
        return deleted

    async def ingest_sources(self, names: Sequence[str] | None = None, **kw: Any) -> IngestReport:
        """Ingest the pipeline's configured ``sources`` (all, or the named ones), applying each source's
        ``metadata_defaults``."""
        total = IngestReport()
        for entry in self.sources:
            if names is not None and entry.name not in names:
                continue
            extra = [MetadataFromPath(entry.metadata_rules)] if entry.metadata_rules else []
            part = await self.ingest(
                entry.source,
                metadata_defaults=entry.metadata_defaults,
                source_name=entry.name,
                delete_missing=entry.delete_missing,
                enrichers=extra,
                **kw,
            )
            total.deleted += part.deleted
            total.documents += part.documents
            total.chunks += part.chunks
            total.skipped += part.skipped
            total.duplicates += part.duplicates
            total.failed.extend(part.failed)
            total.document_ids.extend(part.document_ids)
        return total

    async def delete(self, document_id: str) -> None:
        await self.setup()
        await self.index.delete(document_id)

    # ------------------------------------------------------------------------------ query

    def _retriever_for(self, mode: str | None) -> Any:
        if mode and hasattr(self.retriever, "with_mode"):
            return self.retriever.with_mode(mode)
        return self.retriever

    async def _transformed(self, query: str, ctx: PipelineContext) -> list[str]:
        queries = [query]
        for transform in self.transforms:
            out: list[str] = []
            for q in queries:
                result = transform.transform(q, ctx)
                if asyncio.iscoroutine(result) or isinstance(result, asyncio.Future):
                    result = await result
                out.extend(result)
            queries = list(dict.fromkeys(out)) or queries
        return queries

    async def query(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
        ctx: PipelineContext | None = None,
    ) -> QueryResult:
        """``pre_query`` hooks, query transforms, retrieval, ``post_retrieve`` hooks, rerank, trim to ``top_k``."""
        await self.setup()
        ctx = ctx or PipelineContext()
        started = time.perf_counter()
        retriever = self._retriever_for(mode)
        k = top_k or self.top_k or getattr(retriever, "top_k", None) or 8
        attrs = {
            attr.OPERATION: "retrieval",
            telemetry.DATA_SOURCE_ID: getattr(self.index, "collection_id", None) or self.name,
            telemetry.TOP_K: k,
        }
        with telemetry.span(attr.retrieval_span(self.name), attrs, ctx) as span:
            if telemetry.capture_content(ctx, self.capture_content):
                span.set_attribute(telemetry.QUERY_TEXT, query)
            q, merged = await run_pre_query(self.hooks, ctx, query, filters)
            queries = await self._transformed(q, ctx)
            hits = await retriever.retrieve(queries, merged or None, k, ctx)
            hits = await run_post_retrieve(self.hooks, ctx, hits)
            hits = await self.reranker.rerank(q, hits, ctx)
            span.set_attribute("atliq.retrieval.result_count", min(len(hits), k))
        return QueryResult(
            query=query,
            hits=hits[:k],
            mode=mode or getattr(retriever, "mode", None),
            queries=queries,
            took_ms=(time.perf_counter() - started) * 1000,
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
        """``query`` followed by the answerer and the ``post_answer`` hooks."""
        await self.setup()
        ctx = ctx or PipelineContext()
        result = await self.query(question, top_k=top_k, mode=mode, filters=filters, ctx=ctx)
        llm: Model | None = None
        if isinstance(model, str):
            if self.models is None or model not in self.models:
                raise ConfigurationError(f"unknown model alias '{model}': pass models=ModelRegistry({{...}}) to the pipeline")
            llm = self.models.resolve(model)
        elif model is not None:
            llm = model
        answer = await self.answerer.answer(question, result.hits, ctx, instructions=instructions, model=llm)
        return await run_post_answer(self.hooks, ctx, answer)

    # ------------------------------------------------------------------------------ spec

    def to_spec(self) -> dict[str, Any]:
        """The pipeline as a spec document; ``NotSpecCompatible(path)`` when a stage or hook is custom code."""
        from atliq.rag.spec import pipeline_to_spec

        return pipeline_to_spec(self)

    @classmethod
    def from_spec(
        cls,
        doc: Mapping[str, Any],
        *,
        models: ModelRegistry | None = None,
        env: Mapping[str, str] | None = None,
        overrides: Mapping[str, Any] | None = None,
        hooks: PipelineHooks | Mapping[str, Any] | None = None,
    ) -> Pipeline:
        """Build a pipeline from a spec document. ``${NAME}`` references resolve from ``env`` (default: the
        process environment); ``overrides`` replaces stages by name (``{"index": InMemoryIndex(), ...}``)."""
        from atliq.rag.spec import pipeline_from_spec

        return pipeline_from_spec(doc, models=models, env=env, overrides=overrides, hooks=hooks)

    def __repr__(self) -> str:
        return f"Pipeline(name={self.name!r})"
