"""``KnowledgeTool``: lets an agent search any pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import Field, SecretStr

from atliq.agents.context import RunContext
from atliq.agents.tools import Tool
from atliq.connectors.base import Toolkit
from atliq.connectors.config import ConnectorConfig
from atliq.errors import ConfigurationError, ModelRetry
from atliq.rag.filters import merge_filters
from atliq.rag.hooks import MandatoryFilterViolation
from atliq.rag.protocols import Hit, PipelineContext, PipelineLike

__all__ = ["KnowledgeTool", "KnowledgeToolkit", "result_item"]


def result_item(n: int, hit: Hit) -> dict[str, Any]:
    """One entry of the tool result, in the shape of a query result of the Enterprise RAG API:
    ``chunk_id, document_id, title, page, section, text, score, ranks, metadata, citation``, plus ``n``, the
    1-based position the model can cite as ``[n]``."""
    citation = hit.citation or (f"{hit.document_id}#{hit.page}" if hit.page is not None else hit.document_id)
    return {
        "n": n,
        "chunk_id": hit.chunk_id,
        "document_id": hit.document_id,
        "title": hit.document_title,
        "page": hit.page,
        "section": hit.section,
        "text": hit.text,
        "score": hit.score,
        "ranks": dict(hit.ranks),
        "metadata": dict(hit.metadata),
        "citation": citation,
    }


class KnowledgeTool(Tool):
    """Searches ``pipeline`` (a local ``Pipeline``, a ``HostedPipeline`` or anything ``PipelineLike``).

    Arguments: ``{query, filters?}``. ``filters`` given to the constructor are ANDed with the call's, so a model
    can narrow a search but never widen the configured scope. The result is the query's ``results`` list (see
    :func:`result_item`), numbered so the model can cite ``[n]``.

    The caller's principal and the run metadata are passed to the pipeline, so ``MandatoryFilters`` hooks
    see who is asking.
    """

    kind = "retrieval"

    def __init__(
        self,
        pipeline: PipelineLike,
        top_k: int = 5,
        *,
        name: str = "search_knowledge",
        description: str | None = None,
        filters: dict[str, Any] | None = None,
        mode: str | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        super().__init__(
            name,
            description
            or "Search the knowledge base. Returns numbered excerpts; cite them as [n] in the answer.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to look for, in natural language."},
                    "filters": {
                        "type": "object",
                        "description": "Optional metadata filters: {key: value} or {key: {any_of: [values]}}.",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            timeout_s=timeout_s,
            side_effects="read",
        )
        self.pipeline = pipeline
        self.top_k = top_k
        self.filters = dict(filters) if filters else None
        self.mode = mode

    @property
    def pipeline_name(self) -> str:
        return str(getattr(self.pipeline, "name", "pipeline"))

    async def call(self, ctx: RunContext[Any], arguments: dict[str, Any]) -> Any:
        pctx = PipelineContext(principal=ctx.principal, metadata=dict(ctx.metadata), traceparent=ctx.traceparent)
        asked = arguments.get("filters")
        filters = merge_filters(self.filters, asked) or None
        try:
            result = await self.pipeline.query(arguments["query"], top_k=self.top_k, mode=self.mode, filters=filters, ctx=pctx)
        except MandatoryFilterViolation as exc:
            raise ModelRetry(f"{exc}. Drop that filter and search again.") from exc
        except ConfigurationError as exc:
            if asked and exc.code == "HOSTED_FILTER_UNSUPPORTED":  # the model's filter, not the configuration: let it retry
                raise ModelRetry(str(exc)) from exc
            raise
        return [result_item(n, hit) for n, hit in enumerate(result.hits, start=1)]


class KnowledgeToolkit(Toolkit):
    """``{toolkit: knowledge, config: {base_url, api_key, pipeline, top_k}}``: a hosted pipeline as a tool."""

    name = "knowledge"
    version = "1.0.0"

    class Config(ConnectorConfig):
        base_url: str
        api_key: SecretStr
        pipeline: str
        top_k: int = 5
        timeout_s: float = 30.0
        filters: dict[str, Any] = Field(default_factory=dict)

    def tools(self) -> Sequence[Tool]:
        cfg: Any = self.config
        try:
            from atliq.rag.client import Client
        except ImportError as exc:  # pragma: no cover - rag client ships with the SDK
            raise ConfigurationError("the knowledge toolkit needs atliq.rag.client") from exc
        client = Client(base_url=cfg.base_url, api_key=cfg.api_key.get_secret_value(), timeout_s=cfg.timeout_s)
        return [KnowledgeTool(client.pipeline(cfg.pipeline), top_k=cfg.top_k, filters=cfg.filters or None)]
