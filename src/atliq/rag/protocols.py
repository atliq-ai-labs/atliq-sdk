"""Shared RAG data types and the :class:`PipelineLike` protocol.

These types are what agents (``KnowledgeTool``), hosted clients and local pipelines have in common.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from atliq.agents.context import Principal
from atliq.agents.models.base import Usage

__all__ = [
    "Answer",
    "Block",
    "Chunk",
    "Citation",
    "Document",
    "Hit",
    "IngestReport",
    "PipelineContext",
    "PipelineLike",
    "QueryResult",
]

Metadata = dict[str, Any]


class Document(BaseModel):
    """A document to ingest. ``content`` is raw bytes (any supported format) or text."""

    id: str | None = None
    content: bytes | str = b""
    content_type: str = "text/plain"
    filename: str | None = None
    title: str | None = None
    metadata: Metadata = Field(default_factory=dict)
    external_id: str | None = None
    source: str | None = None


class Block(BaseModel):
    """A structural unit produced by a parser (heading, paragraph, list, table, code)."""

    type: Literal["heading", "paragraph", "list", "table", "row", "code", "other"] = "paragraph"
    text: str
    level: int | None = None
    page: int | None = None
    metadata: Metadata = Field(default_factory=dict)


class Chunk(BaseModel):
    id: str | None = None
    document_id: str | None = None
    index: int = 0
    text: str
    heading_path: list[str] = Field(default_factory=list)
    page: int | None = None
    token_count: int | None = None
    metadata: Metadata = Field(default_factory=dict)


class Hit(BaseModel):
    """A retrieved chunk. Retrievers return hits ordered by descending ``score``."""

    chunk_id: str
    document_id: str
    text: str
    score: float
    document_title: str | None = None
    source: str | None = None
    page: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    metadata: Metadata = Field(default_factory=dict)
    #: 1-based rank of this chunk in each retrieval branch that returned it (``{"vector": 1, "keyword": 2}``)
    ranks: dict[str, int] = Field(default_factory=dict)
    #: ``<document_id>#<page>`` for paged documents, ``<document_id>`` otherwise
    citation: str | None = None

    @property
    def section(self) -> str | None:
        """The heading path as the ``Section > Subsection`` string the service stores."""
        return " > ".join(self.heading_path) or None


class QueryResult(BaseModel):
    query: str
    hits: list[Hit] = Field(default_factory=list)
    mode: str | None = None
    queries: list[str] = Field(default_factory=list)
    took_ms: float | None = None


class Citation(BaseModel):
    marker: int
    chunk_id: str
    document_id: str
    document_title: str | None = None
    page: int | None = None
    snippet: str | None = None
    #: ``<document_id>#<page>`` for paged documents, ``<document_id>`` otherwise
    citation: str | None = None


class Answer(BaseModel):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    hits: list[Hit] = Field(default_factory=list)
    model: str | None = None
    usage: Usage = Field(default_factory=Usage)
    refused: bool = False


class IngestReport(BaseModel):
    documents: int = 0
    chunks: int = 0
    skipped: int = 0
    duplicates: int = 0
    failed: list[dict[str, Any]] = Field(default_factory=list)
    document_ids: list[str] = Field(default_factory=list)
    #: documents removed by ``delete_missing`` (they were in the source before and are gone now)
    deleted: int = 0


@dataclass
class PipelineContext:
    """Passed to hooks and stages: who is asking, request metadata, today's date and a trace handle."""

    principal: Principal | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    today: date = field(default_factory=date.today)
    trace: Any = None
    #: W3C ``traceparent`` of the caller's span; a hosted pipeline sends it so the service continues the trace.
    traceparent: str | None = None


@runtime_checkable
class PipelineLike(Protocol):
    """Implemented by local ``Pipeline`` and ``HostedPipeline``: application code does not care where a
    pipeline runs."""

    name: str

    async def ingest(self, source: Any, **kw: Any) -> IngestReport: ...

    async def query(
        self,
        query: str,
        *,
        top_k: int | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
        ctx: PipelineContext | None = None,
    ) -> QueryResult: ...

    async def answer(
        self,
        question: str,
        *,
        top_k: int | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
        model: str | None = None,
        instructions: str | None = None,
        ctx: PipelineContext | None = None,
    ) -> Answer: ...
