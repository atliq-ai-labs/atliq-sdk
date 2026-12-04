"""``atliq.rag``: programmable RAG pipelines, local or hosted on Atliq Enterprise RAG.

>>> from atliq.rag import Pipeline, FolderSource, StructureChunker, HashEmbedder, InMemoryIndex, HybridRetriever
>>> pipeline = Pipeline("handbook", embedder=HashEmbedder(), index=InMemoryIndex())
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from atliq.rag.filters import FilterError, matches, merge_filters
from atliq.rag.hooks import (
    Dedupe,
    MandatoryFilters,
    MandatoryFilterViolation,
    PipelineHooks,
    PostFilter,
    ResultLimit,
)
from atliq.rag.pipeline import Pipeline, SourceEntry
from atliq.rag.protocols import (
    Answer,
    Block,
    Chunk,
    Citation,
    Document,
    Hit,
    IngestReport,
    PipelineContext,
    PipelineLike,
    QueryResult,
)
from atliq.rag.stages import (
    RRF,
    BytesSource,
    CallableChunker,
    CallableEmbedder,
    CallableEnricher,
    CallableReranker,
    CallableSource,
    CallableTransform,
    CrawlSource,
    DoclingParser,
    FastEmbedEmbedder,
    FixedChunker,
    FolderSource,
    FusionRetriever,
    HashEmbedder,
    HostedRetriever,
    HybridRetriever,
    HyDE,
    Identity,
    InMemoryIndex,
    KeywordRetriever,
    LightParser,
    LLMReranker,
    MetadataFromPath,
    MultiQuery,
    NoRerank,
    NumberedCitationAnswerer,
    OpenAICompatibleEmbedder,
    PgVectorIndex,
    Rewrite,
    SentenceChunker,
    StaticMetadata,
    StructureChunker,
    VectorRetriever,
)

if TYPE_CHECKING:  # pragma: no cover
    from atliq.rag.client import Client
    from atliq.rag.hosted import HostedPipeline

__all__ = [
    "RRF",
    "Answer",
    "Block",
    "BytesSource",
    "CallableChunker",
    "CallableEmbedder",
    "CallableEnricher",
    "CallableReranker",
    "CallableSource",
    "CallableTransform",
    "Chunk",
    "Citation",
    "Client",
    "CrawlSource",
    "Dedupe",
    "DoclingParser",
    "Document",
    "FastEmbedEmbedder",
    "FilterError",
    "FixedChunker",
    "FolderSource",
    "FusionRetriever",
    "HashEmbedder",
    "Hit",
    "HostedPipeline",
    "HostedRetriever",
    "HyDE",
    "HybridRetriever",
    "Identity",
    "InMemoryIndex",
    "IngestReport",
    "KeywordRetriever",
    "LLMReranker",
    "LightParser",
    "MandatoryFilterViolation",
    "MandatoryFilters",
    "MetadataFromPath",
    "MultiQuery",
    "NoRerank",
    "NumberedCitationAnswerer",
    "OpenAICompatibleEmbedder",
    "PgVectorIndex",
    "Pipeline",
    "PipelineContext",
    "PipelineHooks",
    "PipelineLike",
    "PostFilter",
    "QueryResult",
    "ResultLimit",
    "Rewrite",
    "SentenceChunker",
    "SourceEntry",
    "StaticMetadata",
    "StructureChunker",
    "VectorRetriever",
    "matches",
    "merge_filters",
]


def __getattr__(name: str) -> Any:
    # the hosted client loads on first use (it pulls in the HTTP transport)
    if name == "Client":
        from atliq.rag.client import Client

        return Client
    if name == "HostedPipeline":
        from atliq.rag.hosted import HostedPipeline

        return HostedPipeline
    raise AttributeError(f"module 'atliq.rag' has no attribute {name!r}")
