"""Built-in pipeline stages. Each is a protocol-shaped class; any compatible object works."""

from atliq.rag.stages.answer import NumberedCitationAnswerer
from atliq.rag.stages.chunkers import CallableChunker, FixedChunker, SentenceChunker, StructureChunker
from atliq.rag.stages.embedders import (
    CallableEmbedder,
    FastEmbedEmbedder,
    HashEmbedder,
    OpenAICompatibleEmbedder,
)
from atliq.rag.stages.enrichers import CallableEnricher, MetadataFromPath, StaticMetadata
from atliq.rag.stages.indexes import InMemoryIndex, PgVectorIndex
from atliq.rag.stages.parsers import DoclingParser, LightParser
from atliq.rag.stages.rerankers import CallableReranker, LLMReranker, NoRerank
from atliq.rag.stages.retrievers import (
    RRF,
    FusionRetriever,
    HostedRetriever,
    HybridRetriever,
    KeywordRetriever,
    VectorRetriever,
)
from atliq.rag.stages.sources import BytesSource, CallableSource, CrawlSource, FolderSource
from atliq.rag.stages.transforms import CallableTransform, HyDE, Identity, MultiQuery, Rewrite

__all__ = [
    "RRF",
    "BytesSource",
    "CallableChunker",
    "CallableEmbedder",
    "CallableEnricher",
    "CallableReranker",
    "CallableSource",
    "CallableTransform",
    "CrawlSource",
    "DoclingParser",
    "FastEmbedEmbedder",
    "FixedChunker",
    "FolderSource",
    "FusionRetriever",
    "HashEmbedder",
    "HostedRetriever",
    "HyDE",
    "HybridRetriever",
    "Identity",
    "InMemoryIndex",
    "KeywordRetriever",
    "LLMReranker",
    "LightParser",
    "MetadataFromPath",
    "MultiQuery",
    "NoRerank",
    "NumberedCitationAnswerer",
    "OpenAICompatibleEmbedder",
    "PgVectorIndex",
    "Rewrite",
    "SentenceChunker",
    "StaticMetadata",
    "StructureChunker",
    "VectorRetriever",
]
