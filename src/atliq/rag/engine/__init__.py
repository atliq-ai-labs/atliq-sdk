"""The RAG engine: ingestion, retrieval, schema and SQL of the shared index layout. The Enterprise RAG service imports this package; the SDK adds the stage and hook layer on top.

Importing the package is cheap (no database driver); the modules that need one load it when they are used.
"""

from atliq.rag.engine.chunking import (
    DEFAULT_CHUNK_MAX_TOKENS,
    DEFAULT_CHUNK_OVERLAP_TOKENS,
    EMBEDDING_HEADROOM_TOKENS,
    validate_chunk_settings,
)
from atliq.rag.engine.metadata import SYSTEM_KEYS, InvalidMetadata, normalize_metadata, system_metadata
from atliq.rag.engine.query import (
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    MAX_TOP_K,
    MODES,
    QUERY_PREFIX,
    RRF,
    candidate_count,
    resolve_top_k,
    rrf_fuse,
)

__all__ = [
    "DEFAULT_CHUNK_MAX_TOKENS",
    "DEFAULT_CHUNK_OVERLAP_TOKENS",
    "DEFAULT_RRF_K",
    "DEFAULT_TOP_K",
    "EMBEDDING_HEADROOM_TOKENS",
    "MAX_TOP_K",
    "MODES",
    "QUERY_PREFIX",
    "RRF",
    "SYSTEM_KEYS",
    "InvalidMetadata",
    "candidate_count",
    "normalize_metadata",
    "resolve_top_k",
    "rrf_fuse",
    "system_metadata",
    "validate_chunk_settings",
]
