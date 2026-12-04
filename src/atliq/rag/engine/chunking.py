"""Chunk settings shared by the chunkers and the service."""

from __future__ import annotations

from atliq.errors import ConfigurationError

__all__ = [
    "DEFAULT_CHUNK_MAX_TOKENS",
    "DEFAULT_CHUNK_OVERLAP_TOKENS",
    "EMBEDDING_HEADROOM_TOKENS",
    "validate_chunk_settings",
]

DEFAULT_CHUNK_MAX_TOKENS = 480
DEFAULT_CHUNK_OVERLAP_TOKENS = 64
#: Tokens kept free below the embedding model's input limit for the heading path that is prefixed to a chunk
#: before it is embedded.
EMBEDDING_HEADROOM_TOKENS = 32


def validate_chunk_settings(max_tokens: int, overlap: int, model_limit: int | None = 512) -> None:
    """Raise ``ConfigurationError`` (code ``INVALID_CHUNK_SETTINGS``) unless ``max_tokens + 32`` fits the
    embedding model's input limit (512 for the default model) and ``overlap`` is smaller than ``max_tokens``.
    The Enterprise RAG service turns the error into a 422 on collection create."""
    if overlap < 0 or overlap >= max_tokens:
        raise ConfigurationError("chunk overlap must be at least 0 and smaller than the chunk size", "INVALID_CHUNK_SETTINGS")
    if model_limit is not None and max_tokens + EMBEDDING_HEADROOM_TOKENS > model_limit:
        raise ConfigurationError(
            f"chunk size {max_tokens} + {EMBEDDING_HEADROOM_TOKENS} tokens of headroom exceeds the embedding "
            f"model's limit of {model_limit} tokens; use at most {model_limit - EMBEDDING_HEADROOM_TOKENS}",
            "INVALID_CHUNK_SETTINGS",
        )
