"""Small helpers shared by the RAG stages: tokenizing, hashing, ids and sync/async calling."""

from __future__ import annotations

import hashlib
import inspect
import os
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from atliq.rag.protocols import Document

__all__ = [
    "STOPWORDS",
    "TokenCounter",
    "call_maybe_async",
    "chunk_id_for",
    "content_bytes",
    "content_hash",
    "count_tokens",
    "document_id_for",
    "make_citation",
    "new_id",
    "new_ulid",
    "split_sentences",
    "tokenize",
    "word_spans",
]

T = TypeVar("T")

#: Counts the tokens of a text. Chunkers use the embedding model's tokenizer when the embedder offers one
#: (``embedder.count_tokens``) and :func:`count_tokens` otherwise.
TokenCounter = Callable[[str], int]

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")

STOPWORDS = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with"]
)


def count_tokens(text: str) -> int:
    """The fallback token counter: words and punctuation marks. Deterministic and dependency free; it is used
    when the embedder has no tokenizer of its own (a real word-piece tokenizer counts somewhat more tokens,
    which is why the engine keeps 32 tokens of headroom below the model limit, see ``engine.chunking``)."""
    return len(_TOKEN_RE.findall(text))


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens (used by the keyword index and the hash embedder)."""
    return [w.lower() for w in _WORD_RE.findall(text)]


def word_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` offsets of whitespace separated words."""
    return [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_RE.split(text)]
    return [p for p in parts if p]


def content_bytes(content: bytes | str) -> bytes:
    return content if isinstance(content, bytes) else content.encode("utf-8")


def content_hash(document: Document) -> str:
    """SHA-256 of the document's content (hex), used to detect duplicates."""
    return hashlib.sha256(content_bytes(document.content)).hexdigest()


def document_id_for(document: Document) -> str:
    """The document id: the explicit ``id``; else derived from ``external_id``; else from the content.

    Deriving from ``external_id`` makes re-ingesting an edited document replace the old one; deriving from
    the content makes re-ingesting identical content a duplicate.
    """
    if document.id:
        return document.id
    if document.external_id:
        return "doc_" + hashlib.sha256(("ext:" + document.external_id).encode()).hexdigest()[:20]
    return "doc_" + content_hash(document)[:20]


def chunk_id_for(document_id: str, index: int, text: str) -> str:
    return "chk_" + hashlib.sha256(f"{document_id}:{index}:{text}".encode()).hexdigest()[:20]


_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_ulid() -> str:
    """A ULID: 48 bits of millisecond time and 80 random bits, 26 Crockford base32 characters. Ids sort by
    creation time."""
    value = (int(time.time() * 1000) << 80) | int.from_bytes(os.urandom(10), "big")
    return "".join(_CROCKFORD[(value >> shift) & 31] for shift in range(125, -1, -5))


def new_id(prefix: str) -> str:
    """A prefixed ULID such as ``doc_01J...`` (``col_``, ``doc_``, ``chk_``, ``src_``)."""
    return f"{prefix}_{new_ulid()}"


def make_citation(document_id: str, page: int | None) -> str:
    """``<document_id>#<page>`` for paged documents and ``<document_id>`` otherwise."""
    return f"{document_id}#{page}" if page else document_id


async def call_maybe_async(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call a sync or async function and await the result if needed."""
    out = fn(*args, **kwargs)
    if inspect.isawaitable(out):
        out = await out
    return out


def _unused(_: Awaitable[Any]) -> None:  # pragma: no cover
    return None
