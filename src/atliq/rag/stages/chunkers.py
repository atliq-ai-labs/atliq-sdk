"""Chunkers: blocks in, chunks out.

All built-in chunkers respect ``max_tokens`` as a hard limit, keep ``heading_path`` (the headings above a
chunk) and carry up to ``overlap`` tokens of the previous chunk into the next one when a section is split.
Tokens are counted with the embedding model's tokenizer when the pipeline binds an embedder that has one
(``embedder.count_tokens``, as ``FastEmbedEmbedder`` has), and with the deterministic fallback counter
``atliq.rag.util.count_tokens`` otherwise. A chunk's text does not include its heading path: the path is stored
beside it (``section``) and prefixed to the text when the chunk is embedded, which is what the 32 tokens of
headroom below the model limit are for.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Callable
from typing import Any

from pydantic import Field, model_validator

from atliq.connectors.base import ChunkerConnector
from atliq.connectors.config import ConnectorConfig
from atliq.errors import NotSpecCompatible
from atliq.rag.protocols import Block, Chunk
from atliq.rag.stages._base import StageMixin
from atliq.rag.util import TokenCounter, count_tokens, split_sentences

__all__ = ["CallableChunker", "FixedChunker", "SentenceChunker", "StructureChunker"]

_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


class _ChunkConfig(ConnectorConfig):
    max_tokens: int = Field(default=480, ge=8)
    overlap: int = Field(default=64, ge=0)

    @model_validator(mode="after")
    def _check(self) -> _ChunkConfig:
        if self.overlap >= self.max_tokens:
            raise ValueError("overlap must be smaller than max_tokens")
        return self


def _split_long_word(word: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """A single whitespace-free string that is itself over the limit, cut into pieces."""
    pieces: list[str] = []
    start = 0
    while start < len(word):
        end = len(word)
        while end > start + 1 and count(word[start:end]) > max_tokens:
            end = start + max((end - start) * max_tokens // max(count(word[start:end]), 1), 1)
            if end <= start:
                end = start + 1
        pieces.append(word[start:end])
        start = end
    return pieces


def _hard_split(text: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Split text that has no better boundary into word groups of at most ``max_tokens`` tokens."""
    out: list[str] = []
    cur: list[str] = []
    cur_t = 0
    for word in text.split():
        pieces = [word] if count(word) <= max_tokens else _split_long_word(word, max_tokens, count)
        for piece in pieces:
            t = count(piece)
            if cur and cur_t + t > max_tokens:
                out.append(" ".join(cur))
                cur, cur_t = [], 0
            cur.append(piece)
            cur_t += t
    if cur:
        out.append(" ".join(cur))
    return out


def _pack(pieces: list[str], sep: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Greedily join ``pieces`` with ``sep`` into groups of at most ``max_tokens`` tokens."""
    flat: list[str] = []
    for piece in pieces:
        flat.extend([piece] if count(piece) <= max_tokens else _hard_split(piece, max_tokens, count))
    out: list[str] = []
    cur: list[str] = []
    cur_t = 0
    for piece in flat:
        t = count(piece)
        if cur and cur_t + t > max_tokens:
            out.append(sep.join(cur))
            cur, cur_t = [], 0
        cur.append(piece)
        cur_t += t
    if cur:
        out.append(sep.join(cur))
    return out


def _split_table(text: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Split by rows, repeating the header (the first row, and the ``---`` separator row of a pipe table)."""
    rows = [r for r in text.split("\n") if r.strip()]
    if len(rows) < 2:
        return _pack(rows, "\n", max_tokens, count)
    head = 2 if len(rows) > 2 and _TABLE_SEPARATOR.match(rows[1].strip()) else 1
    header, body = "\n".join(rows[:head]), rows[head:]
    if count(header) * 2 >= max_tokens or not body:
        return _pack(rows, "\n", max_tokens, count)
    budget = max_tokens - count(header)
    return [header + "\n" + group for group in _pack(body, "\n", budget, count)]


def _split_block(block: Block, max_tokens: int, count: TokenCounter) -> list[str]:
    text = block.text
    if count(text) <= max_tokens:
        return [text]
    if block.type == "table":
        return _split_table(text, max_tokens, count)
    if block.type in ("code", "list"):
        return _pack(text.split("\n"), "\n", max_tokens, count)
    sentences = split_sentences(text)
    return _pack(sentences or [text], " ", max_tokens, count)


def _tail(text: str, overlap: int, count: TokenCounter) -> str:
    """The last words of ``text`` that fit in ``overlap`` tokens."""
    if overlap <= 0:
        return ""
    words = text.split()
    out: list[str] = []
    t = 0
    for word in reversed(words):
        wt = count(word)
        if t + wt > overlap:
            break
        out.append(word)
        t += wt
    return " ".join(reversed(out))


class _Tokenized:
    """Token counting shared by the chunkers: the fallback counter until an embedder with a tokenizer is bound."""

    _count: TokenCounter = staticmethod(count_tokens)

    def bind_embedder(self, embedder: Any) -> None:
        counter = getattr(embedder, "count_tokens", None)
        if callable(counter):
            self._count = counter


class _SectionChunker(_Tokenized, StageMixin, ChunkerConnector):
    """Shared algorithm: walk blocks, track headings, pack units into chunks."""

    Config = _ChunkConfig  # type: ignore[assignment]
    max_tokens: int
    overlap: int

    def _units(self, block: Block, max_tokens: int, count: TokenCounter) -> list[tuple[str, str]]:
        """``(text, joiner)`` units of a block; ``joiner`` precedes the unit when joined to earlier text."""
        raise NotImplementedError

    def chunk(self, blocks: list[Block], settings: dict[str, Any] | None = None) -> list[Chunk]:
        s = settings or {}
        max_tokens = int(s.get("max_tokens", self.max_tokens))
        overlap = int(s.get("overlap", self.overlap))
        if overlap >= max_tokens:
            raise ValueError("overlap must be smaller than max_tokens")
        count = self._count
        out: list[Chunk] = []
        stack: list[tuple[int, str]] = []
        parts: list[tuple[str, str]] = []
        tokens = 0
        page: int | None = None

        def path() -> list[str]:
            return [t for _, t in stack]

        def emit() -> str:
            nonlocal parts, tokens, page
            if not parts:
                return ""
            text = "".join((joiner if i else "") + piece for i, (piece, joiner) in enumerate(parts))
            out.append(Chunk(index=len(out), text=text, heading_path=path(), page=page, token_count=count(text)))
            parts, tokens, page = [], 0, None
            return text

        for block in blocks:
            if block.type == "heading":
                emit()
                level = block.level or 1
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, block.text))
                continue
            if block.type == "row":
                # a spreadsheet row is always a chunk of its own, with the sheet and row number as metadata
                emit()
                for piece in _split_block(block, max_tokens, count):
                    out.append(
                        Chunk(
                            index=len(out), text=piece, heading_path=path(), page=block.page,
                            token_count=count(piece), metadata=dict(block.metadata),
                        )
                    )
                continue
            for unit, joiner in self._units(block, max_tokens, count):
                ut = count(unit)
                if parts and tokens + ut > max_tokens:
                    previous = emit()
                    # tables and code are structured: a text tail would displace the repeated header / indentation
                    tail = "" if block.type in ("table", "code") else _tail(previous, min(overlap, max_tokens - ut), count)
                    if tail:
                        parts, tokens = [(tail, "")], count(tail)
                if page is None:
                    page = block.page
                parts.append((unit, joiner if parts else ""))
                tokens += ut
        emit()
        return out


class StructureChunker(_SectionChunker):
    """Keeps blocks (paragraphs, lists, tables, code) whole where they fit, starts a new chunk at every
    heading, makes every spreadsheet row its own chunk, splits oversized blocks (tables by rows with the header
    repeated, code and lists by lines, paragraphs by sentences) and carries ``overlap`` tokens across splits
    inside a section."""

    name = "structure"
    version = "1.0.0"
    capabilities = {"structure": True}

    def __init__(
        self, max_tokens: int = 480, overlap: int = 64, *, config: ConnectorConfig | dict[str, Any] | None = None
    ) -> None:
        cfg = self._make_config(config, max_tokens=max_tokens, overlap=overlap)
        super().__init__(cfg)
        self.max_tokens = cfg.max_tokens
        self.overlap = cfg.overlap

    def _units(self, block: Block, max_tokens: int, count: TokenCounter) -> list[tuple[str, str]]:
        return [(t, "\n\n") for t in _split_block(block, max_tokens, count)]


class SentenceChunker(_SectionChunker):
    """Packs sentences across paragraphs within a section (tables and code stay whole units)."""

    name = "sentence"
    version = "1.0.0"
    capabilities = {"structure": False}

    def __init__(
        self, max_tokens: int = 480, overlap: int = 64, *, config: ConnectorConfig | dict[str, Any] | None = None
    ) -> None:
        cfg = self._make_config(config, max_tokens=max_tokens, overlap=overlap)
        super().__init__(cfg)
        self.max_tokens = cfg.max_tokens
        self.overlap = cfg.overlap

    def _units(self, block: Block, max_tokens: int, count: TokenCounter) -> list[tuple[str, str]]:
        if block.type in ("table", "code"):
            return [(t, "\n\n") for t in _split_block(block, max_tokens, count)]
        if block.type == "list":
            lines = [ln for ln in block.text.split("\n") if ln.strip()]
            return [(t, "\n\n" if i == 0 else "\n") for i, t in enumerate(_pack(lines, "\n", max_tokens, count))]
        units: list[tuple[str, str]] = []
        for i, sentence in enumerate(split_sentences(block.text) or [block.text]):
            for j, piece in enumerate(_pack([sentence], " ", max_tokens, count)):
                units.append((piece, "\n\n" if i == 0 and j == 0 else " "))
        return units


class FixedChunker(_Tokenized, StageMixin, ChunkerConnector):
    """Fixed windows of ``max_tokens`` tokens over the whole document, ignoring structure (headings are part
    of the text stream; ``heading_path`` is still recorded from where each window starts)."""

    name = "fixed"
    version = "1.0.0"
    capabilities = {"structure": False}
    Config = _ChunkConfig  # type: ignore[assignment]

    def __init__(
        self, max_tokens: int = 480, overlap: int = 64, *, config: ConnectorConfig | dict[str, Any] | None = None
    ) -> None:
        cfg = self._make_config(config, max_tokens=max_tokens, overlap=overlap)
        super().__init__(cfg)
        self.max_tokens = cfg.max_tokens
        self.overlap = cfg.overlap

    def chunk(self, blocks: list[Block], settings: dict[str, Any] | None = None) -> list[Chunk]:
        s = settings or {}
        max_tokens = int(s.get("max_tokens", self.max_tokens))
        overlap = int(s.get("overlap", self.overlap))
        if overlap >= max_tokens:
            raise ValueError("overlap must be smaller than max_tokens")
        count = self._count
        words: list[tuple[str, int, int | None, list[str]]] = []  # word, tokens, page, path
        stack: list[tuple[int, str]] = []
        for block in blocks:
            if block.type == "heading":
                level = block.level or 1
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, block.text))
            path = [t for _, t in stack]
            for word in block.text.split():
                for piece in [word] if count(word) <= max_tokens else _split_long_word(word, max_tokens, count):
                    words.append((piece, count(piece), block.page, path))
        out: list[Chunk] = []
        i = 0
        while i < len(words):
            j, t = i, 0
            while j < len(words) and t + words[j][1] <= max_tokens:
                t += words[j][1]
                j += 1
            j = max(j, i + 1)
            text = " ".join(w[0] for w in words[i:j])
            out.append(
                Chunk(index=len(out), text=text, heading_path=list(words[i][3]), page=words[i][2], token_count=count(text))
            )
            if j >= len(words):
                break
            k, ov = j, 0
            while k > i + 1 and ov + words[k - 1][1] <= overlap:
                ov += words[k - 1][1]
                k -= 1
            i = k if k > i else j
        return out


class CallableChunker(ChunkerConnector):
    """A chunker from a function ``fn(blocks, settings) -> list[Chunk | str | dict]``."""

    name = "callable"
    version = "1.0.0"

    def __init__(self, fn: Callable[..., Any]) -> None:
        super().__init__()
        self.fn = fn

    def to_spec(self) -> dict[str, Any]:
        raise NotSpecCompatible("chunker", "a callable chunker cannot be written to a spec")

    def chunk(self, blocks: list[Block], settings: dict[str, Any] | None = None) -> list[Chunk]:
        result = self.fn(blocks, settings or {})
        if inspect.isawaitable(result):
            raise TypeError("CallableChunker functions must be synchronous")
        out: list[Chunk] = []
        for i, item in enumerate(result):
            if isinstance(item, Chunk):
                chunk = item.model_copy(update={"index": i})
            elif isinstance(item, str):
                chunk = Chunk(index=i, text=item)
            else:
                chunk = Chunk(**{**item, "index": i})
            if chunk.token_count is None:
                chunk = chunk.model_copy(update={"token_count": count_tokens(chunk.text)})
            out.append(chunk)
        return out
