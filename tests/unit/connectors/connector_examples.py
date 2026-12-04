"""Minimal, valid example connectors, one per kind. They validate the conformance suites themselves."""

from __future__ import annotations

import hashlib
import math
from collections.abc import AsyncIterator, Sequence
from typing import Any

from pydantic import SecretStr

from atliq.agents.models.base import Message, ModelDelta, ModelResponse, ModelSettings, ToolSpec, Usage
from atliq.agents.tools import FunctionTool, Tool
from atliq.connectors import (
    ChunkerConnector,
    ConnectorConfig,
    EmbedderConnector,
    GuardrailConnector,
    IndexConnector,
    ModelConnector,
    ParserConnector,
    RerankerConnector,
    RetrieverConnector,
    SourceConnector,
    Toolkit,
)
from atliq.errors import ConnectorError
from atliq.guardrails.base import GuardrailResult
from atliq.guardrails.context import GuardrailContext
from atliq.rag.protocols import Block, Chunk, Document, Hit, PipelineContext

SECRET = "sk-example-secret-123456"


def _words(text: str) -> set[str]:
    return {w.lower().strip(".,!?") for w in text.split() if w.strip(".,!?")}


class MemSource(SourceConnector):
    """Yields a few documents."""

    name = "mem-source"
    version = "1.0.0"

    class Config(ConnectorConfig):
        texts: list[str] = ["alpha beta gamma", "delta epsilon"]
        token: SecretStr = SecretStr(SECRET)

    async def items(self) -> AsyncIterator[Document]:
        for i, text in enumerate(self.config.texts):  # type: ignore[attr-defined]
            yield Document(id=f"d{i}", content=text, title=f"Doc {i}", external_id=f"ext-{i}")


class LineParser(ParserConnector):
    """Parses text: ``#`` lines are headings, other paragraphs are paragraphs."""

    name = "line-parser"
    version = "1.0.0"

    class Config(ConnectorConfig):
        encoding: str = "utf-8"

    def parse(self, content: bytes, content_type: str, filename: str) -> list[Block]:
        text = content.decode(self.config.encoding)  # type: ignore[attr-defined]
        blocks: list[Block] = []
        for para in (p.strip() for p in text.split("\n\n")):
            if not para:
                continue
            if para.startswith("#"):
                blocks.append(Block(type="heading", text=para.lstrip("# ").strip(), level=len(para) - len(para.lstrip("#"))))
            else:
                blocks.append(Block(type="paragraph", text=para))
        return blocks


class WordChunker(ChunkerConnector):
    """One chunk per block, split every ``max_words`` words."""

    name = "word-chunker"
    version = "1.0.0"

    class Config(ConnectorConfig):
        max_words: int = 40

    def chunk(self, blocks: list[Block], settings: dict[str, Any] | None = None) -> list[Chunk]:
        size = int((settings or {}).get("max_words", self.config.max_words))  # type: ignore[attr-defined]
        chunks: list[Chunk] = []
        for b in blocks:
            words = b.text.split()
            for start in range(0, len(words), size):
                chunks.append(Chunk(index=len(chunks), text=" ".join(words[start : start + size])))
        return chunks


class HashEmbedder(EmbedderConnector):
    """A deterministic bag-of-words embedder (no model)."""

    name = "hash-embedder"
    version = "1.0.0"

    class Config(ConnectorConfig):
        dims: int = 8
        api_key: SecretStr = SecretStr(SECRET)

    def __init__(self, config: Any = None, **kw: Any) -> None:
        super().__init__(config, **kw)
        self.dimensions = self.config.dims  # type: ignore[attr-defined]

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dimensions
        for w in _words(text):
            v[int(hashlib.sha256(w.encode()).hexdigest(), 16) % self.dimensions] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _matches(meta: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    for key, cond in (filters or {}).items():
        if isinstance(cond, dict):
            raise ConnectorError(f"unsupported filter condition on '{key}': {sorted(cond)} (supported: eq)")
        if meta.get(key) != cond:
            return False
    return True


class MemIndex(IndexConnector):
    """An in-memory index."""

    name = "mem-index"
    version = "1.0.0"
    capabilities = {"filters": {"eq"}}

    class Config(ConnectorConfig):
        collection: str = "default"

    def __init__(self, config: Any = None, **kw: Any) -> None:
        super().__init__(config, **kw)
        self._chunks: dict[str, tuple[Chunk, list[float], str | None]] = {}

    async def upsert(self, document: Document, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        for chunk, emb in zip(chunks, embeddings, strict=True):
            self._chunks[chunk.id or f"{document.id}:{chunk.index}"] = (chunk, emb, document.title)

    async def delete(self, document_id: str) -> None:
        for cid in [k for k, (c, _, _) in self._chunks.items() if c.document_id == document_id]:
            del self._chunks[cid]

    def _hit(self, cid: str, score: float) -> Hit:
        chunk, _, title = self._chunks[cid]
        return Hit(
            chunk_id=cid,
            document_id=chunk.document_id or "",
            text=chunk.text,
            score=score,
            document_title=title,
            metadata=dict(chunk.metadata),
        )

    async def vector_search(self, embedding: list[float], top_k: int, filters: dict[str, Any] | None = None) -> list[Hit]:
        scored = [
            (sum(a * b for a, b in zip(embedding, emb, strict=False)), cid)
            for cid, (chunk, emb, _) in self._chunks.items()
            if _matches(chunk.metadata, filters)
        ]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [self._hit(cid, s) for s, cid in scored[:top_k]]

    async def keyword_search(self, query: str, top_k: int, filters: dict[str, Any] | None = None) -> list[Hit]:
        q = _words(query)
        scored = [
            (float(len(q & _words(chunk.text))), cid)
            for cid, (chunk, _, _) in self._chunks.items()
            if _matches(chunk.metadata, filters)
        ]
        scored = [t for t in scored if t[0] > 0]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [self._hit(cid, s) for s, cid in scored[:top_k]]

    async def get(self, chunk_id: str) -> Hit | None:
        return self._hit(chunk_id, 1.0) if chunk_id in self._chunks else None


CORPUS = [
    ("c1", "d1", "Refund policy: annual plans can be refunded within thirty days of purchase.", {"doc_type": "policy"}),
    ("c2", "d1", "Refund policy: monthly plans are not refundable after the first week.", {"doc_type": "policy"}),
    ("c3", "d2", "Invoices are emailed on the first day of every month.", {"doc_type": "billing"}),
]


class CorpusRetriever(RetrieverConnector):
    """Word overlap over a built-in corpus."""

    name = "corpus-retriever"
    version = "1.0.0"
    capabilities = {"filters": {"eq"}}

    class Config(ConnectorConfig):
        api_key: SecretStr = SecretStr(SECRET)

    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: PipelineContext | None
    ) -> list[Hit]:
        for key, cond in (filters or {}).items():
            if isinstance(cond, dict):
                raise ConnectorError(f"unsupported filter condition on '{key}'")
        words = set().union(*(_words(q) for q in queries)) if queries else set()
        hits = [
            Hit(chunk_id=cid, document_id=did, text=text, score=float(len(words & _words(text))), metadata=dict(meta))
            for cid, did, text, meta in CORPUS
            if _matches(meta, filters) and words & _words(text)
        ]
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]


class OverlapReranker(RerankerConnector):
    """Orders hits by word overlap with the query."""

    name = "overlap-reranker"
    version = "1.0.0"

    class Config(ConnectorConfig):
        keep: int = 10

    async def rerank(self, query: str, hits: list[Hit], ctx: PipelineContext | None) -> list[Hit]:
        q = _words(query)
        ranked = sorted(hits, key=lambda h: (-len(q & _words(h.text)), h.chunk_id))
        return [h.model_copy(update={"score": float(len(q & _words(h.text)))}) for h in ranked[: self.config.keep]]  # type: ignore[attr-defined]


class EchoModel(ModelConnector):
    """Answers with the last user message."""

    name = "echo-model"
    version = "1.0.0"

    class Config(ConnectorConfig):
        api_key: SecretStr = SecretStr(SECRET)

    async def request(self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings) -> ModelResponse:
        last = next((m.text for m in reversed(messages) if m.role == "user"), "")
        return ModelResponse(text=f"echo: {last}", usage=Usage(input_tokens=len(last.split()), output_tokens=2, model_calls=1))

    async def stream(self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings) -> AsyncIterator[ModelDelta]:
        resp = await self.request(messages, tools, settings)
        for word in (resp.text or "").split(" "):
            yield ModelDelta(text=word + " ")
        yield ModelDelta(usage=resp.usage, finish_reason="stop")


class DemoToolkit(Toolkit):
    """Two tools: a read-only lookup and a write action."""

    name = "demo-toolkit"
    version = "1.0.0"

    class Config(ConnectorConfig):
        prefix: str = "demo_"
        api_key: SecretStr = SecretStr(SECRET)

    def tools(self) -> Sequence[Tool]:
        prefix = self.config.prefix  # type: ignore[attr-defined]

        def lookup(order_id: str) -> dict[str, Any]:
            """Look up an order."""
            return {"order_id": order_id}

        def cancel(order_id: str) -> dict[str, Any]:
            """Cancel an order."""
            return {"cancelled": order_id}

        return [
            FunctionTool(lookup, name=f"{prefix}lookup", side_effects="read"),
            FunctionTool(cancel, name=f"{prefix}cancel", side_effects="write"),
        ]


class ForbiddenWordGuardrail(GuardrailConnector):
    """Blocks payloads that mention the word 'forbidden'."""

    name = "forbidden-word"
    version = "1.0.0"

    class Config(ConnectorConfig):
        word: str = "forbidden"

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        if self.config.word in str(payload).lower():  # type: ignore[attr-defined]
            return GuardrailResult.block(f"mentions '{self.config.word}'")  # type: ignore[attr-defined]
        return GuardrailResult.allow()
