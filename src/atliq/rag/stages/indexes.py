"""Indexes: where chunks and vectors live.

Both built-in indexes offer, besides the ``IndexConnector`` contract, the optional methods the ingestion engine
uses when present: ``find_document`` (duplicate and replace detection by content hash, id and ``external_id``),
``store`` (``upsert`` that returns the stored ids), ``register_source`` and ``list_documents(source_name=...)``
(``delete_missing``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
from collections import Counter
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import Field, SecretStr

from atliq.connectors.base import IndexConnector
from atliq.connectors.config import ConnectorConfig, HealthStatus
from atliq.errors import ConfigurationError, ConnectorError
from atliq.rag import filters as flt
from atliq.rag.engine import schema, sql
from atliq.rag.engine.chunking import DEFAULT_CHUNK_MAX_TOKENS, DEFAULT_CHUNK_OVERLAP_TOKENS
from atliq.rag.engine.metadata import normalize_metadata
from atliq.rag.protocols import Chunk, Document, Hit
from atliq.rag.stages._base import StageMixin
from atliq.rag.stages.embedders import cosine
from atliq.rag.util import (
    STOPWORDS,
    chunk_id_for,
    content_bytes,
    content_hash,
    count_tokens,
    document_id_for,
    make_citation,
    new_id,
    tokenize,
)

__all__ = ["InMemoryIndex", "PgVectorIndex", "StoredDocument"]


@dataclass
class StoredDocument:
    """What ``store`` reports: the document id (new, or the existing one when it was replaced in place) and
    the ids of its chunks."""

    id: str
    chunk_ids: list[str] = field(default_factory=list)
    replaced: bool = False


def _filter_error(exc: flt.FilterError) -> ConnectorError:
    return ConnectorError(f"invalid filter: {exc}")


def _pick_existing(
    rows: list[dict[str, Any]], doc_id: str | None, external_id: str | None, digest: str | None
) -> dict[str, Any] | None:
    """Of the documents that match by content hash, id or ``external_id``: the hash match first (that is a
    duplicate), then the id match, then the ``external_id`` match (those are replaced in place)."""
    tests: list[Callable[[dict[str, Any]], bool]] = [
        lambda r: digest is not None and r.get("content_hash") == digest,
        lambda r: doc_id is not None and r.get("id") == doc_id,
        lambda r: external_id is not None and r.get("external_id") == external_id,
    ]
    for test in tests:
        for row in rows:
            if test(row):
                return row
    return None


@dataclass
class _StoredChunk:
    chunk: Chunk
    embedding: list[float]
    tokens: list[str]


class InMemoryIndex(StageMixin, IndexConnector):
    """A process-local index with cosine vector search and BM25 keyword search. For tests, notebooks and
    small corpora; the data is lost when the process ends. Metadata keeps its Python types here (numbers and
    booleans compare as such); ``PgVectorIndex`` stores strings and lists of strings."""

    name = "memory"
    version = "1.0.0"
    capabilities = {"filters": sorted(flt.ALL_OPS), "persistent": False}

    class Config(ConnectorConfig):
        collection: str = "default"

    def __init__(self, collection: str = "default", *, config: ConnectorConfig | dict[str, Any] | None = None) -> None:
        cfg = self._make_config(config, collection=collection)
        super().__init__(cfg)
        self.collection: str = cfg.collection
        self._docs: dict[str, dict[str, Any]] = {}
        self._chunks: dict[str, _StoredChunk] = {}
        self._by_doc: dict[str, list[str]] = {}
        self._sources: dict[str, dict[str, Any]] = {}

    # -- writes -----------------------------------------------------------------------------------

    def _remove(self, document_id: str) -> None:
        for cid in self._by_doc.pop(document_id, []):
            self._chunks.pop(cid, None)
        self._docs.pop(document_id, None)

    async def store(
        self,
        document: Document,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        *,
        page_count: int | None = None,
        source_name: str | None = None,
    ) -> StoredDocument:
        """``upsert`` that reports the stored ids. A document with the same id replaces the old one."""
        if len(chunks) != len(embeddings):
            raise ValueError("upsert needs one embedding per chunk")
        doc_id = (chunks[0].document_id if chunks else None) or document.id or document_id_for(document)
        replaced = doc_id in self._docs
        self._remove(doc_id)
        self._docs[doc_id] = {
            "id": doc_id,
            "title": document.title or document.filename,
            "source": document.external_id or document.source,
            "filename": document.filename,
            "content_type": document.content_type,
            "external_id": document.external_id,
            "content_hash": content_hash(document),
            "bytes": len(content_bytes(document.content)),
            "page_count": page_count,
            "metadata": dict(document.metadata),
            "status": "ready",
            "source_name": source_name,
        }
        ids: list[str] = []
        for chunk, emb in zip(chunks, embeddings, strict=True):
            cid = chunk.id or chunk_id_for(doc_id, chunk.index, chunk.text)
            stored = chunk.model_copy(update={"id": cid, "document_id": doc_id}, deep=True)
            haystack = " ".join([*stored.heading_path, stored.text])
            self._chunks[cid] = _StoredChunk(stored, list(emb), tokenize(haystack))
            ids.append(cid)
        self._by_doc[doc_id] = ids
        return StoredDocument(doc_id, ids, replaced)

    async def upsert(self, document: Document, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        await self.store(document, chunks, embeddings)

    async def find_document(
        self, *, doc_id: str | None = None, external_id: str | None = None, content_hash: str | None = None
    ) -> dict[str, Any] | None:
        """The stored document with this content hash (a duplicate), else the one with this id or
        ``external_id`` (to be replaced in place)."""
        row = _pick_existing(list(self._docs.values()), doc_id, external_id, content_hash)
        return dict(row, chunk_count=len(self._by_doc.get(row["id"], []))) if row else None

    async def register_source(self, name: str, type: str = "custom", config: dict[str, Any] | None = None) -> str:
        self._sources.setdefault(name, {"name": name, "type": type, "config": dict(config or {})})
        return name

    async def delete(self, document_id: str) -> None:
        self._remove(document_id)

    # -- reads -----------------------------------------------------------------------------------

    def _hit(self, stored: _StoredChunk, score: float) -> Hit:
        c = stored.chunk
        doc = self._docs.get(c.document_id or "", {})
        return Hit(
            chunk_id=c.id or "",
            document_id=c.document_id or "",
            text=c.text,
            score=score,
            document_title=doc.get("title"),
            source=doc.get("source"),
            page=c.page,
            heading_path=list(c.heading_path),
            metadata=dict(c.metadata),
            citation=make_citation(c.document_id or "", c.page),
        )

    def _candidates(self, filters: dict[str, Any] | None) -> list[_StoredChunk]:
        try:
            flt.validate_filters(filters)
        except flt.FilterError as exc:
            raise _filter_error(exc) from exc
        return [s for s in self._chunks.values() if flt.matches(s.chunk.metadata, filters)]

    async def vector_search(self, embedding: list[float], top_k: int, filters: dict[str, Any] | None = None) -> list[Hit]:
        scored = [(cosine(embedding, s.embedding), i, s) for i, s in enumerate(self._candidates(filters))]
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [self._hit(s, score) for score, _, s in scored[: max(top_k, 0)]]

    async def keyword_search(self, query: str, top_k: int, filters: dict[str, Any] | None = None) -> list[Hit]:
        candidates = self._candidates(filters)
        terms = [t for t in dict.fromkeys(tokenize(query)) if t not in STOPWORDS] or list(dict.fromkeys(tokenize(query)))
        if not terms or not candidates:
            return []
        n = len(self._chunks)
        avg = sum(len(s.tokens) for s in self._chunks.values()) / max(n, 1)
        df = {t: sum(1 for s in self._chunks.values() if t in set(s.tokens)) for t in terms}
        k1, b = 1.5, 0.75
        scored: list[tuple[float, int, _StoredChunk]] = []
        for i, s in enumerate(candidates):
            tf = Counter(s.tokens)
            score = 0.0
            for t in terms:
                if tf[t] == 0:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(s.tokens) / max(avg, 1e-9)))
            if score > 0:
                scored.append((score, i, s))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [self._hit(s, score) for score, _, s in scored[: max(top_k, 0)]]

    async def get(self, chunk_id: str) -> Hit | None:
        stored = self._chunks.get(chunk_id)
        return self._hit(stored, 0.0) if stored else None

    # -- extras used by the pipeline ---------------------------------------------------------------

    async def document_info(self, document_id: str) -> dict[str, Any] | None:
        info = self._docs.get(document_id)
        return dict(info, chunk_count=len(self._by_doc.get(document_id, []))) if info else None

    async def list_documents(self, source_name: str | None = None) -> list[dict[str, Any]]:
        return [
            dict(d, chunk_count=len(self._by_doc.get(i, [])))
            for i, d in self._docs.items()
            if source_name is None or d.get("source_name") == source_name
        ]

    def count(self) -> int:
        return len(self._chunks)

    async def health(self) -> HealthStatus:
        return HealthStatus(ok=True, detail=f"{len(self._docs)} documents, {len(self._chunks)} chunks")


def _split_section(section: str | None) -> list[str]:
    return section.split(" > ") if section else []


class PgVectorIndex(StageMixin, IndexConnector):
    """PostgreSQL with the ``pgvector`` extension, in the layout of the Enterprise RAG service: the shared
    tables ``collections``, ``sources``, ``documents`` and ``chunks`` (``atliq.rag.engine.schema``), HNSW cosine
    vector search, a generated ``tsvector`` column for keyword search and ``jsonb`` metadata filters.

    ``collection`` is the collection *name*. The index attaches to the ``collections`` row of that name (the
    Enterprise RAG service creates it with its settings) or creates one. The schema is created on first use
    when it does not exist yet (``create_schema=False`` never runs DDL).

    The DSN is a secret: pass ``dsn=...`` or set ``ATLIQ_RAG_DSN`` (falling back to ``DATABASE_URL``).

    The shared tables hold 384-dimensional vectors (the fixed dimension: ``BAAI/bge-small-en-v1.5``). An
    embedder with another dimension needs tables of its own: pass ``table_prefix="d1536_"`` and ``dimensions=``
    (or let the pipeline bind the embedder's); the layout is the same under the prefixed names.
    """

    name = "pgvector"
    version = "1.0.0"
    capabilities = {"filters": sorted(flt.ALL_OPS), "persistent": True}
    #: the index creates document and chunk ids (``doc_<ulid>``, ``chk_<ulid>``); ingestion leaves them out
    assigns_ids = True

    class Config(ConnectorConfig):
        dsn: SecretStr | None = None
        collection: str = "default"
        dimensions: int | None = None
        pool_size: int = Field(default=4, ge=1, le=64)
        text_search_config: str = "english"
        hnsw: bool = True
        table_prefix: str | None = None
        create_schema: bool = True
        embedding_model: str | None = None
        chunk_max_tokens: int | None = None
        chunk_overlap_tokens: int | None = None

    def __init__(
        self,
        dsn: str | SecretStr | None = None,
        collection: str = "default",
        dimensions: int | None = None,
        pool_size: int = 4,
        text_search_config: str = "english",
        hnsw: bool = True,
        table_prefix: str | None = None,
        create_schema: bool = True,
        *,
        embedding_model: str | None = None,
        chunk_max_tokens: int | None = None,
        chunk_overlap_tokens: int | None = None,
        pool: Any = None,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        cfg = self._make_config(
            config,
            dsn=dsn,
            collection=collection,
            dimensions=dimensions,
            pool_size=pool_size,
            text_search_config=text_search_config,
            hnsw=hnsw,
            table_prefix=table_prefix,
            create_schema=create_schema,
            embedding_model=embedding_model,
            chunk_max_tokens=chunk_max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )
        super().__init__(cfg)
        schema.validate_collection_name(cfg.collection)
        self.collection: str = cfg.collection
        self.dimensions: int | None = cfg.dimensions
        self.text_search_config: str = cfg.text_search_config
        self.hnsw: bool = cfg.hnsw
        self.create_schema: bool = cfg.create_schema
        self.embedding_model: str | None = cfg.embedding_model
        self.chunk_max_tokens: int | None = cfg.chunk_max_tokens
        self.chunk_overlap_tokens: int | None = cfg.chunk_overlap_tokens
        #: the ``collections.id`` this index is attached to (known after first use)
        self.collection_id: str | None = None
        self._dsn: SecretStr | None = cfg.dsn
        self._pool_size: int = cfg.pool_size
        self._pool: Any = pool
        self._pool_loop: asyncio.AbstractEventLoop | None = None
        self._owns_pool = pool is None
        self.tables = schema.table_names(cfg.table_prefix)
        self._ready = False
        self._ready_lock: asyncio.Lock | None = None
        self._iterative_scan = False

    # -- lifecycle -------------------------------------------------------------------------------

    def bind_embedder(self, embedder: Any) -> None:
        dims = getattr(embedder, "dimensions", 0)
        if dims and not self.dimensions:
            self.dimensions = int(dims)
        if not self.embedding_model:
            self.embedding_model = getattr(embedder, "model_name", None) or getattr(embedder, "name", None)

    def bind_chunker(self, chunker: Any) -> None:
        """Record the chunker's sizes on a new ``collections`` row."""
        if self.chunk_max_tokens is None and isinstance(getattr(chunker, "max_tokens", None), int):
            self.chunk_max_tokens = chunker.max_tokens
        if self.chunk_overlap_tokens is None and isinstance(getattr(chunker, "overlap", None), int):
            self.chunk_overlap_tokens = chunker.overlap

    def _resolve_dsn(self) -> str:
        if self._dsn is not None:
            return self._dsn.get_secret_value()
        for var in ("ATLIQ_RAG_DSN", "DATABASE_URL"):
            if os.environ.get(var):
                return os.environ[var]
        raise ConnectorError("PgVectorIndex needs a DSN: pass dsn=... or set ATLIQ_RAG_DSN (or DATABASE_URL)")

    async def setup(self) -> None:
        if self._pool is not None:
            return
        try:
            from psycopg.rows import dict_row
            from psycopg_pool import AsyncConnectionPool
        except ImportError as exc:  # pragma: no cover - extra not installed
            raise ConnectorError("PgVectorIndex needs psycopg: pip install 'atliq-sdk[rag]'") from exc
        pool = AsyncConnectionPool(
            self._resolve_dsn(), min_size=1, max_size=self._pool_size, kwargs={"row_factory": dict_row}, open=False
        )
        try:
            await pool.open(wait=True, timeout=15)
        except Exception as exc:
            raise ConnectorError(f"cannot connect to PostgreSQL: {type(exc).__name__}", retryable=True) from exc
        self._pool = pool
        self._pool_loop = asyncio.get_running_loop()

    async def close(self) -> None:
        if self._pool is not None and self._owns_pool:
            if self._pool_loop is None or self._pool_loop is asyncio.get_running_loop():
                await self._pool.close()
            # else the pool belongs to an event loop that is gone (a sync wrapper's ``asyncio.run`` ended): its
            # workers ended with that loop and cannot be awaited from this one, so the reference is just dropped
            self._pool = None
            self._pool_loop = None
        self._ready = False

    async def _pool_here(self) -> None:
        """A pool usable on the running event loop. psycopg's async pool is bound to the loop that opened it, so
        a pool left over from another loop (sync wrappers run each call in a fresh ``asyncio.run``) is replaced."""
        loop = asyncio.get_running_loop()
        if self._owns_pool and self._pool is not None and self._pool_loop is not None and self._pool_loop is not loop:
            self._pool = None
            self._pool_loop = None
            self._setup_done = False  # the connector base skips ``setup`` once it has run: let it open a new pool
            self._ready_lock = None  # locks belong to a loop too; the schema and collection stay attached (``_ready``)
        if self._pool is None:
            await self.setup()

    @contextlib.asynccontextmanager
    async def _connection(self) -> AsyncIterator[Any]:
        await self._pool_here()
        async with self._pool.connection() as conn:
            yield conn

    async def health(self) -> HealthStatus:
        try:
            async with self._connection() as conn:
                await conn.execute("SELECT 1")
        except Exception as exc:
            return HealthStatus(ok=False, detail=type(exc).__name__)
        return HealthStatus(ok=True)

    def _resolve_dimensions(self, hint: int | None) -> int:
        dims = self.dimensions or hint
        if not self.tables.prefix:
            if dims is not None and dims != schema.DEFAULT_DIMENSIONS:
                raise ConfigurationError(
                    f"the shared tables hold {schema.DEFAULT_DIMENSIONS}-dimensional vectors but the embedder produces "
                    f"{dims}: pass table_prefix='d{dims}_' to PgVectorIndex to use tables of their own",
                    "EMBEDDING_DIMENSION_MISMATCH",
                )
            return schema.DEFAULT_DIMENSIONS
        if dims is None:
            raise ConnectorError("embedding dimensions are unknown: pass dimensions= or ingest first")
        return dims

    async def _schema_exists(self, conn: Any) -> bool:
        t = self.tables
        cur = await conn.execute(
            "SELECT bool_and(to_regclass(name) IS NOT NULL) AS ok FROM unnest(%s::text[]) AS name",
            [[t.collections, t.sources, t.documents, t.chunks]],
        )
        row = await cur.fetchone()
        return bool(row and row.get("ok"))

    async def _ensure(self, dimensions: int | None = None) -> None:
        """Create the schema if it is missing, attach to the collection row (idempotent, once per process)."""
        if self._ready:
            return
        if self._ready_lock is None:
            self._ready_lock = asyncio.Lock()
        async with self._ready_lock:
            if self._ready:
                return
            dims = self._resolve_dimensions(dimensions)
            t = self.tables
            async with self._connection() as conn:  # noqa: SIM117
                async with conn.transaction():
                    await conn.execute("SELECT pg_advisory_xact_lock(%s)", [schema.SCHEMA_LOCK_KEY])
                    if self.create_schema and not await self._schema_exists(conn):
                        for stmt in schema.ddl(t.prefix, dims, self.text_search_config, self.hnsw):
                            try:
                                await conn.execute(stmt)
                            except Exception as exc:
                                if "EXTENSION" in stmt:
                                    raise ConnectorError(
                                        "cannot enable the pgvector extension (CREATE EXTENSION vector failed): "
                                        "use a PostgreSQL with pgvector installed and a role allowed to create it"
                                    ) from exc
                                raise
                    await conn.execute(
                        f"INSERT INTO {t.collections} (id, name, embedding_model, embedding_dim, chunk_max_tokens, "
                        f"chunk_overlap_tokens) VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (name) DO NOTHING",
                        [
                            new_id("col"),
                            self.collection,
                            self.embedding_model or "unknown",
                            dims,
                            self.chunk_max_tokens or DEFAULT_CHUNK_MAX_TOKENS,
                            self.chunk_overlap_tokens if self.chunk_overlap_tokens is not None else DEFAULT_CHUNK_OVERLAP_TOKENS,
                        ],
                    )
                    cur = await conn.execute(
                        f"SELECT id, embedding_dim FROM {t.collections} WHERE name = %s", [self.collection]
                    )
                    row = await cur.fetchone()
                    if row is None:
                        raise ConnectorError(f"collection '{self.collection}' could not be created")
                    stored_dims = int(row["embedding_dim"])
                    if stored_dims != dims:
                        raise ConnectorError(
                            f"collection '{self.collection}' stores {stored_dims}-dimensional vectors but the embedder "
                            f"produces {dims}; use another collection or re-ingest into a new one"
                        )
                    self.collection_id = str(row["id"])
                    self._iterative_scan = await self._probe_iterative_scan(conn)
            self.dimensions = dims
            self._ready = True

    @staticmethod
    async def _probe_iterative_scan(conn: Any) -> bool:
        """Whether this pgvector has ``hnsw.iterative_scan`` (0.8 and later), which lets filtered queries
        still return ``n`` rows. Any failure means "no": a query must never fail because of it."""
        try:
            async with conn.transaction():
                await conn.execute("SELECT '[1]'::vector")  # loads the library, which defines the setting
                cur = await conn.execute("SELECT 1 AS ok FROM pg_settings WHERE name = 'hnsw.iterative_scan'")
                return await cur.fetchone() is not None
        except Exception:
            return False

    # -- writes ------------------------------------------------------------------------------------

    async def store(
        self,
        document: Document,
        chunks: list[Chunk],
        embeddings: list[list[float]],
        *,
        page_count: int | None = None,
        source_name: str | None = None,
    ) -> StoredDocument:
        """Write a document and its chunks in one transaction. A document that already has this id or
        ``external_id`` in the collection is replaced in place (same id, old chunks deleted). Metadata is
        stored as strings and lists of strings; ``InvalidMetadata`` (a ``ValueError``) for other types."""
        if len(chunks) != len(embeddings):
            raise ValueError("upsert needs one embedding per chunk")
        doc_meta = normalize_metadata(document.metadata)
        chunk_meta = [normalize_metadata(c.metadata) for c in chunks]
        await self.ensure_setup()
        await self._ensure(len(embeddings[0]) if embeddings else None)
        t, cid = self.tables, self.collection_id
        explicit_id = (chunks[0].document_id if chunks else None) or document.id
        title = document.title or document.filename or document.external_id or "Untitled"
        async with self._connection() as conn:  # noqa: SIM117
            async with conn.transaction():
                cur = await conn.execute(
                    f"SELECT id, external_id FROM {t.documents} WHERE collection_id = %s AND (id = %s OR external_id = %s) "
                    f"FOR UPDATE",
                    [cid, explicit_id, document.external_id],
                )
                found = list(await cur.fetchall())
                existing = next((r for r in found if explicit_id and r["id"] == explicit_id), None) or (found[0] if found else None)
                doc_id = str(existing["id"]) if existing else (explicit_id or new_id("doc"))
                await conn.execute(
                    f"INSERT INTO {t.documents} (id, collection_id, source_id, external_id, title, content_type, content_hash, "
                    f"bytes, page_count, metadata, status, error) "
                    f"VALUES (%s, %s, (SELECT id FROM {t.sources} WHERE collection_id = %s AND name = %s), %s, %s, %s, %s, %s, "
                    f"%s, %s::jsonb, 'ready', NULL) "
                    f"ON CONFLICT (id) DO UPDATE SET source_id = COALESCE(EXCLUDED.source_id, {t.documents}.source_id), "
                    f"external_id = EXCLUDED.external_id, title = EXCLUDED.title, content_type = EXCLUDED.content_type, "
                    f"content_hash = EXCLUDED.content_hash, bytes = EXCLUDED.bytes, page_count = EXCLUDED.page_count, "
                    f"metadata = EXCLUDED.metadata, status = 'ready', error = NULL, updated_at = now()",
                    [
                        doc_id,
                        cid,
                        cid,
                        source_name,
                        document.external_id,
                        title,
                        document.content_type,
                        content_hash(document),
                        len(content_bytes(document.content)),
                        page_count,
                        json.dumps(doc_meta),
                    ],
                )
                await conn.execute(f"DELETE FROM {t.chunks} WHERE document_id = %s", [doc_id])
                ids = [chunk.id or new_id("chk") for chunk in chunks]
                rows = [
                    [
                        chunk_id,
                        cid,
                        doc_id,
                        chunk.index,
                        chunk.text,
                        chunk.token_count if chunk.token_count is not None else count_tokens(chunk.text),
                        chunk.page,
                        " > ".join(chunk.heading_path) or None,
                        json.dumps(meta),
                        sql.vector_literal(emb),
                    ]
                    for chunk_id, chunk, meta, emb in zip(ids, chunks, chunk_meta, embeddings, strict=True)
                ]
                if rows:
                    async with conn.cursor() as cur2:
                        await cur2.executemany(
                            f"INSERT INTO {t.chunks} (id, collection_id, document_id, ord, text, token_count, page, section, "
                            f"metadata, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::vector)",
                            rows,
                        )
        return StoredDocument(doc_id, ids, existing is not None)

    async def upsert(self, document: Document, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        await self.store(document, chunks, embeddings)

    async def delete(self, document_id: str) -> None:
        await self._ensure()
        async with self._connection() as conn:
            await conn.execute(
                f"DELETE FROM {self.tables.documents} WHERE collection_id = %s AND id = %s", [self.collection_id, document_id]
            )

    async def register_source(self, name: str, type: str = "custom", config: dict[str, Any] | None = None) -> str:
        """The id of the ``sources`` row called ``name`` in this collection (created if needed), so that the
        documents ingested from it can be listed for ``delete_missing``."""
        await self.ensure_setup()
        await self._ensure()
        t = self.tables
        async with self._connection() as conn:  # noqa: SIM117
            async with conn.transaction():
                await conn.execute(
                    f"INSERT INTO {t.sources} (id, collection_id, type, name, config) VALUES (%s, %s, %s, %s, %s::jsonb) "
                    f"ON CONFLICT (collection_id, name) DO NOTHING",
                    [new_id("src"), self.collection_id, type, name, json.dumps(config or {})],
                )
                cur = await conn.execute(
                    f"SELECT id FROM {t.sources} WHERE collection_id = %s AND name = %s", [self.collection_id, name]
                )
                row = await cur.fetchone()
        return str(row["id"]) if row else name

    # -- reads -------------------------------------------------------------------------------------

    @staticmethod
    def _hit(row: dict[str, Any]) -> Hit:
        page = row.get("page")
        return Hit(
            chunk_id=row["chunk_id"],
            document_id=row["document_id"],
            text=row["text"],
            score=float(row.get("score") or 0.0),
            document_title=row.get("document_title"),
            source=row.get("source"),
            page=page,
            heading_path=_split_section(row.get("section")),
            metadata=dict(row.get("metadata") or {}),
            citation=make_citation(row["document_id"], page),
        )

    async def _fetch(self, query: sql.Query, *, ann: bool = False) -> list[dict[str, Any]]:
        async with self._connection() as conn:
            if ann and self._iterative_scan:
                async with conn.transaction():
                    await conn.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                    cur = await conn.execute(query.sql, query.params)
                    return list(await cur.fetchall())
            cur = await conn.execute(query.sql, query.params)
            return list(await cur.fetchall())

    async def vector_search(self, embedding: list[float], top_k: int, filters: dict[str, Any] | None = None) -> list[Hit]:
        await self._ensure(len(embedding))
        try:
            q = sql.vector_search_sql(self.tables, self.collection_id or "", embedding, top_k, filters)
        except flt.FilterError as exc:
            raise _filter_error(exc) from exc
        return [self._hit(r) for r in await self._fetch(q, ann=True)]

    async def keyword_search(self, query: str, top_k: int, filters: dict[str, Any] | None = None) -> list[Hit]:
        await self._ensure()
        try:
            q = sql.keyword_search_sql(
                self.tables, self.collection_id or "", query, top_k, filters, self.text_search_config
            )
        except flt.FilterError as exc:
            raise _filter_error(exc) from exc
        return [self._hit(r) for r in await self._fetch(q)]

    async def get(self, chunk_id: str) -> Hit | None:
        await self._ensure()
        rows = await self._fetch(sql.get_hit_sql(self.tables, self.collection_id or "", chunk_id))
        return self._hit(rows[0]) if rows else None

    # -- extras used by the pipeline ---------------------------------------------------------------

    _DOC_COLUMNS = (
        "d.id, d.external_id, d.title, d.external_id AS source, d.content_type, d.content_hash, d.bytes, d.page_count, "
        "d.metadata, d.status, d.error, "
        "(SELECT count(*) FROM {chunks} c WHERE c.document_id = d.id) AS chunk_count"
    )

    async def find_document(
        self, *, doc_id: str | None = None, external_id: str | None = None, content_hash: str | None = None
    ) -> dict[str, Any] | None:
        """The stored document with this content hash (a duplicate), else the one with this id or
        ``external_id`` (to be replaced in place)."""
        await self.ensure_setup()
        await self._ensure()
        t = self.tables
        rows = await self._fetch(
            sql.Query(
                f"SELECT {self._DOC_COLUMNS.format(chunks=t.chunks)} FROM {t.documents} d "
                f"WHERE d.collection_id = %s AND (d.content_hash = %s OR d.id = %s OR d.external_id = %s)",
                [self.collection_id, content_hash, doc_id, external_id],
            )
        )
        return _pick_existing([dict(r) for r in rows], doc_id, external_id, content_hash)

    async def document_info(self, document_id: str) -> dict[str, Any] | None:
        await self.ensure_setup()
        await self._ensure()
        t = self.tables
        rows = await self._fetch(
            sql.Query(
                f"SELECT {self._DOC_COLUMNS.format(chunks=t.chunks)} FROM {t.documents} d "
                f"WHERE d.collection_id = %s AND d.id = %s",
                [self.collection_id, document_id],
            )
        )
        return dict(rows[0]) if rows else None

    async def list_documents(self, source_name: str | None = None) -> list[dict[str, Any]]:
        await self.ensure_setup()
        await self._ensure()
        t = self.tables
        where, params = "d.collection_id = %s", [self.collection_id]
        if source_name is not None:
            where += f" AND d.source_id = (SELECT id FROM {t.sources} WHERE collection_id = %s AND name = %s)"
            params += [self.collection_id, source_name]
        rows = await self._fetch(
            sql.Query(
                f"SELECT {self._DOC_COLUMNS.format(chunks=t.chunks)} FROM {t.documents} d WHERE {where} ORDER BY d.id", params
            )
        )
        return [dict(r) for r in rows]
