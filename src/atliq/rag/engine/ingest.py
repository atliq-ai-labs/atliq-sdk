"""Ingestion: parse, chunk, enrich, embed and store one document.

Duplicates are detected by content hash: a document whose bytes are already in the collection is reported as a
duplicate and nothing is re-indexed. A changed version of a document that has the same ``id`` or ``external_id``
replaces the old one in place: same document id, old chunks deleted, new chunks created. Indexes that cannot
look documents up (a third-party index without ``find_document``) fall back to a hash comparison on the
derived document id.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from atliq.errors import ConnectorError
from atliq.rag.engine.metadata import system_metadata
from atliq.rag.hooks import PipelineHooks, run_post_chunk, run_post_parse, run_pre_ingest
from atliq.rag.protocols import Block, Chunk, Document
from atliq.rag.stages.enrichers import apply_enrichers
from atliq.rag.util import chunk_id_for, content_bytes, content_hash, count_tokens, document_id_for, new_id

__all__ = ["EMBED_BATCH", "IngestOutcome", "embedding_text", "ingest_document"]

#: passages are embedded in batches of 32
EMBED_BATCH = 32


@dataclass
class IngestOutcome:
    document_id: str | None
    chunks: int = 0
    duplicate: bool = False
    skipped: bool = False
    reason: str | None = None
    replaced: bool = False


def embedding_text(chunk: Chunk) -> str:
    """The text embedded for a chunk: its heading path (``Section > Subsection``) followed by the chunk text."""
    return (" > ".join(chunk.heading_path) + "\n" if chunk.heading_path else "") + chunk.text


def _title_for(document: Document, blocks: Sequence[Block]) -> str | None:
    """The document's title: the explicit one, an HTML ``<title>``, the first level 1 heading, the file name."""
    if document.title:
        return document.title
    for block in blocks:
        if block.type == "heading" and block.metadata.get("role") == "title":
            return block.text
    for block in blocks:
        if block.type == "heading" and (block.level or 1) == 1:
            return block.text
    return document.filename


async def ingest_document(
    document: Document,
    *,
    parser: Any,
    chunker: Any,
    enrichers: Sequence[Any],
    embedder: Any,
    index: Any,
    hooks: PipelineHooks,
    chunk_settings: dict[str, Any] | None = None,
    force: bool = False,
    source_name: str | None = None,
) -> IngestOutcome:
    doc = await run_pre_ingest(hooks, document)
    if doc is None:
        return IngestOutcome(None, skipped=True, reason="skipped by a pre_ingest hook")
    digest = content_hash(doc)
    assigns_ids = bool(getattr(index, "assigns_ids", False))

    existing: dict[str, Any] | None = None
    finder = getattr(index, "find_document", None)
    if finder is not None:
        existing = await finder(doc_id=doc.id, external_id=doc.external_id, content_hash=digest)
        doc_id = str(existing["id"]) if existing else (doc.id or (new_id("doc") if assigns_ids else document_id_for(doc)))
        if existing and not force and existing.get("content_hash") == digest and existing.get("status") in (None, "ready"):
            return IngestOutcome(doc_id, chunks=int(existing.get("chunk_count") or 0), duplicate=True)
    else:
        doc_id = document_id_for(doc)
        info_fn = getattr(index, "document_info", None)
        if info_fn is not None:
            existing = await info_fn(doc_id)
            if existing is not None and not force and existing.get("content_hash") == digest:
                return IngestOutcome(doc_id, chunks=int(existing.get("chunk_count") or 0), duplicate=True)

    blocks: list[Block] = await asyncio.to_thread(
        parser.parse, content_bytes(doc.content), doc.content_type, doc.filename or doc.source or "document"
    )
    blocks = await run_post_parse(hooks, doc, blocks)
    if not blocks:
        return IngestOutcome(doc_id, skipped=True, reason="no text could be extracted")
    title = _title_for(doc, blocks)
    doc = doc.model_copy(update={"id": doc_id, "title": title})

    chunks = await asyncio.to_thread(chunker.chunk, blocks, chunk_settings)
    chunks = await run_post_chunk(hooks, doc, chunks)
    if not chunks:
        return IngestOutcome(doc_id, skipped=True, reason="no chunks produced")

    system = system_metadata(doc_id, title, doc.external_id, doc.content_type)
    prepared: list[Chunk] = []
    for i, chunk in enumerate(chunks):
        extra = await apply_enrichers(enrichers, doc, chunk)
        prepared.append(
            chunk.model_copy(
                update={
                    "index": i,
                    # an index that assigns ids (doc_<ulid>, chk_<ulid>) does it when it stores the chunk
                    "id": None if assigns_ids else chunk_id_for(doc_id, i, chunk.text),
                    "document_id": doc_id,
                    "token_count": chunk.token_count if chunk.token_count is not None else count_tokens(chunk.text),
                    # system keys come last: callers cannot override them
                    "metadata": {**doc.metadata, **extra, **chunk.metadata, **system},
                }
            )
        )

    embeddings: list[list[float]] = []
    texts = [embedding_text(c) for c in prepared]
    for start in range(0, len(texts), EMBED_BATCH):
        embeddings.extend(await embedder.embed_passages(texts[start : start + EMBED_BATCH]))
    if len(embeddings) != len(prepared):
        raise ConnectorError(f"embedder returned {len(embeddings)} vectors for {len(prepared)} chunks")

    page_count = max((b.page for b in blocks if b.page), default=None)
    store = getattr(index, "store", None)
    if store is not None:
        stored = await store(doc, prepared, embeddings, page_count=page_count, source_name=source_name)
        doc_id = stored.id
    else:
        await index.upsert(doc, prepared, embeddings)
    return IngestOutcome(doc_id, chunks=len(prepared), replaced=existing is not None)

