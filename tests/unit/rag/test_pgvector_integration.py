"""PgVectorIndex end to end on a PostgreSQL with pgvector. Marked ``integration``; it skips unless
``ATLIQ_TEST_PGVECTOR_DSN`` (or ``ATLIQ_TEST_PG_DSN``) points at a database where ``CREATE EXTENSION vector``
works, or a ``pgvector/pgvector:pg16`` image is already present locally (nothing is pulled)."""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from atliq.errors import ConfigurationError
from atliq.rag import HashEmbedder, HybridRetriever, PgVectorIndex, Pipeline, StructureChunker

from .test_pgvector import _container


@pytest.fixture
def event_loop_policy() -> Any:
    """psycopg's async API cannot run on the Windows proactor loop: use the selector loop there."""
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.DefaultEventLoopPolicy()


@pytest.fixture(scope="module")
def pgvector_dsn() -> Iterator[str]:
    explicit = os.environ.get("ATLIQ_TEST_PGVECTOR_DSN") or os.environ.get("ATLIQ_TEST_PG_DSN")
    if explicit:
        yield explicit
        return
    container = _container("pgvector/pgvector:pg16")
    try:
        container.start()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"cannot start pgvector: {exc}")
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.mark.integration
async def test_pgvector_index_end_to_end(pgvector_dsn: str) -> None:
    import psycopg

    try:
        with psycopg.connect(pgvector_dsn, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except Exception:
        pytest.skip("the pgvector extension is not available in this PostgreSQL")

    def pipeline() -> Pipeline:
        return Pipeline(
            "it_collection",
            embedder=HashEmbedder(dimensions=384),  # the shared tables are 384-dimensional
            index=PgVectorIndex(dsn=pgvector_dsn, collection="it_collection"),
            chunker=StructureChunker(max_tokens=60, overlap=5),
            retriever=HybridRetriever(top_k=3),
        )

    async with pipeline() as p:
        docs = {
            "refunds": "# Refunds\n\nAnnual plans can be refunded within thirty days of purchase.",
            "shipping": "# Shipping\n\nOrders ship within two business days by courier.",
        }
        ids: dict[str, str] = {}
        for name, content in docs.items():
            report = await p.ingest(content.encode(), filename=f"{name}.md", external_id=name, metadata={"team": name, "allowed_roles": [name, "public"]})
            assert report.documents == 1
            ids[name] = report.document_ids[0]
        assert all(i.startswith("doc_") for i in ids.values())
        again = await p.ingest(docs["refunds"].encode(), filename="other-name.md", external_id="other", metadata={"team": "refunds"})
        assert again.duplicates == 1 and again.document_ids == [ids["refunds"]]  # same bytes under another name: a duplicate
        for mode in ("hybrid", "vector", "keyword"):
            res = await p.query("annual refund thirty days", mode=mode)
            assert res.hits and res.hits[0].document_id == ids["refunds"], mode
            assert res.hits[0].metadata["source"] == "refunds" and res.hits[0].metadata["doc_id"] == ids["refunds"]
        top = (await p.query("annual refund thirty days", mode="hybrid")).hits[0]
        assert top.ranks.keys() <= {"vector", "keyword"} and top.citation == ids["refunds"] and top.heading_path == ["Refunds"]
        assert not (await p.query("refund", filters={"team": "shipping"}, mode="keyword")).hits
        assert (await p.query("courier", filters={"allowed_roles": {"any_of": ["shipping", "x"]}})).hits[0].document_id == ids["shipping"]
        assert (await p.query("courier", filters={"allowed_roles": "public"})).hits  # a string matches a list-valued field
        replaced = await p.ingest(b"# Refunds\n\nNo refunds anymore.", filename="refunds.md", external_id="refunds", metadata={"team": "refunds"})
        assert replaced.document_ids == [ids["refunds"]]  # replaced in place: same document id
        assert not (await p.query("thirty days", mode="keyword")).hits
        info = await p.index.document_info(ids["shipping"])
        assert info and info["chunk_count"] == 1 and info["status"] == "ready"
        await p.delete(ids["shipping"])
        assert not (await p.query("courier", mode="keyword")).hits
    async with pipeline() as again_pipeline:  # a new process-like instance finds the existing schema
        assert (await again_pipeline.query("refunds")).hits
    wrong = Pipeline(
        "it_collection", embedder=HashEmbedder(dimensions=32), index=PgVectorIndex(dsn=pgvector_dsn, collection="it_collection")
    )
    with pytest.raises(ConfigurationError, match="table_prefix"):
        async with wrong:
            await wrong.query("x")


@pytest.mark.integration
def test_the_index_works_from_separate_event_loops(pgvector_dsn: str) -> None:
    """A sync wrapper runs every call in its own ``asyncio.run``; psycopg's pool belongs to the loop that opened it, so
    the index must open a fresh one instead of reusing workers from a loop that has ended (and must not hang on close)."""
    import uuid

    import psycopg

    prefix = f"l{uuid.uuid4().hex[:6]}_"

    def run(coro: Any) -> Any:  # like asyncio.run, with a selector loop on every platform and Python version
        loop = asyncio.SelectorEventLoop()
        try:
            return loop.run_until_complete(coro)
        finally:
            leftovers = asyncio.all_tasks(loop)
            for task in leftovers:
                task.cancel()
            if leftovers:
                loop.run_until_complete(asyncio.gather(*leftovers, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    p = Pipeline(
        "loops", embedder=HashEmbedder(dimensions=16),
        index=PgVectorIndex(dsn=pgvector_dsn, collection="loops", table_prefix=prefix, dimensions=16),
        chunker=StructureChunker(max_tokens=60, overlap=5), retriever=HybridRetriever(top_k=2),
    )
    try:
        report = run(p.ingest(b"# Refunds\n\nAnnual plans can be refunded within thirty days.", filename="r.md", external_id="r"))
        assert report.documents == 1
        assert run(p.query("annual refund")).hits  # a second loop
        assert run(p.query("annual refund", filters={"source": "r"})).hits  # a third
        run(p.close())  # and a fourth closes it without waiting on workers of a finished loop
        assert run(p.query("annual refund")).hits  # still usable after close: it reconnects
    finally:
        run(p.close())
        with psycopg.connect(pgvector_dsn, autocommit=True) as conn:
            conn.execute(f"DROP TABLE IF EXISTS {prefix}chunks, {prefix}documents, {prefix}sources, {prefix}collections CASCADE")
