"""PgVectorIndex and the shared schema: statements and behaviour against a
recording fake pool (always run), and real-PostgreSQL tests (marked ``integration``; they need Docker and a local
``postgres:16`` image). The end-to-end test that needs pgvector is in ``test_pgvector_integration.py``. No image
is pulled by these tests."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest

from atliq.errors import ConfigurationError, ConnectorError
from atliq.rag import Chunk, Document, HashEmbedder, PgVectorIndex, StructureChunker
from atliq.rag.engine import InvalidMetadata, schema, sql
from atliq.rag.stages.indexes import StoredDocument

from .filter_cases import FILTERS, ROWS

# --------------------------------------------------------------------------- fakes


class FakeCursor:
    def __init__(self, rows: list[dict[str, Any]], log: list[Any]) -> None:
        self.rows, self.log = rows, log

    async def fetchone(self) -> dict[str, Any] | None:
        return self.rows[0] if self.rows else None

    async def fetchall(self) -> list[dict[str, Any]]:
        return list(self.rows)

    async def executemany(self, statement: str, rows: list[list[Any]]) -> None:
        self.log.append(("executemany", statement, rows))


class FakeConn:
    def __init__(self, log: list[Any], responder: Callable[[str, Any], list[dict[str, Any]]]) -> None:
        self.log, self.responder = log, responder

    async def execute(self, statement: str, params: Any = None) -> FakeCursor:
        self.log.append((statement, params))
        return FakeCursor(self.responder(statement, params), self.log)

    @asynccontextmanager
    async def transaction(self) -> Any:
        self.log.append("BEGIN")
        yield
        self.log.append("COMMIT")

    @asynccontextmanager
    async def cursor(self) -> Any:
        yield FakeCursor([], self.log)


class FakePool:
    def __init__(self, responder: Callable[[str, Any], list[dict[str, Any]]] | None = None) -> None:
        self.log: list[Any] = []
        self.responder = responder or (lambda s, p: [])

    @asynccontextmanager
    async def connection(self) -> Any:
        yield FakeConn(self.log, self.responder)

    def statements(self) -> list[str]:
        return [e[0] for e in self.log if isinstance(e, tuple) and e[0] != "executemany"]

    def find(self, needle: str) -> list[tuple[str, Any]]:
        return [e for e in self.log if isinstance(e, tuple) and e[0] != "executemany" and needle in e[0]]


def responder(
    *,
    exists: bool = False,
    dims: int | None = None,
    iterative: bool = False,
    hits: list[dict[str, Any]] | None = None,
    documents: list[dict[str, Any]] | None = None,
    locked: list[dict[str, Any]] | None = None,
) -> Callable[[str, Any], list[dict[str, Any]]]:
    inserted: dict[str, int] = {}

    def answer(statement: str, params: Any) -> list[dict[str, Any]]:
        if "bool_and(to_regclass" in statement:
            return [{"ok": exists}]
        if statement.startswith("INSERT INTO") and "collections (" in statement:
            inserted["dims"] = params[3]
        if "embedding_dim FROM" in statement:
            return [{"id": "col_1", "embedding_dim": dims if dims is not None else inserted.get("dims", 384)}]
        if "pg_settings" in statement:
            return [{"ok": 1}] if iterative else []
        if "FOR UPDATE" in statement:
            return locked or []
        if "sources WHERE collection_id = %s AND name = %s" in statement and statement.startswith("SELECT id"):
            return [{"id": "src_1"}]
        if "AS chunk_id" in statement:
            return hits or []
        if "AS chunk_count" in statement:
            return documents or []
        return []

    return answer


def index(pool: FakePool, **kw: Any) -> PgVectorIndex:
    """An index on small prefixed tables (the shared tables are 384-dimensional)."""
    return PgVectorIndex(collection="handbook", pool=pool, table_prefix="t_", dimensions=2, **kw)


def doc(**kw: Any) -> Document:
    return Document(content=b"hello", filename="a.md", external_id="a.md", content_type="text/markdown", **kw)


def chunks(n: int = 2, **kw: Any) -> list[Chunk]:
    return [
        Chunk(index=i, text=f"chunk {i}", heading_path=["H", "S"], page=i + 1, token_count=2, **kw) for i in range(n)
    ]


HIT_ROW = {
    "chunk_id": "chk_1", "document_id": "doc_1", "text": "t", "ord": 0, "page": 3, "section": "H > S",
    "metadata": {"team": "hr"}, "document_title": "Doc", "source": "a.md", "content_type": "text/markdown", "score": 0.75,
}

# --------------------------------------------------------------------------- the schema


def test_ddl_is_the_prd_section_5_schema() -> None:
    stmts = schema.ddl()
    assert stmts[0] == "CREATE EXTENSION IF NOT EXISTS vector"
    assert [s.split("(")[0].strip() for s in stmts[1:5]] == [
        "CREATE TABLE IF NOT EXISTS collections",
        "CREATE TABLE IF NOT EXISTS sources",
        "CREATE TABLE IF NOT EXISTS documents",
        "CREATE TABLE IF NOT EXISTS chunks",
    ]
    text = "\n".join(stmts)
    for needle in (
        "embedding     vector(384) NOT NULL",
        "tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(section,'') || ' ' || text)) STORED",
        "UNIQUE (collection_id, content_hash)",
        "UNIQUE (collection_id, external_id)",
        "UNIQUE (collection_id, name)",
        "name                 text NOT NULL UNIQUE",
        "chunk_max_tokens     int  NOT NULL DEFAULT 480",
        "chunk_overlap_tokens int  NOT NULL DEFAULT 64",
        "collection_id text NOT NULL REFERENCES collections ON DELETE CASCADE",
        "document_id   text NOT NULL REFERENCES documents ON DELETE CASCADE",
        "source_id     text REFERENCES sources ON DELETE SET NULL",
        "CREATE INDEX IF NOT EXISTS ix_chunks_collection ON chunks (collection_id)",
        "CREATE INDEX IF NOT EXISTS ix_chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops)",
        "CREATE INDEX IF NOT EXISTS ix_chunks_tsv ON chunks USING gin (tsv)",
        "CREATE INDEX IF NOT EXISTS ix_chunks_metadata ON chunks USING gin (metadata)",
    ):
        assert needle in text, needle
    # the service owns these two; the engine never creates them. gin(metadata) is the default jsonb_ops class
    assert "ingest_jobs" not in text and "query_log" not in text and "jsonb_path_ops" not in text
    assert all("IF NOT EXISTS" in s for s in stmts)  # idempotent: coexists with the service's migration


def test_ddl_with_a_table_prefix_has_the_same_layout_under_other_names() -> None:
    text = "\n".join(schema.ddl("d8_", 8))
    for needle in (
        "CREATE TABLE IF NOT EXISTS d8_chunks",
        "vector(8)",
        "REFERENCES d8_collections",
        "REFERENCES d8_documents",
        "CREATE INDEX IF NOT EXISTS d8_ix_chunks_embedding ON d8_chunks USING hnsw",
    ):
        assert needle in text, needle
    assert "CREATE TABLE IF NOT EXISTS chunks" not in text
    assert not any("hnsw" in s for s in schema.ddl(hnsw=False))
    assert schema.migrations()[0][0] == 1 and schema.migrations()[0][1] == schema.ddl()


def test_schema_validation() -> None:
    for call in (
        lambda: schema.ddl(dimensions=0),
        lambda: schema.ddl(dimensions=3000),  # over the HNSW limit
        lambda: schema.ddl(text_search_config="english'; DROP"),
        lambda: schema.table_names("Bad-Prefix"),
        lambda: schema.validate_collection_name(""),
        lambda: schema.validate_collection_name("x" * 201),
    ):
        with pytest.raises(ConfigurationError):
            call()
    assert schema.ddl(dimensions=3000, hnsw=False)  # no HNSW index: up to 16000
    assert schema.validate_collection_name("Policies & Rules") == "Policies & Rules"  # free text, bound as a parameter
    with pytest.raises(ConfigurationError):
        PgVectorIndex(collection="")


# --------------------------------------------------------------------------- attaching to a collection


async def test_first_use_locks_creates_the_schema_once_and_attaches_the_collection() -> None:
    pool = FakePool(responder())
    idx = PgVectorIndex(
        collection="handbook", pool=pool, embedding_model="BAAI/bge-small-en-v1.5", chunk_max_tokens=300, chunk_overlap_tokens=20
    )
    await idx.delete("doc_x")
    stmts = pool.statements()
    assert stmts[0] == "SELECT pg_advisory_xact_lock(%s)" and "CREATE EXTENSION IF NOT EXISTS vector" in stmts
    assert any(s.startswith("CREATE TABLE IF NOT EXISTS chunks") for s in stmts)
    ((_, params),) = pool.find("INSERT INTO collections")
    assert params[0].startswith("col_") and params[1:] == ["handbook", "BAAI/bge-small-en-v1.5", 384, 300, 20]
    assert idx.collection_id == "col_1" and idx.dimensions == 384
    ((_, delete_params),) = pool.find("DELETE FROM documents")
    assert delete_params == ["col_1", "doc_x"]
    tables = sum("CREATE TABLE" in s for s in stmts)
    await idx.delete("doc_y")
    assert sum("CREATE TABLE" in s for s in pool.statements()) == tables  # once per process


async def test_an_existing_schema_is_not_recreated_and_create_schema_false_never_creates() -> None:
    present = FakePool(responder(exists=True))
    idx = PgVectorIndex(collection="handbook", pool=present)
    await idx.delete("d")
    assert not any("CREATE" in s for s in present.statements()) and present.find("INSERT INTO collections")
    never = FakePool(responder(exists=False))
    await PgVectorIndex(collection="handbook", pool=never, create_schema=False).delete("d")
    assert not any("CREATE" in s for s in never.statements())


async def test_other_embedding_dimensions_need_their_own_tables() -> None:
    idx = PgVectorIndex(collection="c", pool=FakePool(responder()))
    idx.bind_embedder(HashEmbedder(dimensions=256))
    with pytest.raises(ConfigurationError, match="table_prefix='d256_'") as err:
        await idx.keyword_search("x", 3)
    assert err.value.code == "EMBEDDING_DIMENSION_MISMATCH"
    pool = FakePool(responder(dims=256))
    own = PgVectorIndex(collection="c", pool=pool, table_prefix="d256_")
    own.bind_embedder(HashEmbedder(dimensions=256))
    await own.keyword_search("x", 3)
    assert any("d256_chunks" in s and "vector(256)" in s for s in pool.statements())
    assert pool.find("INSERT INTO d256_collections") and own.dimensions == 256
    with pytest.raises(ConnectorError, match="dimensions are unknown"):
        await PgVectorIndex(collection="c", pool=FakePool(responder()), table_prefix="t_").keyword_search("x", 3)
    stored = FakePool(responder(dims=4))
    with pytest.raises(ConnectorError, match="4-dimensional"):
        await index(stored).keyword_search("x", 3)


async def test_bind_embedder_and_chunker_fill_in_what_a_new_collection_row_needs() -> None:
    pool = FakePool(responder())
    idx = PgVectorIndex(collection="c", pool=pool, table_prefix="t_")
    idx.bind_embedder(HashEmbedder(dimensions=32))
    idx.bind_chunker(StructureChunker(max_tokens=200, overlap=10))
    await idx.delete("d")
    ((_, params),) = pool.find("INSERT INTO t_collections")
    assert params[1:] == ["c", "hash", 32, 200, 10]
    explicit = PgVectorIndex(collection="c", pool=FakePool(responder()), table_prefix="t_", dimensions=64)
    explicit.bind_embedder(HashEmbedder(dimensions=32))
    assert explicit.dimensions == 64  # explicit wins


# --------------------------------------------------------------------------- writes


async def test_store_writes_a_new_document_and_its_chunks_in_one_transaction() -> None:
    pool = FakePool(responder())
    idx = index(pool)
    result = await idx.store(doc(metadata={"team": "hr", "year": 2024, "tags": ["a", 1]}), chunks(metadata={"doc_id": "x"}) , [[0.5, 0.25], [1.0, 0.0]], page_count=2, source_name="docs")
    assert isinstance(result, StoredDocument) and not result.replaced
    assert result.id.startswith("doc_") and len(result.chunk_ids) == 2 and all(c.startswith("chk_") for c in result.chunk_ids)
    log = pool.log
    tail = log[len(log) - 1 - log[::-1].index("BEGIN") :]  # the last transaction
    assert tail[-1] == "COMMIT"
    select, insert_doc, delete = tail[1], tail[2], tail[3]
    assert "FOR UPDATE" in select[0] and select[1] == ["col_1", None, "a.md"]
    assert "INSERT INTO t_documents" in insert_doc[0] and "ON CONFLICT (id) DO UPDATE" in insert_doc[0]
    doc_params = insert_doc[1]
    assert doc_params[0] == result.id and doc_params[1] == "col_1" and doc_params[3] == "docs"  # source looked up by name
    assert doc_params[4:9] == ["a.md", "a.md", "text/markdown", doc_params[7], 5] and doc_params[9] == 2
    assert json.loads(doc_params[10]) == {"team": "hr", "year": "2024", "tags": ["a", "1"]}  # stored as strings
    assert delete[0].startswith("DELETE FROM t_chunks") and delete[1] == [result.id]
    kind, statement, rows = tail[4]
    assert kind == "executemany" and "%s::vector" in statement and statement.count("%s") == len(rows[0])
    assert [r[0] for r in rows] == result.chunk_ids
    assert rows[0][1:9] == ["col_1", result.id, 0, "chunk 0", 2, 1, "H > S", rows[0][8]] and rows[0][9] == "[0.5,0.25]"
    assert json.loads(rows[0][8]) == {"doc_id": "x"}


async def test_store_replaces_a_document_with_the_same_external_id_in_place() -> None:
    pool = FakePool(responder(locked=[{"id": "doc_old", "external_id": "a.md"}]))
    result = await index(pool).store(doc(), chunks(1), [[0.5, 0.25]])
    assert result.id == "doc_old" and result.replaced
    ((_, params),) = pool.find("INSERT INTO t_documents")
    assert params[0] == "doc_old"
    ((_, delete_params),) = pool.find("DELETE FROM t_chunks")
    assert delete_params == ["doc_old"]


async def test_store_honours_given_ids_and_upsert_is_store() -> None:
    pool = FakePool(responder())
    idx = index(pool)
    given = [Chunk(id="doc-1:0", document_id="doc-1", index=0, text="a"), Chunk(id="doc-1:1", document_id="doc-1", index=1, text="b")]
    result = await idx.store(Document(id="doc-1", content=b"x", title="T"), given, [[0.0, 1.0], [1.0, 0.0]])
    assert result.id == "doc-1" and result.chunk_ids == ["doc-1:0", "doc-1:1"]
    await idx.upsert(Document(id="doc-2", content=b"y"), [Chunk(document_id="doc-2", text="c")], [[0.5, 0.5]])
    assert pool.find("INSERT INTO t_documents")[-1][1][0] == "doc-2"
    with pytest.raises(ValueError):
        await idx.store(doc(), chunks(2), [[0.0, 0.0]])


async def test_metadata_that_is_not_text_numbers_dates_or_lists_is_rejected_before_any_sql() -> None:
    pool = FakePool(responder())
    idx = index(pool)
    for bad in ({"a": {"nested": 1}}, {"a": True}, {"a": None}, {"a": [["x"]]}):
        with pytest.raises(InvalidMetadata) as err:
            await idx.store(doc(metadata=bad), chunks(1), [[0.0, 1.0]])
        assert isinstance(err.value, ValueError) and err.value.key == "a"
    with pytest.raises(InvalidMetadata):
        await idx.store(doc(), chunks(1, metadata={"k": 1.5, "bad": {}}), [[0.0, 1.0]])
    assert pool.log == []


async def test_register_source_find_document_and_listing() -> None:
    docs = [
        {"id": "doc_a", "external_id": "a.md", "content_hash": "h1", "status": "ready", "chunk_count": 2},
        {"id": "doc_b", "external_id": "b.md", "content_hash": "h2", "status": "ready", "chunk_count": 1},
    ]
    pool = FakePool(responder(documents=docs))
    idx = index(pool)
    assert await idx.register_source("docs", "folder", {"path": "/data"}) == "src_1"
    ((_, params),) = pool.find("INSERT INTO t_sources")
    assert params[1:4] == ["col_1", "folder", "docs"] and json.loads(params[4]) == {"path": "/data"}
    hit = await idx.find_document(external_id="b.md", content_hash="h1")
    assert hit is not None and hit["id"] == "doc_a"  # the content hash wins: that is a duplicate
    assert (await idx.find_document(external_id="b.md", content_hash="zz"))["id"] == "doc_b"  # type: ignore[index]
    assert (await idx.find_document(doc_id="doc_b", content_hash="zz"))["id"] == "doc_b"  # type: ignore[index]
    assert await idx.find_document(external_id="nope", content_hash="zz") is None
    listed = await idx.list_documents(source_name="docs")
    assert [d["id"] for d in listed] == ["doc_a", "doc_b"]
    stmt, lparams = pool.find("d.source_id = (SELECT id FROM t_sources")[-1]
    assert lparams == ["col_1", "col_1", "docs"]
    assert (await idx.document_info("doc_a"))["id"] == "doc_a"  # type: ignore[index]


# --------------------------------------------------------------------------- reads


async def test_vector_search_is_the_prd_vector_branch_and_maps_rows_to_hits() -> None:
    pool = FakePool(responder(hits=[HIT_ROW]))
    idx = index(pool)
    hits = await idx.vector_search([0.5, 0.25], 50, {"team": "hr"})
    (hit,) = hits
    assert (hit.chunk_id, hit.score, hit.page, hit.document_title, hit.source) == ("chk_1", 0.75, 3, "Doc", "a.md")
    assert hit.heading_path == ["H", "S"] and hit.section == "H > S" and hit.citation == "doc_1#3"
    stmt, params = pool.find("<=>")[-1]
    assert "SELECT c.id, 1 - (c.embedding <=> %s::vector) AS score FROM t_chunks c WHERE c.collection_id = %s" in stmt
    assert "ORDER BY c.embedding <=> %s::vector LIMIT %s" in stmt
    assert params == ["[0.5,0.25]", "col_1", "team", "hr", "[0.5,0.25]", 50]
    assert "SET LOCAL" not in " ".join(pool.statements())  # this pgvector has no iterative scan
    with pytest.raises(ConnectorError, match="invalid filter"):
        await idx.vector_search([0.5, 0.25], 4, {"team": {"bogus": 1}})


async def test_vector_search_asks_for_iterative_scans_where_pgvector_supports_them() -> None:
    pool = FakePool(responder(iterative=True, hits=[HIT_ROW]))
    await index(pool).vector_search([0.5, 0.25], 50, None)
    at = pool.log.index(("SET LOCAL hnsw.iterative_scan = relaxed_order", None))
    assert pool.log[at - 1] == "BEGIN" and "<=>" in pool.log[at + 1][0]  # in the same transaction, before the query


async def test_keyword_search_is_the_prd_keyword_branch() -> None:
    pool = FakePool(responder(hits=[HIT_ROW]))
    idx = index(pool)
    (hit,) = await idx.keyword_search("refund window", 50, {"allowed_roles": {"any_of": ["a", "b"]}, "team": "hr"})
    assert hit.chunk_id == "chk_1"
    stmt, params = pool.find("websearch_to_tsquery")[-1]
    assert "ts_rank_cd(c.tsv, q.query) AS score" in stmt and "c.tsv @@ q.query" in stmt and "c.collection_id = %s" in stmt
    assert "?| %s::text[]" in stmt and "? %s" in stmt  # ?| for any_of / in, ? for a string
    assert params == ["english", "refund window", "col_1", "allowed_roles", ["a", "b"], "team", "hr", 50]


async def test_get_and_missing_chunk() -> None:
    got = await index(FakePool(responder(hits=[HIT_ROW]))).get("chk_1")
    assert got is not None and got.chunk_id == "chk_1"
    assert await index(FakePool(responder())).get("nope") is None


async def test_dsn_is_a_secret_and_required(monkeypatch: pytest.MonkeyPatch) -> None:
    idx = PgVectorIndex(dsn="postgresql://user:hunter2@db/app", collection="c")
    assert "hunter2" not in repr(idx) and "hunter2" not in repr(idx.config)
    spec = idx.to_spec()
    assert "dsn" not in spec and spec["collection"] == "c" and "table_prefix" not in spec
    monkeypatch.delenv("ATLIQ_RAG_DSN", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ConnectorError, match="needs a DSN"):
        await PgVectorIndex(collection="c").setup()
    monkeypatch.setenv("DATABASE_URL", "postgresql://x")
    assert PgVectorIndex(collection="c")._resolve_dsn() == "postgresql://x"
    monkeypatch.setenv("ATLIQ_RAG_DSN", "postgresql://y")
    assert PgVectorIndex(collection="c")._resolve_dsn() == "postgresql://y"


# --------------------------------------------------------------------------- real PostgreSQL (integration)


def _container(image: str) -> Any:
    os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")
    try:
        import docker
        from testcontainers.postgres import PostgresContainer
    except ImportError:
        pytest.skip("testcontainers is not installed")
    try:
        docker.from_env().images.get(image)  # never pull: use what is already local
    except Exception:
        pytest.skip(f"Docker is unavailable or the image {image} is not present locally")
    return PostgresContainer(image, driver=None)


@pytest.fixture(scope="module")
def postgres_dsn() -> Iterator[str]:
    container = _container("postgres:16")
    try:
        container.start()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"cannot start PostgreSQL: {exc}")
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.mark.integration
def test_filter_sql_agrees_with_the_python_evaluator_on_real_postgres(postgres_dsn: str) -> None:
    import psycopg

    from atliq.rag import filters as flt

    extra = [
        {"year": {"gt": "2000"}},
        {"tags": {"all_of": ["a"], "none_of": ["zzz"]}},
        {"$or": [{"ok": False}, {"doc_type": "policy"}]},
        {"unknown_key": {"ne": "x"}},
        {"unknown_key": {"exists": False}},
        {"allowed_roles": {"any_of": ["public", "nobody"]}, "doc_type": "policy"},
        {"allowed_roles": "staff"},
        {"allowed_roles": {"none_of": ["admin"]}},
    ]
    with psycopg.connect(postgres_dsn) as conn:
        conn.execute("CREATE TEMP TABLE t (id int PRIMARY KEY, metadata jsonb NOT NULL)")
        for i, row in enumerate(ROWS):
            conn.execute("INSERT INTO t VALUES (%s, %s::jsonb)", [i, json.dumps(row)])
        for filters in [*FILTERS, *extra]:
            q = sql.filter_sql(filters, "metadata")
            got = [r[0] for r in conn.execute(f"SELECT id FROM t WHERE {q.sql} ORDER BY id", q.params).fetchall()]
            want = [i for i, row in enumerate(ROWS) if flt.matches(row, filters)]
            assert got == want, f"filter {filters!r}: postgres {got} != python {want}"


@pytest.mark.integration
def test_the_keyword_branch_runs_on_real_postgres(postgres_dsn: str) -> None:
    """The keyword statement against tables of the shared shape (the vector column left out: plain Postgres)."""
    import psycopg

    t = schema.table_names()
    with psycopg.connect(postgres_dsn) as conn:
        conn.execute("CREATE TEMP TABLE documents (id text PRIMARY KEY, title text, external_id text, content_type text)")
        conn.execute(
            "CREATE TEMP TABLE chunks (id text PRIMARY KEY, collection_id text, document_id text, ord int, text text, "
            "page int, section text, metadata jsonb, tsv tsvector GENERATED ALWAYS AS "
            "(to_tsvector('english', coalesce(section,'') || ' ' || text)) STORED)"
        )
        conn.execute("INSERT INTO documents VALUES ('d1', 'Refunds', 'r.md', 'text/markdown'), ('d2', 'Shipping', 's.md', 'text/markdown')")
        rows = [
            ("c1", "col", "d1", 0, "Annual plans can be refunded within thirty days", 1, "Refunds", '{"team": "hr", "allowed_roles": ["staff"]}'),
            ("c2", "col", "d2", 0, "Orders ship within two business days", 1, "Shipping", '{"team": "ops", "allowed_roles": ["public"]}'),
            ("c3", "other", "d2", 1, "Annual refunds are handled elsewhere", 1, "Refunds", '{"team": "hr"}'),
        ]
        for r in rows:
            conn.execute("INSERT INTO chunks (id, collection_id, document_id, ord, text, page, section, metadata) VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb)", r)
        q = sql.keyword_search_sql(t, "col", "refund annual", 50, {"team": "hr"})
        hits = conn.execute(q.sql, q.params).fetchall()
        assert [h[0] for h in hits] == ["c1"]  # chunk_id first; the other collection's c3 is not visible
        by_role = sql.keyword_search_sql(t, "col", "refund annual", 50, {"allowed_roles": {"any_of": ["staff", "public"]}})
        assert [h[0] for h in conn.execute(by_role.sql, by_role.params).fetchall()] == ["c1"]
        none = sql.keyword_search_sql(t, "col", "refund annual", 50, {"allowed_roles": {"any_of": ["public"]}})
        assert conn.execute(none.sql, none.params).fetchall() == []
        # a section is searchable: it is part of the generated tsvector
        section = sql.keyword_search_sql(t, "col", "shipping", 50, None)
        assert [h[0] for h in conn.execute(section.sql, section.params).fetchall()] == ["c2"]
