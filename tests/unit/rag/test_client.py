"""The Enterprise RAG client against the wire shapes of the Enterprise RAG API."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from atliq.agents.context import Principal
from atliq.errors import (
    APIError,
    AuthError,
    ConfigurationError,
    ConflictError,
    ConnectionFailed,
    ForbiddenError,
    JobFailed,
    NotFoundError,
    RateLimitError,
    RunTimeout,
    ServerError,
    ValidationError,
)
from atliq.rag import (
    Client,
    HostedPipeline,
    MandatoryFilters,
    NumberedCitationAnswerer,
    PipelineContext,
    PipelineHooks,
    PostFilter,
)
from atliq.rag.client import CANNOT_FIND, Collection, Job, KeyInfo, Page, Version
from atliq.testing import FakeClock, MockModel, text

BASE = "http://rag.test"
COL = "col_01HXAMPLE"
HIT = {
    "chunk_id": "chk_1",
    "document_id": "doc_1",
    "title": "Billing FAQ",
    "page": 2,
    "section": "Refunds > Annual plans",
    "text": "Annual plans can be cancelled within 30 days.",
    "score": 0.0327,
    "ranks": {"vector": 1, "keyword": 2},
    "metadata": {"doc_id": "doc_1", "title": "Billing FAQ", "content_type": "application/pdf", "source": "faq/billing.pdf", "tenant": "meridian"},
    "citation": "doc_1#2",
}


def client(**kw: Any) -> Client:
    return Client(base_url=BASE + "/", api_key="rk-secret", **kw)


def last(route: respx.Route) -> httpx.Request:
    return route.calls.last.request


def body(route: respx.Route) -> Any:
    return json.loads(last(route).content)


def query_response(*results: dict[str, Any]) -> dict[str, Any]:
    return {"query": "q", "mode": "hybrid", "results": list(results), "took_ms": 41}


def collections_listing(*names: str) -> dict[str, Any]:
    return {"data": [{"id": f"col_{n}", "name": n} for n in names], "next_cursor": None}


# --------------------------------------------------------------------------- service


@respx.mock
async def test_service_endpoints_and_auth_header() -> None:
    health = respx.get(f"{BASE}/health").mock(return_value=httpx.Response(200, json={"status": "ok", "version": "1.0.0"}))
    version = respx.get(f"{BASE}/v1/version").mock(
        return_value=httpx.Response(200, json={"version": "1.0.0", "embedding_model": "BAAI/bge-small-en-v1.5", "parser": "light"})
    )
    me = respx.get(f"{BASE}/v1/me").mock(
        return_value=httpx.Response(200, json={"name": "support-app", "role": "viewer", "pipelines": ["policies", "regulations"]})
    )
    keys = respx.get(f"{BASE}/v1/keys").mock(
        return_value=httpx.Response(200, json={"data": [{"name": "admin-bot", "role": "admin", "pipelines": ["*"]}], "next_cursor": None})
    )
    reload_ = respx.post(f"{BASE}/v1/keys/reload").mock(return_value=httpx.Response(204))
    c = client()
    assert (await c.health())["status"] == "ok"
    v = await c.version()
    assert isinstance(v, Version) and (v.version, v.embedding_model, v.parser) == ("1.0.0", "BAAI/bge-small-en-v1.5", "light")
    info = await c.me()
    assert isinstance(info, KeyInfo) and (info.name, info.role, info.pipelines) == ("support-app", "viewer", ["policies", "regulations"])
    listed = await c.keys.list()
    assert [(k.name, k.role, k.pipelines) for k in listed] == [("admin-bot", "admin", ["*"])]
    assert await c.keys.reload() is None
    for route in (health, version, me, keys, reload_):
        assert last(route).headers["authorization"] == "Bearer rk-secret"
    assert last(health).url.path == "/health"  # trailing slash of base_url handled
    assert "rk-secret" not in repr(c) and "rk-secret" not in str(c._t)


# --------------------------------------------------------------------------- collections


@respx.mock
async def test_collections_crud_and_pagination() -> None:
    coll = {
        "id": COL, "name": "handbook", "description": "d", "embedding_model": "BAAI/bge-small-en-v1.5", "embedding_dim": 384,
        "chunk_max_tokens": 480, "chunk_overlap_tokens": 64, "settings": {"retrieval": {"mode": "hybrid", "top_k": 8}},
        "created_at": "2026-01-01T00:00:00Z", "extra": "kept",
    }
    create = respx.post(f"{BASE}/v1/collections").mock(return_value=httpx.Response(201, json=coll))
    listing = respx.get(f"{BASE}/v1/collections").mock(
        side_effect=[
            httpx.Response(200, json={"data": [coll], "next_cursor": "cur2"}),
            httpx.Response(200, json={"data": [{"id": "col_2", "name": "b"}], "next_cursor": None}),
        ]
    )
    get = respx.get(f"{BASE}/v1/collections/{COL}").mock(return_value=httpx.Response(200, json={**coll, "documents": 12, "chunks": 340}))
    patch = respx.patch(f"{BASE}/v1/collections/{COL}").mock(return_value=httpx.Response(200, json={**coll, "description": "new"}))
    delete = respx.delete(f"{BASE}/v1/collections/{COL}").mock(return_value=httpx.Response(204))
    c = client()
    created = await c.collections.create("handbook", description="d", chunk_max_tokens=480, settings={"retrieval": {"top_k": 8}})
    assert isinstance(created, Collection) and created.id == COL and created.model_extra == {"extra": "kept"}
    assert (created.embedding_model, created.embedding_dim, created.chunk_overlap_tokens) == ("BAAI/bge-small-en-v1.5", 384, 64)
    assert body(create) == {"name": "handbook", "description": "d", "chunk_max_tokens": 480, "settings": {"retrieval": {"top_k": 8}}}
    page1 = await c.collections.list(limit=1)
    assert isinstance(page1, Page) and page1.next_cursor == "cur2" and page1.items[0].name == "handbook"
    assert dict(last(listing).url.params) == {"limit": "1"}
    page2 = await c.collections.list(limit=1, cursor=page1.next_cursor)
    assert dict(last(listing).url.params) == {"limit": "1", "cursor": "cur2"} and page2.next_cursor is None
    got = await c.collections.get(COL)
    assert (got.documents, got.chunks) == (12, 340) and last(get).method == "GET"
    assert (await c.collections.update(COL, description="new")).description == "new"
    assert body(patch) == {"description": "new"}
    assert await c.collections.delete(COL) is None and last(delete).method == "DELETE"


@respx.mock
async def test_path_segments_are_quoted() -> None:
    route = respx.get(f"{BASE}/v1/collections/col_a%2Fb%20c").mock(return_value=httpx.Response(200, json={"id": "x"}))
    await client().collections.get("col_a/b c")
    assert route.called


@respx.mock
async def test_a_collection_name_is_resolved_once_and_remembered() -> None:
    listing = respx.get(f"{BASE}/v1/collections").mock(
        side_effect=[
            httpx.Response(200, json={"data": [{"id": "col_1", "name": "policies"}], "next_cursor": "next"}),
            httpx.Response(200, json={"data": [{"id": "col_2", "name": "handbook"}], "next_cursor": None}),
        ]
    )
    query = respx.post(f"{BASE}/v1/collections/col_2/query").mock(return_value=httpx.Response(200, json=query_response(HIT)))
    docs = respx.get(f"{BASE}/v1/collections/col_2/documents").mock(return_value=httpx.Response(200, json={"data": [], "next_cursor": None}))
    c = client()
    assert (await c.query("handbook", "refund")).hits[0].chunk_id == "chk_1"
    assert [dict(call.request.url.params).get("cursor") for call in listing.calls] == [None, "next"]  # followed the cursor
    assert dict(listing.calls[0].request.url.params)["limit"] == "200"
    await c.documents.list("handbook")
    await c.query("handbook", "again")
    assert listing.call_count == 2 and query.call_count == 2 and docs.call_count == 1  # remembered
    await c.documents.list("col_2")  # an ID is never looked up
    assert listing.call_count == 2 and docs.call_count == 2


@respx.mock
async def test_an_unknown_collection_name_is_not_found_and_ids_pass_through() -> None:
    respx.get(f"{BASE}/v1/collections").mock(return_value=httpx.Response(200, json=collections_listing("policies")))
    with pytest.raises(NotFoundError, match="No collection 'ghost'") as err:
        await client().query("ghost", "x")
    assert err.value.status == 404 and err.value.code == "COLLECTION_NOT_FOUND"
    direct = respx.post(f"{BASE}/v1/collections/col_9/query").mock(return_value=httpx.Response(200, json=query_response()))
    await client().query("col_9", "x")
    assert direct.called


@respx.mock
async def test_create_remembers_the_name_and_delete_forgets_it() -> None:
    respx.post(f"{BASE}/v1/collections").mock(return_value=httpx.Response(201, json={"id": "col_7", "name": "fresh"}))
    listing = respx.get(f"{BASE}/v1/collections").mock(return_value=httpx.Response(200, json=collections_listing()))
    respx.delete(f"{BASE}/v1/collections/col_7").mock(return_value=httpx.Response(204))
    query = respx.post(f"{BASE}/v1/collections/col_7/query").mock(return_value=httpx.Response(200, json=query_response()))
    c = client()
    await c.collections.create("fresh")
    await c.query("fresh", "x")
    assert query.called and not listing.called  # no lookup: create told the client the id
    await c.collections.delete("fresh")
    with pytest.raises(NotFoundError):
        await c.query("fresh", "x")  # forgotten: looked up, and it is gone
    assert listing.called


@respx.mock
async def test_collection_export_sends_query_params_returns_bytes_and_unpacks(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("atliq.toml", "[project]\nkind='pipeline'\n")
        zf.writestr("src/handbook/pipeline.py", "x = 1\n")
    route = respx.post(f"{BASE}/v1/collections/{COL}/export").mock(
        return_value=httpx.Response(200, content=buf.getvalue(), headers={"content-type": "application/zip"})
    )
    c = client()
    data = await c.collections.export(COL, dest=tmp_path / "out", include_documents=True, include_queries=True)
    assert data == buf.getvalue() and dict(last(route).url.params) == {"include_documents": "true", "include_queries": "true"}
    assert not last(route).content  # the options are query parameters, not a body
    assert (tmp_path / "out" / "src" / "handbook" / "pipeline.py").read_text() == "x = 1\n"
    assert await c.collections.export(COL, include_documents=True) == buf.getvalue()
    assert dict(last(route).url.params) == {"include_documents": "true"}
    assert await c.collections.export(COL) == buf.getvalue() and dict(last(route).url.params) == {}

    evil = io.BytesIO()
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", "no")
    respx.post(f"{BASE}/v1/collections/col_2/export").mock(return_value=httpx.Response(200, content=evil.getvalue()))
    with pytest.raises(ValueError, match="outside"):
        await c.collections.export("col_2", dest=tmp_path / "safe")
    assert not (tmp_path / "escape.txt").exists()


# --------------------------------------------------------------------------- documents, sources, jobs


@respx.mock
async def test_document_endpoints() -> None:
    doc = {
        "id": "doc_1", "collection_id": COL, "source_id": None, "external_id": "faq/a.md", "title": "T", "content_type": "text/markdown",
        "content_hash": "ab12", "bytes": 7, "page_count": None, "metadata": {"k": "v"}, "status": "ready", "error": None,
        "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z",
    }
    job = {"id": "job_1", "collection_id": COL, "kind": "document", "status": "queued", "processed": 0, "failed": 0}
    upload = respx.post(f"{BASE}/v1/collections/{COL}/documents").mock(
        return_value=httpx.Response(202, json={"document": {**doc, "status": "processing"}, "job": job})
    )
    lst = respx.get(f"{BASE}/v1/collections/{COL}/documents").mock(return_value=httpx.Response(200, json={"data": [doc], "next_cursor": "n"}))
    get = respx.get(f"{BASE}/v1/collections/{COL}/documents/doc_1").mock(return_value=httpx.Response(200, json=doc))
    chunks = respx.get(f"{BASE}/v1/collections/{COL}/documents/doc_1/chunks").mock(
        return_value=httpx.Response(
            200,
            json={"data": [{"id": "chk_1", "collection_id": COL, "document_id": "doc_1", "ord": 0, "text": "hi", "token_count": 1, "page": 3, "section": "A > B", "metadata": {}}], "next_cursor": None},
        )
    )
    reindex = respx.post(f"{BASE}/v1/collections/{COL}/documents/doc_1/reindex").mock(return_value=httpx.Response(202, json=job))
    delete = respx.delete(f"{BASE}/v1/collections/{COL}/documents/doc_1").mock(return_value=httpx.Response(204))
    c = client()
    result = await c.documents.upload(COL, b"# hello", filename="a.md", title="T", metadata={"k": "v", "allowed_roles": ["public"]}, external_id="faq/a.md")
    assert result.document.id == "doc_1" and result.document.status == "processing" and result.job and result.job.id == "job_1"
    assert result.duplicate is False and result.job.status == "queued"
    raw = last(upload).content.decode()
    assert last(upload).headers["content-type"].startswith("multipart/form-data")
    assert 'filename="a.md"' in raw and "# hello" in raw and 'name="external_id"' in raw and "faq/a.md" in raw
    assert 'name="metadata"' in raw and '{"k": "v", "allowed_roles": ["public"]}' in raw  # a JSON object string
    assert "text/markdown" in raw  # the file part carries a content type
    page = await c.documents.list(COL, limit=10, cursor="c0")
    assert page.items[0].id == "doc_1" and page.items[0].bytes == 7 and page.next_cursor == "n"
    assert dict(last(lst).url.params) == {"limit": "10", "cursor": "c0"}
    await c.documents.list(COL, status="failed", source_id="src_1", filters={"doc_type": "policy", "year": 2025})
    assert dict(last(lst).url.params) == {"status": "failed", "source_id": "src_1", "limit": "50", "filter.doc_type": "policy", "filter.year": "2025"}
    with pytest.raises(TypeError, match="equality pairs"):
        await c.documents.list(COL, filters={"doc_type": {"any_of": ["a"]}})  # type: ignore[dict-item]
    assert (await c.documents.get(COL, "doc_1")).external_id == "faq/a.md" and last(get).method == "GET"
    ch = await c.documents.chunks(COL, "doc_1", limit=5)
    assert (ch.items[0].text, ch.items[0].ord, ch.items[0].section, ch.items[0].page) == ("hi", 0, "A > B", 3)
    assert dict(last(chunks).url.params) == {"limit": "5"}
    assert (await c.documents.reindex(COL, "doc_1")).id == "job_1" and last(reindex).method == "POST"
    assert await c.documents.delete(COL, "doc_1") is None and last(delete).method == "DELETE"


@respx.mock
async def test_duplicate_upload_and_path_and_file_object_sources(tmp_path: Path) -> None:
    route = respx.post(f"{BASE}/v1/collections/{COL}/documents").mock(
        return_value=httpx.Response(200, json={"document": {"id": "doc_9", "status": "ready"}, "duplicate": True})
    )
    f = tmp_path / "note.txt"
    f.write_text("from disk")
    c = client()
    dup = await c.documents.upload(COL, f)
    assert dup.duplicate is True and dup.job is None and dup.document.id == "doc_9"
    assert 'filename="note.txt"' in last(route).content.decode() and "from disk" in last(route).content.decode()
    await c.documents.upload(COL, io.BytesIO(b"stream"), filename="s.bin")
    assert 'filename="s.bin"' in last(route).content.decode()


@respx.mock
async def test_source_endpoints() -> None:
    src = {
        "id": "src_1", "collection_id": COL, "type": "crawl", "name": "site", "config": {"base_url": "http://sample-site", "max_pages": 200},
        "metadata_rules": [{"path_regex": "/policies/([^/]+)/", "set": {"doc_type": "$1"}}], "metadata_defaults": {"team": "hr"},
        "delete_missing": True, "last_sync_at": None, "created_at": "2026-01-01T00:00:00Z",
    }
    create = respx.post(f"{BASE}/v1/collections/{COL}/sources").mock(return_value=httpx.Response(201, json=src))
    lst = respx.get(f"{BASE}/v1/collections/{COL}/sources").mock(return_value=httpx.Response(200, json={"data": [src], "next_cursor": None}))
    sync = respx.post(f"{BASE}/v1/collections/{COL}/sources/src_1/sync").mock(
        return_value=httpx.Response(202, json={"id": "job_9", "kind": "source_sync", "source_id": "src_1", "status": "queued"})
    )
    delete = respx.delete(f"{BASE}/v1/collections/{COL}/sources/src_1").mock(return_value=httpx.Response(204))
    c = client()
    rules = [{"path_regex": "/policies/([^/]+)/", "set": {"doc_type": "$1"}}]
    s = await c.sources.create(
        COL, "crawl", name="site", config={"base_url": "http://sample-site", "max_pages": 200},
        metadata_rules=rules, metadata_defaults={"team": "hr"}, delete_missing=True,
    )
    assert s.id == "src_1" and s.delete_missing is True and s.metadata_rules == rules and s.collection_id == COL
    assert body(create) == {
        "type": "crawl", "name": "site", "config": {"base_url": "http://sample-site", "max_pages": 200},
        "metadata_rules": rules, "metadata_defaults": {"team": "hr"}, "delete_missing": True,
    }
    await c.sources.create(COL, "folder", "docs", {"path": "/data/corpus"})
    assert body(create) == {"type": "folder", "name": "docs", "config": {"path": "/data/corpus"}}  # optional fields are not sent
    assert [x.id for x in (await c.sources.list(COL)).items] == ["src_1"] and last(lst).method == "GET"
    job = await c.sources.sync(COL, "src_1")
    assert (job.id, job.kind, job.source_id) == ("job_9", "source_sync", "src_1") and last(sync).method == "POST"
    assert await c.sources.delete(COL, "src_1") is None and last(delete).method == "DELETE"


@respx.mock
async def test_jobs_get_list_and_wait() -> None:
    clock = FakeClock()
    c = client()
    c._t.clock = clock
    get = respx.get(f"{BASE}/v1/jobs/job_1").mock(
        side_effect=[
            httpx.Response(200, json={"id": "job_1", "status": "queued", "processed": 0, "total": 3}),
            httpx.Response(200, json={"id": "job_1", "status": "running", "processed": 1, "total": 3}),
            httpx.Response(200, json={"id": "job_1", "status": "succeeded", "processed": 3, "total": 3, "failed": 0, "finished_at": "2026-01-01T00:00:09Z"}),
        ]
    )
    job = await c.jobs.wait("job_1", timeout=30, poll_interval=2.0)
    assert isinstance(job, Job) and job.status == "succeeded" and (job.processed, job.total, job.failed) == (3, 3, 0)
    assert get.call_count == 3 and clock.slept == [2.0, 2.0]

    respx.get(f"{BASE}/v1/jobs/bad").mock(return_value=httpx.Response(200, json={"id": "bad", "status": "failed", "error": "parse error"}))
    with pytest.raises(JobFailed, match="parse error") as failed:
        await c.jobs.wait("bad")
    assert failed.value.job.id == "bad"

    respx.get(f"{BASE}/v1/jobs/slow").mock(return_value=httpx.Response(200, json={"id": "slow", "status": "running"}))
    with pytest.raises(RunTimeout):
        await c.jobs.wait("slow", timeout=5, poll_interval=2)
    assert sum(clock.slept[2:]) == pytest.approx(5)

    respx.get(f"{BASE}/v1/collections").mock(return_value=httpx.Response(200, json=collections_listing("handbook")))
    lst = respx.get(f"{BASE}/v1/jobs").mock(return_value=httpx.Response(200, json={"data": [{"id": "job_1", "status": "failed"}], "next_cursor": None}))
    page = await c.jobs.list(collection_id="handbook", status="failed", limit=5)  # a name is resolved to the ID
    assert page.items[0].id == "job_1" and dict(last(lst).url.params) == {"collection_id": "col_handbook", "status": "failed", "limit": "5"}


# --------------------------------------------------------------------------- query and answer


@respx.mock
async def test_raw_query_parses_the_prd_result_shape() -> None:
    no_text = {k: v for k, v in HIT.items() if k != "text"}
    q = respx.post(f"{BASE}/v1/collections/{COL}/query").mock(
        return_value=httpx.Response(200, json=query_response(HIT, {**no_text, "chunk_id": "chk_2", "page": None, "section": None, "citation": "doc_1", "ranks": {"keyword": 1}}))
    )
    c = client()
    res = await c.query(COL, "refund", top_k=3, mode="vector", filters={"tenant": "meridian"}, include_text=False)
    assert body(q) == {"query": "refund", "top_k": 3, "mode": "vector", "filters": {"tenant": "meridian"}, "include_text": False}
    first, second = res.hits
    assert (res.query, res.mode, res.took_ms) == ("q", "hybrid", 41)
    assert (first.chunk_id, first.document_id, first.document_title, first.page) == ("chk_1", "doc_1", "Billing FAQ", 2)
    assert first.heading_path == ["Refunds", "Annual plans"] and first.section == "Refunds > Annual plans"
    assert first.ranks == {"vector": 1, "keyword": 2} and first.citation == "doc_1#2" and first.score == pytest.approx(0.0327)
    assert first.source == "faq/billing.pdf" and first.metadata["tenant"] == "meridian"
    assert second.text == "" and second.page is None and second.heading_path == [] and second.section is None  # include_text=false
    assert second.ranks == {"keyword": 1} and second.citation == "doc_1"
    await c.query(COL, "plain")
    assert body(q) == {"query": "plain"}  # unset arguments are not sent


@respx.mock
async def test_raw_answer_parses_markers_retrieved_usage_and_refusal() -> None:
    a = respx.post(f"{BASE}/v1/collections/{COL}/answer").mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "answer": "Thirty days [1].",
                    "citations": [{"marker": "[1]", "chunk_id": "chk_1", "document_id": "doc_1", "title": "Billing FAQ", "page": 2, "citation": "doc_1#2"}],
                    "retrieved": [HIT],
                    "model": "gpt-x",
                    "usage": {"prompt_tokens": 50, "completion_tokens": 7},
                    "took_ms": 812,
                },
            ),
            httpx.Response(200, json={"answer": CANNOT_FIND, "citations": [], "retrieved": [], "model": "stub", "usage": {"prompt_tokens": 0, "completion_tokens": 0}, "took_ms": 5}),
            httpx.Response(200, json={"answer": "I cannot find that.", "citations": [], "retrieved": [HIT], "model": "gpt-x", "usage": {"prompt_tokens": 9, "completion_tokens": 4}, "took_ms": 3}),
        ]
    )
    c = client()
    ans = await c.answer(COL, "refund?", top_k=4, mode="hybrid", filters={"tenant": "meridian"}, model="default", instructions="short")
    assert body(a) == {"question": "refund?", "top_k": 4, "mode": "hybrid", "filters": {"tenant": "meridian"}, "model": "default", "instructions": "short"}
    assert ans.answer == "Thirty days [1]." and ans.question == "refund?" and ans.refused is False
    (cite,) = ans.citations
    assert (cite.marker, cite.chunk_id, cite.document_id, cite.document_title, cite.page, cite.citation) == (1, "chk_1", "doc_1", "Billing FAQ", 2, "doc_1#2")
    assert [h.chunk_id for h in ans.hits] == ["chk_1"] and ans.hits[0].ranks == {"vector": 1, "keyword": 2}
    assert (ans.usage.input_tokens, ans.usage.output_tokens, ans.model) == (50, 7, "gpt-x")
    nothing = await c.answer(COL, "unknown?")
    assert nothing.refused is True and nothing.citations == [] and nothing.hits == [] and nothing.answer == CANNOT_FIND
    other = await c.answer(COL, "other?")
    assert other.refused is False  # the model said it in its own words: not the service's fixed refusal


@respx.mock
async def test_query_log_entries() -> None:
    entry = {
        "id": 12, "ts": "2026-01-01T00:00:00Z", "key_name": "support-app", "role": "viewer", "collection_id": COL, "kind": "query",
        "query": "refund", "mode": "hybrid", "filters": {"tenant": "meridian"}, "top_k": 8, "result_count": 5, "latency_ms": 41, "error": None,
    }
    log = respx.get(f"{BASE}/v1/queries").mock(return_value=httpx.Response(200, json={"data": [entry], "next_cursor": "z"}))
    page = await client().queries.list(limit=1)
    row = page.items[0]
    assert (row.id, row.key_name, row.role, row.kind, row.result_count, row.latency_ms) == (12, "support-app", "viewer", "query", 5, 41)
    assert row.filters == {"tenant": "meridian"} and page.next_cursor == "z" and dict(last(log).url.params) == {"limit": "1"}


# --------------------------------------------------------------------------- errors


def error_body(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "request_id": "req_01H", **extra}}


@pytest.mark.parametrize(
    ("status", "payload", "headers", "exc"),
    [
        (401, error_body("INVALID_API_KEY", "Missing or unknown key"), {}, AuthError),
        (403, error_body("FORBIDDEN", "viewer cannot upload", details={"required_role": "editor"}), {}, ForbiddenError),
        (404, error_body("COLLECTION_NOT_FOUND", "No collection 'col_01H...'"), {}, NotFoundError),
        (409, error_body("REINDEX_REQUIRED", "Chunking settings are fixed at creation"), {}, ConflictError),
        (413, error_body("EXPORT_TOO_LARGE", "The originals exceed the export limit"), {}, APIError),
        (415, error_body("UNSUPPORTED_MEDIA_TYPE", "image/png is not supported"), {}, APIError),
        (422, error_body("VALIDATION_ERROR", "Invalid request", details=[{"field": "chunk_max_tokens", "message": "must be at most 480"}]), {}, ValidationError),
        (429, error_body("RATE_LIMITED", "slow down"), {"retry-after": "7"}, RateLimitError),
        (502, error_body("LLM_UNAVAILABLE", "model endpoint down"), {}, ServerError),
    ],
)
@respx.mock
async def test_error_mapping_from_the_service_body(status: int, payload: dict[str, Any], headers: dict[str, str], exc: type[APIError]) -> None:
    respx.get(f"{BASE}/v1/me").mock(return_value=httpx.Response(status, json=payload, headers={"x-request-id": "req_header", **headers}))
    with pytest.raises(exc) as err:
        await client().me()
    assert type(err.value) is exc and err.value.status == status and err.value.code == payload["error"]["code"]
    assert err.value.request_id == "req_01H"  # the body's request id
    if exc is ForbiddenError:
        assert err.value.required_role == "editor"  # type: ignore[attr-defined]
    if exc is RateLimitError:
        assert err.value.retry_after == 7  # type: ignore[attr-defined]
    if exc is ValidationError:
        assert err.value.details == [{"field": "chunk_max_tokens", "message": "must be at most 480"}]


@respx.mock
async def test_errors_from_resource_methods_carry_the_same_mapping() -> None:
    respx.post(f"{BASE}/v1/collections/{COL}/documents").mock(
        return_value=httpx.Response(415, json=error_body("UNSUPPORTED_MEDIA_TYPE", "no"))
    )
    with pytest.raises(APIError) as err:
        await client().documents.upload(COL, b"x", filename="a.png")
    assert (err.value.status, err.value.code) == (415, "UNSUPPORTED_MEDIA_TYPE")
    respx.post(f"{BASE}/v1/collections/{COL}/answer").mock(return_value=httpx.Response(502, json=error_body("LLM_UNAVAILABLE", "down")))
    with pytest.raises(ServerError) as llm:
        await client().answer(COL, "q")
    assert llm.value.code == "LLM_UNAVAILABLE"


@respx.mock
async def test_unreachable_server_and_opt_in_retries() -> None:
    respx.get(f"{BASE}/health").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(ConnectionFailed):
        await client().health()
    flaky = respx.get(f"{BASE}/v1/version").mock(
        side_effect=[httpx.Response(503, json={"error": {"message": "x"}}), httpx.Response(200, json={"version": "1"})]
    )
    with pytest.raises(ServerError):
        await client().version()  # no retry policy: one attempt
    assert flaky.call_count == 1
    from atliq.agents.retry import RetryPolicy

    before = flaky.call_count
    flaky.side_effect = [httpx.Response(503, json={"error": {"message": "x"}}), httpx.Response(200, json={"version": "1"})]
    c = client(retry=RetryPolicy(max_attempts=2))
    c._t.clock = FakeClock()
    assert (await c.version()).version == "1" and flaky.call_count - before == 2


def test_sync_view() -> None:
    with respx.mock:
        respx.get(f"{BASE}/v1/collections").mock(return_value=httpx.Response(200, json={"data": [{"id": "col_c"}], "next_cursor": None}))
        assert client().sync().collections.list().items[0].id == "col_c"


# --------------------------------------------------------------------------- hosted pipeline


@respx.mock
async def test_hosted_pipeline_applies_hooks_around_raw_calls() -> None:
    internal = {**HIT, "chunk_id": "chk_2", "metadata": {"tenant": "meridian", "internal": "yes"}}
    respx.get(f"{BASE}/v1/collections").mock(return_value=httpx.Response(200, json=collections_listing("handbook")))
    route = respx.post(f"{BASE}/v1/collections/col_handbook/query").mock(
        return_value=httpx.Response(200, json=query_response(HIT, internal, {**HIT, "chunk_id": "chk_3"}))
    )
    pipe = client().pipeline("handbook")
    assert isinstance(pipe, HostedPipeline) and pipe.name == "handbook" and not route.called  # no network at construction
    pipe.hooks.pre_query.append(MandatoryFilters(lambda ctx: {"tenant": ctx.principal.claims["tenant"]}))  # type: ignore[union-attr]
    pipe.hooks.post_retrieve.append(PostFilter({"internal": {"exists": False}}))
    ctx = PipelineContext(principal=Principal("u7", claims={"tenant": "meridian"}))
    result = await pipe.query("refund window", top_k=2, filters={"doc_type": "policy"}, ctx=ctx)
    assert body(route) == {"query": "refund window", "top_k": 2, "filters": {"doc_type": "policy", "tenant": "meridian"}, "include_text": True}
    assert [h.chunk_id for h in result.hits] == ["chk_1", "chk_3"] and result.query == "refund window"
    from atliq.rag import MandatoryFilterViolation

    with pytest.raises(MandatoryFilterViolation):
        await pipe.query("x", filters={"tenant": "other"}, ctx=ctx)
    raw = await pipe.client.query("handbook", "x")  # the raw client call has no hooks
    assert len(raw.hits) == 3


@respx.mock
async def test_hosted_pipeline_accepts_a_name_or_an_id() -> None:
    by_id = respx.post(f"{BASE}/v1/collections/{COL}/query").mock(return_value=httpx.Response(200, json=query_response(HIT)))
    listing = respx.get(f"{BASE}/v1/collections").mock(return_value=httpx.Response(200, json=collections_listing()))
    result = await client().pipeline(COL).query("x")
    assert by_id.called and not listing.called and result.hits[0].citation == "doc_1#2"


@respx.mock
async def test_filters_are_sent_in_the_services_form_and_unsupported_ones_raise_before_any_request() -> None:
    route = respx.post(f"{BASE}/v1/collections/{COL}/query").mock(return_value=httpx.Response(200, json=query_response(HIT)))
    pipe = client().pipeline(COL)
    roles = {"allowed_roles": {"any_of": ["traveller", "public"]}}
    await pipe.query("x", filters=roles)
    assert body(route)["filters"] == roles
    await pipe.query("x", filters={"region": {"in": ["south", "west"]}, "doc_type": {"eq": "policy"}, "tags": ["a", "b"]})
    assert body(route)["filters"] == {"region": {"in": ["south", "west"]}, "doc_type": "policy", "tags": {"any_of": ["a", "b"]}}
    await pipe.query("x", filters={"$and": [{"a": "1"}, {"b": {"any_of": ["2"]}}]})
    assert body(route)["filters"] == {"a": "1", "b": {"any_of": ["2"]}}  # a $and of different keys is flattened
    await pipe.query("x")
    assert "filters" not in body(route)
    calls = route.call_count
    for bad, named in (
        ({"year": {"gt": "2020"}}, "'gt'"),
        ({"doc_type": {"ne": "faq"}}, "'ne'"),
        ({"tags": {"none_of": ["a"]}}, "'none_of'"),
        ({"tags": {"all_of": ["a", "b"]}}, "'all_of'"),
        ({"owner": {"exists": True}}, "'exists'"),
        ({"$or": [{"a": "1"}, {"b": "2"}]}, "'$or'"),
        ({"$not": {"a": "1"}}, "'$not'"),
        ({"year": 2025}, "non-string value 2025"),
        ({"tags": {"any_of": []}}, "0 values"),
        ({"tags": {"any_of": [str(i) for i in range(101)]}}, "101 values"),
        ({"a": {"eq": "1", "any_of": ["2"]}}, "several conditions"),
        ({"$and": [{"a": "1"}, {"a": "2"}]}, "two conditions on the same key"),
    ):
        with pytest.raises(ConfigurationError, match="PostFilter") as err:
            await pipe.query("x", filters=bad)
        assert named in str(err.value) and err.value.code == "HOSTED_FILTER_UNSUPPORTED"
    assert route.call_count == calls  # nothing was sent for any of them


@respx.mock
async def test_a_mandatory_filter_the_service_cannot_evaluate_raises_instead_of_being_dropped() -> None:
    route = respx.post(f"{BASE}/v1/collections/{COL}/query").mock(return_value=httpx.Response(200, json=query_response(HIT)))
    pipe = client().pipeline(COL, hooks={"pre_query": [MandatoryFilters.static({"level": {"lte": "3"}})]})
    with pytest.raises(ConfigurationError, match="'lte'"):
        await pipe.query("x")
    merged = client().pipeline(COL, hooks={"pre_query": [MandatoryFilters.static({"tenant": "meridian"})]})
    with pytest.raises(ConfigurationError, match="two conditions on the same key"):
        # the caller's different condition on 'tenant' is refused by MandatoryFilters first; a different key works
        await merged.query("x", filters={"$and": [{"tenant": "meridian"}, {"tenant": "other"}]})
    await merged.query("x", filters={"team": {"in": ["hr"]}})
    assert body(route)["filters"] == {"team": {"in": ["hr"]}, "tenant": "meridian"}


@respx.mock
async def test_hosted_answer_server_side_and_local_when_post_retrieve_hooks_exist() -> None:
    ans_route = respx.post(f"{BASE}/v1/collections/{COL}/answer").mock(
        return_value=httpx.Response(
            200,
            json={"answer": "Server answer [1].", "citations": [], "retrieved": [HIT], "model": "stub", "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "took_ms": 3},
        )
    )
    secret = {**HIT, "chunk_id": "chk_2", "text": "A secret salary table.", "metadata": {"secret": "yes"}}
    q_route = respx.post(f"{BASE}/v1/collections/{COL}/query").mock(return_value=httpx.Response(200, json=query_response(HIT, secret)))
    c = client()
    pipe = c.pipeline(COL, hooks={"pre_query": [MandatoryFilters.static({"tenant": "meridian"})]})
    out = await pipe.answer("refund?", model="default", ctx=PipelineContext())
    assert out.answer == "Server answer [1]." and out.question == "refund?"
    assert body(ans_route) == {"question": "refund?", "filters": {"tenant": "meridian"}, "model": "default"}

    guarded = c.pipeline(COL, hooks={"post_retrieve": [PostFilter({"secret": {"exists": False}})]})
    with pytest.raises(ConfigurationError, match="local answerer"):
        await guarded.answer("refund?")
    model = MockModel([text("Local answer [1].")])
    local = c.pipeline(COL, hooks={"post_retrieve": [PostFilter({"secret": {"exists": False}})]}, answerer=NumberedCitationAnswerer(model))
    got = await local.answer("refund?")
    assert got.answer == "Local answer [1]." and ans_route.call_count == 1 and q_route.call_count == 1
    assert "salary" not in model.requests[0].messages[1].text and [h.chunk_id for h in got.hits] == ["chk_1"]


@respx.mock
async def test_hosted_ingest_uploads_and_applies_pre_ingest() -> None:
    up = respx.post(f"{BASE}/v1/collections/{COL}/documents").mock(
        side_effect=[
            httpx.Response(202, json={"document": {"id": "doc_1"}, "job": {"id": "job_1", "status": "queued"}}),
            httpx.Response(200, json={"document": {"id": "doc_2"}, "duplicate": True}),
            httpx.Response(500, json={"error": {"message": "boom"}}),
        ]
    )
    job = respx.get(f"{BASE}/v1/jobs/job_1").mock(return_value=httpx.Response(200, json={"id": "job_1", "status": "succeeded"}))
    pipe = client().pipeline(COL)
    pipe.hooks.pre_ingest.append(lambda d: None if d.filename == "skip.md" else d)
    from atliq.rag import BytesSource, Document

    source = BytesSource([Document(content=b"a", filename="a.md"), Document(content=b"b", filename="b.md"), Document(content=b"c", filename="skip.md"), Document(content=b"d", filename="d.md")])
    report = await pipe.ingest(source, wait=True)
    assert (report.documents, report.duplicates, report.skipped) == (1, 1, 1)
    assert report.failed and "ServerError" in report.failed[0]["error"] and up.call_count == 3 and job.called
    pipe.hooks = PipelineHooks(post_chunk=[lambda d, c: c])
    with pytest.raises(ConfigurationError, match="post_chunk"):
        await pipe.ingest(b"x", filename="x.md")


async def test_a_knowledge_tool_run_sends_its_traceparent_to_the_service() -> None:
    """The caller's trace continues in the Enterprise RAG service: the hosted query carries the run's traceparent."""
    import httpx
    import respx

    from atliq.agents import Agent
    from atliq.agents.knowledge import KnowledgeTool
    from atliq.rag import Client
    from atliq.testing import MockModel, text, tool_call

    answer = {"query": "q", "mode": "hybrid", "results": [{"chunk_id": "chk_1", "document_id": "doc_1", "title": "T", "text": "x", "score": 0.1}], "took_ms": 1}
    with respx.mock(base_url="http://rag.test") as router:
        router.get("/v1/collections").respond(json={"data": [{"id": "col_1", "name": "handbook"}], "next_cursor": None})
        route = router.post("/v1/collections/col_1/query").respond(json=answer)
        client = Client("http://rag.test", "key", client=httpx.AsyncClient())
        agent = Agent(MockModel([tool_call("search_knowledge", query="refunds"), text("done")]), tools=[KnowledgeTool(client.pipeline("handbook"))])
        result = await agent.run("go")
    sent = route.calls.last.request.headers["traceparent"]
    assert sent.split("-")[1] == result.trace_id  # the same trace as the run
