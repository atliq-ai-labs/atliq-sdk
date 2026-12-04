"""The engine rules, on the stages that run without a database:
ingestion (dedupe, replace in place, system metadata, ids), chunking, embedding, retrieval parameters, sources and
spans."""

from __future__ import annotations

import io
import re
import sys
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from atliq.errors import ConfigurationError, NotSpecCompatible
from atliq.rag import (
    Block,
    Chunk,
    CrawlSource,
    Document,
    FolderSource,
    HashEmbedder,
    HybridRetriever,
    InMemoryIndex,
    KeywordRetriever,
    NumberedCitationAnswerer,
    Pipeline,
    SourceEntry,
    StructureChunker,
    VectorRetriever,
)
from atliq.rag.engine import (
    InvalidMetadata,
    candidate_count,
    normalize_metadata,
    resolve_top_k,
    rrf_fuse,
    system_metadata,
    validate_chunk_settings,
)
from atliq.rag.engine.ingest import embedding_text
from atliq.rag.protocols import Hit, PipelineContext
from atliq.rag.spec import pipeline_from_spec, validate_pipeline_spec
from atliq.rag.stages.embedders import FastEmbedEmbedder
from atliq.rag.stages.parsers import LightParser
from atliq.rag.stages.sources import CRAWL_USER_AGENT
from atliq.rag.util import make_citation, new_id, new_ulid
from atliq.testing import MockModel, text
from atliq.tracing import RecordingTracer
from atliq.tracing import attributes as attr

# --------------------------------------------------------------------------- helpers


class CountingEmbedder(HashEmbedder):
    def __init__(self) -> None:
        super().__init__(dimensions=64)
        self.passages = 0

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        self.passages += len(texts)
        return await super().embed_passages(texts)


class AssigningIndex(InMemoryIndex):
    """An in-memory index that, like ``PgVectorIndex``, makes the ids itself and records what it was given."""

    assigns_ids = True

    def __init__(self) -> None:
        super().__init__()
        self.stored: list[dict[str, Any]] = []

    async def store(self, document: Document, chunks: list[Chunk], embeddings: list[list[float]], **kw: Any) -> Any:
        self.stored.append({"document": document, "chunks": chunks, **kw})
        chunks = [c.model_copy(update={"id": new_id("chk")}) for c in chunks]
        return await super().store(document, chunks, embeddings, **kw)


def pipeline(index: Any = None, **kw: Any) -> Pipeline:
    return Pipeline(
        "kb", embedder=kw.pop("embedder", None) or HashEmbedder(dimensions=64), index=index or InMemoryIndex(),
        chunker=StructureChunker(max_tokens=60, overlap=5), **kw,
    )


def workbook(rows: int = 50) -> bytes:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "People"
    ws.append(["Name", "Department", "Floor"])
    for i in range(rows):
        ws.append([f"Person {i}", "Ops" if i % 2 else "Sales", i])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# --------------------------------------------------------------------------- ids, metadata


def test_ids_are_prefixed_sortable_ulids() -> None:
    assert re.fullmatch(r"doc_[0-9A-HJKMNP-TV-Z]{26}", new_id("doc"))
    assert len({new_ulid() for _ in range(200)}) == 200
    assert make_citation("doc_1", 2) == "doc_1#2" and make_citation("doc_1", None) == "doc_1"


def test_metadata_is_stored_as_strings_and_lists_of_strings() -> None:
    from datetime import date

    out = normalize_metadata({"a": "x", "n": 3, "f": 1.5, "d": date(2024, 1, 2), "l": ["x", 2], "s": {"b", "a"}})
    assert out == {"a": "x", "n": "3", "f": "1.5", "d": "2024-01-02", "l": ["x", "2"], "s": ["a", "b"]}
    for bad in ({"k": True}, {"k": None}, {"k": {"x": 1}}, {"k": [["x"]]}, {1: "x"}):
        with pytest.raises(InvalidMetadata):
            normalize_metadata(bad)  # type: ignore[arg-type]
    assert system_metadata("doc_1", "T", None, "text/plain") == {"doc_id": "doc_1", "title": "T", "content_type": "text/plain"}


# --------------------------------------------------------------------------- ingestion


async def test_chunk_metadata_is_the_document_metadata_plus_the_system_keys() -> None:
    p = pipeline()
    report = await p.ingest(
        b"# Refunds\n\nAnnual plans can be refunded.", filename="r.md", external_id="faq/r.md",
        metadata={"team": "hr", "title": "spoofed", "doc_id": "spoofed", "allowed_roles": ["public"]},
    )
    (doc_id,) = report.document_ids
    (hit,) = (await p.query("annual refunded", mode="keyword")).hits
    assert hit.metadata == {
        "team": "hr", "allowed_roles": ["public"], "doc_id": doc_id, "title": "Refunds", "source": "faq/r.md",
        "content_type": "text/markdown",
    }
    no_external = await p.ingest(b"# Other\n\nShipping takes two days.", filename="o.md")
    (h2,) = (await p.query("shipping", mode="keyword")).hits
    assert "source" not in h2.metadata and h2.metadata["doc_id"] == no_external.document_ids[0]


async def test_same_content_under_another_name_is_a_duplicate_and_embeds_nothing() -> None:
    emb = CountingEmbedder()
    p = pipeline(embedder=emb)
    first = await p.ingest(b"# A\n\nsome policy text", filename="a.md", external_id="a")
    spent = emb.passages
    again = await p.ingest(b"# A\n\nsome policy text", filename="b.md", external_id="b")
    assert again.duplicates == 1 and again.documents == 0 and again.document_ids == first.document_ids
    assert emb.passages == spent
    forced = await p.ingest(b"# A\n\nsome policy text", filename="a.md", external_id="a", force=True)
    assert forced.documents == 1 and emb.passages > spent


async def test_a_changed_document_with_the_same_external_id_is_replaced_in_place() -> None:
    idx = AssigningIndex()
    p = pipeline(idx)
    first = await p.ingest(b"# R\n\nannual plans can be refunded", filename="r.md", external_id="r")
    (doc_id,) = first.document_ids
    assert re.fullmatch(r"doc_[0-9A-HJKMNP-TV-Z]{26}", doc_id)  # the index assigns ids: ULIDs, not hashes
    second = await p.ingest(b"# R\n\nno refunds anymore", filename="r.md", external_id="r")
    assert second.document_ids == [doc_id] and second.documents == 1
    assert idx.count() == 1 and not await idx.keyword_search("annual", 5)
    chunk_ids = [c.chunk_id for c in await idx.keyword_search("refunds", 5)]
    assert chunk_ids and all(c.startswith("chk_") for c in chunk_ids)
    assert all(s["chunks"][0].id is None for s in idx.stored)  # ingestion leaves the chunk ids to the index


async def test_a_row_that_is_still_processing_is_re_ingested_not_reported_as_a_duplicate() -> None:
    """The service creates the document row (status ``processing``) before it ingests it."""

    class Existing(AssigningIndex):
        async def find_document(self, *, doc_id: str | None = None, external_id: str | None = None, content_hash: str | None = None) -> Any:
            return {"id": "doc_given", "content_hash": content_hash, "status": "processing", "chunk_count": 0}

    idx = Existing()
    report = await pipeline(idx).ingest(b"# R\n\ntext", filename="r.md", external_id="r")
    assert report.documents == 1 and report.document_ids == ["doc_given"] and idx.stored[0]["document"].id == "doc_given"


async def test_titles_come_from_the_html_title_the_first_heading_or_the_file_name() -> None:
    p = pipeline()
    html = await p.ingest(b"<html><head><title>Billing FAQ</title></head><body><h1>Intro</h1><p>refund text</p></body></html>", filename="x.html")
    plain = await p.ingest(b"# Handbook\n\nonboarding text", filename="h.md")
    bare = await p.ingest(b"just words about shipping", filename="notes.txt")
    explicit = await p.ingest(b"# Ignored\n\nwarranty text", filename="w.md", title="Warranty")
    titles = {d["id"]: d["title"] for d in await p.index.list_documents()}
    assert [titles[i] for i in (html.document_ids[0], plain.document_ids[0], bare.document_ids[0], explicit.document_ids[0])] == [
        "Billing FAQ", "Handbook", "notes.txt", "Warranty",
    ]


async def test_page_count_and_source_name_reach_the_index() -> None:
    class Paged:
        name = "paged"

        def parse(self, content: bytes, content_type: str, filename: str) -> list[Block]:
            return [Block(type="paragraph", text="one", page=1), Block(type="paragraph", text="two", page=3)]

    idx = AssigningIndex()
    p = pipeline(idx, parser=Paged())
    await p.ingest(b"x", filename="a.pdf", source_name="docs")
    assert idx.stored[0]["page_count"] == 3 and idx.stored[0]["source_name"] == "docs"


# --------------------------------------------------------------------------- spreadsheets


async def test_a_workbook_with_50_rows_gives_50_row_chunks_that_start_with_their_header_names() -> None:
    p = pipeline()
    report = await p.ingest(workbook(50), filename="people.xlsx", external_id="people.xlsx")
    assert report.chunks == 50
    hits = (await p.query("Person 7", mode="keyword", top_k=50)).hits
    assert hits[0].text == "Name: Person 7; Department: Ops; Floor: 7"
    chunks = [h for h in (await p.query("Person Ops Sales", mode="keyword", top_k=50)).hits]
    assert len(chunks) == 50
    assert all(re.match(r"Name: Person \d+; Department: (Ops|Sales); Floor: \d+$", h.text) for h in chunks)
    seven = next(h for h in chunks if h.text.startswith("Name: Person 7;"))
    assert seven.heading_path == ["People"] and seven.metadata["sheet"] == "People" and seven.metadata["row"] == "9"


def test_a_row_block_is_always_a_chunk_of_its_own() -> None:
    blocks = [
        Block(type="heading", text="Sheet", level=2),
        Block(type="paragraph", text="intro"),
        Block(type="row", text="A: 1; B: 2", metadata={"sheet": "Sheet", "row": "2"}),
        Block(type="row", text="A: 3; B: 4", metadata={"sheet": "Sheet", "row": "3"}),
        Block(type="paragraph", text="outro"),
    ]
    chunks = StructureChunker(max_tokens=400, overlap=10).chunk(blocks)
    assert [c.text for c in chunks] == ["intro", "A: 1; B: 2", "A: 3; B: 4", "outro"]
    assert [c.metadata for c in chunks] == [{}, {"sheet": "Sheet", "row": "2"}, {"sheet": "Sheet", "row": "3"}, {}]
    assert all(c.heading_path == ["Sheet"] for c in chunks)


# --------------------------------------------------------------------------- chunking rules


def test_a_long_table_is_split_by_rows_with_its_header_and_separator_repeated() -> None:
    rows = ["| part | price |", "| --- | --- |"] + [f"| p{i} | {i} |" for i in range(40)]
    chunks = StructureChunker(max_tokens=40, overlap=4).chunk([Block(type="table", text="\n".join(rows))])
    assert len(chunks) > 2
    assert all(c.text.startswith("| part | price |\n| --- | --- |\n| p") for c in chunks)
    body = "\n".join(c.text for c in chunks)
    assert all(f"| p{i} |" in body for i in range(40))


def test_a_table_that_fits_stays_whole_and_the_page_is_the_first_blocks() -> None:
    table = "| a | b |\n| --- | --- |\n| 1 | 2 |"
    (chunk,) = StructureChunker(max_tokens=100).chunk(
        [Block(type="table", text=table, page=4), Block(type="paragraph", text="after", page=5)]
    )
    assert chunk.text == table + "\n\nafter" and chunk.page == 4


def test_chunks_are_counted_with_the_embedders_tokenizer_once_bound() -> None:
    class TwoTokensPerWord:
        def count_tokens(self, text: str) -> int:
            return 2 * len(text.split())

    chunker = StructureChunker(max_tokens=50, overlap=0)
    blocks = [Block(type="paragraph", text="word " * 40)]
    default = chunker.chunk(blocks)
    chunker.bind_embedder(TwoTokensPerWord())
    bound = chunker.chunk(blocks)
    assert len(bound) > len(default) and all(c.token_count is not None and c.token_count <= 50 for c in bound)
    chunker.bind_embedder(object())  # an embedder without a tokenizer leaves the counter as it is
    assert len(chunker.chunk(blocks)) == len(bound)


def test_the_heading_path_is_prefixed_when_embedding_not_stored_in_the_text() -> None:
    chunk = Chunk(text="body text", heading_path=["Refunds", "Annual plans"])
    assert embedding_text(chunk) == "Refunds > Annual plans\nbody text" and chunk.text == "body text"
    assert embedding_text(Chunk(text="body")) == "body"


def test_chunk_settings_must_leave_32_tokens_below_the_embedding_limit() -> None:
    validate_chunk_settings(480, 64, 512)
    validate_chunk_settings(1000, 10, None)
    for size, overlap, limit in ((481, 64, 512), (480, 480, 512), (300, -1, 512)):
        with pytest.raises(ConfigurationError) as err:
            validate_chunk_settings(size, overlap, limit)
        assert err.value.code == "INVALID_CHUNK_SETTINGS"


async def test_a_pipeline_checks_the_chunk_size_against_its_embedders_limit() -> None:
    class Limited(HashEmbedder):
        max_input_tokens = 512

    ok = Pipeline("kb", embedder=Limited(), index=InMemoryIndex(), chunker=StructureChunker(max_tokens=480, overlap=64))
    await ok.setup()
    too_big = Pipeline("kb", embedder=Limited(), index=InMemoryIndex(), chunker=StructureChunker(max_tokens=500, overlap=10))
    with pytest.raises(ConfigurationError, match="exceeds"):
        await too_big.setup()
    overridden = Pipeline("kb", embedder=Limited(), index=InMemoryIndex(), chunk_settings={"max_tokens": 510, "overlap": 5})
    with pytest.raises(ConfigurationError, match="exceeds"):
        await overridden.setup()


# --------------------------------------------------------------------------- embedding (fastembed)


class FakeTextEmbedding:
    instances: list[FakeTextEmbedding] = []

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.calls: list[tuple[str, Any, Any]] = []
        self.model = types.SimpleNamespace(tokenizer=types.SimpleNamespace(encode=self._encode))
        FakeTextEmbedding.instances.append(self)

    @staticmethod
    def _encode(text: str, add_special_tokens: bool = True) -> Any:
        return types.SimpleNamespace(ids=list(range(len(text.split()) * 2)))

    def passage_embed(self, texts: Sequence[str], batch_size: int = 256) -> Any:
        self.calls.append(("passage", list(texts), batch_size))
        return iter([[3.0, 4.0] for _ in texts])

    def query_embed(self, query: str) -> Any:
        self.calls.append(("query", query, None))
        return iter([[3.0, 4.0]])

    def embed(self, texts: Sequence[str], batch_size: int = 256) -> Any:
        return iter([[3.0, 4.0] for _ in texts])


@pytest.fixture
def fake_fastembed(monkeypatch: pytest.MonkeyPatch) -> type[FakeTextEmbedding]:
    FakeTextEmbedding.instances.clear()
    module = types.ModuleType("fastembed")
    module.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    return FakeTextEmbedding


async def test_fastembed_prefixes_queries_not_passages_and_normalizes(fake_fastembed: type[FakeTextEmbedding]) -> None:
    e = FastEmbedEmbedder()
    assert e.model_name == "BAAI/bge-small-en-v1.5" and e.dimensions == 384 and e.batch_size == 32 and e.max_input_tokens == 512
    assert e.count_tokens("three small words") == 3  # no model loaded yet: the fallback counter
    await e.ensure_setup()
    assert e.count_tokens("three small words") == 6  # the model's tokenizer
    assert await e.embed_passages(["a", "b"]) == [[0.6, 0.8], [0.6, 0.8]]
    assert await e.embed_query("refund window") == [0.6, 0.8]
    (engine,) = fake_fastembed.instances
    assert engine.calls[0] == ("passage", ["a", "b"], 32)  # no prefix on passages, batches of 32
    assert engine.calls[1] == ("query", "Represent this sentence for searching relevant passages: refund window", None)


async def test_fastembed_query_prefix_is_for_bge_and_can_be_set(fake_fastembed: type[FakeTextEmbedding]) -> None:
    other = FastEmbedEmbedder("intfloat/multilingual-e5-large")
    assert other.query_prefix == "" and other.max_input_tokens == 512 and other.dimensions == 1024
    assert FastEmbedEmbedder("nomic-ai/nomic-embed-text-v1.5").max_input_tokens == 8192
    custom = FastEmbedEmbedder("intfloat/multilingual-e5-large", query_prefix="query: ")
    await custom.ensure_setup()
    await custom.embed_query("x")
    assert fake_fastembed.instances[-1].calls[-1][1] == "query: x"
    assert FastEmbedEmbedder(query_prefix="").query_prefix == ""
    assert FastEmbedEmbedder().to_spec() == {"type": "fastembed", "model": "BAAI/bge-small-en-v1.5", "batch_size": 32}


# --------------------------------------------------------------------------- retrieval parameters


def hit(chunk_id: str, **kw: Any) -> Hit:
    return Hit(chunk_id=chunk_id, document_id="d", text=chunk_id, score=1.0, **kw)


def test_rrf_with_names_reports_ranks_and_breaks_ties_by_the_vector_rank() -> None:
    a, b, c, d = hit("A"), hit("B"), hit("C"), hit("D")
    fused = rrf_fuse([[a, b, c], [b, a, d]], names=["vector", "keyword"])
    # A (v1, k2) and B (v2, k1) tie on 1/61 + 1/62, and so do C (v3) and D (k3): the vector rank decides
    assert [h.chunk_id for h in fused] == ["A", "B", "C", "D"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62) and fused[2].score == pytest.approx(1 / 63)
    assert [h.ranks for h in fused] == [{"vector": 1, "keyword": 2}, {"vector": 2, "keyword": 1}, {"vector": 3}, {"keyword": 3}]
    keyword_first = rrf_fuse([[b, a], [a, b]], names=["keyword", "vector"])
    assert [h.chunk_id for h in keyword_first] == ["A", "B"]  # ranks swapped: still the better vector rank first
    with pytest.raises(ValueError):
        rrf_fuse([[a]], names=["x", "y"])


def test_candidate_count_and_top_k() -> None:
    assert [candidate_count(k) for k in (1, 8, 12, 13, 50)] == [50, 50, 50, 52, 200]
    assert resolve_top_k(None) == 8 and resolve_top_k(50) == 50
    for bad in (0, 51):
        with pytest.raises(ValueError):
            resolve_top_k(bad)


class SpyIndex(InMemoryIndex):
    def __init__(self) -> None:
        super().__init__()
        self.asked: list[tuple[str, int]] = []

    async def vector_search(self, embedding: list[float], top_k: int, filters: dict[str, Any] | None = None) -> list[Hit]:
        self.asked.append(("vector", top_k))
        return await super().vector_search(embedding, top_k, filters)

    async def keyword_search(self, query: str, top_k: int, filters: dict[str, Any] | None = None) -> list[Hit]:
        self.asked.append(("keyword", top_k))
        return await super().keyword_search(query, top_k, filters)


async def test_each_branch_fetches_max_50_and_4_times_top_k_candidates() -> None:
    spy = SpyIndex()
    p = pipeline(spy)
    await p.ingest(b"# A\n\nrefund policy text", filename="a.md")
    for top_k in (3, 8, 20):
        spy.asked.clear()
        await p.query("refund policy", top_k=top_k)
        assert spy.asked == [("vector", candidate_count(top_k)), ("keyword", candidate_count(top_k))]
    assert candidate_count(20) == 80
    fixed = pipeline(spy, retriever=HybridRetriever(top_k=5, candidates=30))
    await fixed.ingest(b"# A\n\nrefund policy text", filename="a.md")
    spy.asked.clear()
    await fixed.query("refund", top_k=5)
    assert spy.asked == [("vector", 30), ("keyword", 30)]
    assert "candidates" not in HybridRetriever().to_spec()


async def test_hits_carry_ranks_and_citations_in_every_mode() -> None:
    p = pipeline()
    report = await p.ingest(b"# Refunds\n\nannual plans can be refunded within thirty days", filename="r.md", external_id="r")
    (doc_id,) = report.document_ids
    hybrid = (await p.query("annual refunded", mode="hybrid")).hits[0]
    assert hybrid.ranks == {"vector": 1, "keyword": 1} and hybrid.citation == doc_id
    assert (await p.query("annual refunded", mode="vector")).hits[0].ranks == {"vector": 1}
    assert (await p.query("annual refunded", mode="keyword")).hits[0].ranks == {"keyword": 1}
    assert VectorRetriever().capabilities and KeywordRetriever().capabilities


# --------------------------------------------------------------------------- sources


async def test_delete_missing_removes_what_a_source_no_longer_has(tmp_path: Path) -> None:
    (tmp_path / "keep.md").write_text("# Keep\n\nkeep this policy")
    (tmp_path / "gone.md").write_text("# Gone\n\nremove this policy")
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.md").write_text("# X\n\nunrelated source")
    p = pipeline(
        sources=[
            SourceEntry("docs", FolderSource(tmp_path, exclude=["other/*"]), delete_missing=True),
            SourceEntry("elsewhere", FolderSource(other), delete_missing=True),
        ]
    )
    first = await p.ingest_sources()
    assert first.documents == 3 and first.deleted == 0
    (tmp_path / "gone.md").unlink()
    second = await p.ingest_sources()
    assert second.deleted == 1 and second.duplicates == 2
    remaining = {d["external_id"] for d in await p.index.list_documents()}
    assert remaining == {"keep.md", "x.md"}  # the other source's document is not touched
    keep_only = await p.ingest(FolderSource(tmp_path, exclude=["other/*"]), source_name="docs")  # without delete_missing nothing goes
    assert keep_only.deleted == 0


async def test_source_metadata_rules_apply_to_that_source_only(tmp_path: Path) -> None:
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "a.md").write_text("# A\n\npolicy text here")
    p = pipeline(
        sources=[SourceEntry("s", FolderSource(tmp_path), {"team": "hr"}, [{"path_regex": "/policies/", "set": {"kind": "policy"}}])]
    )
    await p.ingest_sources()
    (hit_,) = (await p.query("policy text", mode="keyword")).hits
    assert hit_.metadata["kind"] == "policy" and hit_.metadata["team"] == "hr"
    other = pipeline()
    await other.ingest(FolderSource(tmp_path))
    assert "kind" not in (await other.query("policy text", mode="keyword")).hits[0].metadata


def test_delete_missing_is_a_source_option_of_the_spec() -> None:
    doc = {
        "apiVersion": "atliq.rag/v1", "kind": "Pipeline", "metadata": {"name": "kb"},
        "spec": {
            "embedder": {"type": "hash"}, "index": {"type": "memory"},
            "sources": [{"type": "folder", "name": "docs", "config": {"path": "."}, "delete_missing": True}],
        },
    }
    assert validate_pipeline_spec(doc).ok
    built = pipeline_from_spec(doc)
    assert built.sources[0].delete_missing is True
    assert built.to_spec()["spec"]["sources"][0]["delete_missing"] is True
    plain = {**doc, "spec": {**doc["spec"], "sources": [{"type": "folder", "name": "docs", "config": {"path": "."}}]}}
    assert "delete_missing" not in pipeline_from_spec(plain).to_spec()["spec"]["sources"][0]
    per_source = {**doc, "spec": {**doc["spec"], "sources": [{"type": "folder", "name": "d", "config": {}, "metadata_rules": []}]}}
    assert not validate_pipeline_spec(per_source).ok  # the spec has one pipeline-wide metadata_rules list
    ruled = pipeline_from_spec(doc)
    ruled.sources[0].metadata_rules = [{"path_regex": "x", "set": {"a": "b"}}]
    with pytest.raises(NotSpecCompatible):
        ruled.to_spec()


def html_response(body: str) -> httpx.Response:
    return httpx.Response(200, text=body, headers={"content-type": "text/html"})


@respx.mock
async def test_crawl_honours_robots_sends_its_user_agent_and_uses_url_paths_as_ids() -> None:
    robots = respx.get("http://site.test/robots.txt").mock(
        return_value=httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")
    )
    respx.get("http://site.test/").mock(return_value=html_response('<a href="/a.html">a</a><a href="/private/x.html">p</a>'))
    respx.get("http://site.test/a.html").mock(return_value=html_response("<h1>A</h1>"))
    secret = respx.get("http://site.test/private/x.html").mock(return_value=html_response("<h1>secret</h1>"))
    docs = [d async for d in CrawlSource("http://site.test/").items()]
    assert [(d.external_id, d.source) for d in docs] == [("/", "http://site.test/"), ("/a.html", "http://site.test/a.html")]
    assert not secret.called and docs[0].metadata == {}
    assert robots.calls[0].request.headers["user-agent"] == CRAWL_USER_AGENT
    assert all(c.request.headers["user-agent"] == CRAWL_USER_AGENT for c in respx.calls)


@respx.mock
async def test_crawl_follows_directory_index_lists_and_keeps_files_that_match_include() -> None:
    respx.get("http://site.test/robots.txt").mock(return_value=httpx.Response(404))
    index = '<html><body><h1>Index of /</h1><a href="../">../</a><a href="handbook.pdf">handbook.pdf</a><a href="notes.txt">notes.txt</a><a href="warranty.md">warranty.md</a></body></html>'
    respx.get("http://site.test/").mock(return_value=html_response(index))
    respx.get("http://site.test/handbook.pdf").mock(return_value=httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}))
    skipped = respx.get("http://site.test/notes.txt").mock(return_value=httpx.Response(200, text="n"))
    respx.get("http://site.test/warranty.md").mock(return_value=httpx.Response(200, text="# W", headers={"content-type": "application/octet-stream"}))
    docs = [d async for d in CrawlSource("http://site.test/", include=["*.pdf", "*.md"]).items()]
    assert [d.external_id for d in docs] == ["/", "/handbook.pdf", "/warranty.md"]
    assert not skipped.called  # a file that is not wanted is not even fetched
    assert docs[1].content_type == "application/pdf" and docs[2].content_type == "text/markdown"  # guessed from the name


@respx.mock
async def test_crawl_same_origin_depth_and_defaults() -> None:
    respx.get("http://site.test/robots.txt").mock(return_value=httpx.Response(404))
    respx.get("http://site.test/").mock(return_value=html_response('<a href="http://other.test/x">o</a>'))
    other = respx.get("http://other.test/x").mock(return_value=html_response("<h1>X</h1>"))
    respx.get("http://other.test/robots.txt").mock(return_value=httpx.Response(404))
    assert [d.external_id async for d in CrawlSource("http://site.test/").items()] == ["/"] and not other.called
    both = [d.source async for d in CrawlSource("http://site.test/", same_origin=False).items()]
    assert both == ["http://site.test/", "http://other.test/x"]
    spec = CrawlSource("http://site.test/").to_spec()
    assert (spec["max_pages"], spec["max_depth"], spec["same_origin"]) == (200, 3, True)


# --------------------------------------------------------------------------- parsers


def test_html_keeps_form_text_drops_scripts_and_navigation_and_tags_the_title() -> None:
    html = (
        "<html><head><title>Guide</title><style>p{}</style></head><body><header>site</header><nav>menu</nav>"
        "<h1>Real heading</h1><form><p>Form text</p></form><footer>foot</footer><script>x()</script></body></html>"
    )
    blocks = LightParser().parse(html.encode(), "text/html", "g.html")
    assert blocks[0].metadata == {"role": "title"} and blocks[0].text == "Guide"
    joined = " ".join(b.text for b in blocks)
    assert "Form text" in joined and "site" not in joined and "menu" not in joined and "foot" not in joined and "x()" not in joined


class FakePdfPage:
    def __init__(self, lines: list[tuple[str, float, float, float]]) -> None:
        self.lines = lines

    def extract_text_lines(self, return_chars: bool = False) -> list[dict[str, Any]]:
        return [
            {"text": t, "top": top, "bottom": bottom, "chars": [{"text": "x", "size": size}] * 3}
            for t, size, top, bottom in self.lines
        ]


def fake_pdfplumber(pages: list[FakePdfPage]) -> types.ModuleType:
    module = types.ModuleType("pdfplumber")

    class Pdf:
        def __init__(self) -> None:
            self.pages = pages

        def __enter__(self) -> Pdf:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    module.open = lambda stream: Pdf()  # type: ignore[attr-defined]
    return module


def test_pdf_headings_are_lines_with_a_font_size_above_the_page_median(monkeypatch: pytest.MonkeyPatch) -> None:
    page1 = FakePdfPage(
        [
            ("Refund policy", 20.0, 50, 70),
            ("Annual plans can be refunded", 10.0, 80, 92),
            ("within thirty days.", 10.0, 93, 105),
            ("Eligibility", 14.0, 130, 146),
            ("Monthly plans are not refundable.", 10.0, 150, 162),
            ("a long gap above this paragraph", 10.0, 200, 212),
            ("- first", 10.0, 230, 242),
            ("- second", 10.0, 243, 255),
        ]
    )
    page2 = FakePdfPage([("Contact support for help.", 10.0, 50, 62), ("Or write to us.", 10.0, 63, 75)])
    monkeypatch.setitem(sys.modules, "pdfplumber", fake_pdfplumber([page1, page2]))
    blocks = LightParser().parse(b"%PDF", "application/pdf", "p.pdf")
    assert [(b.type, b.level, b.page, b.text) for b in blocks] == [
        ("heading", 1, 1, "Refund policy"),
        ("paragraph", None, 1, "Annual plans can be refunded within thirty days."),
        ("heading", 2, 1, "Eligibility"),
        ("paragraph", None, 1, "Monthly plans are not refundable."),
        ("paragraph", None, 1, "a long gap above this paragraph"),
        ("list", None, 1, "- first\n- second"),
        ("paragraph", None, 2, "Contact support for help. Or write to us."),
    ]
    assert [b.page for b in LightParser(max_pages=1).parse(b"%PDF", "application/pdf", "p.pdf")][-1] == 1


def test_pdf_falls_back_to_pypdf_when_pdfplumber_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from .test_chunkers_parsers import _pdf

    module = types.ModuleType("pdfplumber")

    def boom(stream: Any) -> Any:
        raise RuntimeError("cannot read this file")

    module.open = boom  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pdfplumber", module)
    blocks = LightParser().parse(_pdf(["Page one text"]), "application/pdf", "a.pdf")
    assert [(b.text, b.page) for b in blocks] == [("Page one text", 1)]


def test_pdfplumber_reads_a_real_pdf_with_a_larger_heading() -> None:
    pytest.importorskip("pdfplumber")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
    ]
    stream = b"BT /F1 24 Tf 72 720 Td (Refund policy) Tj ET BT /F1 11 Tf 72 680 Td (Annual plans can be refunded.) Tj ET"
    objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = io.BytesIO(b"%PDF-1.4\n")
    out.seek(0, 2)
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    blocks = LightParser().parse(out.getvalue(), "application/pdf", "r.pdf")
    assert (blocks[0].type, blocks[0].text, blocks[0].level) == ("heading", "Refund policy", 1)
    assert blocks[1].type == "paragraph" and "Annual plans" in blocks[1].text


# --------------------------------------------------------------------------- spans


async def test_a_query_is_a_retrieval_span_with_embed_and_db_query_children() -> None:
    tracer = RecordingTracer()
    ctx = PipelineContext(trace=tracer)
    p = pipeline()
    await p.ingest(b"# A\n\nrefund policy text", filename="a.md")
    await p.query("secret refund question", top_k=4, ctx=ctx)
    (root,) = tracer.named("retrieval kb")
    assert root.attributes["gen_ai.operation.name"] == "retrieval"
    assert root.attributes["gen_ai.data_source.id"] == "kb" and root.attributes["gen_ai.retrieval.top_k"] == 4
    children = [s for s in tracer.spans if s.parent_id == root.span_id]
    assert sorted(s.name for s in children) == ["db.query", "db.query", "embed"]
    assert "gen_ai.retrieval.query.text" not in root.attributes  # content only when capture is on
    capturing = RecordingTracer(capture_content=True)
    await p.query("secret refund question", ctx=PipelineContext(trace=capturing))
    assert capturing.named("retrieval kb")[0].attributes["gen_ai.retrieval.query.text"] == "secret refund question"
    flagged = pipeline(capture_content=True)
    await flagged.ingest(b"# A\n\nrefund", filename="a.md")
    own = RecordingTracer()
    await flagged.query("refund", ctx=PipelineContext(trace=own))
    assert own.named("retrieval kb")[0].attributes["gen_ai.retrieval.query.text"] == "refund"


async def test_the_data_source_id_is_the_collection_id_when_the_index_knows_it() -> None:
    idx = InMemoryIndex()
    idx.collection_id = "col_01J"  # type: ignore[attr-defined]
    p = pipeline(idx)
    await p.ingest(b"# A\n\ntext", filename="a.md")
    tracer = RecordingTracer()
    await p.query("text", ctx=PipelineContext(trace=tracer))
    assert tracer.named("retrieval kb")[0].attributes["gen_ai.data_source.id"] == "col_01J"


async def test_the_answer_is_a_chat_span_with_usage() -> None:
    tracer = RecordingTracer()
    model = MockModel([text("Annual plans are refundable [1].")], name="stub-model")
    p = pipeline(answerer=NumberedCitationAnswerer(model))
    await p.ingest(b"# R\n\nannual plans are refundable", filename="r.md")
    await p.answer("refund?", ctx=PipelineContext(trace=tracer))
    (chat,) = tracer.named(attr.chat_span("stub-model"))
    assert chat.attributes[attr.OPERATION] == "chat" and attr.INPUT_MESSAGES not in chat.attributes
    assert attr.USAGE_INPUT_TOKENS in chat.attributes
    assert tracer.named("retrieval kb")  # the retrieval and the chat are in one trace
    captured = RecordingTracer(capture_content=True)
    model2 = MockModel([text("x")], name="stub-model")
    p.answerer = NumberedCitationAnswerer(model2)
    await p.answer("refund?", ctx=PipelineContext(trace=captured))
    assert "Excerpts:" in captured.named("chat")[0].attributes[attr.INPUT_MESSAGES]


async def test_spans_reach_the_opentelemetry_api_without_a_tracer_in_the_context(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from atliq.rag.engine import telemetry

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(telemetry.otel_trace, "get_tracer", lambda *a, **k: provider.get_tracer("test"))
    p = pipeline()
    await p.ingest(b"# A\n\nrefund policy", filename="a.md")
    await p.query("refund")
    names = [s.name for s in exporter.get_finished_spans()]
    assert "retrieval kb" in names and "embed" in names and "db.query" in names
