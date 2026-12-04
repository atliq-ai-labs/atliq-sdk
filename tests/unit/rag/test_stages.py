from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from atliq.errors import ConnectorError
from atliq.rag import (
    RRF,
    BytesSource,
    CallableEmbedder,
    CallableReranker,
    CallableSource,
    CallableTransform,
    CrawlSource,
    Document,
    FolderSource,
    FusionRetriever,
    HashEmbedder,
    HostedRetriever,
    HybridRetriever,
    HyDE,
    Identity,
    InMemoryIndex,
    KeywordRetriever,
    LLMReranker,
    MetadataFromPath,
    MultiQuery,
    NoRerank,
    NumberedCitationAnswerer,
    OpenAICompatibleEmbedder,
    Pipeline,
    Rewrite,
    StaticMetadata,
    StructureChunker,
    VectorRetriever,
)
from atliq.rag.engine.query import rrf_fuse
from atliq.rag.protocols import Chunk, Hit
from atliq.rag.stages.answer import REFUSAL_TEXT, SYSTEM_PROMPT, cited_markers
from atliq.rag.stages.embedders import cosine
from atliq.testing import MockModel, text

DOCS = {
    "policies/refunds.md": "# Refunds\n\nAnnual plans can be refunded within 30 days. Monthly plans are not refundable.\n",
    "policies/shipping.md": "# Shipping\n\nOrders ship in two business days. Express delivery costs extra.\n",
    "faq/accounts.md": "# Accounts\n\nReset your password from the login page. Contact support for locked accounts.\n",
}


def hit(chunk_id: str, doc: str = "d", text_: str = "t", score: float = 0.0, **md: Any) -> Hit:
    return Hit(chunk_id=chunk_id, document_id=doc, text=text_, score=score, metadata=md)


async def loaded_pipeline(**kw: Any) -> Pipeline:
    p = Pipeline(
        "kb",
        embedder=HashEmbedder(),
        index=InMemoryIndex(),
        chunker=StructureChunker(max_tokens=80, overlap=8),
        enrichers=[MetadataFromPath([{"path_regex": "/([^/]+)/", "set": {"area": "$1"}}])],
        **kw,
    )
    for path, content in DOCS.items():
        await p.ingest(content.encode(), filename=path.rsplit("/", 1)[1], source=path, external_id=path)
    return p


# --------------------------------------------------------------------------- embedders


async def test_hash_embedder_is_deterministic_normalized_and_lexically_meaningful() -> None:
    e = HashEmbedder(dimensions=128)
    a1, a2 = await e.embed_passages(["annual refund policy", "annual refund policy"])
    assert a1 == a2 and len(a1) == 128
    assert abs(sum(x * x for x in a1) - 1.0) < 1e-9
    q = await e.embed_query("refund policy for annual plans")
    related, other = await e.embed_passages(["annual refund policy", "express delivery shipping cost"])
    assert cosine(q, related) > cosine(q, other)
    assert await HashEmbedder(128).embed_query("x") == await HashEmbedder(128).embed_query("x")


@respx.mock
async def test_openai_compatible_embedder_batches_orders_and_hides_key() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append({"auth": request.headers["authorization"], "input": body["input"], "model": body["model"]})
        data = [{"index": i, "embedding": [float(len(t)), 0.0]} for i, t in enumerate(body["input"])]
        return httpx.Response(200, json={"data": list(reversed(data))})

    respx.post("http://emb.test/v1/embeddings").mock(side_effect=handler)
    e = OpenAICompatibleEmbedder("http://emb.test/v1", api_key="sk-secret", model="m", batch_size=2)
    vectors = await e.embed_passages(["a", "bb", "ccc"])
    assert vectors == [[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]] and e.dimensions == 2
    assert [c["input"] for c in calls] == [["a", "bb"], ["ccc"]]
    assert calls[0]["auth"] == "Bearer sk-secret"
    assert "sk-secret" not in repr(e) and "sk-secret" not in repr(e.config)


@respx.mock
async def test_openai_compatible_embedder_errors() -> None:
    respx.post("http://emb.test/v1/embeddings").mock(return_value=httpx.Response(503, text="busy"))
    e = OpenAICompatibleEmbedder("http://emb.test/v1")
    with pytest.raises(ConnectorError) as err:
        await e.embed_query("x")
    assert err.value.retryable


async def test_callable_embedder() -> None:
    e = CallableEmbedder(lambda texts: [[float(len(t)), 1.0] for t in texts], dimensions=2)
    assert await e.embed_query("abc") == [3.0, 1.0]
    assert e.dimensions == 2


# --------------------------------------------------------------------------- index


async def test_in_memory_index_search_replace_delete() -> None:
    p = await loaded_pipeline()
    idx: InMemoryIndex = p.index
    assert idx.count() == 3 and len(await idx.list_documents()) == 3
    hits = await idx.keyword_search("refunded annual plans", 5)
    assert hits[0].source == "policies/refunds.md" and hits[0].score > 0
    assert all(a.score >= b.score for a, b in zip(hits, hits[1:], strict=False))
    emb = await p.embedder.embed_query("password reset login")
    vec = await idx.vector_search(emb, 2)
    assert vec[0].source == "faq/accounts.md" and len(vec) == 2
    assert vec[0].metadata["area"] == "faq"
    # replace: same external_id, new content, old chunks gone
    await p.ingest(b"# Refunds\n\nNo refunds at all.\n", filename="refunds.md", source="policies/refunds.md", external_id="policies/refunds.md")
    assert idx.count() == 3
    assert not await idx.keyword_search("annual", 5)
    (info,) = [d for d in await idx.list_documents() if d["external_id"] == "policies/refunds.md"]
    await idx.delete(info["id"])
    assert idx.count() == 2
    assert await idx.get("missing") is None


async def test_in_memory_index_filters_and_errors() -> None:
    p = await loaded_pipeline()
    idx: InMemoryIndex = p.index
    emb = await p.embedder.embed_query("plans orders accounts")
    hits = await idx.vector_search(emb, 10, {"area": "policies"})
    assert {h.metadata["area"] for h in hits} == {"policies"} and len(hits) == 2
    assert await idx.keyword_search("password", 5, {"area": {"ne": "faq"}}) == []
    with pytest.raises(ConnectorError, match="invalid filter"):
        await idx.vector_search(emb, 3, {"area": {"between": [1, 2]}})
    with pytest.raises(ValueError):
        await idx.upsert(Document(content=b"x"), [Chunk(text="a")], [])


# --------------------------------------------------------------------------- fusion and retrievers


def test_rrf_hand_computed() -> None:
    a, b, c = hit("A"), hit("B"), hit("C")
    fused = rrf_fuse([[a, b, c], [b, a]], k=60)
    assert [h.chunk_id for h in fused] == ["A", "B", "C"]  # A and B tie (1/61+1/62): first seen wins
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[2].score == pytest.approx(1 / 63)
    weighted = rrf_fuse([[a, b], [b, a]], k=10, weights=[2.0, 1.0])
    assert [h.chunk_id for h in weighted] == ["A", "B"]
    assert weighted[0].score == pytest.approx(2 / 11 + 1 / 12) and weighted[1].score == pytest.approx(2 / 12 + 1 / 11)
    assert rrf_fuse([[hit("x1", text_="Same  text")], [hit("x2", text_="same text")]], key="text")[0].score == pytest.approx(2 / 61)
    with pytest.raises(ValueError):
        rrf_fuse([[a]], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        RRF(k=0)


async def test_hybrid_vector_keyword_modes_and_top_k() -> None:
    p = await loaded_pipeline()
    for mode in ("hybrid", "vector", "keyword"):
        res = await p.query("refund annual plans", top_k=2, mode=mode)
        assert res.mode == mode and 1 <= len(res.hits) <= 2
        assert res.hits[0].source == "policies/refunds.md"
        assert all(a.score >= b.score for a, b in zip(res.hits, res.hits[1:], strict=False))
    with pytest.raises(Exception, match="unknown retrieval mode"):
        await p.query("x", mode="bogus")


async def test_retrievers_need_binding_and_check_filters() -> None:
    with pytest.raises(Exception, match="not bound"):
        await VectorRetriever().retrieve(["q"], None, 3, None)
    p = await loaded_pipeline()
    kr = KeywordRetriever()
    kr.bind(p.index, p.embedder)
    assert (await kr.retrieve(["password"], {"area": "faq"}, 3, None))[0].source == "faq/accounts.md"
    with pytest.raises(ConnectorError, match="invalid filter"):
        await kr.retrieve(["x"], {"a": {"nope": 1}}, 3, None)


class _FakeHosted:
    name = "remote"

    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.seen: list[Any] = []

    async def query(self, query: str, **kw: Any) -> Any:
        from atliq.rag import QueryResult

        self.seen.append((query, kw))
        return QueryResult(query=query, hits=self.hits)


async def test_hosted_retriever_declares_and_enforces_capabilities() -> None:
    fake = _FakeHosted([hit("r1", score=0.9), hit("r2", score=0.5)])
    r = HostedRetriever(fake, top_k=2)  # type: ignore[arg-type]
    assert set(r.capabilities["filters"]) >= {"eq", "any_of"} and "$or" not in r.capabilities["filters"]
    hits = await r.retrieve(["q"], {"allowed_roles": {"any_of": ["public"]}}, 2, None)
    assert [h.chunk_id for h in hits] == ["r1", "r2"] and fake.seen[0][1]["filters"] == {"allowed_roles": {"any_of": ["public"]}}
    with pytest.raises(ConnectorError, match=r"\$or"):
        await r.retrieve(["q"], {"$or": [{"a": 1}, {"b": 2}]}, 2, None)


async def test_fusion_retriever_combines_local_and_hosted() -> None:
    p = await loaded_pipeline()
    local = HybridRetriever(top_k=3)
    local.bind(p.index, p.embedder)
    remote_hit = hit("remote-1", doc="r", text_="Annual plans can be refunded within 30 days. Monthly plans are not refundable.")
    hosted = HostedRetriever(_FakeHosted([remote_hit, hit("remote-2", text_="Something else entirely")]))  # type: ignore[arg-type]
    fusion = FusionRetriever([local, hosted], fusion=RRF(k=60, key="text"), top_k=3)
    hits = await fusion.retrieve(["refund annual plans"], None, 3, None)
    assert len(hits) == 3
    # the same passage from both systems is one hit with the summed score
    top = hits[0]
    assert "refunded within 30 days" in top.text and top.score > 1 / 61
    assert set(fusion.capabilities["filters"]) >= {"eq"}
    with pytest.raises(ConnectorError, match=r"\$not"):
        await fusion.retrieve(["q"], {"$not": {"a": 1}}, 3, None)  # hosted cannot honour it: fusion refuses


# --------------------------------------------------------------------------- model stages


async def test_transforms() -> None:
    assert Identity().transform("q", None) == ["q"]
    assert await Rewrite(MockModel([text('"annual plan refund window"\nextra')])).transform("how long to refund?", None) == ["annual plan refund window"]
    assert await Rewrite(MockModel([text("   ")])).transform("keep me", None) == ["keep me"]
    mq = MultiQuery(MockModel([text('["refund window", "refund time limit", "refund window"]')]), n=3)
    assert await mq.transform("refund?", None) == ["refund?", "refund window", "refund time limit"]
    assert await MultiQuery(MockModel([text("- one\n- two")]), n=1).transform("q", None) == ["q", "one"]
    assert await HyDE(MockModel([text("Refunds are available for 30 days.")])).transform("q", None) == ["q", "Refunds are available for 30 days."]
    assert await CallableTransform(lambda q, ctx: [q, q.upper()]).transform("a", None) == ["a", "A"]
    unresolved = Rewrite("default")
    with pytest.raises(Exception, match="not resolved"):
        await unresolved.transform("q", None)


async def test_llm_reranker_orders_by_score_and_survives_bad_replies() -> None:
    hits = [hit("a", text_="alpha", score=0.9), hit("b", text_="beta", score=0.8), hit("c", text_="gamma", score=0.7)]
    reply = text('```json\n{"scores": [{"index": 0, "score": 2}, {"index": 1, "score": 9}, {"index": 2, "score": 5}]}\n```')
    good = MockModel([reply, reply])
    out = await LLMReranker(good).rerank("q", hits, None)
    assert [h.chunk_id for h in out] == ["b", "c", "a"] and out[0].score == 9.0
    assert [h.chunk_id for h in await LLMReranker(good, top_n=1).rerank("q", hits, None)] == ["b"]
    assert await LLMReranker(MockModel([text("no idea")])).rerank("q", hits, None) == hits
    assert await NoRerank().rerank("q", hits, None) == hits
    assert await LLMReranker(MockModel([])).rerank("q", hits[:1], None) == hits[:1]  # nothing to rank: no call
    flipped = await CallableReranker(lambda q, h, ctx: list(reversed(h))).rerank("q", hits, None)
    assert [h.chunk_id for h in flipped] == ["c", "b", "a"]


def test_cited_markers_keep_only_excerpts_that_were_sent() -> None:
    assert cited_markers("A [1, 2] and B [7] and C [2] [0].", 3) == [1, 2]
    assert cited_markers("no markers", 3) == [] and cited_markers("[3] then [1]", 3) == [3, 1]


async def test_answerer_builds_the_prd_prompt_and_drops_citations_that_match_no_excerpt() -> None:
    hits = [
        Hit(chunk_id="c1", document_id="d1", text="Refunds within 30 days.", score=0.9, document_title="Billing FAQ", page=2),
        Hit(chunk_id="c2", document_id="d2", text="Shipping takes two days.", score=0.5, document_title="Shipping"),
    ]
    reply = "Annual plans are refundable for 30 days [1]. Shipping is quick [2, 9]."
    model = MockModel([text(reply), text("I cannot find that in the excerpts.")])
    a = NumberedCitationAnswerer(model, instructions="Answer in one sentence.")
    ans = await a.answer("refund window?", hits)
    assert ans.answer == reply  # the text is left unchanged: [9] stays in it, but cites nothing
    assert [(c.marker, c.chunk_id, c.citation) for c in ans.citations] == [(1, "c1", "d1#2"), (2, "c2", "d2")] and not ans.refused
    system, user = (m.text for m in model.requests[0].messages)
    assert system == SYSTEM_PROMPT + "\nAnswer in one sentence."
    assert SYSTEM_PROMPT.startswith("You answer questions using only the numbered excerpts provided.")
    assert user == (
        "Excerpts:\n[1] (Billing FAQ, p. 2) Refunds within 30 days.\n[2] (Shipping) Shipping takes two days.\n"
        "Question: refund window?"
    )
    no_extra = NumberedCitationAnswerer(MockModel([text("x")]))
    assert no_extra.build_messages("q", hits)[0][0].text == SYSTEM_PROMPT  # no instructions: no extra line
    # a reply that says it cannot find the answer is just an answer: no citations
    other = await a.answer("who won?", hits)
    assert other.citations == []
    empty_model = MockModel([])
    empty = await NumberedCitationAnswerer(empty_model).answer("q", [])  # no hits: the model is not called
    assert empty.answer == REFUSAL_TEXT == "I cannot find this in the indexed documents." and empty.citations == []
    assert empty_model.call_count == 0


# --------------------------------------------------------------------------- sources, enrichers


async def test_folder_source_include_exclude_and_external_ids(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.md").write_text("# X")
    (tmp_path / "a" / "y.txt").write_text("y")
    (tmp_path / "z.md").write_text("# Z")
    (tmp_path / "skip.log").write_text("l")
    src = FolderSource(tmp_path, include=["*.md", "*.txt"], exclude=["a/y.txt"])
    docs = [d async for d in src.items()]
    assert [d.source for d in docs] == ["a/x.md", "z.md"]
    assert docs[0].external_id == "a/x.md" and docs[0].content_type == "text/markdown"
    assert [d.source async for d in FolderSource(tmp_path, recursive=False).items()] == ["skip.log", "z.md"]
    with pytest.raises(ConnectorError):
        [d async for d in FolderSource(tmp_path / "missing").items()]
    assert FolderSource(tmp_path).to_spec() == {"type": "folder", "path": str(tmp_path), "include": ["*"], "exclude": [], "recursive": True}


@respx.mock
async def test_crawl_source_same_host_depth_and_limits() -> None:
    html = lambda body: httpx.Response(200, text=body, headers={"content-type": "text/html"})  # noqa: E731
    respx.get("http://site.test/robots.txt").mock(return_value=httpx.Response(404))
    respx.get("http://site.test/").mock(return_value=html('<a href="/a">a</a><a href="http://other.test/x">o</a><a href="/b">b</a>'))
    respx.get("http://site.test/a").mock(return_value=html('<h1>A</h1><a href="/c">c</a>'))
    respx.get("http://site.test/b").mock(return_value=html("<h1>B</h1>"))
    c_route = respx.get("http://site.test/c").mock(return_value=html("<h1>C</h1>"))
    urls = [d.source async for d in CrawlSource("http://site.test/", max_pages=10, max_depth=1).items()]
    assert urls == ["http://site.test/", "http://site.test/a", "http://site.test/b"] and not c_route.called
    limited = [d.source async for d in CrawlSource("http://site.test/", max_pages=2, max_depth=3).items()]
    assert len(limited) == 2
    only_a = [d.source async for d in CrawlSource("http://site.test/", include=[r"^/a$"], max_depth=1).items()]
    assert "http://site.test/a" in only_a and "http://site.test/b" not in only_a


async def test_bytes_and_callable_sources_and_enrichers() -> None:
    docs = [d async for d in BytesSource(b"hello", filename="h.txt", metadata={"k": "v"}).items()]
    assert docs[0].content == b"hello" and docs[0].metadata == {"k": "v"} and docs[0].content_type == "text/plain"
    given = Document(content=b"x", filename="g.md")
    assert [d async for d in BytesSource(given).items()] == [given]
    assert [d.filename async for d in CallableSource(lambda: [given]).items()] == ["g.md"]

    async def gen() -> Any:
        yield given

    assert [d.filename async for d in CallableSource(lambda: gen()).items()] == ["g.md"]
    rule = MetadataFromPath([{"path_regex": "/policies/([^/]+)/(\\d{4})", "set": {"doc_type": "$1", "year": "${2}"}}])
    d = Document(content=b"", source="policies/refunds/2024-rev.md")
    assert rule.enrich(d, Chunk(text="t")) == {"doc_type": "refunds", "year": "2024"}
    assert rule.enrich(Document(content=b"", source="faq/a.md"), Chunk(text="t")) == {}
    assert StaticMetadata({"team": "hr"}).enrich(d, Chunk(text="t")) == {"team": "hr"}
    with pytest.raises(Exception, match="path_regex"):
        MetadataFromPath([{"set": {}}])
