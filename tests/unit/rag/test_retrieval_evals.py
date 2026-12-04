from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from atliq.agents.context import Principal
from atliq.rag import (
    Client,
    HashEmbedder,
    HybridRetriever,
    InMemoryIndex,
    MandatoryFilters,
    Pipeline,
    PipelineContext,
    StructureChunker,
)
from atliq.rag.protocols import Hit
from atliq.testing import MockModel, text
from atliq.testing.retrieval import (
    MRR,
    ContextPrecision,
    HitRateAtK,
    NDCGAtK,
    RecallAtK,
    RetrievalCase,
    RetrievalDataset,
    RetrievalEvalRunner,
    RetrievalReport,
    matched_entries,
)


def h(doc: str, chunk: str | None = None, **md: Any) -> Hit:
    return Hit(chunk_id=chunk or doc, document_id=doc, text=f"text of {doc}", score=1.0, metadata=md)


RANKING = [h("d1"), h("d2"), h("d3"), h("d4"), h("d5")]
CASE = RetrievalCase(query="q", relevant=["d2", "d5"])


async def score(metric: Any, hits: list[Hit], case: RetrievalCase = CASE) -> float:
    return float(await metric.score(case, hits))


async def test_metrics_match_hand_computed_values() -> None:
    assert await score(RecallAtK(1), RANKING) == 0.0
    assert await score(RecallAtK(2), RANKING) == 0.5
    assert await score(RecallAtK(3), RANKING) == 0.5
    assert await score(RecallAtK(5), RANKING) == 1.0
    assert await score(HitRateAtK(1), RANKING) == 0.0
    assert await score(HitRateAtK(2), RANKING) == 1.0
    assert await score(MRR(), RANKING) == 0.5
    assert await score(MRR(), [h("x"), h("y")]) == 0.0
    # gains 1 at ranks 2 and 5; ideal puts both at ranks 1 and 2
    dcg = 1 / math.log2(3) + 1 / math.log2(6)
    ideal = 1 / math.log2(2) + 1 / math.log2(3)
    assert await score(NDCGAtK(5), RANKING) == pytest.approx(dcg / ideal)
    assert await score(NDCGAtK(2), RANKING) == pytest.approx((1 / math.log2(3)) / ideal)
    assert await score(NDCGAtK(5), [h("d2"), h("d5")]) == pytest.approx(1.0)
    assert RecallAtK(3).name == "recall@3" and NDCGAtK(10).name == "ndcg@10" and MRR().name == "mrr"


async def test_several_chunks_of_one_document_count_once() -> None:
    hits = [h("d2", "d2-a"), h("d2", "d2-b"), h("d5")]
    assert await score(RecallAtK(3), hits) == 1.0
    assert await score(NDCGAtK(3), hits) == pytest.approx((1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))


async def test_relevance_by_id_external_id_source_and_metadata() -> None:
    hit = Hit(chunk_id="c", document_id="d9", text="t", score=1, source="policies/a.md", metadata={"external_id": "ext-1", "doc_type": "policy", "year": 2024})
    assert matched_entries(hit, ["d9", "ext-1", "policies/a.md", "other"]) == {0, 1, 2}
    assert matched_entries(hit, [{"doc_type": "policy"}, {"doc_type": "faq"}, {"year": {"gte": 2024}}]) == {0, 2}
    assert matched_entries(hit, [{"external_id": "ext-1", "doc_type": "policy"}, {"source": "nope"}]) == {0}
    case = RetrievalCase(query="q", relevant=[{"doc_type": "policy"}])
    assert await score(MRR(), [h("x", doc_type="faq"), h("y", doc_type="policy")], case) == 0.5
    assert await score(RecallAtK(3), [], RetrievalCase(query="q", relevant=[])) == 1.0


async def test_context_precision_uses_the_judge_model() -> None:
    judge = MockModel([text('{"verdicts": [true, false, true, true]}'), text("garbage")])
    cp = ContextPrecision(judge, k=4)
    assert await score(cp, RANKING) == 0.75
    assert await score(cp, RANKING) == 0.0
    assert await score(ContextPrecision(MockModel([])), []) == 0.0
    assert "Question: q" in judge.requests[0].messages[1].text


def test_dataset_jsonl_round_trip(tmp_path: Path) -> None:
    ds = RetrievalDataset([CASE, RetrievalCase(query="q2", relevant=[{"doc_type": "faq"}], filters={"tenant": "a"}, ctx=PipelineContext())])
    path = tmp_path / "cases.jsonl"
    ds.to_jsonl(path)
    lines = path.read_text().splitlines()
    assert len(lines) == 2 and "ctx" not in json.loads(lines[1])
    loaded = RetrievalDataset.from_jsonl(path)
    assert len(loaded) == 2 and loaded.cases[1].filters == {"tenant": "a"} and loaded.cases[1].relevant == [{"doc_type": "faq"}]
    path.write_text('{"query": "ok", "relevant": ["a"]}\n{"relevant": []}\n')
    with pytest.raises(ValueError, match=r"cases.jsonl:2"):
        RetrievalDataset.from_jsonl(path)


# --------------------------------------------------------------------------- runner


DOCS = {
    "refunds": "# Refunds\n\nAnnual plans can be refunded within thirty days of purchase.",
    "shipping": "# Shipping\n\nOrders ship within two business days by courier.",
    "passwords": "# Passwords\n\nReset your password from the login page using email.",
}


async def local_pipeline() -> Pipeline:
    p = Pipeline("kb", embedder=HashEmbedder(), index=InMemoryIndex(), chunker=StructureChunker(max_tokens=60, overlap=5), retriever=HybridRetriever(top_k=5))
    for name, content in DOCS.items():
        await p.ingest(content.encode(), filename=f"{name}.md", external_id=name, metadata={"tenant": "a" if name != "passwords" else "b"})
    return p


DATASET = RetrievalDataset(
    [
        RetrievalCase(query="refund annual plan thirty days", relevant=["refunds"]),
        RetrievalCase(query="courier shipping days", relevant=["shipping"]),
        RetrievalCase(query="reset password login", relevant=[{"tenant": "b"}]),
    ]
)


async def test_runner_on_local_pipeline_and_report_diff() -> None:
    p = await local_pipeline()
    metrics = [RecallAtK(3), MRR(), NDCGAtK(3)]
    report = await RetrievalEvalRunner(p, DATASET, metrics).run()
    assert report.means["recall@3"] == 1.0 and report.means["mrr"] == 1.0
    assert [c.query for c in report.cases] == [c.query for c in DATASET] and all(c.error is None for c in report.cases)
    again = RetrievalReport.from_json(report.to_json())
    assert again.means == report.means
    # a change in the pipeline shows its effect: a mandatory filter that excludes tenant b hurts the third case
    p.hooks.pre_query.append(MandatoryFilters.static({"tenant": "a"}))
    worse = await RetrievalEvalRunner(p, DATASET, metrics).run()
    diff = worse.diff(report)
    assert diff.metrics["recall@3"][2] == pytest.approx(-1 / 3) and diff.regressed and not diff.improved
    assert [c["query"] for c in diff.cases] == ["reset password login"]
    assert report.diff(worse).improved


async def test_runner_on_a_custom_retriever_and_with_errors() -> None:
    class Fixed:
        def __init__(self) -> None:
            self.calls: list[Any] = []

        async def retrieve(self, queries: list[str], filters: Any, top_k: int, ctx: Any) -> list[Hit]:
            self.calls.append((queries, filters, top_k))
            if queries[0] == "boom":
                raise RuntimeError("backend down")
            return [h("refunds"), h("shipping")]

    fixed = Fixed()
    ds = RetrievalDataset([RetrievalCase(query="a", relevant=["shipping"], filters={"t": 1}), RetrievalCase(query="boom", relevant=["x"])])
    report = await RetrievalEvalRunner(fixed, ds, [HitRateAtK(2), MRR()], top_k=7).run()
    assert fixed.calls[0] == (["a"], {"t": 1}, 7)
    assert report.cases[0].scores == {"hit_rate@2": 1.0, "mrr": 0.5}
    assert report.cases[1].error == "RuntimeError: backend down" and report.cases[1].scores["mrr"] == 0.0
    assert report.means["mrr"] == 0.25


@respx.mock
async def test_runner_on_a_hosted_pipeline_passes_the_case_context() -> None:
    respx.get("http://rag.test/v1/collections").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "col_handbook", "name": "handbook"}], "next_cursor": None})
    )
    route = respx.post("http://rag.test/v1/collections/col_handbook/query").mock(
        return_value=httpx.Response(200, json={"results": [{"chunk_id": "chk_1", "document_id": "refunds", "text": "t", "score": 1}]})
    )
    pipe = Client("http://rag.test", "k").pipeline("handbook")
    pipe.hooks.pre_query.append(MandatoryFilters(lambda ctx: {"tenant": ctx.principal.claims["tenant"]}))  # type: ignore[union-attr]
    case = RetrievalCase(query="refund", relevant=["refunds"], ctx=PipelineContext(principal=Principal("u", claims={"tenant": "meridian"})))
    report = await RetrievalEvalRunner(pipe, [case], [RecallAtK(1), MRR()], top_k=3).run()
    assert report.means == {"recall@1": 1.0, "mrr": 1.0}
    assert json.loads(route.calls.last.request.content)["filters"] == {"tenant": "meridian"}


def test_run_sync() -> None:
    class One:
        async def retrieve(self, queries: Any, filters: Any, top_k: int, ctx: Any) -> list[Hit]:
            return [h("d")]

    report = RetrievalEvalRunner(One(), [RetrievalCase(query="q", relevant=["d"])], [MRR()]).run_sync()
    assert report.means["mrr"] == 1.0
