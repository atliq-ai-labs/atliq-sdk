"""``KnowledgeTool`` as AgentBuilder defines the ``knowledge`` tool: arguments ``{query, filters?}``,
configured filters merged with the call's, and the query ``results`` list as the result."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from atliq.agents import Principal
from atliq.agents.context import RunContext
from atliq.agents.knowledge import KnowledgeTool, result_item
from atliq.errors import ModelRetry, ToolError
from atliq.rag import Client, Hit, MandatoryFilters, PipelineContext, QueryResult

BASE = "http://rag.test"
COL = "col_01HXAMPLE"
RESULT = {
    "chunk_id": "chk_1",
    "document_id": "doc_1",
    "title": "Billing FAQ",
    "page": 2,
    "section": "Refunds > Annual plans",
    "text": "Annual plans can be cancelled within 30 days.",
    "score": 0.0327,
    "ranks": {"vector": 1, "keyword": 2},
    "metadata": {"doc_id": "doc_1", "title": "Billing FAQ", "content_type": "application/pdf", "source": "faq/billing.pdf"},
    "citation": "doc_1#2",
}
API_KEYS = {"chunk_id", "document_id", "title", "page", "section", "text", "score", "ranks", "metadata", "citation"}


def ctx(**kw: Any) -> RunContext[Any]:
    return RunContext(deps=None, run_id="run_1", **kw)


def hosted(**kw: Any) -> Any:
    return Client(base_url=BASE, api_key="rk").pipeline(COL, **kw)


def route(results: list[dict[str, Any]] | None = None) -> respx.Route:
    payload = {"query": "q", "mode": "hybrid", "results": [RESULT] if results is None else results, "took_ms": 3}
    return respx.post(f"{BASE}/v1/collections/{COL}/query").mock(return_value=httpx.Response(200, json=payload))


def sent(r: respx.Route) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(r.calls.last.request.content)
    return body


def test_the_schema_takes_a_query_and_optional_filters() -> None:
    tool = KnowledgeTool(hosted())
    schema = tool.parameters
    assert set(schema["properties"]) == {"query", "filters"} and schema["required"] == ["query"]
    assert schema["additionalProperties"] is False and tool.kind == "retrieval" and tool.side_effects == "read"


@respx.mock
async def test_the_result_is_the_query_results_list_in_the_api_shape() -> None:
    r = route([RESULT, {**RESULT, "chunk_id": "chk_2", "page": None, "section": None, "citation": "doc_1", "ranks": {"keyword": 1}}])
    out = await KnowledgeTool(hosted(), top_k=2).invoke(ctx(), {"query": "refund window"})
    assert isinstance(out, list) and len(out) == 2
    for n, item in enumerate(out, start=1):
        assert set(item) == API_KEYS | {"n"} and item["n"] == n  # the API's fields, numbered for [n] citations
    first, second = out
    assert first == {**RESULT, "n": 1}
    assert (second["page"], second["section"], second["citation"], second["ranks"]) == (None, None, "doc_1", {"keyword": 1})
    assert sent(r) == {"query": "refund window", "top_k": 2, "include_text": True}  # top_k from the configuration


@respx.mock
async def test_configured_filters_are_merged_with_the_calls() -> None:
    r = route()
    tool = KnowledgeTool(hosted(), filters={"tenant": "meridian"})
    await tool.invoke(ctx(), {"query": "x"})
    assert sent(r)["filters"] == {"tenant": "meridian"}
    await tool.invoke(ctx(), {"query": "x", "filters": {"doc_type": "policy", "region": {"in": ["south", "west"]}}})
    assert sent(r)["filters"] == {"tenant": "meridian", "doc_type": "policy", "region": {"in": ["south", "west"]}}
    await KnowledgeTool(hosted()).invoke(ctx(), {"query": "x", "filters": {"doc_type": "policy"}})
    assert sent(r)["filters"] == {"doc_type": "policy"}
    await KnowledgeTool(hosted()).invoke(ctx(), {"query": "x"})
    assert "filters" not in sent(r)


@respx.mock
async def test_a_model_cannot_widen_the_configured_scope() -> None:
    r = route()
    calls = r.call_count
    tool = KnowledgeTool(hosted(), filters={"tenant": "meridian"})
    with pytest.raises(ModelRetry, match="two conditions on the same key"):  # an AND of two conditions on one key
        await tool.invoke(ctx(), {"query": "x", "filters": {"tenant": "other"}})
    assert r.call_count == calls  # nothing was sent


@respx.mock
async def test_filters_the_service_cannot_evaluate_come_back_to_the_model_as_a_retry() -> None:
    r = route()
    calls = r.call_count
    tool = KnowledgeTool(hosted())
    with pytest.raises(ModelRetry, match="'gt'") as err:
        await tool.invoke(ctx(), {"query": "x", "filters": {"year": {"gt": "2020"}}})
    assert "PostFilter" in err.value.message and r.call_count == calls


@respx.mock
async def test_a_misconfigured_filter_is_a_plain_tool_error_not_a_retry() -> None:
    r = route()
    calls = r.call_count
    tool = KnowledgeTool(hosted(), filters={"level": {"lte": "3"}})
    with pytest.raises(ToolError, match="'lte'") as err:
        await tool.invoke(ctx(), {"query": "x"})  # the configuration is wrong, the model cannot fix it by asking again
    assert err.value.retryable is False and "ConfigurationError" in str(err.value) and r.call_count == calls


@respx.mock
async def test_mandatory_filter_hooks_see_the_principal_and_a_model_override_is_a_retry() -> None:
    r = route()
    pipe = hosted(hooks={"pre_query": [MandatoryFilters(lambda c: {"tenant": c.principal.claims["tenant"]})]})  # type: ignore[union-attr]
    tool = KnowledgeTool(pipe)
    principal = Principal("u7", claims={"tenant": "meridian"})
    await tool.invoke(ctx(principal=principal), {"query": "x"})
    assert sent(r)["filters"] == {"tenant": "meridian"}
    with pytest.raises(ModelRetry, match="override the mandatory filter"):
        await tool.invoke(ctx(principal=principal), {"query": "x", "filters": {"tenant": "other"}})


class FakePipeline:
    """Any ``PipelineLike``: the tool only needs ``name`` and ``query``."""

    name = "local-kb"

    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits
        self.seen: dict[str, Any] = {}

    async def query(self, query: str, **kw: Any) -> QueryResult:
        self.seen = {"query": query, **kw}
        return QueryResult(query=query, hits=self.hits)


async def test_works_over_any_pipeline_and_fills_in_citations_when_the_pipeline_did_not() -> None:
    hits = [
        Hit(chunk_id="c1", document_id="doc_1", text="a", score=2.0, document_title="T", page=4, heading_path=["A", "B"], ranks={"vector": 1}),
        Hit(chunk_id="c2", document_id="doc_2", text="b", score=1.0, citation="custom"),
    ]
    pipe = FakePipeline(hits)
    tool = KnowledgeTool(pipe, top_k=3, mode="vector")
    out = await tool.invoke(ctx(metadata={"k": "v"}), {"query": "q"})
    assert [(i["n"], i["citation"], i["section"], i["title"]) for i in out] == [(1, "doc_1#4", "A > B", "T"), (2, "custom", None, None)]
    assert pipe.seen["top_k"] == 3 and pipe.seen["mode"] == "vector" and isinstance(pipe.seen["ctx"], PipelineContext)
    assert pipe.seen["ctx"].metadata == {"k": "v"} and tool.pipeline_name == "local-kb"  # the span is `retrieval local-kb`
    assert result_item(1, Hit(chunk_id="c", document_id="doc_9", text="t", score=0.1))["citation"] == "doc_9"
