"""A ``KnowledgeTool`` result (the query ``results`` list) reaches the run's retrieved excerpts, so the ``grounding``
guardrail can check the answer's ``[n]`` citations against them."""

from __future__ import annotations

from typing import Any

import pytest

from atliq.agents import Agent
from atliq.agents.knowledge import KnowledgeTool
from atliq.errors import GuardrailTripped
from atliq.guardrails import Guardrails
from atliq.guardrails.catalog import create
from atliq.rag.protocols import Hit, PipelineContext, QueryResult
from atliq.testing import MockModel, text, tool_call


class FakePipeline:
    name = "handbook"

    async def query(self, query: str, *, top_k: int | None = None, mode: str | None = None, filters: dict[str, Any] | None = None, ctx: PipelineContext | None = None) -> QueryResult:
        hit = Hit(
            chunk_id="chk_1", document_id="doc_1", text="Annual plans can be refunded within 30 days.", score=0.03,
            document_title="Billing FAQ", page=2, heading_path=["Refunds", "Annual plans"], ranks={"vector": 1, "keyword": 1},
            citation="doc_1#2",
        )
        return QueryResult(query=query, hits=[hit], mode="hybrid")

    async def ingest(self, source: Any, **kw: Any) -> Any:  # pragma: no cover - not used
        raise NotImplementedError

    async def answer(self, question: str, **kw: Any) -> Any:  # pragma: no cover - not used
        raise NotImplementedError


def agent_for(answer: str) -> Agent[Any, Any]:
    tool = KnowledgeTool(FakePipeline(), name="search_knowledge")
    guardrails = Guardrails(output=[create("grounding", {"mode": "citations"})])
    model = MockModel([tool_call("search_knowledge", query="refund window"), text(answer)])
    return Agent(model, tools=[tool], guardrails=guardrails)


async def test_excerpts_from_a_knowledge_tool_are_recorded() -> None:
    result = await agent_for("Annual plans are refundable for 30 days [1].").run("refund window?")
    assert result.status == "completed"
    (excerpt,) = result.state.retrieved
    assert excerpt["id"] == "chk_1" and excerpt["document_id"] == "doc_1" and excerpt["source"] == "Billing FAQ"
    assert excerpt["page"] == 2 and excerpt["n"] == 1 and "30 days" in excerpt["text"]


async def test_the_tool_result_has_the_query_result_shape() -> None:
    result = await agent_for("ok [1]").run("refund window?")
    tool_message = next(m for m in result.messages if m.role == "tool")
    assert '"citation": "doc_1#2"' in tool_message.text and '"section": "Refunds > Annual plans"' in tool_message.text
    assert '"ranks": {"vector": 1, "keyword": 1}' in tool_message.text


async def test_a_citation_that_matches_no_excerpt_trips_the_guardrail() -> None:
    with pytest.raises(GuardrailTripped):
        await agent_for("Refunds take 30 days [7].").run("refund window?")
