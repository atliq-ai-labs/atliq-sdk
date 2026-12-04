from __future__ import annotations

import io
from typing import Any

import pytest

from atliq.agents import Agent, ApprovalDecision, ApprovalPolicy, Approvers, Principal, Rule, tool
from atliq.agents.approvals import Tool
from atliq.agents.checkpoint import InMemoryCheckpointer
from atliq.guardrails import GuardrailResult, Guardrails, guardrail
from atliq.testing import MockModel, ScriptedTool, text, tool_call
from atliq.tracing import ConsoleTracer, NullTracer, OtelTracer, RecordingTracer, parse_traceparent


@tool
def lookup(q: str) -> str:
    """Look something up."""
    return f"result for {q}"


async def test_span_names_and_attributes() -> None:
    tracer = RecordingTracer()
    agent = Agent(MockModel([tool_call("lookup", q="x"), text("done")]), name="support", tools=[lookup], tracer=tracer)
    r = await agent.run("go")
    names = [s.name for s in tracer.spans]
    assert "invoke_agent support" in names and names.count("chat mock") == 2 and "execute_tool lookup" in names
    chat = tracer.named("chat")[0]
    assert chat.attributes["gen_ai.operation.name"] == "chat" and chat.attributes["gen_ai.request.model"] == "mock"
    assert chat.attributes["gen_ai.usage.input_tokens"] > 0
    tool_span = tracer.named("execute_tool")[0]
    assert tool_span.attributes["gen_ai.tool.name"] == "lookup" and tool_span.parent_id
    root = tracer.named("invoke_agent")[0]
    assert root.attributes["gen_ai.agent.name"] == "support" and root.parent_id is None
    assert {s.trace_id for s in tracer.spans} == {r.trace_id}  # one trace per run


async def test_invoke_agent_span_carries_id_name_version_and_conversation() -> None:
    from atliq.agents.workflow import Workflow
    from atliq.export import sample_agent_spec

    tracer = RecordingTracer()
    agent = Agent(MockModel(["hi"]), name="support", tracer=tracer)
    await agent.run("go", session="conv-1")
    root = tracer.named("invoke_agent")[0]
    assert root.attributes["gen_ai.agent.id"] == "support" and root.attributes["gen_ai.agent.name"] == "support"
    assert "gen_ai.agent.version" not in root.attributes  # an agent has a version only when one is set
    assert root.attributes["gen_ai.conversation.id"] == "conv-1"

    versioned = RecordingTracer()
    other = Agent(MockModel(["hi"]), name="support", tracer=versioned)
    other.version = "3"  # type: ignore[attr-defined]
    await other.run("again")
    assert versioned.named("invoke_agent")[0].attributes["gen_ai.agent.version"] == "3"

    spec_tracer = RecordingTracer()
    spec = sample_agent_spec()
    wf = Workflow.from_spec(spec, model=MockModel.default(), version="7", tracer=spec_tracer,
                            tools={"lookup_order": lambda order_id: {"total": 10}, "issue_refund": lambda order_id, amount: {"ok": True}})
    await wf.run({"order_id": "O-1", "message": "hello"}, session="conv-2")
    span = spec_tracer.named("invoke_agent")[0]
    assert span.name == "invoke_agent refund-helper"
    assert span.attributes["gen_ai.agent.id"] == "refund-helper" and span.attributes["gen_ai.agent.name"] == "Refund helper"
    assert span.attributes["gen_ai.agent.version"] == "7" and span.attributes["gen_ai.conversation.id"] == "conv-2"


async def test_content_is_captured_only_when_asked() -> None:
    quiet, loud = RecordingTracer(), RecordingTracer(capture_content=True)
    for tr in (quiet, loud):
        await Agent(MockModel([tool_call("lookup", q="secret-question"), text("secret-answer")]), tools=[lookup], tracer=tr).run("top secret prompt")
    flat_quiet = " ".join(str(v) for s in quiet.spans for v in s.attributes.values())
    assert "secret" not in flat_quiet and "top secret prompt" not in flat_quiet
    flat_loud = " ".join(str(v) for s in loud.spans for v in s.attributes.values())
    assert "top secret prompt" in flat_loud and "secret-question" in flat_loud and "result for secret-question" in flat_loud


async def test_guardrail_approval_and_budget_spans() -> None:
    from atliq.agents import Budget

    @guardrail(placement="input")
    def note(payload: Any) -> GuardrailResult:
        return GuardrailResult.warn("hm")

    tracer = RecordingTracer()
    policy = ApprovalPolicy(rules=[Rule(Tool("gate"), Approvers(roles=["ops"]))])
    gate = ScriptedTool("gate", "ok", side_effects="write")
    agent = Agent(
        MockModel([tool_call("gate"), text("done")], default_usage=None),
        tools=[gate], approvals=policy, guardrails=Guardrails(input=[note]), tracer=tracer, checkpointer=InMemoryCheckpointer(),
        budget=Budget(max_total_tokens=1000, warn_at=0.001),
    )
    r = await agent.run("go")
    g = tracer.named("atliq.guardrail")[0]
    assert g.name == "atliq.guardrail note" and g.attributes["atliq.guardrail.action"] == "warn" and g.attributes["atliq.guardrail.tripwire"] is False
    pause = tracer.named("atliq.approval")[0]
    assert pause.attributes["atliq.approval.required"] is True and pause.attributes["atliq.approval.id"] == r.approvals[0].approval_id
    assert tracer.named("atliq.budget") and tracer.named("atliq.budget")[0].events[0][0] == "atliq.budget"
    await agent.resume(r.state, [ApprovalDecision(approval_id=r.approvals[0].approval_id, decision="approve", approver=Principal("o", ["ops"]))])
    decided = [s for s in tracer.named("atliq.approval") if s.attributes.get("atliq.approval.decision") == "approve"]
    assert decided


async def test_a_resumed_run_continues_its_original_trace() -> None:
    tracer = RecordingTracer()
    gate = ScriptedTool("gate", "ok", side_effects="write")
    policy = ApprovalPolicy(default=Approvers())
    agent = Agent(MockModel([tool_call("gate"), text("done")]), tools=[gate], approvals=policy, tracer=tracer)
    r = await agent.run("go")
    resumed = await agent.resume(r.state, [ApprovalDecision(approval_id=r.approvals[0].approval_id, decision="approve", approver=Principal("x"))])
    assert resumed.trace_id == r.trace_id
    roots = tracer.named("invoke_agent")
    assert len(roots) == 2 and {s.trace_id for s in roots} == {r.trace_id}
    assert roots[1].parent_id == parse_traceparent(r.state.traceparent)[1]  # type: ignore[index]


async def test_failed_run_records_the_exception_on_the_span() -> None:
    tracer = RecordingTracer()
    with pytest.raises(Exception):
        await Agent(MockModel([]), tracer=tracer).run("x")
    assert tracer.named("invoke_agent")[0].exception and "ScriptExhausted" in tracer.named("invoke_agent")[0].exception  # type: ignore[operator]


async def test_console_tracer_prints_a_tree() -> None:
    out = io.StringIO()
    await Agent(MockModel([tool_call("lookup", q="x"), text("ok")]), tools=[lookup], tracer=ConsoleTracer(out)).run("go")
    lines = out.getvalue().splitlines()
    assert any("invoke_agent agent" in ln and not ln.startswith(" ") for ln in lines)
    assert any(ln.startswith("  ") and "execute_tool lookup" in ln for ln in lines)


async def test_null_tracer_still_gives_trace_ids() -> None:
    r = await Agent(MockModel([text("x")]), tracer=NullTracer()).run("go")
    assert r.trace_id and len(r.trace_id) == 32 and parse_traceparent(r.state.traceparent) is not None


async def test_otel_tracer_exports_genai_spans() -> None:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = OtelTracer(provider)
    agent = Agent(MockModel([tool_call("lookup", q="x"), text("done")]), name="support", tools=[lookup], tracer=tracer)
    r = await agent.run("go")
    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"invoke_agent support", "chat mock", "execute_tool lookup"} <= set(spans)
    root = spans["invoke_agent support"]
    assert format(root.context.trace_id, "032x") == r.trace_id
    assert spans["execute_tool lookup"].parent.span_id == root.context.span_id
    assert spans["chat mock"].attributes["gen_ai.usage.output_tokens"] > 0
    assert "prompt" not in str(spans["chat mock"].attributes)
