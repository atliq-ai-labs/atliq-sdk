from __future__ import annotations

import copy
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel

from atliq.agents import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRejected,
    Approvers,
    Arg,
    NotSpecCompatible,
    Principal,
    Rule,
    tool,
)
from atliq.agents.checkpoint import FileCheckpointer, InMemoryCheckpointer
from atliq.agents.events import StepFinished, StepStarted
from atliq.agents.models import PriceTable
from atliq.agents.state import RunState
from atliq.agents.workflow import Workflow
from atliq.errors import (
    ConfigurationError,
    GuardrailTripped,
    InputValidationError,
    InvalidModelOutput,
    MaxStepsExceeded,
    ToolError,
)
from atliq.guardrails import GuardrailResult, Guardrails, InputGuardrail, guardrail
from atliq.testing import FakeClock, MockModel, ScriptedTool, text, tool_call
from atliq.testing import json as mock_json

SPEC_PATH = Path(__file__).parents[2] / "fixtures" / "specs" / "refund_helper.yaml"


def load_spec() -> dict[str, Any]:
    return yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


ORDER = {"type": "object", "properties": {"order_id": {"type": "string"}}}
REFUND = {"type": "object", "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}}}


def refund_workflow(total: float, wants: bool = True, **kw: Any) -> tuple[Workflow, ScriptedTool, ScriptedTool, MockModel]:
    lookup = ScriptedTool("lookup_order", {"total": total}, parameters=ORDER)
    refund = ScriptedTool("issue_refund", {"refunded": True}, side_effects="write", parameters=REFUND)
    model = MockModel([mock_json({"wants_refund": wants})])
    kw.setdefault("price_table", PriceTable({"mock": (1.0, 1.0, "USD")}))  # the spec has max_cost: a price is required
    wf = Workflow.from_spec(load_spec(), tools={"lookup_order": lookup, "issue_refund": refund}, model=model, checkpointer=InMemoryCheckpointer(), **kw)
    return wf, lookup, refund, model


INPUT = {"order_id": "O-1042", "message": "I want my money back"}


def decide(aid: str, who: str, roles: list[str], decision: str = "approve", **kw: Any) -> ApprovalDecision:
    return ApprovalDecision(approval_id=aid, decision=decision, approver=Principal(who, roles), **kw)  # type: ignore[arg-type]


async def test_no_refund_path() -> None:
    wf, lookup, refund, model = refund_workflow(9000, wants=False)
    r = await wf.run(INPUT)
    assert r.status == "completed" and r.output == {"status": "no_refund_requested"}
    assert lookup.call_count == 1 and refund.call_count == 0
    assert "I want my money back" in model.requests[0].messages[-1].text  # templates rendered from `input`


async def test_small_refund_needs_no_human() -> None:
    wf, _, refund, _ = refund_workflow(3000)
    r = await wf.run(INPUT)
    assert r.status == "completed" and r.output == {"status": "refunded", "refund": {"refunded": True}}
    assert refund.calls == [{"order_id": "O-1042", "amount": 3000}]  # types survive templating: amount is a number


async def test_medium_refund_pauses_for_one_approver_and_resumes() -> None:
    wf, _, refund, _ = refund_workflow(9000)
    r = await wf.run(INPUT, principal=Principal("agent-user", ["care"]))
    assert r.status == "awaiting_approval" and refund.call_count == 0
    (req,) = r.approvals
    assert req.kind == "step" and req.title == "Approve refund" and req.summary == "Refund 9000 on order O-1042"
    assert req.required_roles == ["finance_lead"] and req.count == 1 and req.payload == {"amount": 9000}
    assert req.editable == ["amount"] and req.expires_at is not None
    done = await wf.resume(r.run_id, [decide(req.approval_id, "f1", ["finance_lead"], comment="fine")])
    assert done.status == "completed" and done.output["status"] == "refunded" and refund.call_count == 1
    assert done.state.workflow["outputs"]["approve"] == {"decision": "approve", "payload": {"amount": 9000}, "approvers": ["f1"], "comment": "fine"}


async def test_big_refund_needs_two_approvers_and_separation_of_duties() -> None:
    wf, _, refund, _ = refund_workflow(60000)
    r = await wf.run(INPUT, principal=Principal("u7", ["finance_lead"]))
    (req,) = r.approvals
    assert req.count == 2 and req.required_roles == ["finance_lead", "cfo"]
    from atliq.errors import ApproverNotAllowed

    with pytest.raises(ApproverNotAllowed):
        await wf.resume(r.state, [decide(req.approval_id, "u7", ["finance_lead"])])
    one = await wf.resume(r.state, [decide(req.approval_id, "f1", ["finance_lead"])])
    assert one.status == "awaiting_approval"
    two = await wf.resume(one.state, [decide(req.approval_id, "c1", ["cfo"])])
    assert two.status == "completed" and refund.call_count == 1


async def test_reject_routes_to_on_reject() -> None:
    wf, _, refund, _ = refund_workflow(9000)
    r = await wf.run(INPUT)
    done = await wf.resume(r.state, [decide(r.approvals[0].approval_id, "f1", ["finance_lead"], "reject", comment="no")])
    assert done.output == {"status": "rejected"} and refund.call_count == 0
    assert done.state.workflow["outputs"]["approve"]["decision"] == "reject"


async def test_edit_changes_payload_and_reevaluates_the_policy() -> None:
    wf, _, refund, _ = refund_workflow(9000)
    r = await wf.run(INPUT)
    aid = r.approvals[0].approval_id
    from atliq.errors import InvalidApprovalEdit

    with pytest.raises(InvalidApprovalEdit):
        await wf.resume(r.state, [decide(aid, "f1", ["finance_lead"], "edit", edits={"order_id": "x"})])
    done = await wf.resume(r.state, [decide(aid, "f1", ["finance_lead"], "edit", edits={"amount": 4000})])
    # 4000 is below the thresholds: the policy allows it, and the refund uses the edited amount
    assert done.status == "completed" and refund.calls[0]["amount"] == 4000


async def test_expired_approval_follows_on_reject() -> None:
    clock = FakeClock()
    wf, _, refund, _ = refund_workflow(9000, clock=clock)
    r = await wf.run(INPUT, principal=Principal("u1"))
    clock.advance(timedelta(hours=25))
    done = await wf.resume(r.state)
    assert done.output == {"status": "rejected"} and done.state.workflow["outputs"]["approve"]["decision"] == "expired"


async def test_resume_in_a_fresh_process(tmp_path: Path) -> None:
    ckpt = FileCheckpointer(tmp_path)
    wf, _, refund, _ = refund_workflow(9000)
    wf.checkpointer = ckpt
    r = await wf.run(INPUT)
    raw = (tmp_path / f"{r.run_id}.json").read_text(encoding="utf-8")
    json.loads(raw)
    wf2, lookup2, refund2, _ = refund_workflow(9000)  # a brand new engine instance, nothing shared
    done = await wf2.resume(RunState.from_json(raw), [decide(r.approvals[0].approval_id, "f1", ["finance_lead"])])
    assert done.status == "completed" and refund2.call_count == 1 and lookup2.call_count == 0  # lookup was not repeated


async def test_events_cover_each_step() -> None:
    wf, _, _, _ = refund_workflow(3000)
    events: list[Any] = []
    await wf.run(INPUT, stream=events.append)
    started = [e.step_id for e in events if isinstance(e, StepStarted)]
    finished = [e for e in events if isinstance(e, StepFinished)]
    assert started == [e.step_id for e in finished] == ["lookup", "classify", "route", "approve", "refund", "done_ok"]
    assert finished[2].output == {"chosen": "approve"} and finished[2].next == "approve"
    assert [e.seq for e in events] == list(range(1, len(events) + 1))


async def test_invalid_json_from_the_model_gets_one_retry() -> None:
    wf, _, _, _ = refund_workflow(3000)
    model = MockModel([text("not json"), mock_json({"wants_refund": False})])
    with wf.override(model=model):
        r = await wf.run(INPUT)
    assert r.output["status"] == "no_refund_requested" and len(model.requests) == 2
    assert "not valid" in model.requests[1].messages[-1].text

    model2 = MockModel([text("nope"), text('{"wants_refund": "maybe"}')])
    with wf.override(model=model2), pytest.raises(InvalidModelOutput) as exc:
        await wf.run(INPUT)
    assert exc.value.code == "INVALID_MODEL_OUTPUT"


async def test_input_validation() -> None:
    wf, _, _, _ = refund_workflow(3000)
    with pytest.raises(InputValidationError):
        await wf.run({"order_id": "x"})  # `message` is required by the spec's input_schema

    class In(BaseModel):
        n: int

    typed = Workflow("typed-wf", input_type=In)
    typed.end("done", output={"double": "{{ input.n * 2 }}"})
    assert (await typed.run({"n": 4})).output == {"double": 8}
    with pytest.raises(InputValidationError):
        await typed.run({"n": "x"})


# ------------------------------------------------------------------ step types and limits


async def test_code_native_workflow_with_callables_and_spec_incompatibility() -> None:
    lookup = ScriptedTool("lookup", {"total": 10}, parameters=ORDER)
    wf = Workflow("native", tools=[lookup])
    wf.tool("look", lookup, args=lambda s: {"order_id": s["input"]["id"].upper()}, next="route")
    wf.branch("route", cases=[(lambda s: s["steps"]["look"]["output"]["total"] > 5, "big")], default="small")
    wf.end("big", output=lambda s: {"size": "big"})
    wf.end("small", output={"size": "small"})
    r = await wf.run({"id": "o1"})
    assert r.output == {"size": "big"} and lookup.calls == [{"order_id": "O1"}]
    with pytest.raises(NotSpecCompatible) as exc:
        wf.to_spec()
    assert exc.value.path


def test_workflow_validation_errors() -> None:
    wf = Workflow("bad")
    with pytest.raises(ConfigurationError):
        wf.validate()
    wf.tool("a", lambda: 1, next="nowhere")  # type: ignore[arg-type]
    wf.end("e")
    with pytest.raises(ConfigurationError, match="unknown step"):
        wf.validate()
    with pytest.raises(ConfigurationError, match="duplicate"):
        wf.end("e")


async def test_max_steps_and_timeout() -> None:
    wf = Workflow("loop", max_steps=5)
    wf.branch("b", cases=[("{{ true }}", "b")], default="e")
    wf.end("e")
    with pytest.raises(MaxStepsExceeded) as exc:
        await wf.run({})
    assert exc.value.code == "MAX_STEPS_EXCEEDED"

    from atliq.errors import RunTimedOut

    clock = FakeClock()

    @tool
    def slow() -> str:
        clock.advance(100)
        return "ok"

    t = Workflow("slow-wf", tools=[slow], clock=clock, timeout_s=30)
    t.tool("one", slow, next="two")
    t.tool("two", slow, next="end")
    t.end("end")
    with pytest.raises(RunTimedOut) as exc2:
        await t.run({})
    assert exc2.value.code == "RUN_TIMEOUT"


async def test_tool_step_errors_retry_and_continue() -> None:
    from atliq.agents import RetryPolicy
    from atliq.agents.rest import HttpToolError

    n = {"c": 0}

    @tool
    def flaky() -> dict[str, int]:
        n["c"] += 1
        if n["c"] < 3:
            raise HttpToolError("busy", status=503)
        return {"ok": n["c"]}

    @tool
    def broken() -> str:
        raise ToolError("kaput")

    wf = Workflow("tools-wf", tools=[flaky, broken], clock=FakeClock())
    wf.tool("a", flaky, retry=RetryPolicy(max_attempts=3), next="b")
    wf.tool("b", broken, on_error="continue", next="done")
    wf.end("done", output={"a": "{{ steps.a.output.ok }}", "b": "{{ steps.b.output.error }}"})
    r = await wf.run({})
    assert r.output == {"a": 3, "b": "kaput"}

    wf2 = Workflow("fail-wf", tools=[broken])
    wf2.tool("b", broken, next="done")
    wf2.end("done")
    with pytest.raises(ToolError, match="kaput"):
        await wf2.run({})


async def test_tool_step_approval_policy() -> None:
    deleter = ScriptedTool("delete_account", {"deleted": True}, side_effects="write", parameters={"type": "object", "properties": {"id": {"type": "string"}}})
    wf = Workflow("tool-approval", tools=[deleter], checkpointer=InMemoryCheckpointer())
    wf.tool("del", deleter, args={"id": "{{ input.id }}"}, approval=ApprovalPolicy(rules=[Rule(Arg("id").matches("^vip"), Approvers(roles=["ops"], count=1))]), next="done")
    wf.end("done", output="{{ steps.del.output }}")
    ok = await wf.run({"id": "regular-1"})
    assert ok.status == "completed" and deleter.call_count == 1
    r = await wf.run({"id": "vip-9"})
    assert r.status == "awaiting_approval" and deleter.call_count == 1
    done = await wf.resume(r.state, [decide(r.approvals[0].approval_id, "o1", ["ops"])])
    assert done.status == "completed" and deleter.call_count == 2 and done.output == {"deleted": True}
    r2 = await wf.run({"id": "vip-10"})
    with pytest.raises(ToolError, match="rejected: not now"):  # a rejected tool step (on_error=fail) fails the run
        await wf.resume(r2.state, [decide(r2.approvals[0].approval_id, "o1", ["ops"], "reject", comment="not now")])
    assert deleter.call_count == 2


async def test_approval_step_without_policy_always_needs_one_approver() -> None:
    wf = Workflow("plain-approval", checkpointer=InMemoryCheckpointer())
    wf.approval("ask", title="Proceed?", summary="Go on", next="done")
    wf.end("done", output={"by": "{{ steps.ask.output.approvers }}"})
    r = await wf.run({})
    assert r.status == "awaiting_approval" and r.approvals[0].required_roles == []
    done = await wf.resume(r.state, [decide(r.approvals[0].approval_id, "anyone", [])])
    assert done.output == {"by": ["anyone"]}


async def test_approval_step_reject_without_on_reject_fails_the_run() -> None:
    wf = Workflow("fail-approval", checkpointer=InMemoryCheckpointer())
    wf.approval("ask", title="Proceed?", next="done")
    wf.end("done")
    r = await wf.run({})
    with pytest.raises(ApprovalRejected):
        await wf.resume(r.state, [decide(r.approvals[0].approval_id, "x", [], "reject")])


async def test_agent_step_runs_the_tool_loop_and_reports_calls() -> None:
    lookup = ScriptedTool("lookup_order", {"total": 12}, parameters=ORDER)
    model = MockModel([tool_call("lookup_order", order_id="O1"), text("The total is 12")])
    wf = Workflow("agent-wf", model=model, tools=[lookup], instructions="You help with orders.")
    wf.agent("ask", prompt="Order {{ input.id }}: what is the total?", tools=["lookup_order"], next="done")
    wf.end("done", output={"answer": "{{ steps.ask.output.text }}", "tools": "{{ steps.ask.output.tool_calls | length }}"})
    r = await wf.run({"id": "O1"})
    assert r.output == {"answer": "The total is 12", "tools": 1}
    assert model.requests[0].messages[0].text == "You help with orders."
    assert model.requests[0].messages[-1].text == "Order O1: what is the total?"
    assert r.usage.model_calls == 2 and r.usage.tool_calls == 1


async def test_agent_step_approvals_pause_the_workflow_and_resume() -> None:
    refund = ScriptedTool("issue_refund", {"ok": True}, side_effects="write", parameters=REFUND)
    model = MockModel([tool_call("issue_refund", order_id="O1", amount=70000), text("refunded")])
    policy = ApprovalPolicy(rules=[Rule(Arg("amount").gt(50000), Approvers(roles=["cfo"], count=1))])
    wf = Workflow("agent-approval", model=model, tools=[refund], approvals=policy, checkpointer=InMemoryCheckpointer())
    wf.agent("act", prompt="refund it", next="done")
    wf.end("done", output="{{ steps.act.output.text }}")
    r = await wf.run({})
    assert r.status == "awaiting_approval" and r.approvals[0].tool == "issue_refund" and refund.call_count == 0
    # a fresh engine (another process) continues the agent step inside the workflow
    model2 = MockModel([text("refunded")])
    wf2 = Workflow("agent-approval", model=model2, tools=[ScriptedTool("issue_refund", {"ok": True}, side_effects="write", parameters=REFUND)], approvals=policy)
    wf2.agent("act", prompt="refund it", next="done")
    wf2.end("done", output="{{ steps.act.output.text }}")
    done = await wf2.resume(RunState.from_json(r.state.to_json()), [decide(r.approvals[0].approval_id, "c1", ["cfo"])])
    assert done.status == "completed" and done.output == "refunded"


async def test_session_history_is_available_to_steps() -> None:
    from atliq.agents.sessions import InMemorySessionStore

    store = InMemorySessionStore()
    model = MockModel([text("Hi Asha"), text("You said hello earlier")])
    wf = Workflow("chat", model=model, session_store=store)
    wf.llm("reply", prompt="{{ input.message }}", history=True, next="done")
    wf.end("done", output="{{ steps.reply.output.text }}")
    await wf.run({"message": "hello"}, session="s1")
    await wf.run({"message": "what did I say?"}, session="s1")
    second = [m.text for m in model.requests[1].messages]
    assert '{"message": "hello"}' in second and "Hi Asha" in second and second[-1] == "what did I say?"


async def test_guardrails_apply_to_workflows() -> None:
    @guardrail(placement="input")
    def no_secrets(payload: Any) -> GuardrailResult:
        return GuardrailResult.block("secret in input") if "hunter2" in json.dumps(payload) else GuardrailResult.allow()

    wf = Workflow("guarded", guardrails=Guardrails(input=[no_secrets]))
    wf.end("done", output="ok")
    assert (await wf.run({"msg": "fine"})).output == "ok"
    with pytest.raises(GuardrailTripped):
        await wf.run({"msg": "my password is hunter2"})
    _ = InputGuardrail


# ------------------------------------------------------------------ spec round trips


def test_spec_round_trip_is_stable() -> None:
    wf, _, _, _ = refund_workflow(1)
    prices = PriceTable({"default": (1.0, 1.0, "USD")})
    wf2 = Workflow.from_spec(load_spec(), tools=[ScriptedTool("lookup_order", 1), ScriptedTool("issue_refund", 1)], model="default", price_table=prices)
    spec = wf2.to_spec()
    assert spec["spec"]["workflow"]["start"] == "lookup"
    again = Workflow.from_spec(spec, tools=[ScriptedTool("lookup_order", 1), ScriptedTool("issue_refund", 1)], model="default", price_table=prices).to_spec()
    assert again == spec
    # and the content survives: same steps, same templates, same policy
    original = load_spec()["spec"]["workflow"]["steps"]
    produced = {s["id"]: s for s in spec["spec"]["workflow"]["steps"]}
    assert [s["id"] for s in original] == list(produced)
    assert produced["approve"]["policy"]["rules"][0]["require"]["count"] == 2
    assert produced["refund"]["args"]["amount"] == "{{ steps.approve.output.payload.amount }}"
    assert spec["spec"]["budget"]["max_cost"] == 0.25 and spec["spec"]["approvals"]["policy"]["rules"][0]["require"]["roles"] == ["finance_lead", "cfo"]
    _ = (wf, copy)


def test_from_spec_rejects_invalid_documents_and_unbound_tools() -> None:
    doc = load_spec()
    doc["spec"]["workflow"]["steps"][0]["next"] = "missing"
    with pytest.raises(ConfigurationError) as exc:
        Workflow.from_spec(doc, tools=[ScriptedTool("lookup_order", 1), ScriptedTool("issue_refund", 1)])
    assert exc.value.code == "INVALID_SPEC"
    with pytest.raises(ConfigurationError) as exc2:
        Workflow.from_spec(load_spec(), tools=[ScriptedTool("lookup_order", 1)])
    assert "issue_refund" in str(exc2.value)
