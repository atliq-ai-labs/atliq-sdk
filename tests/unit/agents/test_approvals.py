from __future__ import annotations

import json
from datetime import timedelta
from typing import Any

import pytest

from atliq.agents import Agent, ApprovalRejected, Principal
from atliq.agents.approvals import (
    Allow,
    ApprovalDecision,
    ApprovalPolicy,
    Approvers,
    Arg,
    Ctx,
    Deny,
    PolicyContext,
    Rule,
    TemplatePredicate,
    Tool,
)
from atliq.agents.checkpoint import FileCheckpointer, InMemoryCheckpointer
from atliq.agents.state import RunState
from atliq.errors import ApprovalAlreadyDecided, ApproverNotAllowed, InvalidApprovalEdit, UnknownApproval
from atliq.testing import FakeClock, MockModel, ScriptedTool, text, tool_call

REFUND_SCHEMA = {
    "type": "object",
    "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}},
    "required": ["order_id", "amount"],
}


def pc(tool: str = "request_refund", **args: Any) -> PolicyContext:
    return PolicyContext(tool=tool, args=args, principal=Principal("u7", ["care"], {"tenant": "meridian"}), metadata={"channel": "web"})


# ------------------------------------------------------------------ predicates and policy table


@pytest.mark.parametrize(
    ("pred", "ctx", "expected"),
    [
        (Tool("delete_*"), pc("delete_user"), True),
        (Tool("delete_*"), pc("request_refund"), False),
        (Arg("amount").gt(5000), pc(amount=5001), True),
        (Arg("amount").gt(5000), pc(amount=5000), False),
        (Arg("amount").gte(5000), pc(amount=5000), True),
        (Arg("amount").lt(10), pc(amount=3), True),
        (Arg("amount").lte(3), pc(amount=3), True),
        (Arg("order.region").eq("IN"), pc(order={"region": "IN"}), True),
        (Arg("order.region").ne("IN"), pc(order={"region": "IN"}), False),
        (Arg("order.region").ne("IN"), pc(), True),  # missing counts as None
        (Arg("amount").gt(1), pc(), False),  # comparisons with a missing value are false
        (Arg("kind").in_(["a", "b"]), pc(kind="b"), True),
        (Arg("kind").matches(r"^ref"), pc(kind="refund"), True),
        (Arg("kind").exists(), pc(kind=None), False),
        (Arg("kind").exists(), pc(kind="x"), True),
        (Ctx("principal.tenant").eq("meridian"), pc(), True),
        (Ctx("principal.id").eq("u7"), pc(), True),
        (Ctx("principal.roles").exists(), pc(), True),
        (Ctx("metadata.channel").eq("web"), pc(), True),
        (Tool("request_*") & Arg("amount").gt(1) & ~Arg("amount").gt(100), pc(amount=50), True),
        (Tool("nope") | Arg("amount").gt(1), pc(amount=2), True),
        (~Tool("request_refund"), pc(), False),
    ],
)
def test_predicates(pred: Any, ctx: PolicyContext, expected: bool) -> None:
    assert pred.evaluate(ctx) is expected
    # the template form (used when a policy is written to a spec) must agree with native evaluation
    assert TemplatePredicate("{{ " + pred.to_template() + " }}").evaluate(ctx) is expected


def test_policy_first_match_wins_then_default() -> None:
    policy = ApprovalPolicy(
        rules=[
            Rule(Tool("delete_*"), Deny("deletes are never automatic")),
            Rule(Tool("request_refund") & Arg("amount").gt(50000), Approvers(roles=["finance_lead", "cfo"], count=2)),
            Rule(Tool("request_refund") & Arg("amount").gt(5000), Approvers(roles=["finance_lead"], count=1)),
            Rule(Tool("request_refund") & Ctx("principal.tenant").ne("internal"), Approvers(roles=["ops"], count=1)),
        ],
        default=Allow(),
    )
    assert isinstance(policy.evaluate(pc("delete_x")).outcome, Deny)
    big = policy.evaluate(pc(amount=60000))
    assert isinstance(big.outcome, Approvers) and big.outcome.count == 2 and big.rule_index == 1
    mid = policy.evaluate(pc(amount=6000))
    assert isinstance(mid.outcome, Approvers) and mid.outcome.roles == ("finance_lead",) and mid.rule_index == 2
    tenant = policy.evaluate(pc(amount=10))
    assert isinstance(tenant.outcome, Approvers) and tenant.outcome.roles == ("ops",)
    internal = PolicyContext(tool="request_refund", args={"amount": 1}, principal=Principal("u", claims={"tenant": "internal"}))
    assert isinstance(policy.evaluate(internal).outcome, Allow) and policy.evaluate(internal).rule_index is None
    # every rule is guarded by Tool(...): another tool falls through to the default
    assert isinstance(policy.evaluate(pc("other")).outcome, Allow)
    other = ApprovalPolicy(rules=policy.rules[3:], default=Deny("x"))
    assert isinstance(other.evaluate(pc("another")).outcome, Deny)


def test_policy_spec_round_trip() -> None:
    from datetime import timedelta

    policy = ApprovalPolicy(
        rules=[
            Rule(Tool("delete_*"), Deny("never")),
            Rule(Tool("r") & Arg("amount").gt(5), Approvers(roles=["fin"], count=2, separation_of_duties=True, expires_in=timedelta(hours=1), on_reject="fail"), editable=["amount"]),
        ],
        default=Approvers(roles=["ops"]),
    )
    doc = policy.to_spec()
    again = ApprovalPolicy.from_spec(json.loads(json.dumps(doc)))
    for ctx in (pc("delete_x"), pc("r", amount=9), pc("r", amount=1)):
        a, b = policy.evaluate(ctx), again.evaluate(ctx)
        assert type(a.outcome) is type(b.outcome) and a.rule_index == b.rule_index
    rule = again.rules[1].then
    assert isinstance(rule, Approvers) and rule.expires_in == timedelta(hours=1) and rule.on_reject == "fail"
    assert again.rules[1].editable == ("amount",)


# ------------------------------------------------------------------ pause, decide, resume


def make_agent(policy: ApprovalPolicy, clock: FakeClock | None = None, ckpt: Any = None, script: list[Any] | None = None) -> tuple[Agent[Any, Any], ScriptedTool]:
    refund = ScriptedTool("request_refund", {"refunded": True}, side_effects="write", parameters=REFUND_SCHEMA)
    model = MockModel(script or [tool_call("request_refund", order_id="O1", amount=9000), text("done")])
    agent = Agent(model, tools=[refund], approvals=policy, checkpointer=ckpt or InMemoryCheckpointer(), clock=clock)
    return agent, refund


FINANCE = ApprovalPolicy(rules=[Rule(Arg("amount").gt(5000), Approvers(roles=["finance_lead"], count=1, separation_of_duties=True, expires_in=timedelta(hours=24)))])


def approve(aid: str, who: str, roles: list[str], **kw: Any) -> ApprovalDecision:
    return ApprovalDecision(approval_id=aid, decision=kw.pop("decision", "approve"), approver=Principal(who, roles), **kw)


async def test_run_pauses_and_resumes_without_repeating_the_tool() -> None:
    agent, refund = make_agent(FINANCE)
    r = await agent.run("refund", principal=Principal("u7", ["care"]))
    assert r.status == "awaiting_approval" and refund.call_count == 0 and r.output is None
    (req,) = r.approvals
    assert req.tool == "request_refund" and req.required_roles == ["finance_lead"] and req.status == "pending"
    assert req.arguments == {"order_id": "O1", "amount": 9000}
    r2 = await agent.resume(r.run_id, [approve(req.approval_id, "f1", ["finance_lead"], comment="ok")])
    assert r2.status == "completed" and r2.output == "done" and refund.call_count == 1
    # resuming a finished run is harmless
    r3 = await agent.resume(r.run_id)
    assert r3.status == "completed" and refund.call_count == 1


async def test_state_is_json_and_resumes_in_a_fresh_agent(tmp_path: Any) -> None:
    ckpt = FileCheckpointer(tmp_path)
    agent, refund = make_agent(FINANCE, ckpt=ckpt)
    r = await agent.run("refund", principal=Principal("u7", ["care"]))
    raw = r.state.to_json()
    json.loads(raw)  # it is plain JSON
    # "another process": a new Agent object, a new model, the state loaded from JSON
    agent2, refund2 = make_agent(FINANCE, ckpt=ckpt, script=[text("done")])
    state = RunState.from_json(raw)
    done = await agent2.resume(state, [approve(r.approvals[0].approval_id, "f1", ["finance_lead"])])
    assert done.status == "completed" and refund2.call_count == 1 and refund.call_count == 0
    assert (await ckpt.load(r.run_id)).status == "completed"  # type: ignore[union-attr]


async def test_completed_tools_are_not_repeated_and_interrupted_ones_reuse_the_key() -> None:
    lookup = ScriptedTool("lookup", {"ok": 1})
    refund = ScriptedTool("request_refund", {"refunded": True}, side_effects="write", parameters=REFUND_SCHEMA)
    from atliq.testing import tool_calls

    model = MockModel([tool_calls(("lookup", {}), ("request_refund", {"order_id": "O1", "amount": 9000})), text("done")])
    agent = Agent(model, tools=[lookup, refund], approvals=FINANCE, checkpointer=InMemoryCheckpointer())
    r = await agent.run("go", principal=Principal("u7"))
    assert lookup.call_count == 1  # the free call ran while the other waits for approval
    aid = r.approvals[0].approval_id
    await agent.resume(r.state, [approve(aid, "f1", ["finance_lead"])])
    assert lookup.call_count == 1 and refund.call_count == 1

    # simulate a crash after approval but before the tool produced a result: it runs again, same key
    first_key = refund.contexts[0].idempotency_key
    state = r.state.model_copy(deep=True)
    req = state.approvals[0]
    req.status, req.decisions = "approved", []
    state.pending_calls[1].status = "approved"  # type: ignore[index]
    state.tool_results.pop(state.pending_calls[1].call_id, None)  # type: ignore[index]
    model2 = MockModel([text("done again")])
    agent2 = Agent(model2, tools=[lookup, refund], approvals=FINANCE)
    r2 = await agent2.resume(state)
    assert r2.status == "completed" and refund.call_count == 2 and lookup.call_count == 1
    assert refund.contexts[1].idempotency_key == first_key and refund.contexts[1].attempt == 1


async def test_role_count_and_separation_of_duties() -> None:
    policy = ApprovalPolicy(rules=[Rule(Tool("request_refund"), Approvers(roles=["finance_lead", "cfo"], count=2, separation_of_duties=True))])
    agent, refund = make_agent(policy)
    r = await agent.run("go", principal=Principal("u7", ["finance_lead"]))
    aid = r.approvals[0].approval_id

    with pytest.raises(ApproverNotAllowed):  # no required role
        await agent.resume(r.state, [approve(aid, "x", ["care"])])
    with pytest.raises(ApproverNotAllowed):  # the run's own principal may not approve
        await agent.resume(r.state, [approve(aid, "u7", ["finance_lead"])])

    one = await agent.resume(r.state, [approve(aid, "f1", ["finance_lead"])])
    assert one.status == "awaiting_approval" and refund.call_count == 0  # needs a second approver
    again = await agent.resume(one.state, [approve(aid, "f1", ["finance_lead"])])
    assert again.status == "awaiting_approval"  # the same approver counts once
    two = await agent.resume(again.state, [approve(aid, "c1", ["cfo"])])
    assert two.status == "completed" and refund.call_count == 1


async def test_empty_roles_means_any_approver() -> None:
    agent, refund = make_agent(ApprovalPolicy(default=Approvers()))
    r = await agent.run("go")
    out = await agent.resume(r.state, [approve(r.approvals[0].approval_id, "anyone", [])])
    assert out.status == "completed"


async def test_expiry_fails_the_call_as_rejected() -> None:
    clock = FakeClock()
    agent, refund = make_agent(FINANCE, clock=clock)
    r = await agent.run("go", principal=Principal("u7"))
    clock.advance(timedelta(hours=25))
    out = await agent.resume(r.state, [approve(r.approvals[0].approval_id, "f1", ["finance_lead"])])  # too late: ignored
    assert refund.call_count == 0 and out.status == "completed"
    tool_msg = [m for m in out.messages if m.role == "tool"][0]
    assert tool_msg.is_error and "rejected" in tool_msg.text and "expired" in tool_msg.text
    assert out.state.approvals[0].status == "expired"


async def test_expiry_without_any_decision() -> None:
    clock = FakeClock()
    agent, refund = make_agent(FINANCE, clock=clock)
    r = await agent.run("go", principal=Principal("u7"))
    clock.advance(timedelta(hours=30))
    out = await agent.resume(r.state)  # nobody decided; resume notices the expiry
    assert out.state.approvals[0].status == "expired" and refund.call_count == 0


async def test_reject_returns_a_tool_error_or_fails_the_run() -> None:
    agent, refund = make_agent(FINANCE)
    r = await agent.run("go", principal=Principal("u7"))
    out = await agent.resume(r.state, [approve(r.approvals[0].approval_id, "f1", ["finance_lead"], decision="reject", comment="too high")])
    assert out.status == "completed" and refund.call_count == 0
    assert [m for m in out.messages if m.role == "tool"][0].text == "Error: rejected: too high"

    hard = ApprovalPolicy(rules=[Rule(Tool("request_refund"), Approvers(roles=["fin"], on_reject="fail"))])
    agent2, _ = make_agent(hard)
    r2 = await agent2.run("go")
    with pytest.raises(ApprovalRejected):
        await agent2.resume(r2.state, [approve(r2.approvals[0].approval_id, "f1", ["fin"], decision="reject", comment="no")])


async def test_edit_decision_changes_only_editable_arguments_and_reevaluates() -> None:
    policy = ApprovalPolicy(
        rules=[
            Rule(Arg("amount").gt(50000), Approvers(roles=["cfo"], count=1), editable=["amount"]),
            Rule(Arg("amount").gt(5000), Approvers(roles=["finance_lead"], count=1), editable=["amount"]),
        ]
    )
    agent, refund = make_agent(policy, script=[tool_call("request_refund", order_id="O1", amount=60000), text("done")])
    r = await agent.run("go", principal=Principal("u7"))
    aid = r.approvals[0].approval_id
    assert r.approvals[0].required_roles == ["cfo"] and r.approvals[0].editable == ["amount"]

    with pytest.raises(InvalidApprovalEdit):  # order_id is not editable
        await agent.resume(r.state, [approve(aid, "c1", ["cfo"], decision="edit", edits={"order_id": "O2"})])
    with pytest.raises(InvalidApprovalEdit):  # invalid arguments are rejected
        await agent.resume(r.state, [approve(aid, "c1", ["cfo"], decision="edit", edits={"amount": "lots"})])
    with pytest.raises(ApproverNotAllowed):  # re-evaluation: 4000 needs no human, 9000 needs finance_lead, not care
        await agent.resume(r.state, [approve(aid, "x", ["care"], decision="edit", edits={"amount": 9000})])

    # edited to 9000: now a finance_lead rule applies, the CFO (who edited) is not in its roles
    with pytest.raises(ApproverNotAllowed):
        await agent.resume(r.state, [approve(aid, "c1", ["cfo"], decision="edit", edits={"amount": 9000})])
    # edited to 4000: the policy no longer asks for a human, the call runs with the new value
    out = await agent.resume(r.state, [approve(aid, "c1", ["cfo"], decision="edit", edits={"amount": 4000})])
    assert out.status == "completed" and refund.calls == [{"order_id": "O1", "amount": 4000}]


async def test_an_edit_that_makes_the_policy_allow_still_needs_an_authorised_editor() -> None:
    """Editing is deciding: an edit that brings the amount under the threshold must not approve the call on behalf of
    someone who holds none of the required roles (or who is the requester under separation of duties)."""
    policy = ApprovalPolicy(
        rules=[Rule(Arg("amount").gt(5000), Approvers(roles=["finance_lead"], count=1, separation_of_duties=True), editable=["amount"])]
    )
    agent, refund = make_agent(policy, script=[tool_call("request_refund", order_id="O1", amount=9000), text("done")])
    r = await agent.run("go", principal=Principal("u7", ["care", "finance_lead"]))
    aid = r.approvals[0].approval_id

    with pytest.raises(ApproverNotAllowed):  # no required role: cannot edit the amount below the limit and approve
        await agent.resume(r.state, [approve(aid, "x", ["care"], decision="edit", edits={"amount": 10})])
    with pytest.raises(ApproverNotAllowed):  # the requester holds the role but separation of duties forbids it
        await agent.resume(r.state, [approve(aid, "u7", ["finance_lead"], decision="edit", edits={"amount": 10})])
    assert refund.call_count == 0 and r.state.approvals[0].status == "pending"  # nothing changed

    out = await agent.resume(r.state, [approve(aid, "f1", ["finance_lead"], decision="edit", edits={"amount": 10})])
    assert out.status == "completed" and refund.calls == [{"order_id": "O1", "amount": 10}]  # an authorised edit works


async def test_unknown_and_already_decided_approvals() -> None:
    agent, _ = make_agent(FINANCE)
    r = await agent.run("go", principal=Principal("u7"))
    with pytest.raises(UnknownApproval):
        await agent.resume(r.state, [approve("apr_missing", "f1", ["finance_lead"])])
    done = await agent.resume(r.state, [approve(r.approvals[0].approval_id, "f1", ["finance_lead"])])
    with pytest.raises(ApprovalAlreadyDecided):
        await agent.resume(done.state.model_copy(update={"status": "awaiting_approval"}), [approve(r.approvals[0].approval_id, "f2", ["finance_lead"])])


async def test_deny_and_tool_level_policy_and_requires_approval_flag() -> None:
    deny = ApprovalPolicy(rules=[Rule(Tool("request_refund"), Deny("refunds are frozen"))])
    agent, refund = make_agent(deny)
    out = await agent.run("go")
    assert out.status == "completed" and refund.call_count == 0
    assert "denied by policy: refunds are frozen" in [m for m in out.messages if m.role == "tool"][0].text

    flagged = ScriptedTool("request_refund", {"ok": 1}, side_effects="write", parameters=REFUND_SCHEMA, requires_approval=True)
    model = MockModel([tool_call("request_refund", order_id="O", amount=1), text("ok")])
    a2 = Agent(model, tools=[flagged])
    r = await a2.run("go")
    assert r.status == "awaiting_approval" and flagged.call_count == 0
    done = await a2.resume(r.state, [approve(r.approvals[0].approval_id, "someone", [])])
    assert done.status == "completed" and flagged.call_count == 1

    # a tool-level policy is checked before the agent-level one
    tool_level = ScriptedTool(
        "request_refund", {"ok": 1}, side_effects="write", parameters=REFUND_SCHEMA,
        requires_approval=ApprovalPolicy(rules=[Rule(Arg("amount").gt(10), Approvers(roles=["tool_role"]))]),
    )
    a3 = Agent(MockModel([tool_call("request_refund", order_id="O", amount=50), text("x")]), tools=[tool_level],
               approvals=ApprovalPolicy(default=Approvers(roles=["agent_role"])))
    r3 = await a3.run("go")
    assert r3.approvals[0].required_roles == ["tool_role"]


async def test_input_blocking_budget_approval_and_events() -> None:
    events: list[Any] = []
    agent, _ = make_agent(FINANCE)
    r = await agent.run("go", principal=Principal("u7"), stream=events.append)
    assert [type(e).__name__ for e in events if type(e).__name__ == "ApprovalRequested"] == ["ApprovalRequested"]
    assert events[-1].status == "awaiting_approval"
    events.clear()
    await agent.resume(r.state, [approve(r.approvals[0].approval_id, "f1", ["finance_lead"])], stream=events.append)
    kinds = [type(e).__name__ for e in events]
    assert "ApprovalDecided" in kinds and kinds[-1] == "RunFinished"
    assert events[0].seq == r.state.event_seq + 1  # numbering continues across resume
