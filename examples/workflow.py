"""A workflow built in code: tool steps, a branch, an approval step with a two-person rule, and an end step.

The same graph can be written as a spec document (YAML); workflows built from templates are spec-compatible
(`to_spec()`), those that use Python callables are code-native.
"""

from __future__ import annotations

import asyncio

from atliq.agents import ApprovalDecision, ApprovalPolicy, Approvers, Arg, Principal, Rule
from atliq.agents.checkpoint import InMemoryCheckpointer
from atliq.agents.workflow import Workflow
from atliq.testing import ScriptedTool

lookup_order = ScriptedTool(
    "lookup_order", {"total": 60000}, parameters={"type": "object", "properties": {"order_id": {"type": "string"}}}
)
issue_refund = ScriptedTool(
    "issue_refund",
    {"refunded": True},
    side_effects="write",
    parameters={"type": "object", "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}}},
)

wf = Workflow("refund-helper", tools=[lookup_order, issue_refund], checkpointer=InMemoryCheckpointer())
wf.tool("lookup", lookup_order, args={"order_id": "{{ input.order_id }}"}, next="route")
wf.branch("route", cases=[("{{ steps.lookup.output.total > 5000 }}", "approve")], default="refund")
wf.approval(
    "approve",
    title="Approve refund",
    summary="Refund {{ steps.lookup.output.total }} on order {{ input.order_id }}",
    policy=ApprovalPolicy(
        rules=[Rule(Arg("payload.amount").gt(50000), Approvers(roles=["finance_lead", "cfo"], count=2))],
        default=Approvers(roles=["finance_lead"], count=1),
    ),
    payload={"amount": "{{ steps.lookup.output.total }}"},
    editable=["amount"],
    next="refund",
)
wf.tool(
    "refund",
    issue_refund,
    args={"order_id": "{{ input.order_id }}", "amount": "{{ steps.approve.output.payload.amount }}"},
    next="done",
)
wf.end("done", output={"refund": "{{ steps.refund.output }}"})


async def main() -> None:
    result = await wf.run({"order_id": "O-1042"})
    (request,) = result.approvals
    print(result.status, "-", request.title, "-", request.summary, f"(needs {request.count} approvers)")
    for who, role in (("f1", "finance_lead"), ("c1", "cfo")):
        result = await wf.resume(
            result.state,
            [ApprovalDecision(approval_id=request.approval_id, decision="approve", approver=Principal(who, [role]))],
        )
    print(result.status, result.output)


if __name__ == "__main__":
    asyncio.run(main())
