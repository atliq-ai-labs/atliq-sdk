"""Approvals: a run pauses for a human, serializes to JSON, and resumes (even in another process).

A tool call that the policy gates is not executed. ``run`` returns ``status="awaiting_approval"``; the caller
collects decisions and calls ``resume``. Completed tool calls are never repeated.
"""

from __future__ import annotations

from datetime import timedelta

from atliq.agents import (
    Agent,
    ApprovalDecision,
    ApprovalPolicy,
    Approvers,
    Arg,
    Principal,
    Rule,
    RunContext,
    tool,
)
from atliq.agents.approvals import Tool
from atliq.agents.checkpoint import InMemoryCheckpointer
from atliq.agents.state import RunState
from atliq.testing import MockModel, text, tool_call

policy = ApprovalPolicy(
    rules=[
        Rule(Tool("delete_*"), Approvers(roles=["admin"])),
        Rule(
            Tool("request_refund") & Arg("amount").gt(5000),
            Approvers(roles=["finance_lead"], count=1, separation_of_duties=True, expires_in=timedelta(hours=24)),
        ),
    ],
    default=ApprovalPolicy().default,  # everything else runs without a human
)


@tool(side_effects="write", idempotent=True)
async def request_refund(ctx: RunContext[None], order_id: str, amount: float) -> dict[str, object]:
    """Request a refund for an order.

    Args:
        order_id: The order identifier.
        amount: Refund amount in rupees.
    """
    # a real implementation passes ctx.idempotency_key to the payment API, so a retry cannot refund twice
    return {"order_id": order_id, "amount": amount, "idempotency_key": ctx.idempotency_key[:12]}


def make_agent() -> Agent[None, str]:
    model = MockModel([tool_call("request_refund", order_id="O-1042", amount=9000), text("The refund is done.")])
    return Agent(model, tools=[request_refund], approvals=policy, checkpointer=InMemoryCheckpointer())


async def main() -> None:
    agent = make_agent()
    result = await agent.run("Refund order O-1042", principal=Principal("u7", roles=["care"]))
    print(result.status, [a.tool for a in result.approvals])  # awaiting_approval ['request_refund']

    saved = result.state.to_json()  # plain JSON: store it anywhere
    request = result.approvals[0]
    print("needs one of:", request.required_roles)

    # ... later, possibly in another process: rebuild the agent and resume from the saved state
    agent2 = Agent(
        MockModel([text("The refund is done.")]), tools=[request_refund], approvals=policy
    )
    finished = await agent2.resume(
        RunState.from_json(saved),
        decisions=[
            ApprovalDecision(
                approval_id=request.approval_id,
                decision="approve",
                approver=Principal("f1", roles=["finance_lead"]),
                comment="checked the order",
            )
        ],
    )
    print(finished.status, "-", finished.output)


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
