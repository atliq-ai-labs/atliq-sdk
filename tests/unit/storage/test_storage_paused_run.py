"""A run that paused for approval survives the checkpointer and resumes with a fresh agent (and, for the
file and SQLite backends, a fresh checkpointer object, as another process would have)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from atliq.agents import Agent, Principal
from atliq.agents.approvals import ApprovalDecision, ApprovalPolicy, Approvers
from atliq.agents.checkpoint import FileCheckpointer, SQLiteCheckpointer
from atliq.agents.state import RunState
from atliq.agents.tools import FunctionTool
from atliq.testing import MockModel, text, tool_call


def build_agent(model: MockModel, checkpointer: Any, executed: list[tuple[str, float]]) -> Agent[Any, str]:
    def request_refund(order_id: str, amount: float) -> str:
        """Request a refund for an order."""
        executed.append((order_id, amount))
        return f"refunded {order_id}"

    return Agent(
        model=model,
        name="refunder",
        instructions="Refund orders.",
        tools=[FunctionTool(request_refund, side_effects="write")],
        approvals=ApprovalPolicy(default=Approvers(roles=["finance_lead"], count=1, separation_of_duties=True)),
        checkpointer=checkpointer,
    )


def factories(tmp_path: Path) -> dict[str, Callable[[], Any]]:
    return {
        "file": lambda: FileCheckpointer(tmp_path / "ckpt"),
        "sqlite": lambda: SQLiteCheckpointer(tmp_path / "ckpt.db"),
    }


@pytest.mark.parametrize("kind", ["file", "sqlite"])
async def test_paused_run_round_trips_and_resumes_in_a_fresh_agent(kind: str, tmp_path: Path) -> None:
    make = factories(tmp_path)[kind]
    executed: list[tuple[str, float]] = []

    first = build_agent(MockModel([tool_call("request_refund", order_id="O-1", amount=10)]), make(), executed)
    paused = await first.run("refund O-1", principal=Principal("agent-owner", roles=["care"]))
    assert paused.status == "awaiting_approval"
    assert executed == []  # not run before approval
    approval = paused.pending_approvals[0]

    # what the checkpointer holds is the state the run returned, and it is plain JSON
    stored = await make().load(paused.run_id)
    assert stored is not None and stored.status == "awaiting_approval"
    assert stored.model_dump(mode="json") == paused.state.model_dump(mode="json")
    assert RunState.from_json(stored.to_json()).model_dump(mode="json") == stored.model_dump(mode="json")

    # a new agent object and a new checkpointer object continue the run
    second = build_agent(MockModel([text("Refund issued.")]), make(), executed)
    decision = ApprovalDecision(
        approval_id=approval.approval_id,
        decision="approve",
        approver=Principal("lead-1", roles=["finance_lead"]),
        comment="ok",
    )
    done = await second.resume(paused.run_id, decisions=[decision])
    assert done.status == "completed"
    assert done.output == "Refund issued."
    assert executed == [("O-1", 10.0)]  # exactly once

    final = await make().load(paused.run_id)
    assert final is not None and final.status == "completed"
    assert final.tool_results[paused.state.pending_calls[0].call_id].content == "refunded O-1"  # type: ignore[index]

    # resuming a finished run runs nothing again
    again = await build_agent(MockModel([]), make(), executed).resume(paused.run_id)
    assert again.status == "completed" and executed == [("O-1", 10.0)]
