"""Fixture agent: look up an order, then refund it (the refund needs one approval).

The model is a function of the messages, so a second process that resumes the run from its state continues the
script where the first one stopped. Tool calls are appended to the file named by ``FIXTURE_LOG``.
"""

from __future__ import annotations

import os
from typing import Any

from atliq.agents import Agent, tool
from atliq.testing import MockModel, text, tool_call


def _log(line: str) -> None:
    path = os.environ.get("FIXTURE_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


@tool(side_effects="read")
def lookup_order(order_id: str) -> dict[str, Any]:
    """Look up an order."""
    _log(f"lookup:{order_id}")
    return {"order_id": order_id, "total": 120.0}


@tool(side_effects="write", requires_approval=True)
def issue_refund(order_id: str, amount: float) -> dict[str, Any]:
    """Issue a refund."""
    _log(f"refund:{order_id}:{amount}")
    return {"refunded": amount}


def script(messages: list[Any]) -> Any:
    results = [m for m in messages if m.role == "tool"]
    if not results:
        return tool_call("lookup_order", order_id="O-1")
    if len(results) == 1:
        return tool_call("issue_refund", order_id="O-1", amount=120.0)
    return text("refunded 120.0 on O-1")


agent: Agent[Any, str] = Agent(
    model=MockModel(script),
    name="runner-fixture",
    instructions="You are a refund assistant.",
    tools=[lookup_order, issue_refund],
)
