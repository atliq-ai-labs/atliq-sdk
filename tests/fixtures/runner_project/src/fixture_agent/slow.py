"""Fixture agent whose tool never finishes in time: used to test ``cancel``."""

from __future__ import annotations

import asyncio
from typing import Any

from atliq.agents import Agent, tool
from atliq.testing import MockModel, text, tool_call


@tool(timeout_s=120)
async def slow(seconds: float = 60.0) -> str:
    """Sleep for a while."""
    await asyncio.sleep(seconds)
    return "done"


def script(messages: list[Any]) -> Any:
    if not any(m.role == "tool" for m in messages):
        return tool_call("slow", seconds=60.0)
    return text("finished")


agent: Agent[Any, str] = Agent(model=MockModel(script), name="slow-fixture", tools=[slow])
