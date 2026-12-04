"""Fixture agent that reports the environment variable names it can see: used to test env scrubbing."""

from __future__ import annotations

import json
import os
from typing import Any

from atliq.agents import Agent, tool
from atliq.testing import MockModel, text, tool_call


@tool
def env_keys() -> list[str]:
    """Names of the environment variables visible to the project."""
    return sorted(os.environ)


def script(messages: list[Any]) -> Any:
    results = [m for m in messages if m.role == "tool"]
    if not results:
        return tool_call("env_keys")
    return text(json.dumps(json.loads(results[-1].content)))


agent: Agent[Any, str] = Agent(model=MockModel(script), name="env-fixture", tools=[env_keys])
