"""Fixture agent with a deterministic answer: ``echo: <input>``. Used by the CLI run and eval tests."""

from __future__ import annotations

from typing import Any

from atliq.agents import Agent
from atliq.testing import MockModel, text


def script(messages: list[Any]) -> Any:
    last_user = [m for m in messages if m.role == "user"][-1]
    return text("echo: " + last_user.text)


agent: Agent[Any, str] = Agent(model=MockModel(script), name="echo-fixture")
