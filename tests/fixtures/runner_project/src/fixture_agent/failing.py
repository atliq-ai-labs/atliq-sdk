"""Fixture agent whose model fails: used to test the ``error`` message."""

from __future__ import annotations

from typing import Any

from atliq.agents import Agent
from atliq.testing import MockModel, error

agent: Agent[Any, str] = Agent(model=MockModel([error(ValueError("the model is down"))]), name="failing-fixture")
