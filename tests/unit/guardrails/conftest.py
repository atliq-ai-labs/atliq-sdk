"""Fixtures for the guardrail tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from atliq.agents.context import RunContext
from atliq.agents.models.base import Model
from atliq.guardrails.base import Placement
from atliq.guardrails.context import GuardrailContext


@pytest.fixture
def make_ctx() -> Callable[..., GuardrailContext]:
    """``make_ctx(placement="input", retrieved=[...], model=MockModel(...))``."""

    def make(
        placement: Placement = "input",
        *,
        tool: str | None = None,
        retrieved: list[dict[str, Any]] | None = None,
        model: Model | None = None,
    ) -> GuardrailContext:
        return GuardrailContext(
            run=RunContext(deps=None, run_id="run_test"),
            placement=placement,
            tool=tool,
            retrieved=retrieved or [],
            default_model=model,
        )

    return make
