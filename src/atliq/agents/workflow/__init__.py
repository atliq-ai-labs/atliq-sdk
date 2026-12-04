"""Workflows: the graph engine behind AgentBuilder specs, also usable in code.

The engine loads lazily: ``atliq.agents.rest`` and the approval predicates import only the expression
module, and must not pull in the whole agent stack.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from atliq.agents.workflow.expressions import ExpressionError, evaluate_condition, render_string, render_value

if TYPE_CHECKING:  # pragma: no cover
    from atliq.agents.workflow.steps import (
        AgentStep,
        ApprovalStep,
        BranchStep,
        EndStep,
        LlmStep,
        OutputFormat,
        Step,
        ToolStep,
    )
    from atliq.agents.workflow.workflow import (
        Workflow,
        approvals_from_spec,
        budget_from_spec,
        guardrails_from_spec,
    )

_LAZY = {
    **dict.fromkeys(
        ["AgentStep", "ApprovalStep", "BranchStep", "EndStep", "LlmStep", "OutputFormat", "Step", "ToolStep"],
        "atliq.agents.workflow.steps",
    ),
    **dict.fromkeys(
        ["Workflow", "approvals_from_spec", "budget_from_spec", "guardrails_from_spec"],
        "atliq.agents.workflow.workflow",
    ),
}

__all__ = [
    "AgentStep",
    "ApprovalStep",
    "BranchStep",
    "EndStep",
    "ExpressionError",
    "LlmStep",
    "OutputFormat",
    "Step",
    "ToolStep",
    "Workflow",
    "approvals_from_spec",
    "budget_from_spec",
    "evaluate_condition",
    "guardrails_from_spec",
    "render_string",
    "render_value",
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'atliq.agents.workflow' has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
