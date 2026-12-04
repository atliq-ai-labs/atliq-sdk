"""``atliq.agents``: code-first agents.

>>> from atliq.agents import Agent
>>> from atliq.agents.models import OpenAICompatible
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from atliq.agents.agent import Agent
from atliq.agents.approvals import (
    Allow,
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    Approvers,
    Arg,
    Ctx,
    Deny,
    Rule,
)
from atliq.agents.budgets import Budget, InMemoryBudgetLedger, LedgerBudget
from atliq.agents.context import Principal, RunContext
from atliq.agents.events import (
    ApprovalRequested,
    BudgetWarning,
    Event,
    GuardrailChecked,
    ModelRequested,
    RunFinished,
    RunStarted,
    TextDelta,
    ToolCalled,
    ToolResult,
)
from atliq.agents.principal import PrincipalSigner, verify_principal
from atliq.agents.protocols import AgentLike
from atliq.agents.rest import RestTool
from atliq.agents.result import RunResult
from atliq.agents.retry import Exponential, Fixed, RetryPolicy
from atliq.agents.state import RunState
from atliq.agents.tools import FunctionTool, Tool, tool
from atliq.errors import (
    AgentLocked,
    ApprovalRejected,
    AtliqError,
    BudgetExceeded,
    GuardrailTripped,
    MaxIterationsExceeded,
    ModelError,
    ModelRetry,
    NotSpecCompatible,
    OutputValidationError,
    ToolError,
)

if TYPE_CHECKING:  # pragma: no cover
    from atliq.agents.client import Client
    from atliq.agents.knowledge import KnowledgeTool
    from atliq.agents.remote import RemoteAgent
    from atliq.agents.workflow import Workflow

__all__ = [
    "Agent",
    "AgentLike",
    "AgentLocked",
    "Allow",
    "ApprovalDecision",
    "ApprovalPolicy",
    "ApprovalRejected",
    "ApprovalRequest",
    "ApprovalRequested",
    "Approvers",
    "Arg",
    "AtliqError",
    "Budget",
    "BudgetExceeded",
    "BudgetWarning",
    "Client",
    "Ctx",
    "Deny",
    "Event",
    "Exponential",
    "Fixed",
    "FunctionTool",
    "GuardrailChecked",
    "GuardrailTripped",
    "InMemoryBudgetLedger",
    "KnowledgeTool",
    "LedgerBudget",
    "MaxIterationsExceeded",
    "ModelError",
    "ModelRequested",
    "ModelRetry",
    "NotSpecCompatible",
    "OutputValidationError",
    "Principal",
    "PrincipalSigner",
    "RemoteAgent",
    "RestTool",
    "RetryPolicy",
    "Rule",
    "RunContext",
    "RunFinished",
    "RunResult",
    "RunStarted",
    "RunState",
    "TextDelta",
    "Tool",
    "ToolCalled",
    "ToolError",
    "ToolResult",
    "Workflow",
    "tool",
    "verify_principal",
]


def __getattr__(name: str) -> Any:
    # The hosted client, remote agent and workflow engine load on first use.
    if name == "Client":
        from atliq.agents.client import Client

        return Client
    if name == "KnowledgeTool":
        from atliq.agents.knowledge import KnowledgeTool

        return KnowledgeTool
    if name == "RemoteAgent":
        from atliq.agents.remote import RemoteAgent

        return RemoteAgent
    if name == "Workflow":
        from atliq.agents.workflow import Workflow

        return Workflow
    raise AttributeError(f"module 'atliq.agents' has no attribute {name!r}")
