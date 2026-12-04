"""``RunResult``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel

from atliq.agents.approvals.request import ApprovalRequest
from atliq.agents.events import Event
from atliq.agents.models.base import Message, Usage
from atliq.agents.state import RunState
from atliq.agents.tools import to_jsonable
from atliq.guardrails.base import GuardrailRecord

__all__ = ["RunResult"]

OutT = TypeVar("OutT")


@dataclass
class RunResult(Generic[OutT]):
    """What a run returns. ``status`` is ``"completed"``, ``"awaiting_approval"`` or ``"failed"``.

    Failures that are not approvals are raised as exceptions (``GuardrailTripped``, ``BudgetExceeded``,
    ``MaxIterationsExceeded``, ``OutputValidationError``, ``ToolError``, ``ModelError``); a result with
    ``status="failed"`` is only returned when a stored failed run is looked up by idempotency key.
    """

    run_id: str
    status: Literal["completed", "awaiting_approval", "failed"]
    output: OutT | None
    messages: list[Message]
    usage: Usage
    cost: float | None
    guardrails: list[GuardrailRecord]
    approvals: list[ApprovalRequest]
    state: RunState
    trace_id: str | None = None
    note: str | None = None
    error: str | None = None
    events: list[Event] = field(default_factory=list)

    @property
    def pending_approvals(self) -> list[ApprovalRequest]:
        return [a for a in self.approvals if a.status == "pending"]

    def to_dict(self) -> dict[str, Any]:
        """The JSON form used by the runner protocol (``finished`` messages) and the platform."""
        out = self.output
        return {
            "run_id": self.run_id,
            "status": self.status,
            "output": out.model_dump(mode="json") if isinstance(out, BaseModel) else to_jsonable(out),
            "usage": self.usage.model_dump(),
            "cost": self.cost,
            "guardrails": [g.model_dump(mode="json") for g in self.guardrails],
            "approvals": [a.model_dump(mode="json") for a in self.approvals],
            "trace_id": self.trace_id,
            "note": self.note,
            "error": self.error,
        }
