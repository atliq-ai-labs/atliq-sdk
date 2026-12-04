"""``RunState``: everything needed to resume a run, as a JSON-serializable Pydantic model."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from atliq.agents.approvals.request import ApprovalDecision, ApprovalRequest
from atliq.agents.context import Principal
from atliq.agents.models.base import Message, Usage
from atliq.guardrails.base import GuardrailRecord
from atliq.version import __version__

__all__ = ["PendingCall", "RunState", "ToolResultRecord"]

RunStatus = Literal["running", "awaiting_approval", "completed", "failed"]


class ToolResultRecord(BaseModel):
    """A finished tool call. Stored by ``call_id``: a resumed run never calls a finished tool again."""

    content: str
    is_error: bool = False
    #: The tool asked the model to retry (``ModelRetry``) rather than failing.
    retry_requested: bool = False
    attempts: int = 1
    #: Result of a validation error against the tool's schema (counts against ``output_retries``).
    validation_error: bool = False
    #: The tool returned structured data (``content`` is its JSON), not a plain string.
    structured: bool = False


class PendingCall(BaseModel):
    """One tool call of the model turn that is being processed."""

    call_id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    step_id: str = ""
    status: Literal["pending", "awaiting_approval", "approved", "done"] = "pending"
    approval_id: str | None = None
    #: Tool input guardrails already ran for this call (do not run them twice after a pause).
    input_checked: bool = False


class RunState(BaseModel):
    run_id: str
    agent_name: str
    spec_hash: str | None = None
    sdk_version: str = __version__
    status: RunStatus = "running"

    input: Any = None
    messages: list[Message] = Field(default_factory=list)
    #: Number of leading messages that came from the session store (not appended again).
    history_len: int = 0
    iteration: int = 0
    #: The tool calls of the model turn in flight; ``None`` between turns.
    pending_calls: list[PendingCall] | None = None
    tool_results: dict[str, ToolResultRecord] = Field(default_factory=dict)
    approvals: list[ApprovalRequest] = Field(default_factory=list)
    decisions: list[ApprovalDecision] = Field(default_factory=list)

    usage: Usage = Field(default_factory=Usage)
    cost: float | None = None
    budget: dict[str, Any] = Field(default_factory=dict)
    guardrails: list[GuardrailRecord] = Field(default_factory=list)
    retrieved: list[dict[str, Any]] = Field(default_factory=list)

    metadata: dict[str, Any] = Field(default_factory=dict)
    principal: Principal | None = None
    session_id: str | None = None
    idempotency_key: str | None = None

    input_guardrails_done: bool = False
    output_retries_used: int = 0
    output: Any = None
    note: str | None = None
    error: str | None = None
    error_code: str | None = None

    trace_id: str | None = None
    traceparent: str | None = None
    event_seq: int = 0

    #: Used by the workflow engine: ``current_step``, ``step_outputs``, the nested agent step state.
    workflow: dict[str, Any] | None = None

    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def pending_approvals(self) -> list[ApprovalRequest]:
        return [a for a in self.approvals if a.status == "pending"]

    def approval_for(self, approval_id: str) -> ApprovalRequest | None:
        for a in self.approvals:
            if a.approval_id == approval_id:
                return a
        return None

    def to_json(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_json(cls, text: str | bytes) -> RunState:
        return cls.model_validate_json(text)
