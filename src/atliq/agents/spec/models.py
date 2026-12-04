"""Pydantic models of the agent spec document.

The JSON schema shipped as ``agent.schema.json`` is generated from these models
(``python -m atliq.agents.spec.schema``).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "AgentSpec",
    "AgentSpecBody",
    "ApprovalStepSpec",
    "ApprovalsSpec",
    "BranchCaseSpec",
    "BranchStepSpec",
    "BudgetSpec",
    "EndStepSpec",
    "GuardrailRef",
    "GuardrailsSpec",
    "LimitsSpec",
    "LlmStepSpec",
    "AgentStepSpec",
    "OutputSpec",
    "PolicyRuleSpec",
    "PolicySpec",
    "RequireSpec",
    "RetrySpec",
    "SpecMetadata",
    "StepSpec",
    "ToolStepSpec",
    "ToolkitRef",
    "WindowSpec",
    "WorkflowSpec",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class SpecMetadata(_Strict):
    id: str = Field(pattern=r"^[a-z0-9-]{3,48}$", description="Slug: [a-z0-9-]{3,48}")
    name: str
    description: str = ""


class OutputSpec(_Strict):
    format: Literal["text", "json"] = "text"
    schema_: dict[str, Any] | None = Field(default=None, alias="schema")


class RequireSpec(_Strict):
    roles: list[str] = Field(default_factory=list)
    count: int = Field(default=1, ge=1)
    separation_of_duties: bool = False
    expires_in_s: float | None = Field(default=None, gt=0)
    on_reject: str | None = None
    editable: list[str] = Field(default_factory=list)


class PolicyRuleSpec(_Strict):
    when: str
    require: RequireSpec | None = None
    allow: bool | None = None
    deny: str | None = None


class PolicySpec(_Strict):
    rules: list[PolicyRuleSpec] = Field(default_factory=list)
    default: Any = "allow"  # "allow" | {deny: reason} | {require: {...}}


RetryKind = Literal["Timeout", "ConnectionFailed", "Http5xx", "Http429"]


def _all_retry_kinds() -> list[RetryKind]:
    return ["Timeout", "ConnectionFailed", "Http5xx", "Http429"]


class RetrySpec(_Strict):
    max_attempts: int = Field(default=3, ge=1, le=20)
    backoff_s: float = Field(default=0.5, ge=0)
    retry_on: list[RetryKind] = Field(default_factory=_all_retry_kinds)


class _StepBase(_Strict):
    id: str = Field(min_length=1)
    next: str | None = None


class LlmStepSpec(_StepBase):
    type: Literal["llm"]
    prompt: str
    system: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    history: bool | None = None
    output: OutputSpec | None = None


class AgentStepSpec(_StepBase):
    type: Literal["agent"]
    prompt: str
    tools: list[str] | None = None
    max_iterations: int = Field(default=8, ge=1, le=50)
    system: str | None = None
    model: str | None = None
    history: bool | None = None
    output: OutputSpec | None = None


class ToolStepSpec(_StepBase):
    type: Literal["tool"]
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    timeout_s: float = Field(default=30, gt=0)
    retry: RetrySpec | None = None
    on_error: Literal["fail", "continue"] = "fail"
    approval: PolicySpec | None = None


class BranchCaseSpec(_Strict):
    when: str
    next: str


class BranchStepSpec(_Strict):
    id: str = Field(min_length=1)
    type: Literal["branch"]
    cases: list[BranchCaseSpec]
    default: str


class ApprovalStepSpec(_StepBase):
    type: Literal["approval"]
    title: str
    summary: str = ""
    payload: dict[str, Any] | None = None
    editable: list[str] | None = None
    policy: PolicySpec | None = None
    timeout_s: float = Field(default=86400, gt=0)
    on_reject: str | None = None


class EndStepSpec(_Strict):
    id: str = Field(min_length=1)
    type: Literal["end"]
    output: Any = None


StepSpec = Annotated[
    Union[LlmStepSpec, AgentStepSpec, ToolStepSpec, BranchStepSpec, ApprovalStepSpec, EndStepSpec],
    Field(discriminator="type"),
]


class WorkflowSpec(_Strict):
    start: str
    steps: list[StepSpec]


class GuardrailRef(_Strict):
    name: str
    config: dict[str, Any] = Field(default_factory=dict)


class GuardrailsSpec(_Strict):
    input: list[GuardrailRef] = Field(default_factory=list)
    output: list[GuardrailRef] = Field(default_factory=list)
    tool_input: list[GuardrailRef] = Field(default_factory=list)
    tool_output: list[GuardrailRef] = Field(default_factory=list)


class WindowSpec(_Strict):
    scope: str = Field(description="agent, key, principal or claim:<name>")
    window: Literal["minute", "hour", "day", "week", "month", "total"] = "day"
    max_cost: float | None = Field(default=None, ge=0)
    max_total_tokens: int | None = Field(default=None, ge=0)
    max_input_tokens: int | None = Field(default=None, ge=0)
    max_output_tokens: int | None = Field(default=None, ge=0)
    max_model_calls: int | None = Field(default=None, ge=0)


class BudgetSpec(_Strict):
    max_cost: float | None = Field(default=None, ge=0)
    currency: str = "USD"
    max_input_tokens: int | None = Field(default=None, ge=0)
    max_output_tokens: int | None = Field(default=None, ge=0)
    max_total_tokens: int | None = Field(default=None, ge=0)
    max_model_calls: int | None = Field(default=None, ge=0)
    max_tool_calls: int | None = Field(default=None, ge=0)
    max_iterations: int | None = Field(default=None, ge=0)
    max_seconds: float | None = Field(default=None, ge=0)
    warn_at: float = Field(default=0.8, gt=0, le=1)
    on_exceed: Literal["raise", "stop", "approve"] = "raise"
    windows: list[WindowSpec] = Field(default_factory=list)


class LimitsSpec(_Strict):
    max_steps: int = Field(default=25, ge=1, le=200)
    timeout_s: float = Field(default=300, ge=1, le=3600)


class ApprovalsSpec(_Strict):
    policy: PolicySpec


class ToolkitRef(_Strict):
    toolkit: str
    config: dict[str, Any] = Field(default_factory=dict)


class AgentSpecBody(_Strict):
    model: str = "default"
    instructions: str = ""
    input_schema: dict[str, Any] | None = None
    tools: list[Union[str, ToolkitRef]] = Field(default_factory=list)
    limits: LimitsSpec = Field(default_factory=LimitsSpec)
    budget: BudgetSpec | None = None
    guardrails: GuardrailsSpec | None = None
    approvals: ApprovalsSpec | None = None
    workflow: WorkflowSpec
    ui: dict[str, Any] | None = Field(default=None, description="Editor-only data, ignored by the engine")


class AgentSpec(_Strict):
    apiVersion: Literal["atliq.agentbuilder/v1"]
    kind: Literal["Agent"]
    metadata: SpecMetadata
    spec: AgentSpecBody
