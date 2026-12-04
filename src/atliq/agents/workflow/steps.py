"""Workflow steps as plain dataclasses.

Templated fields (``prompt``, ``args``, ``when``...) take template strings (spec compatible) or Python
callables of the run variables (code-native: ``Workflow.to_spec()`` then raises ``NotSpecCompatible``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from atliq.agents.approvals.policy import ApprovalPolicy
from atliq.agents.retry import RetryPolicy
from atliq.agents.spec import models as sm
from atliq.errors import NotSpecCompatible

__all__ = [
    "AgentStep",
    "ApprovalStep",
    "BranchStep",
    "EndStep",
    "LlmStep",
    "OutputFormat",
    "Step",
    "ToolStep",
    "step_from_spec",
]

Templated = Any  # str | Callable[[dict[str, Any]], Any] | dict | list | scalar


def _plain(value: Any, path: str) -> Any:
    """``value`` if it contains only JSON-like data (templates are strings); callables are not spec data."""
    if callable(value):
        raise NotSpecCompatible(path, f"{path} is a Python callable, which cannot be written to a spec")
    if isinstance(value, dict):
        return {k: _plain(v, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise NotSpecCompatible(path, f"{path} holds a {type(value).__name__}, which cannot be written to a spec")


@dataclass
class OutputFormat:
    format: Literal["text", "json"] = "text"
    schema: dict[str, Any] | None = None

    def to_spec(self) -> dict[str, Any]:
        out: dict[str, Any] = {"format": self.format}
        if self.schema is not None:
            out["schema"] = self.schema
        return out


@dataclass
class Step:
    id: str
    next: str | None = None
    type: ClassVar[str] = ""

    def to_spec(self, path: str) -> dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError

    def _base(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "type": self.type}
        return out

    def _with_next(self, out: dict[str, Any]) -> dict[str, Any]:
        if self.next is not None:
            out["next"] = self.next
        return out


@dataclass
class LlmStep(Step):
    prompt: Templated = ""
    system: Templated | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    history: bool = False
    output: OutputFormat | None = None
    type: ClassVar[str] = "llm"

    def to_spec(self, path: str) -> dict[str, Any]:
        out = self._base()
        out["prompt"] = _plain(self.prompt, f"{path}.prompt")
        for key in ("system", "model", "temperature", "max_tokens"):
            value = getattr(self, key)
            if value is not None:
                out[key] = _plain(value, f"{path}.{key}")
        if self.history:
            out["history"] = True
        if self.output is not None:
            out["output"] = self.output.to_spec()
        return self._with_next(out)


@dataclass
class AgentStep(Step):
    prompt: Templated = ""
    tools: list[str] | None = None
    max_iterations: int = 8
    system: Templated | None = None
    model: str | None = None
    history: bool = False
    output: OutputFormat | None = None
    type: ClassVar[str] = "agent"

    def to_spec(self, path: str) -> dict[str, Any]:
        out = self._base()
        out["prompt"] = _plain(self.prompt, f"{path}.prompt")
        if self.tools is not None:
            out["tools"] = list(self.tools)
        if self.max_iterations != 8:
            out["max_iterations"] = self.max_iterations
        for key in ("system", "model"):
            value = getattr(self, key)
            if value is not None:
                out[key] = _plain(value, f"{path}.{key}")
        if self.history:
            out["history"] = True
        if self.output is not None:
            out["output"] = self.output.to_spec()
        return self._with_next(out)


@dataclass
class ToolStep(Step):
    tool: str = ""
    args: Templated = field(default_factory=dict)
    timeout_s: float | None = None
    retry: RetryPolicy | None = None
    on_error: Literal["fail", "continue"] = "fail"
    approval: ApprovalPolicy | None = None
    type: ClassVar[str] = "tool"

    def to_spec(self, path: str) -> dict[str, Any]:
        out = self._base()
        out["tool"] = self.tool
        out["args"] = _plain(self.args, f"{path}.args")
        if self.timeout_s is not None:
            out["timeout_s"] = self.timeout_s
        if self.retry is not None:
            out["retry"] = self.retry.to_dict()
        if self.on_error != "fail":
            out["on_error"] = self.on_error
        if self.approval is not None:
            out["approval"] = self.approval.to_spec()
        return self._with_next(out)


@dataclass
class BranchStep(Step):
    cases: list[tuple[Templated, str]] = field(default_factory=list)
    default: str | None = None
    type: ClassVar[str] = "branch"

    def to_spec(self, path: str) -> dict[str, Any]:
        out = self._base()
        out["cases"] = [
            {"when": _plain(when, f"{path}.cases[{i}].when"), "next": nxt} for i, (when, nxt) in enumerate(self.cases)
        ]
        if self.default is None:
            raise NotSpecCompatible(f"{path}.default", "a branch needs a default to be written to a spec")
        out["default"] = self.default
        return out


@dataclass
class ApprovalStep(Step):
    title: Templated = ""
    summary: Templated = ""
    payload: Templated | None = None
    editable: list[str] | None = None
    policy: ApprovalPolicy | None = None
    timeout_s: float = 86400.0
    on_reject: str | None = None
    type: ClassVar[str] = "approval"

    def to_spec(self, path: str) -> dict[str, Any]:
        out = self._base()
        out["title"] = _plain(self.title, f"{path}.title")
        out["summary"] = _plain(self.summary, f"{path}.summary")
        if self.payload is not None:
            out["payload"] = _plain(self.payload, f"{path}.payload")
        if self.editable:
            out["editable"] = list(self.editable)
        if self.policy is not None:
            out["policy"] = self.policy.to_spec()
        if self.timeout_s != 86400.0:
            out["timeout_s"] = self.timeout_s
        if self.on_reject is not None:
            out["on_reject"] = self.on_reject
        return self._with_next(out)


@dataclass
class EndStep(Step):
    output: Templated = None
    type: ClassVar[str] = "end"

    def to_spec(self, path: str) -> dict[str, Any]:
        out = self._base()
        out["output"] = _plain(self.output, f"{path}.output")
        return out


def _output(spec: sm.OutputSpec | None) -> OutputFormat | None:
    if spec is None:
        return None
    return OutputFormat(format=spec.format, schema=spec.schema_)


def step_from_spec(step: Any, default_next: str | None) -> Step:
    """Build a step from its spec model. ``default_next`` is the following step of the list, used when the
    spec leaves ``next`` out."""
    if isinstance(step, sm.LlmStepSpec):
        return LlmStep(
            step.id, step.next or default_next, step.prompt, step.system, step.model, step.temperature,
            step.max_tokens, bool(step.history), _output(step.output),
        )
    if isinstance(step, sm.AgentStepSpec):
        return AgentStep(
            step.id, step.next or default_next, step.prompt, step.tools, step.max_iterations, step.system,
            step.model, bool(step.history), _output(step.output),
        )
    if isinstance(step, sm.ToolStepSpec):
        retry = None
        if step.retry is not None:
            retry = RetryPolicy.from_dict(step.retry.model_dump())
        approval = ApprovalPolicy.from_spec(step.approval.model_dump()) if step.approval is not None else None
        return ToolStep(
            step.id, step.next or default_next, step.tool, step.args, step.timeout_s, retry, step.on_error, approval
        )
    if isinstance(step, sm.BranchStepSpec):
        return BranchStep(step.id, None, [(c.when, c.next) for c in step.cases], step.default)
    if isinstance(step, sm.ApprovalStepSpec):
        policy = ApprovalPolicy.from_spec(step.policy.model_dump()) if step.policy is not None else None
        return ApprovalStep(
            step.id, step.next or default_next, step.title, step.summary, step.payload, step.editable, policy,
            step.timeout_s, step.on_reject,
        )
    if isinstance(step, sm.EndStepSpec):
        return EndStep(step.id, None, step.output)
    raise TypeError(f"unsupported step spec {step!r}")  # pragma: no cover


Callback = Callable[[dict[str, Any]], Any]
