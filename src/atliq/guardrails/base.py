"""Guardrail model: results, placements, ``Guardrails`` container and the engine hook.

The catalog of built-in guardrails lives in :mod:`atliq.guardrails.catalog`.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, Union, runtime_checkable

from pydantic import BaseModel, Field

from atliq.errors import ConfigurationError

if TYPE_CHECKING:
    from atliq.guardrails.context import GuardrailContext

__all__ = [
    "Blocked",
    "CustomGuardrail",
    "Guardrail",
    "GuardrailRecord",
    "GuardrailResult",
    "Guardrails",
    "InputGuardrail",
    "OutputGuardrail",
    "Placement",
    "ToolInputGuardrail",
    "ToolOutputGuardrail",
    "guardrail",
    "run_guardrails",
]

Action = Literal["allow", "block", "redact", "replace", "warn"]
Placement = Literal["input", "output", "tool_input", "tool_output"]


class GuardrailResult(BaseModel):
    """Outcome of one check. ``payload`` carries the substituted value for ``redact`` and ``replace``."""

    action: Action = "allow"
    payload: Any | None = None
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    tripwire: bool = False

    @classmethod
    def allow(cls, **details: Any) -> GuardrailResult:
        return cls(action="allow", details=details)

    @classmethod
    def block(cls, reason: str, *, tripwire: bool = True, **details: Any) -> GuardrailResult:
        return cls(action="block", reason=reason, tripwire=tripwire, details=details)

    @classmethod
    def redact(cls, payload: Any, reason: str | None = None, **details: Any) -> GuardrailResult:
        return cls(action="redact", payload=payload, reason=reason, details=details)

    @classmethod
    def replace(cls, payload: Any, reason: str | None = None, **details: Any) -> GuardrailResult:
        return cls(action="replace", payload=payload, reason=reason, details=details)

    @classmethod
    def warn(cls, reason: str, **details: Any) -> GuardrailResult:
        return cls(action="warn", reason=reason, details=details)


class GuardrailRecord(BaseModel):
    """A stored guardrail result (``RunResult.guardrails``)."""

    guardrail: str
    placement: Placement
    action: Action
    tripwire: bool = False
    reason: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    tool: str | None = None


@runtime_checkable
class Guardrail(Protocol):
    name: str

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult: ...


G = TypeVar("G", bound=Guardrail)

OnBlock = Literal["raise", "replace", "tool_error"]


@dataclass
class _Placed:
    guardrail: Guardrail
    on_block: OnBlock = "raise"
    replacement: str = "Sorry, I can't help with that."
    tools: Sequence[str] | None = None
    placement: Placement = "input"

    @property
    def name(self) -> str:
        return getattr(self.guardrail, "name", type(self.guardrail).__name__)

    def applies_to(self, tool: str | None) -> bool:
        if self.tools is None or tool is None:
            return True
        return tool in self.tools


class InputGuardrail(_Placed):
    """Runs before the first model call (``blocking``) or concurrently with it (``parallel``; a trip
    cancels the model call)."""

    mode: Literal["blocking", "parallel"]

    def __init__(
        self,
        guardrail: Guardrail,
        mode: Literal["blocking", "parallel"] = "blocking",
        on_block: OnBlock = "raise",
        replacement: str = "Sorry, I can't help with that.",
    ) -> None:
        if on_block == "tool_error":
            raise ConfigurationError("on_block='tool_error' only applies to tool guardrails")
        super().__init__(guardrail, on_block, replacement, None, "input")
        self.mode = mode


class OutputGuardrail(_Placed):
    """Runs after output validation."""

    def __init__(
        self, guardrail: Guardrail, on_block: OnBlock = "raise", replacement: str = "Sorry, I can't help with that."
    ) -> None:
        if on_block == "tool_error":
            raise ConfigurationError("on_block='tool_error' only applies to tool guardrails")
        super().__init__(guardrail, on_block, replacement, None, "output")


class ToolInputGuardrail(_Placed):
    """Runs before approval and execution of each matching tool call. Payload: ``{"tool", "arguments"}``."""

    def __init__(
        self, guardrail: Guardrail, tools: Sequence[str] | None = None, on_block: OnBlock = "raise"
    ) -> None:
        if on_block == "replace":
            raise ConfigurationError("on_block='replace' only applies to input and output guardrails")
        super().__init__(guardrail, on_block, "", tools, "tool_input")


class ToolOutputGuardrail(_Placed):
    """Runs after each matching tool call, before the result reaches the model."""

    def __init__(
        self, guardrail: Guardrail, tools: Sequence[str] | None = None, on_block: OnBlock = "raise"
    ) -> None:
        if on_block == "replace":
            raise ConfigurationError("on_block='replace' only applies to input and output guardrails")
        super().__init__(guardrail, on_block, "", tools, "tool_output")


PlacedLike = Union[Guardrail, _Placed]


def _wrap(items: Iterable[Any], cls: type[_Placed]) -> list[Any]:
    out: list[Any] = []
    for item in items:
        if isinstance(item, _Placed):
            if not isinstance(item, cls):
                raise ConfigurationError(f"{type(item).__name__} cannot be used here: expected {cls.__name__}")
            out.append(item)
        else:
            out.append(cls(item))
    return out


class Guardrails:
    """The guardrails of an agent or workflow. Bare guardrails are wrapped with default options."""

    def __init__(
        self,
        input: Iterable[Any] = (),
        output: Iterable[Any] = (),
        tool_input: Iterable[Any] = (),
        tool_output: Iterable[Any] = (),
    ) -> None:
        self.input: list[InputGuardrail] = _wrap(input, InputGuardrail)
        self.output: list[OutputGuardrail] = _wrap(output, OutputGuardrail)
        self.tool_input: list[ToolInputGuardrail] = _wrap(tool_input, ToolInputGuardrail)
        self.tool_output: list[ToolOutputGuardrail] = _wrap(tool_output, ToolOutputGuardrail)

    def is_empty(self) -> bool:
        return not (self.input or self.output or self.tool_input or self.tool_output)

    def merged(self, other: Guardrails | None) -> Guardrails:
        if other is None:
            return self
        return Guardrails(
            self.input + other.input,
            self.output + other.output,
            self.tool_input + other.tool_input,
            self.tool_output + other.tool_output,
        )

    def uses_model(self) -> bool:
        return any(
            getattr(p.guardrail, "uses_model", False)
            for group in (self.input, self.output, self.tool_input, self.tool_output)
            for p in group
        )


@dataclass
class Blocked:
    placed: _Placed
    result: GuardrailResult


@dataclass
class GuardrailRun:
    payload: Any
    records: list[GuardrailRecord] = field(default_factory=list)
    blocked: Blocked | None = None


async def run_guardrails(
    placed: Sequence[_Placed],
    payload: Any,
    ctx: GuardrailContext,
    *,
    tool: str | None = None,
    on_checked: Callable[[GuardrailRecord], Awaitable[None]] | None = None,
    span_factory: Callable[[str, dict[str, Any]], Any] | None = None,
) -> GuardrailRun:
    """Run ``placed`` in order over ``payload``. Redactions and replacements chain; the first block stops."""
    run = GuardrailRun(payload=payload)
    for p in placed:
        if not p.applies_to(tool):
            continue
        attrs = {"atliq.guardrail.placement": p.placement}
        span_cm = span_factory(f"atliq.guardrail {p.name}", attrs) if span_factory else None
        span = span_cm.__enter__() if span_cm is not None else None
        try:
            raw: Any = p.guardrail.check(ctx, run.payload)
            if inspect.isawaitable(raw):
                raw = await raw
            if isinstance(raw, bool):  # tolerate custom guardrails returning a bool
                raw = GuardrailResult.allow() if raw else GuardrailResult.block("check failed")
            result: GuardrailResult = raw
            if span is not None:
                span.set_attribute("atliq.guardrail.action", result.action)
                span.set_attribute("atliq.guardrail.tripwire", bool(result.tripwire))
        finally:
            if span_cm is not None:
                span_cm.__exit__(None, None, None)
        record = GuardrailRecord(
            guardrail=p.name,
            placement=p.placement,
            action=result.action,
            tripwire=result.tripwire,
            reason=result.reason,
            details=result.details,
            tool=tool,
        )
        run.records.append(record)
        if on_checked is not None:
            await on_checked(record)
        if result.action in ("redact", "replace"):
            run.payload = result.payload
        elif result.action == "block":
            run.blocked = Blocked(p, result)
            return run
    return run


# --------------------------------------------------------------------------- custom guardrails


class CustomGuardrail:
    """A guardrail built from a function by :func:`guardrail`."""

    def __init__(self, fn: Callable[..., Any], name: str, placement: Placement, uses_model: bool = False) -> None:
        self.fn = fn
        self.name = name
        self.placement = placement
        self.uses_model = uses_model
        self._takes_ctx = len(inspect.signature(fn).parameters) >= 2

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        out = self.fn(ctx, payload) if self._takes_ctx else self.fn(payload)
        if inspect.isawaitable(out):
            out = await out
        if isinstance(out, GuardrailResult):
            return out
        if isinstance(out, bool):
            return GuardrailResult.allow() if out else GuardrailResult.block(f"{self.name} rejected the payload")
        if out is None:
            return GuardrailResult.allow()
        raise TypeError(f"custom guardrail '{self.name}' must return GuardrailResult or bool, not {type(out).__name__}")

    def placed(self, **options: Any) -> _Placed:
        """The guardrail wrapped for its declared placement."""
        cls: dict[str, type[_Placed]] = {
            "input": InputGuardrail,
            "output": OutputGuardrail,
            "tool_input": ToolInputGuardrail,
            "tool_output": ToolOutputGuardrail,
        }
        return cls[self.placement](self, **options)


def guardrail(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    placement: Placement = "input",
    name: str | None = None,
) -> Any:
    """Decorator: make a function a guardrail. The function takes ``(payload)`` or ``(ctx, payload)`` and
    returns a :class:`GuardrailResult` or a bool (``True`` allows)."""

    def wrap(f: Callable[..., Any]) -> CustomGuardrail:
        return CustomGuardrail(f, name or f.__name__, placement)

    return wrap(fn) if fn is not None else wrap
