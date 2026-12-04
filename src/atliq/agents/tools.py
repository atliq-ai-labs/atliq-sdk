"""Tools: typed functions the model can call."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import re
import typing
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import httpx
import jsonschema
from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic import ValidationError as PydanticValidationError
from pydantic_core import to_jsonable_python

from atliq.agents.context import RunContext
from atliq.agents.models.base import ToolSpec
from atliq.agents.retry import RetryPolicy
from atliq.errors import ModelRetry, ToolError

if TYPE_CHECKING:
    from atliq.agents.approvals.policy import ApprovalPolicy
    from atliq.guardrails.base import Guardrails

__all__ = [
    "FunctionTool",
    "SideEffects",
    "Tool",
    "ToolArgumentError",
    "coerce_tools",
    "parse_docstring",
    "serialize_result",
    "tool",
    "to_jsonable",
]

SideEffects = Literal["none", "read", "write"]


class ToolArgumentError(ToolError):
    """The model passed arguments that do not match the tool's schema."""

    def __init__(self, message: str) -> None:
        super().__init__(message, retryable=False)


def to_jsonable(value: Any) -> Any:
    """JSON-serializable form of a tool result (Pydantic models via ``model_dump(mode="json")``)."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable_python(dataclasses.asdict(value), fallback=str)
    try:
        return to_jsonable_python(value, fallback=str)
    except Exception:  # pragma: no cover - defensive
        return str(value)


def serialize_result(value: Any) -> str:
    """Text placed in the tool message: strings as they are, everything else as JSON."""
    if isinstance(value, str):
        return value
    return json.dumps(to_jsonable(value), ensure_ascii=False, default=str)


# --------------------------------------------------------------------------- docstrings

_GOOGLE_SECTIONS = {"args", "arguments", "parameters", "params"}
_ANY_SECTION = re.compile(
    r"^(args|arguments|parameters|params|returns?|yields?|raises?|examples?|notes?|see also|attributes|warns?)\s*:?\s*$",
    re.I,
)
_GOOGLE_PARAM = re.compile(r"^\s*\*{0,2}(\w+)\s*(?:\(([^)]*)\))?\s*:\s*(.*)$")


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Return ``(summary, {param: description})`` for a Google or NumPy style docstring."""
    if not doc:
        return "", {}
    lines = inspect.cleandoc(doc).splitlines()
    summary_lines: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if not line.strip() and summary_lines:
            break
        if _ANY_SECTION.match(line.strip()) and _is_header(lines, idx):
            break
        if line.strip():
            summary_lines.append(line.strip())
        idx += 1
    summary = " ".join(summary_lines)

    params: dict[str, str] = {}
    i = 0
    while i < len(lines):
        header = lines[i].strip()
        m = _ANY_SECTION.match(header)
        if not (m and _is_header(lines, i)):
            i += 1
            continue
        name = m.group(1).lower()
        numpy = i + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[i + 1].strip() or "x") is not None
        start = i + 2 if numpy else i + 1
        end = start
        while end < len(lines):
            if _ANY_SECTION.match(lines[end].strip()) and _is_header(lines, end) and _indent(lines[end]) == _indent(lines[i]):
                break
            end += 1
        if name in _GOOGLE_SECTIONS:
            block = lines[start:end]
            if numpy:
                params.update(_parse_numpy_params(block))
            else:
                params.update(_parse_google_params(block))
        i = end
    return summary, params


def _is_header(lines: list[str], idx: int) -> bool:
    line = lines[idx].strip()
    if line.endswith(":"):
        return True
    return idx + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[idx + 1].strip() or "x") is not None


def _parse_google_params(block: list[str]) -> dict[str, str]:
    out: dict[str, list[str]] = {}
    base: int | None = None
    current: str | None = None
    for line in block:
        if not line.strip():
            continue
        if base is None:
            base = _indent(line)
        if _indent(line) <= base:
            m = _GOOGLE_PARAM.match(line)
            if m:
                current = m.group(1)
                out[current] = [m.group(3).strip()] if m.group(3).strip() else []
                continue
        if current is not None:
            out[current].append(line.strip())
    return {k: " ".join(v).strip() for k, v in out.items()}


def _parse_numpy_params(block: list[str]) -> dict[str, str]:
    out: dict[str, list[str]] = {}
    current: str | None = None
    for line in block:
        if not line.strip():
            continue
        if _indent(line) == 0:
            current = line.split(":")[0].strip().lstrip("*")
            out[current] = []
        elif current is not None:
            out[current].append(line.strip())
    return {k: " ".join(v).strip() for k, v in out.items()}


# --------------------------------------------------------------------------- schema helpers


def _strip_titles(node: Any, *, keep: set[str] | None = None) -> Any:
    """Drop the noisy ``title`` keys Pydantic adds (but keep properties that are *named* title)."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "title" and isinstance(value, str):
                continue
            if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
                out[key] = {k: _strip_titles(v) for k, v in value.items()}
            else:
                out[key] = _strip_titles(value)
        return out
    if isinstance(node, list):
        return [_strip_titles(v) for v in node]
    return node


def _is_ctx_param(name: str, annotation: Any, position: int) -> bool:
    if position != 0 or name != "ctx":
        return False
    if annotation is inspect.Parameter.empty or annotation is Any:
        return True
    origin = typing.get_origin(annotation) or annotation
    if origin is RunContext:
        return True
    return isinstance(annotation, str) and annotation.replace(" ", "").startswith(
        ("RunContext", "atliq.agents.RunContext", "Any", "typing.Any")
    )


# --------------------------------------------------------------------------- Tool classes


class Tool:
    """A callable capability with a JSON schema. Subclasses implement :meth:`call`."""

    #: ``"retrieval"`` for tools that return retrieved excerpts (recorded for grounding checks and traced).
    kind: str = "tool"

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any] | None = None,
        *,
        timeout_s: float = 30.0,
        retry: RetryPolicy | None = None,
        side_effects: SideEffects = "read",
        idempotent: bool | None = None,
        requires_approval: bool | ApprovalPolicy = False,
        guardrails: Guardrails | None = None,
        sequential: bool = False,
        forward_principal: bool = False,
        send_idempotency_key: bool = False,
    ) -> None:
        if side_effects not in ("none", "read", "write"):
            raise ValueError(f"side_effects must be 'none', 'read' or 'write', not {side_effects!r}")
        self.name = name
        self.description = description
        self.parameters: dict[str, Any] = parameters or {"type": "object", "properties": {}}
        self.timeout_s = timeout_s
        self.retry = retry
        self.side_effects: SideEffects = side_effects
        self.idempotent = idempotent if idempotent is not None else side_effects in ("none", "read")
        self.requires_approval = requires_approval
        self.guardrails = guardrails
        self.sequential = sequential
        self.forward_principal = forward_principal
        self.send_idempotency_key = send_idempotency_key

    # -- model facing ------------------------------------------------------------------------

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)

    @property
    def sends_idempotency_key(self) -> bool:
        """Whether the idempotency key is sent to the callee (write tools, or when forced)."""
        return self.side_effects == "write" or self.send_idempotency_key

    # -- execution ----------------------------------------------------------------------------

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate ``arguments`` against the JSON schema; returns them (possibly coerced)."""
        validator = jsonschema.Draft202012Validator(self.parameters)
        errors = sorted(validator.iter_errors(arguments), key=lambda e: list(e.path))
        if errors:
            raise ToolArgumentError(
                f"invalid arguments for tool '{self.name}': "
                + "; ".join(
                    (".".join(str(p) for p in e.path) or "<arguments>") + ": " + e.message for e in errors
                )
            )
        return arguments

    async def call(self, ctx: RunContext[Any], arguments: dict[str, Any]) -> Any:
        raise NotImplementedError

    async def invoke(self, ctx: RunContext[Any], arguments: dict[str, Any]) -> Any:
        """Validate, call with the timeout and map exceptions (one attempt, no retry)."""
        validated = self.validate_arguments(arguments)
        try:
            return await asyncio.wait_for(self.call(ctx, validated), timeout=self.timeout_s)
        except (ToolError, ModelRetry):
            raise
        except asyncio.TimeoutError:
            raise ToolError(f"tool '{self.name}' timed out after {self.timeout_s:g}s", retryable=True) from None
        except asyncio.CancelledError:
            raise
        except (httpx.TimeoutException, httpx.TransportError, ConnectionError) as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}", retryable=True) from exc
        except Exception as exc:
            raise ToolError(f"{type(exc).__name__}: {exc}", retryable=False) from exc

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, side_effects={self.side_effects!r})"


class FunctionTool(Tool):
    """A tool built from a Python function; the schema comes from its type hints and docstring."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        **options: Any,
    ) -> None:
        self.fn = fn
        self.is_async = inspect.iscoroutinefunction(fn)
        summary, param_docs = parse_docstring(inspect.getdoc(fn))
        self.takes_ctx, self.args_model = _build_args_model(fn, param_docs)
        schema = _strip_titles(self.args_model.model_json_schema())
        schema.setdefault("type", "object")
        schema.setdefault("properties", {})
        super().__init__(
            name or str(getattr(fn, "__name__", "tool")),
            description if description is not None else summary,
            schema,
            **options,
        )

    def validate_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            self.args_model.model_validate(arguments)
        except PydanticValidationError as exc:
            problems = "; ".join(
                (".".join(str(p) for p in e["loc"]) or "<arguments>") + ": " + e["msg"] for e in exc.errors()
            )
            raise ToolArgumentError(f"invalid arguments for tool '{self.name}': {problems}") from exc
        return arguments

    async def call(self, ctx: RunContext[Any], arguments: dict[str, Any]) -> Any:
        parsed = self.args_model.model_validate(arguments)
        kwargs = {field_name: getattr(parsed, field_name) for field_name in type(parsed).model_fields}
        if self.takes_ctx:
            kwargs = {"ctx": ctx, **kwargs}
        if self.is_async:
            return await self.fn(**kwargs)
        return await asyncio.to_thread(self.fn, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Tools stay directly callable (handy in unit tests)."""
        return self.fn(*args, **kwargs)


def _build_args_model(fn: Callable[..., Any], param_docs: dict[str, str]) -> tuple[bool, type[BaseModel]]:
    sig = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn, include_extras=True)
    except Exception:
        hints = {}
    fields: dict[str, Any] = {}
    takes_ctx = False
    for position, (pname, param) in enumerate(sig.parameters.items()):
        raw_ann = hints.get(pname, param.annotation)
        if _is_ctx_param(pname, raw_ann, position):
            takes_ctx = True
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise TypeError(f"tool '{fn.__name__}': *args/**kwargs are not supported")
        ann: Any = Any if raw_ann is inspect.Parameter.empty else raw_ann
        if isinstance(ann, str):
            ann = Any
        default: Any = ... if param.default is inspect.Parameter.empty else param.default
        desc = param_docs.get(pname)
        field_info = Field(default, description=desc) if desc else Field(default)
        fields[pname] = (ann, field_info)
    model = create_model(
        f"{getattr(fn, '__name__', 'tool')}_args",
        __config__=ConfigDict(extra="forbid", arbitrary_types_allowed=True),
        **fields,
    )
    return takes_ctx, model


@overload
def tool(fn: Callable[..., Any], /) -> FunctionTool: ...


@overload
def tool(
    fn: None = None,
    /,
    *,
    name: str | None = ...,
    description: str | None = ...,
    timeout_s: float = ...,
    retry: RetryPolicy | None = ...,
    side_effects: SideEffects = ...,
    idempotent: bool | None = ...,
    requires_approval: bool | ApprovalPolicy = ...,
    guardrails: Guardrails | None = ...,
    sequential: bool = ...,
    forward_principal: bool = ...,
    send_idempotency_key: bool = ...,
) -> Callable[[Callable[..., Any]], FunctionTool]: ...


def tool(fn: Callable[..., Any] | None = None, /, **options: Any) -> Any:
    """Turn a function into a :class:`FunctionTool`. Usable as ``@tool`` and ``@tool(...)``.

    Options: ``name``, ``description``, ``timeout_s`` (30), ``retry``, ``side_effects``
    (``"none"``, ``"read"`` default, ``"write"``), ``idempotent``, ``requires_approval``, ``guardrails``,
    ``sequential``, ``forward_principal`` and ``send_idempotency_key``.
    """

    def wrap(f: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(f, **options)

    if fn is not None:
        return wrap(fn)
    return wrap


def coerce_tools(items: Sequence[Tool | Callable[..., Any]]) -> list[Tool]:
    """Wrap plain callables as tools."""
    out: list[Tool] = []
    for item in items:
        out.append(item if isinstance(item, Tool) else FunctionTool(item))
    return out


# kept for type checkers: the awaitable alias used by toolkits
ToolFn = Callable[..., Awaitable[Any]]
