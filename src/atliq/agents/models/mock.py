"""``MockModel``: replays a script. Records every request."""

from __future__ import annotations

import inspect
import json as _json
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Union

from atliq.agents.budgets import estimate_prompt_tokens
from atliq.agents.models.base import (
    Message,
    ModelDelta,
    ModelResponse,
    ModelSettings,
    ToolCall,
    ToolSpec,
    Usage,
)
from atliq.errors import ScriptExhausted

__all__ = [
    "MockModel",
    "RecordedRequest",
    "Scripted",
    "error",
    "example_from_schema",
    "json",
    "text",
    "tool_call",
    "tool_calls",
]


@dataclass
class Scripted:
    """One scripted model response."""

    text: str | None = None
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    usage: Usage | None = None
    finish_reason: str | None = None
    raise_error: BaseException | None = None


def text(content: str, *, usage: Usage | None = None) -> Scripted:
    """A plain text answer."""
    return Scripted(text=content, usage=usage, finish_reason="stop")


def tool_call(name: str, /, **arguments: Any) -> Scripted:
    """The model calls one tool: ``tool_call("add", a=1, b=2)``."""
    return Scripted(tool_calls=[(name, arguments)], finish_reason="tool_calls")


def tool_calls(*calls: Scripted | tuple[str, dict[str, Any]]) -> Scripted:
    """The model calls several tools in one turn (they run concurrently)."""
    out: list[tuple[str, dict[str, Any]]] = []
    for c in calls:
        out.extend(c.tool_calls if isinstance(c, Scripted) else [c])
    return Scripted(tool_calls=out, finish_reason="tool_calls")


def json(value: Any, *, usage: Usage | None = None) -> Scripted:
    """A structured answer: the JSON text of ``value`` (a dict or a Pydantic model)."""
    body = value.model_dump_json() if hasattr(value, "model_dump_json") else _json.dumps(value)
    return Scripted(text=body, usage=usage, finish_reason="stop")


def error(exc: BaseException) -> Scripted:
    """The call raises ``exc`` (for testing fallbacks and retries)."""
    return Scripted(raise_error=exc)


ScriptItem = Union[Scripted, str]
ScriptFn = Callable[[list[Message]], Any]

#: How much of the prompt the default responder echoes.
DEFAULT_ECHO_CHARS = 80


def _resolve_ref(ref: str, root: dict[str, Any]) -> dict[str, Any]:
    node: Any = root
    for part in ref.removeprefix("#/").split("/"):
        node = node.get(part, {}) if isinstance(node, dict) else {}
    return node if isinstance(node, dict) else {}


def example_from_schema(schema: dict[str, Any], _root: dict[str, Any] | None = None, _depth: int = 0) -> Any:
    """A value that satisfies the obvious part of a JSON schema, used by the default responder: a string is
    ``"mock"``, a number or integer ``0``, a boolean ``true``, an array ``[]``, an object holds its required
    fields. ``const`` and ``enum`` use their first value; ``anyOf``/``oneOf`` use the first non-null option;
    local ``$ref`` s are followed."""
    root = _root if _root is not None else schema
    if not isinstance(schema, dict) or _depth > 12:
        return None
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    if "$ref" in schema:
        return example_from_schema(_resolve_ref(str(schema["$ref"]), root), root, _depth + 1)
    for key in ("anyOf", "oneOf"):
        options = [o for o in schema.get(key, []) if isinstance(o, dict) and o.get("type") != "null"]
        if options:
            return example_from_schema(options[0], root, _depth + 1)
    if schema.get("allOf"):
        merged: dict[str, Any] = {}
        for part in schema["allOf"]:
            part = _resolve_ref(str(part["$ref"]), root) if isinstance(part, dict) and "$ref" in part else part
            if isinstance(part, dict):
                merged = {**merged, **part, "properties": {**merged.get("properties", {}), **part.get("properties", {})},
                          "required": [*merged.get("required", []), *part.get("required", [])]}
        return example_from_schema(merged, root, _depth + 1)
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "null")
    if kind is None and "properties" in schema:
        kind = "object"
    if kind == "string":
        return "mock"
    if kind in ("number", "integer"):
        return 0
    if kind == "boolean":
        return True
    if kind == "array":
        return []
    if kind == "object":
        props = schema.get("properties", {})
        return {name: example_from_schema(props.get(name, {}), root, _depth + 1) for name in schema.get("required", [])}
    return None


def _last_user_text(messages: list[Message]) -> str:
    for m in reversed(messages):
        if m.role == "user" and m.text:
            return m.text
    return ""


@dataclass
class RecordedRequest:
    messages: list[Message]
    tools: list[ToolSpec]
    settings: ModelSettings


class MockModel:
    """A model that replays a script: a list of responses, or a function of the messages.

    Raises :class:`ScriptExhausted` when called past the end of a list. ``native_output=False`` makes the
    agent use the ``final_result`` tool for structured output instead of native JSON mode.

    Without a script (``MockModel()`` or :meth:`default`) it answers every request with the **default
    responder**, which is what AgentBuilder's mock mode uses: it never calls a tool; a plain request gets
    ``"[mock] "`` plus the first 80 characters of the prompt (the last user message); a request for structured
    output (``ModelSettings.output_schema``) gets JSON generated from the schema (strings ``"mock"``, numbers
    ``0``, booleans ``true``, arrays ``[]``, objects with their required fields), or ``mock_output`` when it was
    given. Usage is the number of characters sent divided by four.
    """

    def __init__(
        self,
        script: Sequence[ScriptItem] | ScriptFn | None = None,
        *,
        name: str = "mock",
        native_output: bool = True,
        default_usage: Usage | None = None,
        mock_output: Any = None,
    ) -> None:
        self.name = name
        self.supports_native_output = native_output
        self._script = script
        self._index = 0
        self._counter = 0
        self._default_usage = default_usage
        self.mock_output = mock_output
        self.requests: list[RecordedRequest] = []

    @classmethod
    def default(cls, *, mock_output: Any = None, name: str = "mock") -> MockModel:
        """A model with the default responder. ``mock_output`` overrides the JSON it generates for structured
        output (AgentBuilder passes a run's ``metadata.mock_output`` here)."""
        return cls(None, name=name, mock_output=mock_output)

    def _default_response(self, messages: list[Message], settings: ModelSettings) -> Scripted:
        prompt = _last_user_text(messages)
        if settings.output_schema is not None:
            value = self.mock_output if self.mock_output is not None else example_from_schema(settings.output_schema)
            body = _json.dumps(value)
        else:
            body = "[mock] " + prompt[:DEFAULT_ECHO_CHARS]
        sent = sum(len(m.text) for m in messages)
        return Scripted(text=body, usage=Usage(input_tokens=sent // 4, output_tokens=max(1, len(body) // 4)), finish_reason="stop")

    @property
    def call_count(self) -> int:
        return len(self.requests)

    def reset(self) -> None:
        self._index = 0
        self._counter = 0
        self.requests.clear()

    def _next(self, messages: list[Message], settings: ModelSettings) -> Scripted:
        if self._script is None:
            return self._default_response(messages, settings)
        if callable(self._script):
            item: Any = self._script(messages)
            if inspect.isawaitable(item):  # pragma: no cover - sync callables only
                raise TypeError("MockModel script functions must be synchronous")
        else:
            if self._index >= len(self._script):
                raise ScriptExhausted(
                    f"MockModel script exhausted after {len(self._script)} responses "
                    f"(request #{len(self.requests)})"
                )
            item = self._script[self._index]
            self._index += 1
        if isinstance(item, str):
            return text(item)
        if item is None:
            raise ScriptExhausted("MockModel script function returned None")
        if not isinstance(item, Scripted):
            raise TypeError(f"unsupported script item {item!r}")
        return item

    async def request(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse:
        self.requests.append(
            RecordedRequest([m.model_copy(deep=True) for m in messages], list(tools), settings.model_copy())
        )
        item = self._next(messages, settings)
        if item.raise_error is not None:
            raise item.raise_error
        calls: list[ToolCall] = []
        for cname, args in item.tool_calls:
            self._counter += 1
            calls.append(ToolCall(id=f"call_{self._counter}", name=cname, arguments=dict(args)))
        usage = item.usage
        if usage is None:
            usage = self._default_usage.model_copy() if self._default_usage else Usage(
                input_tokens=estimate_prompt_tokens(messages),
                output_tokens=max(1, (len(item.text or "") + sum(len(str(a)) for _, a in item.tool_calls)) // 4),
            )
        usage = usage.model_copy(update={"model_calls": 1})
        return ModelResponse(
            text=item.text,
            tool_calls=calls,
            usage=usage,
            model=self.name,
            finish_reason=item.finish_reason or ("tool_calls" if calls else "stop"),
        )

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> AsyncIterator[ModelDelta]:
        response = await self.request(messages, tools, settings)
        if response.text:
            words = response.text.split(" ")
            for i, word in enumerate(words):
                yield ModelDelta(text=word + (" " if i < len(words) - 1 else ""))
        for index, tc in enumerate(response.tool_calls):
            yield ModelDelta(
                tool_call_index=index,
                tool_call_id=tc.id,
                tool_call_name=tc.name,
                tool_call_arguments=_json.dumps(tc.arguments),
            )
        yield ModelDelta(usage=response.usage, finish_reason=response.finish_reason)
