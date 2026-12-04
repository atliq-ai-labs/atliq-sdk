"""Messages, usage and the :class:`Model` protocol."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "Message",
    "Model",
    "ModelDelta",
    "ModelRegistry",
    "ModelResponse",
    "ModelSettings",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "content_text",
]

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    """A tool call requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """One conversation message. ``content`` is text or a list of content parts."""

    role: Role
    content: str | list[dict[str, Any]] | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    is_error: bool = False

    @classmethod
    def system(cls, text: str) -> Message:
        return cls(role="system", content=text)

    @classmethod
    def user(cls, content: str | list[dict[str, Any]]) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, text: str | None = None, tool_calls: list[ToolCall] | None = None) -> Message:
        return cls(role="assistant", content=text, tool_calls=tool_calls or [])

    @classmethod
    def tool(cls, call_id: str, name: str, content: str, is_error: bool = False) -> Message:
        return cls(role="tool", content=content, tool_call_id=call_id, name=name, is_error=is_error)

    @property
    def text(self) -> str:
        return content_text(self.content)


def content_text(content: str | list[dict[str, Any]] | None) -> str:
    """Flatten message content to text (non text parts are dropped)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content:
        if part.get("type") in (None, "text") and isinstance(part.get("text"), str):
            parts.append(part["text"])
    return "\n".join(parts)


class ToolSpec(BaseModel):
    """What the model sees of a tool."""

    name: str
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class ModelSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float | None = None
    max_tokens: int | None = None
    timeout_s: float | None = None
    seed: int | None = None
    parallel_tool_calls: bool | None = None
    #: JSON schema the final answer must satisfy (native structured output).
    output_schema: dict[str, Any] | None = None
    output_name: str = "final_result"
    #: Set by the agent: the tool the model must call (``final_result``) or ``"required"``/``"auto"``.
    tool_choice: str | None = None

    def merged(self, other: ModelSettings | None) -> ModelSettings:
        """``other`` wins where it is set."""
        if other is None:
            return self
        data = self.model_dump()
        for key, value in other.model_dump().items():
            if value is not None and not (key == "output_name" and value == "final_result"):
                data[key] = value
        return ModelSettings(**data)


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0
    tool_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            model_calls=self.model_calls + other.model_calls,
            tool_calls=self.tool_calls + other.tool_calls,
        )

    def add(self, other: Usage) -> None:
        """In-place accumulate."""
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.model_calls += other.model_calls
        self.tool_calls += other.tool_calls


class ModelResponse(BaseModel):
    text: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    model: str | None = None
    finish_reason: str | None = None
    raw: Any = Field(default=None, exclude=True, repr=False)


class ModelDelta(BaseModel):
    """A streamed fragment of a model response."""

    text: str | None = None
    #: A fragment of a tool call: ``index`` identifies the call, ``arguments`` is a JSON text fragment.
    tool_call_index: int | None = None
    tool_call_id: str | None = None
    tool_call_name: str | None = None
    tool_call_arguments: str | None = None
    usage: Usage | None = None
    finish_reason: str | None = None


@runtime_checkable
class Model(Protocol):
    """A chat model with native tool calling."""

    name: str

    async def request(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse: ...

    def stream(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> AsyncIterator[ModelDelta]: ...


class ModelRegistry:
    """Resolves string aliases (``"default"``, ``"fast"``) to models."""

    def __init__(self, models: dict[str, Model] | None = None) -> None:
        self._models: dict[str, Model] = dict(models or {})

    def register(self, alias: str, model: Model) -> None:
        self._models[alias] = model

    def resolve(self, model: Model | str) -> Model:
        if not isinstance(model, str):
            return model
        try:
            return self._models[model]
        except KeyError:
            known = ", ".join(sorted(self._models)) or "(none)"
            raise KeyError(f"unknown model alias '{model}'; registered aliases: {known}") from None

    def __contains__(self, alias: object) -> bool:
        return alias in self._models

    def aliases(self) -> list[str]:
        return sorted(self._models)
