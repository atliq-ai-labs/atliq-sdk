"""The runner protocol: newline-delimited JSON on stdin and stdout.

Every message has ``"v": 1`` and a ``"type"``:

======  ================  ==========================================================================
from    type              fields
======  ================  ==========================================================================
runner  ``ready``         ``agent``, ``sdk_version``
platform ``run``          ``run_id``, ``input``, ``principal``, ``metadata``, ``session_id?``,
                          ``state?``, ``decisions?`` (when resuming)
runner  ``event``         ``event`` (a run event)
runner  ``checkpoint``    ``state`` (a ``RunState``); the platform stores it
runner  ``paused``        ``state``, ``approvals``
runner  ``finished``      ``result`` (``status``, ``output``, ``usage``, ``cost``, ``guardrails``)
runner  ``error``         ``code``, ``message``, ``retryable``
runner  ``log``           ``level``, ``message``
platform ``cancel``       none
======  ================  ==========================================================================
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter
from pydantic import ValidationError as PydanticValidationError

from atliq.errors import AtliqError

__all__ = [
    "PROTOCOL_VERSION",
    "CancelMessage",
    "CheckpointMessage",
    "ErrorMessage",
    "EventMessage",
    "FinishedMessage",
    "LogMessage",
    "Message",
    "PausedMessage",
    "ProtocolError",
    "ReadyMessage",
    "RunMessage",
    "decode",
    "encode",
]

PROTOCOL_VERSION = 1


class ProtocolError(AtliqError):
    """A line was not a valid protocol message."""


class _Base(BaseModel):
    # unknown fields from a newer platform are ignored
    model_config = ConfigDict(extra="ignore")

    v: Literal[1] = 1


class ReadyMessage(_Base):
    type: Literal["ready"] = "ready"
    agent: str
    sdk_version: str


class RunMessage(_Base):
    """Start a run, or resume one when ``state`` (and usually ``decisions``) is present."""

    type: Literal["run"] = "run"
    run_id: str
    input: Any = None
    principal: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    session_id: str | None = None
    state: dict[str, Any] | None = None
    decisions: list[dict[str, Any]] | None = None


class EventMessage(_Base):
    type: Literal["event"] = "event"
    event: dict[str, Any]


class CheckpointMessage(_Base):
    type: Literal["checkpoint"] = "checkpoint"
    state: dict[str, Any]


class PausedMessage(_Base):
    type: Literal["paused"] = "paused"
    state: dict[str, Any]
    approvals: list[dict[str, Any]] = Field(default_factory=list)


class FinishedMessage(_Base):
    type: Literal["finished"] = "finished"
    result: dict[str, Any]


class ErrorMessage(_Base):
    type: Literal["error"] = "error"
    code: str
    message: str
    retryable: bool = False


class LogMessage(_Base):
    type: Literal["log"] = "log"
    level: Literal["debug", "info", "warning", "error"] = "info"
    message: str


class CancelMessage(_Base):
    type: Literal["cancel"] = "cancel"


Message = Annotated[
    Union[
        ReadyMessage,
        RunMessage,
        EventMessage,
        CheckpointMessage,
        PausedMessage,
        FinishedMessage,
        ErrorMessage,
        LogMessage,
        CancelMessage,
    ],
    Field(discriminator="type"),
]

_ADAPTER: TypeAdapter[Any] = TypeAdapter(Message)


def encode(message: BaseModel) -> str:
    """One protocol line (without the trailing newline)."""
    return json.dumps(message.model_dump(mode="json"), separators=(",", ":"), ensure_ascii=False)


def decode(line: str | bytes) -> Any:
    """Parse one protocol line. Raises :class:`ProtocolError` for malformed JSON, a missing or wrong ``v``
    and unknown message types."""
    text = line.decode("utf-8") if isinstance(line, bytes) else line
    text = text.strip()
    if not text:
        raise ProtocolError("empty line")
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"not JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProtocolError("a message must be a JSON object")
    if raw.get("v") != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported protocol version {raw.get('v')!r} (expected {PROTOCOL_VERSION})")
    try:
        return _ADAPTER.validate_python(raw)
    except PydanticValidationError as exc:
        kinds = raw.get("type")
        raise ProtocolError(f"invalid '{kinds}' message: {exc.errors()[0]['msg']}") from exc
