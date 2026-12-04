"""Run events. The same events are written to spans and sent by the platform's SSE."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, Field, TypeAdapter

from atliq.agents.models.base import Usage

__all__ = [
    "ApprovalDecided",
    "ApprovalRequested",
    "BudgetWarning",
    "Event",
    "EventHandler",
    "EventSink",
    "GuardrailChecked",
    "ModelRequested",
    "RunEvent",
    "RunFinished",
    "RunStarted",
    "StepFinished",
    "StepStarted",
    "TextDelta",
    "ToolCalled",
    "ToolResult",
    "event_from_dict",
]


class Event(BaseModel):
    """Base class. Every event has ``run_id``, ``seq`` and ``time``."""

    run_id: str
    seq: int
    time: datetime


class RunStarted(Event):
    type: Literal["run_started"] = "run_started"
    agent: str
    session_id: str | None = None
    resumed: bool = False


class ModelRequested(Event):
    type: Literal["model_requested"] = "model_requested"
    model: str
    iteration: int
    message_count: int


class TextDelta(Event):
    type: Literal["text_delta"] = "text_delta"
    text: str


class ToolCalled(Event):
    type: Literal["tool_called"] = "tool_called"
    call_id: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(Event):
    type: Literal["tool_result"] = "tool_result"
    call_id: str
    tool: str
    content: str
    is_error: bool = False
    attempts: int = 1


class GuardrailChecked(Event):
    type: Literal["guardrail_checked"] = "guardrail_checked"
    guardrail: str
    placement: str
    action: str
    tripwire: bool = False
    reason: str | None = None
    tool: str | None = None


class ApprovalRequested(Event):
    type: Literal["approval_requested"] = "approval_requested"
    approval_id: str
    tool: str | None = None
    call_id: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    required_roles: list[str] = Field(default_factory=list)
    count: int = 1
    expires_at: datetime | None = None
    kind: str = "tool"
    title: str | None = None


class ApprovalDecided(Event):
    type: Literal["approval_decided"] = "approval_decided"
    approval_id: str
    status: str
    approvers: list[str] = Field(default_factory=list)
    comment: str | None = None


class BudgetWarning(Event):
    type: Literal["budget_warning"] = "budget_warning"
    kind: str
    limit: float
    used: float
    scope: str | None = None


class StepStarted(Event):
    type: Literal["step_started"] = "step_started"
    step_id: str
    step_type: str


class StepFinished(Event):
    type: Literal["step_finished"] = "step_finished"
    step_id: str
    step_type: str
    output: Any = None
    next: str | None = None


class RunFinished(Event):
    type: Literal["run_finished"] = "run_finished"
    status: str
    output: Any = None
    usage: Usage = Field(default_factory=Usage)
    error: str | None = None
    error_code: str | None = None


RunEvent = Annotated[
    Union[
        RunStarted,
        ModelRequested,
        TextDelta,
        ToolCalled,
        ToolResult,
        GuardrailChecked,
        ApprovalRequested,
        ApprovalDecided,
        BudgetWarning,
        StepStarted,
        StepFinished,
        RunFinished,
    ],
    Field(discriminator="type"),
]

_EVENT_ADAPTER: TypeAdapter[Any] = TypeAdapter(RunEvent)


def event_from_dict(data: dict[str, Any]) -> Event:
    """Parse an event from its JSON form (used by the runner protocol and the clients)."""
    parsed: Event = _EVENT_ADAPTER.validate_python(data)
    return parsed


EventHandler = Callable[[Event], Union[Awaitable[None], None]]


class EventSink:
    """Numbers events (``seq`` continues across resume) and forwards them to the handlers."""

    def __init__(
        self,
        run_id: str,
        now: Callable[[], datetime],
        handlers: list[EventHandler] | None = None,
        start_seq: int = 0,
    ) -> None:
        self.run_id = run_id
        self._now = now
        self.handlers: list[EventHandler] = list(handlers or [])
        self.seq = start_seq
        self.events: list[Event] = []
        self._pending: list[Awaitable[None]] = []

    @property
    def streaming(self) -> bool:
        return bool(self.handlers)

    async def emit(self, factory: type[Event], **fields: Any) -> Event:
        self.seq += 1
        event = factory(run_id=self.run_id, seq=self.seq, time=self._now(), **fields)
        self.events.append(event)
        for handler in self.handlers:
            result = handler(event)
            if inspect.isawaitable(result):
                await result
        return event


async def stream_events(
    start: Callable[[EventHandler], Awaitable[Any]],
) -> AsyncIterator[Event]:
    """Run ``start(handler)`` as a task and yield the events it emits. The task's exception, if any, is
    raised after the events have been delivered."""
    queue: asyncio.Queue[Event | None] = asyncio.Queue()

    async def handler(event: Event) -> None:
        await queue.put(event)

    async def runner() -> Any:
        try:
            return await start(handler)
        finally:
            await queue.put(None)

    task = asyncio.ensure_future(runner())
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield item
        await task
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
