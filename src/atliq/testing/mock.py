"""Mocks for testing agents: ``MockModel``, ``ScriptedTool``, ``FakeClock``."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any

from atliq.agents.context import RunContext
from atliq.agents.models.mock import (
    MockModel,
    RecordedRequest,
    Scripted,
    error,
    json,
    text,
    tool_call,
    tool_calls,
)
from atliq.agents.tools import SideEffects, Tool
from atliq.errors import ToolError

__all__ = [
    "FakeClock",
    "MockModel",
    "RecordedRequest",
    "Scripted",
    "ScriptedTool",
    "error",
    "json",
    "override_tools",
    "text",
    "tool_call",
    "tool_calls",
]


class FakeClock:
    """A controllable clock for budgets, approval expiry, retries and session compaction.

    ``sleep`` advances the clock instead of waiting, so retry backoff and rate limiting run instantly.
    """

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start or datetime(2026, 1, 1, tzinfo=timezone.utc)
        self._mono = 1000.0
        self.slept: list[float] = []

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._mono

    def advance(self, seconds: float | timedelta) -> None:
        delta = seconds if isinstance(seconds, timedelta) else timedelta(seconds=seconds)
        self._now += delta
        self._mono += delta.total_seconds()

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.advance(max(seconds, 0))
        await asyncio.sleep(0)


class ScriptedTool(Tool):
    """A fake tool that returns recorded results and records its calls.

    ``results`` is a list (one per call, the last repeats unless ``cycle=False``), a single value, or a
    function of the arguments. An exception instance in the list is raised.
    """

    def __init__(
        self,
        name: str,
        results: Any = None,
        *,
        description: str = "",
        parameters: dict[str, Any] | None = None,
        side_effects: SideEffects = "read",
        idempotent: bool | None = None,
        **options: Any,
    ) -> None:
        super().__init__(
            name,
            description or f"Scripted tool {name}",
            parameters or {"type": "object", "properties": {}, "additionalProperties": True},
            side_effects=side_effects,
            idempotent=idempotent,
            **options,
        )
        self._results = results
        self._index = 0
        self.calls: list[dict[str, Any]] = []
        self.contexts: list[RunContext[Any]] = []

    @property
    def call_count(self) -> int:
        return len(self.calls)

    async def call(self, ctx: RunContext[Any], arguments: dict[str, Any]) -> Any:
        self.calls.append(dict(arguments))
        self.contexts.append(ctx)
        results = self._results
        if callable(results):
            out = results(**arguments) if arguments else results()
        elif isinstance(results, Sequence) and not isinstance(results, (str, bytes)):
            out = results[min(self._index, len(results) - 1)]
            self._index += 1
        else:
            out = results
        if isinstance(out, BaseException):
            raise out
        if asyncio.iscoroutine(out):
            out = await out
        return out


def override_tools(**fakes: Any) -> list[Tool]:
    """Build scripted fakes by name for ``agent.override(tools=override_tools(lookup_order={...}))``."""
    out: list[Tool] = []
    for name, results in fakes.items():
        out.append(results if isinstance(results, Tool) else ScriptedTool(name, results))
    return out


_ = (Callable, ToolError)
