"""``RateLimitedModel``: client-side request and token limits that wait rather than fail."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator

from atliq.agents.budgets import estimate_prompt_tokens
from atliq.agents.models.base import Message, Model, ModelDelta, ModelResponse, ModelSettings, ToolSpec
from atliq.clock import Clock, SystemClock

__all__ = ["RateLimitedModel"]

WINDOW_S = 60.0


class RateLimitedModel:
    """Sliding one-minute window on requests and (estimated, then actual) tokens.

    When a limit would be exceeded the call waits (using the clock's ``sleep``) until the oldest entries
    leave the window. A request that alone exceeds ``tokens_per_minute`` is let through when the window is empty.
    """

    def __init__(
        self,
        model: Model,
        requests_per_minute: int | None = None,
        tokens_per_minute: int | None = None,
        *,
        clock: Clock | None = None,
    ) -> None:
        self.model = model
        self.rpm = requests_per_minute
        self.tpm = tokens_per_minute
        self.clock: Clock = clock or SystemClock()
        self.name = model.name
        self.supports_native_output = getattr(model, "supports_native_output", True)
        self._events: deque[list[float]] = deque()  # [time, tokens]
        self._lock = asyncio.Lock()

    def _trim(self, now: float) -> None:
        while self._events and now - self._events[0][0] >= WINDOW_S:
            self._events.popleft()

    def _wait_needed(self, now: float, tokens: int) -> float:
        self._trim(now)
        wait = 0.0
        if self.rpm is not None and len(self._events) >= self.rpm:
            wait = max(wait, self._events[len(self._events) - self.rpm][0] + WINDOW_S - now)
        if self.tpm is not None and self._events:
            used = sum(e[1] for e in self._events)
            if used + tokens > self.tpm:
                running = used
                for t, tok in self._events:
                    running -= tok
                    if running + tokens <= self.tpm:
                        wait = max(wait, t + WINDOW_S - now)
                        break
                else:
                    wait = max(wait, self._events[-1][0] + WINDOW_S - now)
        return max(wait, 0.0)

    async def _admit(self, tokens: int) -> list[float]:
        async with self._lock:
            while True:
                now = self.clock.monotonic()
                wait = self._wait_needed(now, tokens)
                if wait <= 0:
                    entry = [now, float(tokens)]
                    self._events.append(entry)
                    return entry
                await self.clock.sleep(wait)

    async def request(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse:
        entry = await self._admit(estimate_prompt_tokens(messages) + (settings.max_tokens or 0))
        resp = await self.model.request(messages, tools, settings)
        if resp.usage.total_tokens:
            entry[1] = float(resp.usage.total_tokens)
        return resp

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> AsyncIterator[ModelDelta]:
        entry = await self._admit(estimate_prompt_tokens(messages) + (settings.max_tokens or 0))
        async for delta in self.model.stream(messages, tools, settings):
            if delta.usage is not None and delta.usage.total_tokens:
                entry[1] = float(delta.usage.total_tokens)
            yield delta
