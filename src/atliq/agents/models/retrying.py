"""``RetryingModel``: retry one model with a :class:`RetryPolicy`."""

from __future__ import annotations

import random
from collections.abc import AsyncIterator

from atliq.agents.models.base import Message, Model, ModelDelta, ModelResponse, ModelSettings, ToolSpec
from atliq.agents.retry import RetryPolicy, call_with_retry, is_retryable, retry_after_of
from atliq.clock import Clock, SystemClock

__all__ = ["RetryingModel"]


class RetryingModel:
    """Wraps ``model``; retries only as ``policy`` says (nothing is retried by default elsewhere)."""

    def __init__(
        self, model: Model, policy: RetryPolicy, *, clock: Clock | None = None, rng: random.Random | None = None
    ) -> None:
        self.model = model
        self.policy = policy
        self.clock: Clock = clock or SystemClock()
        self.rng = rng
        self.name = model.name
        self.supports_native_output = getattr(model, "supports_native_output", True)

    async def request(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse:
        return await call_with_retry(
            lambda _attempt: self.model.request(messages, tools, settings),
            self.policy,
            clock=self.clock,
            rng=self.rng,
        )

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> AsyncIterator[ModelDelta]:
        attempt = 1
        while True:
            started = False
            try:
                async for delta in self.model.stream(messages, tools, settings):
                    started = True
                    yield delta
                return
            except Exception as exc:
                if started or attempt >= self.policy.max_attempts or not is_retryable(exc, self.policy):
                    raise
                delay = self.policy.backoff.delay(attempt, self.rng)
                if self.policy.respect_retry_after:
                    delay = max(delay, retry_after_of(exc) or 0.0)
                await self.clock.sleep(delay)
                attempt += 1
