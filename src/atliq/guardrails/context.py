"""``GuardrailContext``: what a guardrail can see and use while it checks a payload."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from atliq.agents.context import RunContext
from atliq.agents.models.base import Message, Model, ModelResponse, ModelSettings
from atliq.guardrails.base import Placement

__all__ = ["GuardrailContext"]

ModelCaller = Callable[[Model, list[Message], ModelSettings | None], Awaitable[ModelResponse]]


@dataclass
class GuardrailContext:
    """Passed to ``Guardrail.check``.

    ``call_model`` is how guardrails that use a model make the call: the engine records the usage
    against the run's budget and traces it. ``retrieved`` lists the excerpts retrieval tools returned
    during this run (each ``{"text": ..., "source": ..., "id": ...}``), for grounding checks.
    """

    run: RunContext[Any]
    placement: Placement
    tool: str | None = None
    messages: list[Message] = field(default_factory=list)
    retrieved: list[dict[str, Any]] = field(default_factory=list)
    default_model: Model | None = None
    _caller: ModelCaller | None = None

    async def call_model(
        self, messages: list[Message], model: Model | None = None, settings: ModelSettings | None = None
    ) -> ModelResponse:
        target = model or self.default_model
        if target is None:
            raise RuntimeError("this guardrail needs a model: pass model=... or run it inside an agent")
        if self._caller is not None:
            return await self._caller(target, messages, settings)
        return await target.request(messages, [], settings or ModelSettings())
