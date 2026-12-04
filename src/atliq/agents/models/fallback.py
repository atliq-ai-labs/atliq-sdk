"""``FallbackModel``: try the next model on transient failures."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence

from atliq.agents.models.base import Message, Model, ModelDelta, ModelResponse, ModelSettings, ToolSpec
from atliq.agents.retry import RetryPolicy, is_retryable
from atliq.errors import ConnectionFailed, Http5xx, Http429, Timeout

__all__ = ["FallbackModel", "leaf_model_names"]

DEFAULT_ON: tuple[type[BaseException], ...] = (Timeout, ConnectionFailed, Http5xx, Http429)


class FallbackModel:
    """``FallbackModel([m1, m2, ...], on=(...))`` tries the next model on timeouts, connection errors,
    429 and 5xx (``on`` takes the same classifiers as ``RetryPolicy.retry_on``). Other errors propagate.
    A stream falls back only before its first fragment."""

    def __init__(self, models: Sequence[Model], on: tuple[type[BaseException], ...] = DEFAULT_ON) -> None:
        if not models:
            raise ValueError("FallbackModel needs at least one model")
        self.models = list(models)
        self.on = on
        self._policy = RetryPolicy(max_attempts=2, retry_on=on)
        self.name = "fallback(" + ",".join(m.name for m in self.models) + ")"
        self.supports_native_output = all(getattr(m, "supports_native_output", True) for m in self.models)

    def _should_fall_back(self, exc: BaseException) -> bool:
        return is_retryable(exc, self._policy)

    async def request(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse:
        last: BaseException | None = None
        for model in self.models:
            try:
                return await model.request(messages, tools, settings)
            except Exception as exc:
                if not self._should_fall_back(exc):
                    raise
                last = exc
        assert last is not None
        raise last

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> AsyncIterator[ModelDelta]:
        last: BaseException | None = None
        for model in self.models:
            started = False
            try:
                async for delta in model.stream(messages, tools, settings):
                    started = True
                    yield delta
                return
            except Exception as exc:
                if started or not self._should_fall_back(exc):
                    raise
                last = exc
        assert last is not None
        raise last


def leaf_model_names(model: Model) -> list[str]:
    """Names of the concrete models behind wrappers (used to check that prices exist)."""
    inner = getattr(model, "models", None)
    if inner:
        out: list[str] = []
        for m in inner:
            out.extend(leaf_model_names(m))
        return out
    wrapped = getattr(model, "model", None)
    if wrapped is not None and not isinstance(wrapped, str) and hasattr(wrapped, "request"):
        return leaf_model_names(wrapped)
    return [model.name]
