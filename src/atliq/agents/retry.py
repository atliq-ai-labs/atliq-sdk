"""Opt-in retries. No call is retried unless a :class:`RetryPolicy` says so."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx

from atliq.clock import Clock, SystemClock
from atliq.errors import ConnectionFailed, Http5xx, Http429, Timeout, ToolError

__all__ = ["Exponential", "Fixed", "RetryPolicy", "call_with_retry", "is_retryable", "retry_after_of"]

T = TypeVar("T")


@dataclass(frozen=True)
class Exponential:
    """``delay(n) = min(base * factor ** (n - 1), max_delay)``; with ``jitter`` the result is drawn
    uniformly from ``[delay / 2, delay]`` ("equal jitter") so it stays within known bounds."""

    base: float = 0.5
    factor: float = 2.0
    max_delay: float = 30.0
    jitter: bool = True

    def delay(self, attempt: int, rng: random.Random | None = None) -> float:
        raw = min(self.base * (self.factor ** max(attempt - 1, 0)), self.max_delay)
        if not self.jitter:
            return raw
        r = rng or random
        return raw / 2 + r.uniform(0, raw / 2)


@dataclass(frozen=True)
class Fixed:
    seconds: float = 1.0
    jitter: bool = False

    def delay(self, attempt: int, rng: random.Random | None = None) -> float:
        if not self.jitter:
            return self.seconds
        r = rng or random
        return self.seconds / 2 + r.uniform(0, self.seconds / 2)


@dataclass(frozen=True)
class RetryPolicy:
    """``max_attempts`` counts the first call: ``max_attempts=1`` means no retry."""

    max_attempts: int = 3
    backoff: Exponential | Fixed = field(default_factory=Exponential)
    retry_on: tuple[type[BaseException], ...] = (Timeout, ConnectionFailed, Http5xx, Http429)
    respect_retry_after: bool = True

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")

    def to_dict(self) -> dict[str, Any]:
        names = [k.__name__ for k in self.retry_on]
        delay = self.backoff.base if isinstance(self.backoff, Exponential) else self.backoff.seconds
        return {"max_attempts": self.max_attempts, "backoff_s": delay, "retry_on": names}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RetryPolicy:
        kinds = {
            "Timeout": Timeout,
            "ConnectionFailed": ConnectionFailed,
            "Http5xx": Http5xx,
            "Http429": Http429,
        }
        retry_on = tuple(kinds[n] for n in data.get("retry_on", kinds) if n in kinds) or cls.retry_on
        backoff_s = float(data.get("backoff_s", 0.5))
        return cls(
            max_attempts=int(data.get("max_attempts", 3)),
            backoff=Exponential(base=backoff_s),
            retry_on=retry_on,
        )


def _status_of(exc: BaseException) -> int | None:
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code
    return None


def retry_after_of(exc: BaseException) -> float | None:
    """The ``Retry-After`` (seconds) an exception carries, if any."""
    value = getattr(exc, "retry_after", None)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(exc, httpx.HTTPStatusError):
        header = exc.response.headers.get("retry-after")
        if header:
            try:
                return float(header)
            except ValueError:
                return None
    return None


def _chain(exc: BaseException) -> list[BaseException]:
    out: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in out and len(out) < 8:
        out.append(cur)
        cur = cur.__cause__
    return out


def is_retryable(exc: BaseException, policy: RetryPolicy) -> bool:
    """Whether ``exc`` (or its cause) is retried under ``policy`` (it is never retried without one).

    A ``ToolError(retryable=True)`` is always retried; other errors are matched against ``policy.retry_on``.
    """
    if isinstance(exc, ToolError) and exc.retryable:
        return True
    return any(_matches(e, policy) for e in _chain(exc))


def _matches(exc: BaseException, policy: RetryPolicy) -> bool:
    status = _status_of(exc)
    for kind in policy.retry_on:
        if kind is Timeout and isinstance(exc, (Timeout, httpx.TimeoutException, asyncio.TimeoutError)):
            return True
        if kind is ConnectionFailed and isinstance(
            exc, (ConnectionFailed, httpx.TransportError, ConnectionError, asyncio.TimeoutError)
        ):
            return True
        if kind is Http5xx and status is not None and 500 <= status <= 599:
            return True
        if kind is Http429 and status == 429:
            return True
        if kind not in (Timeout, ConnectionFailed, Http5xx, Http429) and isinstance(exc, kind):
            return True
    return False


async def call_with_retry(
    fn: Callable[[int], Awaitable[T]],
    policy: RetryPolicy | None,
    *,
    clock: Clock | None = None,
    rng: random.Random | None = None,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
) -> T:
    """Call ``fn(attempt)`` (attempt starts at 1). Without a policy the call is made exactly once."""
    if policy is None or policy.max_attempts <= 1:
        return await fn(1)
    clk = clock or SystemClock()
    attempt = 1
    while True:
        try:
            return await fn(attempt)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if attempt >= policy.max_attempts or not is_retryable(exc, policy):
                raise
            delay = policy.backoff.delay(attempt, rng)
            if policy.respect_retry_after:
                ra = retry_after_of(exc)
                if ra is not None:
                    delay = max(delay, ra)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            await clk.sleep(delay)
            attempt += 1
