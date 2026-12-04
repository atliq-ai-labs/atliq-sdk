"""Budgets and ledgers.

``Budget`` limits one run. A :class:`BudgetLedger` with :class:`LedgerBudget` windows limits many
runs (a tenant per day, for example): an entry is reserved before each model call and reconciled after.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from atliq.agents.models.base import Message, Usage, content_text
from atliq.agents.models.prices import PriceTable
from atliq.errors import BudgetExceeded, ConfigurationError, NotSpecCompatible, PriceUnknown

if TYPE_CHECKING:
    from atliq.agents.context import RunContext

__all__ = [
    "Amounts",
    "Budget",
    "BudgetLedger",
    "BudgetTracker",
    "BudgetVerdict",
    "InMemoryBudgetLedger",
    "LedgerBudget",
    "PostgresBudgetLedger",
    "SQLiteBudgetLedger",
    "estimate_prompt_tokens",
    "require_prices",
    "window_bucket",
]

Window = Literal["minute", "hour", "day", "week", "month", "total"]
OnExceed = Literal["raise", "stop", "approve"]


@dataclass(frozen=True)
class Budget:
    """Per-run limits. ``None`` means unlimited."""

    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_total_tokens: int | None = None
    max_cost: float | None = None
    currency: str = "USD"
    max_model_calls: int | None = None
    max_tool_calls: int | None = None
    max_iterations: int | None = None
    max_seconds: float | None = None
    warn_at: float = 0.8
    on_exceed: OnExceed = "raise"

    def __post_init__(self) -> None:
        if self.on_exceed not in ("raise", "stop", "approve"):
            raise ValueError("on_exceed must be 'raise', 'stop' or 'approve'")
        if not 0 < self.warn_at <= 1:
            raise ValueError("warn_at must be in (0, 1]")

    def limits(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for kind in (
            "input_tokens",
            "output_tokens",
            "total_tokens",
            "cost",
            "model_calls",
            "tool_calls",
            "iterations",
            "seconds",
        ):
            value = getattr(self, "max_" + kind)
            if value is not None:
                out[kind] = float(value)
        return out

    def to_spec(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for kind in self.limits():
            out["max_" + kind] = getattr(self, "max_" + kind)
        if self.max_cost is not None and self.currency != "USD":
            out["currency"] = self.currency
        if self.warn_at != 0.8:
            out["warn_at"] = self.warn_at
        out["on_exceed"] = self.on_exceed
        return out

    @classmethod
    def from_spec(cls, doc: dict[str, Any] | None) -> Budget:
        doc = dict(doc or {})
        doc.pop("windows", None)
        return cls(**doc)


# --------------------------------------------------------------------------- ledgers


@dataclass
class Amounts:
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0
    model_calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def plus(self, other: Amounts) -> Amounts:
        return Amounts(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost + other.cost,
            self.model_calls + other.model_calls,
        )

    def minus(self, other: Amounts) -> Amounts:
        return Amounts(
            self.input_tokens - other.input_tokens,
            self.output_tokens - other.output_tokens,
            self.cost - other.cost,
            self.model_calls - other.model_calls,
        )

    def get(self, kind: str) -> float:
        return float(self.total_tokens if kind == "total_tokens" else getattr(self, kind))


LEDGER_KINDS = ("input_tokens", "output_tokens", "total_tokens", "cost", "model_calls")


def window_bucket(window: str, now: datetime) -> str:
    """The bucket key of ``now`` in ``window`` (UTC)."""
    if window == "minute":
        return now.strftime("%Y%m%dT%H%M")
    if window == "hour":
        return now.strftime("%Y%m%dT%H")
    if window == "day":
        return now.strftime("%Y%m%d")
    if window == "week":
        iso = now.isocalendar()
        return f"{iso[0]}W{iso[1]:02d}"
    if window == "month":
        return now.strftime("%Y%m")
    if window == "total":
        return "all"
    raise ConfigurationError(f"unknown ledger window '{window}'", "INVALID_WINDOW")


@runtime_checkable
class BudgetLedger(Protocol):
    """Shared usage counters across runs."""

    async def reserve(
        self, scope: str, window: str, bucket: str, limits: dict[str, float], amounts: Amounts
    ) -> str:
        """Atomically add ``amounts`` to the bucket unless a limit would be exceeded
        (raises :class:`BudgetExceeded`). Returns a reservation id."""
        ...

    async def reconcile(self, reservation_id: str, actual: Amounts) -> None:
        """Replace the reserved amounts with the actual ones."""
        ...

    async def release(self, reservation_id: str) -> None:
        """Give a reservation back (the call failed before it spent anything)."""
        ...

    async def used(self, scope: str, window: str, bucket: str) -> Amounts: ...


class InMemoryBudgetLedger:
    """Process-local ledger (tests, single-process apps)."""

    def __init__(self) -> None:
        self._used: dict[tuple[str, str, str], Amounts] = {}
        self._reservations: dict[str, tuple[tuple[str, str, str], Amounts]] = {}
        self._lock = asyncio.Lock()

    async def reserve(
        self, scope: str, window: str, bucket: str, limits: dict[str, float], amounts: Amounts
    ) -> str:
        key = (scope, window, bucket)
        async with self._lock:
            current = self._used.get(key, Amounts())
            projected = current.plus(amounts)
            for kind, limit in limits.items():
                if projected.get(kind) > limit:
                    raise BudgetExceeded(kind, limit, projected.get(kind), scope)
            self._used[key] = projected
            rid = uuid.uuid4().hex
            self._reservations[rid] = (key, amounts)
            return rid

    async def reconcile(self, reservation_id: str, actual: Amounts) -> None:
        async with self._lock:
            entry = self._reservations.pop(reservation_id, None)
            if entry is None:
                return
            key, reserved = entry
            self._used[key] = self._used.get(key, Amounts()).minus(reserved).plus(actual)

    async def release(self, reservation_id: str) -> None:
        async with self._lock:
            entry = self._reservations.pop(reservation_id, None)
            if entry is None:
                return
            key, reserved = entry
            self._used[key] = self._used.get(key, Amounts()).minus(reserved)

    async def used(self, scope: str, window: str, bucket: str) -> Amounts:
        async with self._lock:
            u = self._used.get((scope, window, bucket), Amounts())
            return Amounts(u.input_tokens, u.output_tokens, u.cost, u.model_calls)


def __getattr__(name: str) -> Any:
    # The SQL ledgers live in their own module so psycopg is only imported when asked for.
    if name in ("SQLiteBudgetLedger", "PostgresBudgetLedger"):
        from atliq.agents import budgets_sql

        return getattr(budgets_sql, name)
    raise AttributeError(name)


if TYPE_CHECKING:  # pragma: no cover
    from atliq.agents.budgets_sql import PostgresBudgetLedger, SQLiteBudgetLedger


ScopeFn = Callable[["RunContext[Any]"], str]


@dataclass(frozen=True)
class LedgerBudget:
    """A window limit enforced through a ledger.

    ``scope`` is a function of the run context, or a spec string: ``"agent"``, ``"principal"``,
    ``"key"`` or ``"claim:<name>"`` (only spec strings can be written to a spec document).
    """

    ledger: BudgetLedger
    scope: str | ScopeFn = "agent"
    window: Window = "day"
    max_cost: float | None = None
    max_total_tokens: int | None = None
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    max_model_calls: int | None = None

    def limits(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for kind in ("input_tokens", "output_tokens", "total_tokens", "cost", "model_calls"):
            value = getattr(self, "max_" + kind)
            if value is not None:
                out[kind] = float(value)
        return out

    def resolve_scope(self, ctx: RunContext[Any]) -> str:
        if callable(self.scope):
            return self.scope(ctx)
        spec = self.scope
        if spec == "agent":
            return f"agent:{ctx.agent_name}"
        if spec == "principal":
            return f"principal:{ctx.principal.id if ctx.principal else 'anonymous'}"
        if spec == "key":
            return f"key:{ctx.metadata.get('api_key_id', 'unknown')}"
        if spec.startswith("claim:"):
            name = spec.split(":", 1)[1]
            claims = ctx.principal.claims if ctx.principal else {}
            return f"{name}:{claims.get(name, 'unknown')}"
        return spec

    def to_spec(self) -> dict[str, Any]:
        if callable(self.scope):
            raise NotSpecCompatible("budget.windows[].scope", "a callable ledger scope cannot be written to a spec")
        out: dict[str, Any] = {"scope": self.scope, "window": self.window}
        for kind in ("cost", "total_tokens", "input_tokens", "output_tokens", "model_calls"):
            value = getattr(self, "max_" + kind)
            if value is not None:
                out["max_" + kind] = value
        return out


# --------------------------------------------------------------------------- run-level tracking


def require_prices(budget: Budget | None, prices: PriceTable, model_names: list[str]) -> None:
    """``max_cost`` needs a price (in the budget's currency) for every model that can be called."""
    if budget is None or budget.max_cost is None:
        return
    for name in model_names:
        if not prices.known(name):
            raise PriceUnknown(f"Budget(max_cost=...) needs a price for model '{name}': add it to the PriceTable")
        cur = prices.currency(name)
        if cur != budget.currency:
            raise PriceUnknown(f"model '{name}' is priced in {cur}, but the budget currency is {budget.currency}")


def estimate_prompt_tokens(messages: list[Message]) -> int:
    """A cheap estimate (about four characters per token) used to reserve ledger entries."""
    total = 0
    for m in messages:
        total += 4 + len(content_text(m.content)) // 4
        for tc in m.tool_calls:
            total += 4 + (len(tc.name) + len(str(tc.arguments))) // 4
    return max(total, 1)


@dataclass
class BudgetVerdict:
    """What the engine must do after a budget check."""

    action: Literal["ok", "raise", "stop", "approve"] = "ok"
    exceeded: BudgetExceeded | None = None
    warnings: list[tuple[str, float, float]] = field(default_factory=list)  # (kind, limit, used)

    def raise_if_needed(self) -> None:
        if self.action == "raise" and self.exceeded is not None:
            raise self.exceeded


class BudgetTracker:
    """Applies a :class:`Budget` and ledgers to one run. Counters live in ``counters`` (a plain dict
    stored in the run state, so budgets survive pause and resume)."""

    DEFAULT_RESERVE_OUTPUT = 1024

    def __init__(
        self,
        budget: Budget | None,
        ledgers: list[LedgerBudget],
        prices: PriceTable,
        counters: dict[str, Any],
        *,
        now: Callable[[], datetime],
        monotonic: Callable[[], float],
    ) -> None:
        self.budget = budget
        self.ledgers = ledgers
        self.prices = prices
        self.c = counters
        self._now = now
        self._monotonic = monotonic
        self._segment_start = monotonic()
        self.c.setdefault("cost", 0.0)
        self.c.setdefault("active_seconds", 0.0)
        self.c.setdefault("warned", [])
        self.c.setdefault("waived", [])

    # -- bookkeeping ---------------------------------------------------------------------------

    @property
    def cost(self) -> float:
        return float(self.c["cost"])

    def elapsed_seconds(self) -> float:
        return float(self.c["active_seconds"]) + (self._monotonic() - self._segment_start)

    def checkpoint_time(self) -> None:
        """Fold the current active segment into the counters (call before pausing or saving)."""
        now = self._monotonic()
        self.c["active_seconds"] = float(self.c["active_seconds"]) + (now - self._segment_start)
        self._segment_start = now

    def waive(self, kind: str) -> None:
        if kind not in self.c["waived"]:
            self.c["waived"].append(kind)

    # -- checks --------------------------------------------------------------------------------

    def _used(self, kind: str, usage: Usage, iterations: int) -> float:
        if kind == "cost":
            return self.cost
        if kind == "seconds":
            return self.elapsed_seconds()
        if kind == "iterations":
            return float(iterations)
        if kind == "total_tokens":
            return float(usage.total_tokens)
        return float(getattr(usage, kind))

    def _verdict(self, kind: str, limit: float, used: float, scope: str | None = None) -> BudgetVerdict:
        exc = BudgetExceeded(kind, limit, used, scope)
        on_exceed = self.budget.on_exceed if self.budget else "raise"
        return BudgetVerdict(action=on_exceed, exceeded=exc)

    def check(self, usage: Usage, iterations: int, *, before: Literal["model", "tool", "after"], pending_tools: int = 0) -> BudgetVerdict:
        """Check the per-run limits.

        ``before="model"``: one more model call (and iteration) is about to happen.
        ``before="tool"``: ``pending_tools`` more tool calls are about to happen.
        ``before="after"``: a call just finished; nothing is about to happen.
        """
        verdict = BudgetVerdict()
        b = self.budget
        if b is None:
            return verdict
        for kind, limit in b.limits().items():
            if kind in self.c["waived"]:
                continue
            used = self._used(kind, usage, iterations)
            projected = used
            if before == "model" and kind in ("model_calls", "iterations"):
                projected = used + 1
            elif before == "tool" and kind == "tool_calls":
                projected = used + pending_tools
            if projected > limit or (before == "model" and kind in ("total_tokens", "input_tokens", "output_tokens", "cost", "seconds") and used >= limit):
                return self._verdict(kind, limit, projected)
            if limit > 0 and used / limit >= b.warn_at and kind not in self.c["warned"]:
                self.c["warned"].append(kind)
                verdict.warnings.append((kind, limit, used))
        return verdict

    def record_model(self, model: str | None, usage: Usage) -> float | None:
        """Add the cost of a model call; returns it (``None`` for an unpriced model)."""
        cost = self.prices.cost_of(model, usage)
        if cost is not None:
            self.c["cost"] = self.cost + cost
            self.c["priced"] = True
        return cost

    @property
    def priced(self) -> bool:
        """Whether any model call so far had a price (otherwise the run's cost is unknown)."""
        return bool(self.c.get("priced"))

    def require_price(self, model_names: list[str]) -> None:
        require_prices(self.budget, self.prices, model_names)

    # -- ledgers ---------------------------------------------------------------------------------

    async def reserve(
        self, ctx: RunContext[Any], model: str | None, prompt_tokens: int, max_tokens: int | None
    ) -> list[tuple[LedgerBudget, str]]:
        """Reserve an estimated amount in every ledger window. On failure everything reserved so far is
        released and :class:`BudgetExceeded` is raised."""
        if not self.ledgers:
            return []
        out_tokens = max_tokens or self.DEFAULT_RESERVE_OUTPUT
        est_cost = self.prices.cost(model, prompt_tokens, out_tokens) or 0.0
        amounts = Amounts(prompt_tokens, out_tokens, est_cost, 1)
        held: list[tuple[LedgerBudget, str]] = []
        for lb in self.ledgers:
            scope = lb.resolve_scope(ctx)
            bucket = window_bucket(lb.window, self._now())
            try:
                rid = await lb.ledger.reserve(scope, lb.window, bucket, lb.limits(), amounts)
            except BaseException:
                await self.release(held)
                raise
            held.append((lb, rid))
        return held

    async def reconcile(self, held: list[tuple[LedgerBudget, str]], model: str | None, usage: Usage) -> None:
        if not held:
            return
        cost = self.prices.cost_of(model, usage) or 0.0
        actual = Amounts(usage.input_tokens, usage.output_tokens, cost, 1)
        for lb, rid in held:
            await lb.ledger.reconcile(rid, actual)

    async def release(self, held: list[tuple[LedgerBudget, str]]) -> None:
        for lb, rid in held:
            await lb.ledger.release(rid)
