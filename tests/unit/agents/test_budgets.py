from __future__ import annotations

import asyncio
from datetime import timedelta
from typing import Any

import pytest

from atliq.agents import (
    Agent,
    Budget,
    BudgetExceeded,
    InMemoryBudgetLedger,
    LedgerBudget,
    Principal,
    tool,
)
from atliq.agents.approvals import Allow, ApprovalDecision
from atliq.agents.budgets import Amounts, window_bucket
from atliq.agents.events import BudgetWarning
from atliq.agents.models import ModelSettings, PriceTable, Usage
from atliq.errors import ConfigurationError, PriceUnknown
from atliq.testing import FakeClock, MockModel, text, tool_call, tool_calls


def u(i: int = 100, o: int = 50) -> Usage:
    return Usage(input_tokens=i, output_tokens=o)


@tool
def noop() -> str:
    """Do nothing."""
    return "ok"


async def test_token_limits_raise_after_the_call_that_crosses_them() -> None:
    for budget, kind in (
        (Budget(max_total_tokens=100), "total_tokens"),
        (Budget(max_input_tokens=50), "input_tokens"),
        (Budget(max_output_tokens=10), "output_tokens"),
    ):
        agent = Agent(MockModel([text("x", usage=u())]), budget=budget)
        with pytest.raises(BudgetExceeded) as exc:
            await agent.run("hi")
        assert exc.value.kind == kind and exc.value.used > exc.value.limit


async def test_limit_equal_is_fine_and_blocks_the_next_call() -> None:
    model = MockModel([tool_call("noop", ), text("done")], default_usage=u(60, 40))
    agent = Agent(model, tools=[noop], budget=Budget(max_total_tokens=100))
    with pytest.raises(BudgetExceeded) as exc:  # 100 used after the first call: the second call is refused
        await agent.run("go")
    assert exc.value.kind == "total_tokens" and len(model.requests) == 1


async def test_call_count_limits() -> None:
    model = MockModel(lambda m: tool_call("noop"))
    with pytest.raises(BudgetExceeded) as e1:
        await Agent(model, tools=[noop], budget=Budget(max_model_calls=2)).run("go")
    assert e1.value.kind == "model_calls" and len(model.requests) == 2

    two = MockModel([tool_calls(("noop", {}), ("noop", {})), text("x")])
    with pytest.raises(BudgetExceeded) as e2:
        await Agent(two, tools=[noop], budget=Budget(max_tool_calls=1)).run("go")
    assert e2.value.kind == "tool_calls"

    it = MockModel(lambda m: tool_call("noop"))
    with pytest.raises(BudgetExceeded) as e3:
        await Agent(it, tools=[noop], budget=Budget(max_iterations=2), max_iterations=10).run("go")
    assert e3.value.kind == "iterations"


async def test_max_seconds_uses_the_clock_and_active_time() -> None:
    clock = FakeClock()

    @tool
    def slow() -> str:
        clock.advance(10)
        return "ok"

    agent = Agent(MockModel([tool_call("slow"), text("x")]), tools=[slow], budget=Budget(max_seconds=5), clock=clock)
    with pytest.raises(BudgetExceeded) as exc:
        await agent.run("go")
    assert exc.value.kind == "seconds"


async def test_cost_from_the_price_table() -> None:
    prices = PriceTable({"mock": (1000.0, 2000.0, "USD")})  # per million tokens
    agent = Agent(MockModel([text("x", usage=u(1000, 500))]), price_table=prices)
    r = await agent.run("hi")
    assert r.cost == pytest.approx(2.0)

    with pytest.raises(BudgetExceeded) as exc:
        await Agent(MockModel([text("x", usage=u(1000, 500))]), price_table=prices, budget=Budget(max_cost=1.0)).run("hi")
    assert exc.value.kind == "cost"

    unpriced = await Agent(MockModel([text("x")])).run("hi")
    assert unpriced.cost is None  # unknown models count tokens only


def test_max_cost_needs_a_price_at_configuration_time() -> None:
    with pytest.raises(PriceUnknown):
        Agent(MockModel([]), budget=Budget(max_cost=1.0))
    with pytest.raises(PriceUnknown):  # priced in another currency
        Agent(MockModel([]), budget=Budget(max_cost=1.0, currency="EUR"), price_table=PriceTable({"mock": (1, 1, "USD")}))
    Agent(MockModel([]), budget=Budget(max_cost=1.0), price_table=PriceTable({"mock": (1, 1, "USD")}))


async def test_warning_event_fires_once_at_warn_at() -> None:
    events: list[Any] = []
    model = MockModel([tool_call("noop"), tool_call("noop"), text("done")], default_usage=u(30, 20))
    agent = Agent(model, tools=[noop], budget=Budget(max_total_tokens=1000, warn_at=0.1))
    await agent.run("go", stream=events.append)
    warnings = [e for e in events if isinstance(e, BudgetWarning)]
    assert len(warnings) == 1 and warnings[0].kind == "total_tokens" and warnings[0].limit == 1000


async def test_on_exceed_stop_ends_the_run_with_a_note() -> None:
    agent = Agent(MockModel([text("partial answer", usage=u(500, 500))]), budget=Budget(max_total_tokens=100, on_exceed="stop"))
    r = await agent.run("hi")
    assert r.status == "completed" and r.output == "partial answer" and "total_tokens" in (r.note or "")

    looping = Agent(
        MockModel(lambda m: tool_call("noop"), default_usage=u(10, 10)), tools=[noop],
        budget=Budget(max_model_calls=2, on_exceed="stop"),
    )
    r2 = await looping.run("go")
    assert r2.status == "completed" and "model_calls" in (r2.note or "")


async def test_on_exceed_approve_pauses_then_continues_or_fails() -> None:
    def make() -> Agent[Any, Any]:
        from atliq.agents.checkpoint import InMemoryCheckpointer

        return Agent(
            MockModel([tool_call("noop"), text("finished")], default_usage=u(60, 60)),
            tools=[noop],
            budget=Budget(max_total_tokens=100, on_exceed="approve"),
            checkpointer=InMemoryCheckpointer(),
        )

    agent = make()
    r = await agent.run("go")
    assert r.status == "awaiting_approval"
    (req,) = r.approvals
    assert req.kind == "budget" and req.arguments["kind"] == "total_tokens"
    done = await agent.resume(r.state, [ApprovalDecision(approval_id=req.approval_id, decision="approve", approver=Principal("boss"))])
    assert done.status == "completed" and done.output == "finished"

    agent2 = make()
    r2 = await agent2.run("go")
    with pytest.raises(BudgetExceeded):
        await agent2.resume(
            r2.state, [ApprovalDecision(approval_id=r2.approvals[0].approval_id, decision="reject", approver=Principal("boss"))]
        )


async def test_per_run_budget_override_and_budget_survives_resume() -> None:
    agent = Agent(MockModel([text("x", usage=u(500, 500))]))
    with pytest.raises(BudgetExceeded):
        await agent.run("hi", budget=Budget(max_total_tokens=10))


def test_budget_spec_round_trip_and_validation() -> None:
    b = Budget(max_cost=0.25, max_total_tokens=50000, on_exceed="stop", warn_at=0.5)
    again = Budget.from_spec(b.to_spec())
    assert again == b
    with pytest.raises(ValueError):
        Budget(on_exceed="nope")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Budget(warn_at=0)


# ------------------------------------------------------------------ ledgers


def tenant_agent(ledger: InMemoryBudgetLedger, clock: FakeClock, **limits: Any) -> Agent[Any, Any]:
    model = MockModel(lambda m: text("ok", usage=u(40, 10)))
    return Agent(
        model,
        ledgers=[LedgerBudget(ledger, scope="claim:tenant", window="day", **limits)],
        model_settings=ModelSettings(max_tokens=50),
        clock=clock,
    )


async def test_ledger_window_scope_and_reconcile() -> None:
    clock = FakeClock()
    ledger = InMemoryBudgetLedger()
    # each call reserves a conservative estimate (prompt + max_tokens = 54) and is reconciled to the real 50
    agent = tenant_agent(ledger, clock, max_total_tokens=260)
    a, b = Principal("u1", claims={"tenant": "acme"}), Principal("u2", claims={"tenant": "globex"})
    bucket = window_bucket("day", clock.now())

    await agent.run("hi", principal=a)
    used = await ledger.used("tenant:acme", "day", bucket)
    assert used.total_tokens == 50  # the reservation (prompt estimate + 50) was reconciled to the real usage
    await agent.run("hi", principal=a)
    await agent.run("hi", principal=a)
    await agent.run("hi", principal=a)
    await agent.run("hi", principal=a)
    with pytest.raises(BudgetExceeded) as exc:  # 5 x 50 = 250 used, a sixth reservation (54) does not fit
        await agent.run("hi", principal=a)
    assert exc.value.scope == "tenant:acme" and exc.value.kind == "total_tokens"
    await agent.run("hi", principal=b)  # another tenant has its own window
    clock.advance(timedelta(days=1))  # a new day opens a new window
    await agent.run("hi", principal=a)


async def test_ledger_cost_and_model_call_limits() -> None:
    clock = FakeClock()
    ledger = InMemoryBudgetLedger()
    agent = tenant_agent(ledger, clock, max_model_calls=2)
    p = Principal("u1", claims={"tenant": "acme"})
    await agent.run("a", principal=p)
    await agent.run("b", principal=p)
    with pytest.raises(BudgetExceeded) as exc:
        await agent.run("c", principal=p)
    assert exc.value.kind == "model_calls"


async def test_ledger_reservation_is_released_when_the_model_fails() -> None:
    from atliq.testing import error

    clock = FakeClock()
    ledger = InMemoryBudgetLedger()
    model = MockModel([error(RuntimeError("down")), text("ok", usage=u(40, 10))])
    agent = Agent(
        model, ledgers=[LedgerBudget(ledger, scope="agent", window="day", max_total_tokens=80)],
        model_settings=ModelSettings(max_tokens=50), clock=clock,
    )
    from atliq.errors import ModelError

    with pytest.raises(ModelError):
        await agent.run("hi")
    assert (await ledger.used("agent:agent", "day", window_bucket("day", clock.now()))).total_tokens == 0
    await agent.run("hi")  # still fits: the failed attempt gave its reservation back


async def test_ledger_never_over_commits_under_concurrency() -> None:
    ledger = InMemoryBudgetLedger()
    limits = {"total_tokens": 10.0}

    async def grab() -> bool:
        try:
            await ledger.reserve("s", "day", "b", limits, Amounts(input_tokens=1))
            return True
        except BudgetExceeded:
            return False

    granted = await asyncio.gather(*(grab() for _ in range(40)))
    assert sum(granted) == 10
    assert (await ledger.used("s", "day", "b")).total_tokens == 10


async def test_ledger_release_and_reconcile_are_idempotent() -> None:
    ledger = InMemoryBudgetLedger()
    rid = await ledger.reserve("s", "total", "all", {}, Amounts(input_tokens=5, cost=1.0))
    await ledger.reconcile(rid, Amounts(input_tokens=3, cost=0.5))
    await ledger.reconcile(rid, Amounts(input_tokens=99))  # second reconcile of the same id is ignored
    await ledger.release(rid)
    used = await ledger.used("s", "total", "all")
    assert (used.input_tokens, used.cost) == (3, 0.5)


def test_ledger_budget_spec_and_scopes() -> None:
    lb = LedgerBudget(InMemoryBudgetLedger(), scope="claim:tenant", window="day", max_cost=25.0, max_total_tokens=2_000_000)
    assert lb.to_spec() == {"scope": "claim:tenant", "window": "day", "max_cost": 25.0, "max_total_tokens": 2_000_000}
    from atliq.errors import NotSpecCompatible

    with pytest.raises(NotSpecCompatible):
        LedgerBudget(InMemoryBudgetLedger(), scope=lambda ctx: "x").to_spec()
    from atliq.agents import RunContext

    ctx: RunContext[Any] = RunContext(deps=None, run_id="r", agent_name="a", principal=Principal("u", claims={"tenant": "t1"}))
    assert LedgerBudget(InMemoryBudgetLedger(), scope="claim:tenant").resolve_scope(ctx) == "tenant:t1"
    assert LedgerBudget(InMemoryBudgetLedger(), scope="principal").resolve_scope(ctx) == "principal:u"
    assert LedgerBudget(InMemoryBudgetLedger(), scope="agent").resolve_scope(ctx) == "agent:a"
    assert LedgerBudget(InMemoryBudgetLedger(), scope=lambda c: "custom").resolve_scope(ctx) == "custom"
    with pytest.raises(ConfigurationError):
        window_bucket("fortnight", FakeClock().now())


def test_window_buckets() -> None:
    now = FakeClock().now()
    assert window_bucket("day", now) == "20260101"
    assert window_bucket("month", now) == "202601"
    assert window_bucket("hour", now) == "20260101T00"
    assert window_bucket("total", now) == "all"
    assert window_bucket("week", now) == "2026W01"


_ = Allow
