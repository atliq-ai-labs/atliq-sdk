"""Budgets: per-run limits, and shared limits across runs with a ledger.

``Budget`` limits one run. A ledger with ``LedgerBudget`` windows limits many runs, for example a tenant per day:
an estimate is reserved before each model call and reconciled with the real usage afterwards.
"""

from __future__ import annotations

import asyncio

from atliq.agents import Agent, Budget, BudgetExceeded, InMemoryBudgetLedger, LedgerBudget, Principal
from atliq.agents.models import ModelSettings, PriceTable, Usage
from atliq.testing import MockModel, text

# no built-in prices: say what your model costs (per million tokens), or max_cost cannot be enforced
prices = PriceTable({"mock": (3.0, 15.0, "USD")})


async def per_run() -> None:
    model = MockModel(lambda messages: text("a long answer", usage=Usage(input_tokens=400_000, output_tokens=100_000)))
    agent = Agent(model, price_table=prices, budget=Budget(max_cost=1.0, max_total_tokens=1_000_000))
    try:
        await agent.run("hello")
    except BudgetExceeded as exc:
        print(f"stopped: {exc.kind} {exc.used:.2f} > {exc.limit}")  # cost 2.70 > 1.0


async def per_tenant() -> None:
    ledger = InMemoryBudgetLedger()
    agent = Agent(
        MockModel(lambda messages: text("ok", usage=Usage(input_tokens=40, output_tokens=10))),
        model_settings=ModelSettings(max_tokens=50),
        ledgers=[LedgerBudget(ledger, scope="claim:tenant", window="day", max_total_tokens=120)],
    )
    acme = Principal("u1", claims={"tenant": "acme"})
    for i in range(4):
        try:
            await agent.run("hi", principal=acme)
            print(f"run {i + 1}: ok")
        except BudgetExceeded as exc:
            print(f"run {i + 1}: {exc.scope} is out of budget")


if __name__ == "__main__":
    asyncio.run(per_run())
    asyncio.run(per_tenant())
