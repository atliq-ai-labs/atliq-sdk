"""Contract checks shared by every session store, checkpointer and budget ledger implementation."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from atliq.agents.budgets import Amounts, BudgetLedger
from atliq.agents.checkpoint.base import Checkpointer
from atliq.agents.models.base import Message, ToolCall
from atliq.agents.sessions.base import SessionStore
from atliq.agents.state import PendingCall, RunState, ToolResultRecord
from atliq.errors import BudgetExceeded


def sample_messages() -> list[Message]:
    return [
        Message.user("Refund order O-1 — café \U0001f600"),
        Message.assistant("Looking it up", [ToolCall(id="call_1", name="lookup", arguments={"order_id": "O-1", "n": 1.5})]),
        Message.tool("call_1", "lookup", '{"total": 5000}'),
        Message.assistant("Total is 5000"),
    ]


async def session_contract(store: SessionStore) -> None:
    assert await store.load("s1") == []

    msgs = sample_messages()
    await store.append("s1", msgs[:2])
    await store.append("s1", msgs[2:])
    assert await store.load("s1") == msgs  # order and content, tool calls included

    await store.append("s1", [])  # a no-op
    assert await store.load("s1") == msgs

    assert await store.load("other") == []  # sessions are independent
    await store.append("other", [Message.user("hi")])
    assert len(await store.load("s1")) == 4

    await store.replace("s1", msgs[-1:])
    assert await store.load("s1") == msgs[-1:]
    await store.append("s1", [Message.user("again")])
    assert [m.role for m in await store.load("s1")] == ["assistant", "user"]

    await store.replace("s1", [])
    assert await store.load("s1") == []
    assert [m.text for m in await store.load("other")] == ["hi"]

    # concurrent appends never lose or interleave-corrupt messages
    await asyncio.gather(*(store.append("conc", [Message.user(f"m{i}")]) for i in range(20)))
    assert sorted(m.text for m in await store.load("conc")) == sorted(f"m{i}" for i in range(20))


def sample_state(run_id: str = "run_a", status: str = "running") -> RunState:
    st = RunState(run_id=run_id, agent_name="agent", status=status)  # type: ignore[arg-type]
    st.messages = sample_messages()
    st.iteration = 2
    st.pending_calls = [PendingCall(call_id="call_2", name="lookup", arguments={"order_id": "O-2"}, step_id="turn-2")]
    st.tool_results["call_1"] = ToolResultRecord(content='{"total": 5000}')
    st.metadata = {"channel": "web", "n": [1, 2, 3]}
    st.usage.input_tokens = 12
    st.cost = 0.0123
    return st


async def checkpointer_contract(ckpt: Checkpointer) -> None:
    assert await ckpt.load("missing") is None

    state = sample_state()
    await ckpt.save(state)
    loaded = await ckpt.load("run_a")
    assert loaded is not None
    assert loaded.model_dump(mode="json") == state.model_dump(mode="json")
    assert loaded.pending_calls is not None and loaded.pending_calls[0].call_id == "call_2"

    state.status = "awaiting_approval"
    state.iteration = 3
    await ckpt.save(state)  # overwrites
    again = await ckpt.load("run_a")
    assert again is not None and again.status == "awaiting_approval" and again.iteration == 3

    await ckpt.save(sample_state("run_b"))
    other = await ckpt.load("run_b")
    assert other is not None and other.run_id == "run_b"
    assert (await ckpt.load("run_a")) is not None

    # concurrent saves of one run leave a valid latest state
    states = [sample_state("run_c") for _ in range(10)]
    for i, s in enumerate(states):
        s.iteration = i
    await asyncio.gather(*(ckpt.save(s) for s in states))
    final = await ckpt.load("run_c")
    assert final is not None and final.iteration in range(10)


LIMITS = {"total_tokens": 100.0, "cost": 1.0}


async def ledger_contract(ledger: BudgetLedger) -> None:
    assert await ledger.used("tenant:a", "day", "20260101") == Amounts()

    rid = await ledger.reserve("tenant:a", "day", "20260101", LIMITS, Amounts(30, 10, 0.2, 1))
    used = await ledger.used("tenant:a", "day", "20260101")
    assert (used.input_tokens, used.output_tokens, used.cost, used.model_calls) == (30, 10, 0.2, 1)

    # reconcile replaces the reservation with what was actually spent
    await ledger.reconcile(rid, Amounts(20, 5, 0.1, 1))
    used = await ledger.used("tenant:a", "day", "20260101")
    assert (used.input_tokens, used.output_tokens, round(used.cost, 6), used.model_calls) == (20, 5, 0.1, 1)
    await ledger.reconcile(rid, Amounts(999, 999, 9.0, 9))  # a reservation settles only once
    assert (await ledger.used("tenant:a", "day", "20260101")).input_tokens == 20

    # release gives a reservation back
    rid2 = await ledger.reserve("tenant:a", "day", "20260101", LIMITS, Amounts(50, 0, 0.3, 1))
    assert (await ledger.used("tenant:a", "day", "20260101")).total_tokens == 75
    await ledger.release(rid2)
    assert (await ledger.used("tenant:a", "day", "20260101")).total_tokens == 25

    # exceeding a limit raises with the details and changes nothing
    with pytest.raises(BudgetExceeded) as err:
        await ledger.reserve("tenant:a", "day", "20260101", LIMITS, Amounts(90, 0, 0.0, 1))
    assert err.value.kind == "total_tokens"
    assert err.value.limit == 100
    assert err.value.used == 115
    assert err.value.scope == "tenant:a"
    assert (await ledger.used("tenant:a", "day", "20260101")).total_tokens == 25
    with pytest.raises(BudgetExceeded) as cost_err:
        await ledger.reserve("tenant:a", "day", "20260101", LIMITS, Amounts(1, 0, 5.0, 1))
    assert cost_err.value.kind == "cost"

    # scopes, windows and buckets are independent
    await ledger.reserve("tenant:b", "day", "20260101", LIMITS, Amounts(100, 0, 0.0, 1))
    await ledger.reserve("tenant:a", "day", "20260102", LIMITS, Amounts(100, 0, 0.0, 1))
    await ledger.reserve("tenant:a", "month", "202601", LIMITS, Amounts(100, 0, 0.0, 1))

    # no limits means no refusal
    await ledger.reserve("free", "total", "all", {}, Amounts(10**6, 0, 0.0, 1))


async def ledger_concurrency_contract(ledger: BudgetLedger, tasks: int = 40) -> None:
    """Many concurrent reservations never push the total past the limit."""
    limits = {"total_tokens": 200.0}

    async def attempt() -> str | None:
        try:
            return await ledger.reserve("conc", "day", "b", limits, Amounts(10, 0, 0.0, 1))
        except BudgetExceeded:
            return None

    results = await asyncio.gather(*(attempt() for _ in range(tasks)))
    granted = [r for r in results if r is not None]
    assert len(granted) == 20  # exactly the number that fits: 20 * 10 == 200
    assert (await ledger.used("conc", "day", "b")).total_tokens == 200

    # released reservations make room again
    await asyncio.gather(*(ledger.release(r) for r in granted[:5]))
    assert (await ledger.used("conc", "day", "b")).total_tokens == 150
    more = await asyncio.gather(*(attempt() for _ in range(10)))
    assert len([r for r in more if r is not None]) == 5


def assert_messages_equal(a: list[Message], b: list[Message]) -> None:
    assert [m.model_dump() for m in a] == [m.model_dump() for m in b]


_ = Any
