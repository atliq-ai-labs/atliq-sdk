"""The Postgres session store, checkpointer and budget ledger, against a real PostgreSQL.

Marked ``integration``: run with ``pytest -m integration tests/unit/storage -k postgres``. The container uses
the local ``postgres:16`` image (nothing is pulled); the tests skip when Docker or the image is missing.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
from collections.abc import AsyncIterator, Iterator
from typing import Any

import pytest
from storage_contracts import (
    checkpointer_contract,
    ledger_concurrency_contract,
    ledger_contract,
    sample_messages,
    sample_state,
    session_contract,
)

from atliq.agents import Agent, Principal
from atliq.agents.approvals import ApprovalDecision, ApprovalPolicy, Approvers
from atliq.agents.budgets import Amounts
from atliq.agents.budgets_sql import PostgresBudgetLedger
from atliq.agents.checkpoint import PostgresCheckpointer
from atliq.agents.sessions import PostgresSessionStore
from atliq.agents.tools import FunctionTool
from atliq.errors import BudgetExceeded
from atliq.testing import MockModel, text, tool_call

pytestmark = pytest.mark.integration

IMAGE = "postgres:16"
TABLES = "atliq_session_messages, atliq_checkpoints, atliq_budget_usage, atliq_budget_reservations"


@pytest.fixture(scope="session")
def pg_dsn() -> Iterator[str]:
    os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")  # Ryuk would need an image pull
    try:
        found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        pytest.skip(f"docker is not available: {exc}")
    if found.returncode != 0:
        pytest.skip(f"the local image {IMAGE} is not present (these tests never pull images)")
    try:
        from testcontainers.postgres import PostgresContainer

        container = PostgresContainer(IMAGE, driver=None)
        container.start()
    except Exception as exc:  # docker daemon down, port clash...
        pytest.skip(f"could not start {IMAGE}: {exc}")
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.fixture
def dsn(pg_dsn: str) -> str:
    """The DSN with the atliq tables dropped, so every test also exercises table creation."""
    import psycopg

    with psycopg.connect(pg_dsn, autocommit=True) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {TABLES}")
    return pg_dsn


@pytest.fixture
async def session_store(dsn: str) -> AsyncIterator[PostgresSessionStore]:
    store = PostgresSessionStore(dsn)
    yield store
    await store.close()


@pytest.fixture
async def checkpointer(dsn: str) -> AsyncIterator[PostgresCheckpointer]:
    ckpt = PostgresCheckpointer(dsn)
    yield ckpt
    await ckpt.close()


@pytest.fixture
async def ledger(dsn: str) -> AsyncIterator[PostgresBudgetLedger]:
    led = PostgresBudgetLedger(dsn)
    yield led
    await led.close()


async def test_ensure_schema_creates_every_table_up_front_and_is_idempotent(dsn: str) -> None:
    import psycopg

    stores = [PostgresSessionStore(dsn), PostgresCheckpointer(dsn), PostgresBudgetLedger(dsn)]
    try:
        for store in stores:
            await store.ensure_schema()
            await store.ensure_schema()  # idempotent
        with psycopg.connect(dsn, autocommit=True) as conn:
            found = {r[0] for r in conn.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE 'atliq_%'")}
        assert set(TABLES.split(", ")) <= found
    finally:
        for store in stores:
            await store.close()


async def test_postgres_session_store_contract(session_store: PostgresSessionStore) -> None:
    await session_contract(session_store)


async def test_postgres_checkpointer_contract(checkpointer: PostgresCheckpointer) -> None:
    await checkpointer_contract(checkpointer)


async def test_postgres_ledger_contract(ledger: PostgresBudgetLedger) -> None:
    await ledger_contract(ledger)


async def test_postgres_ledger_concurrency(ledger: PostgresBudgetLedger) -> None:
    await ledger_concurrency_contract(ledger)


async def test_postgres_ledger_concurrent_across_separate_pools(dsn: str) -> None:
    """Separate ledger objects (separate pools, as separate processes would have) share one limit."""
    ledgers = [PostgresBudgetLedger(dsn, max_size=4) for _ in range(3)]

    async def attempt(i: int) -> bool:
        try:
            await ledgers[i % 3].reserve("t", "day", "d", {"total_tokens": 100.0}, Amounts(10, 0, 0.0, 1))
            return True
        except BudgetExceeded:
            return False

    try:
        results = await asyncio.gather(*(attempt(i) for i in range(30)))
        assert sum(results) == 10
        assert (await ledgers[0].used("t", "day", "d")).total_tokens == 100
    finally:
        for led in ledgers:
            await led.close()


async def test_postgres_reservation_outlives_the_object_that_made_it(dsn: str) -> None:
    first = PostgresBudgetLedger(dsn)
    rid = await first.reserve("t", "day", "d1", {"total_tokens": 100.0}, Amounts(60, 0, 0.0, 1))
    await first.close()
    second = PostgresBudgetLedger(dsn)
    try:
        assert (await second.used("t", "day", "d1")).total_tokens == 60
        await second.reconcile(rid, Amounts(10, 5, 0.0, 1))
        assert (await second.used("t", "day", "d1")).total_tokens == 15
    finally:
        await second.close()


async def test_postgres_stores_share_data_between_instances_and_tables_are_created_concurrently(dsn: str) -> None:
    # first use from several objects at once must not race on CREATE TABLE
    stores = [PostgresSessionStore(dsn) for _ in range(4)]
    try:
        await asyncio.gather(*(s.append(f"s{i}", sample_messages()[:1]) for i, s in enumerate(stores)))
        assert await stores[0].load("s3") == sample_messages()[:1]
    finally:
        for s in stores:
            await s.close()

    a, b = PostgresCheckpointer(dsn), PostgresCheckpointer(dsn)
    try:
        await a.save(sample_state("run_pg"))
        loaded = await b.load("run_pg")
        assert loaded is not None and loaded.run_id == "run_pg"
        await b.delete("run_pg")
        assert await a.load("run_pg") is None
    finally:
        await a.close()
        await b.close()


async def test_postgres_paused_run_resumes_with_a_fresh_checkpointer(dsn: str) -> None:
    executed: list[str] = []

    def build(model: MockModel, ckpt: PostgresCheckpointer) -> Agent[Any, str]:
        def request_refund(order_id: str) -> str:
            """Request a refund."""
            executed.append(order_id)
            return "refunded"

        return Agent(
            model=model,
            name="refunder",
            tools=[FunctionTool(request_refund, side_effects="write")],
            approvals=ApprovalPolicy(default=Approvers(roles=["lead"])),
            checkpointer=ckpt,
        )

    c1 = PostgresCheckpointer(dsn)
    c2 = PostgresCheckpointer(dsn)
    try:
        paused = await build(MockModel([tool_call("request_refund", order_id="O-1")]), c1).run("go")
        assert paused.status == "awaiting_approval"
        decision = ApprovalDecision(
            approval_id=paused.pending_approvals[0].approval_id,
            decision="approve",
            approver=Principal("lead-1", roles=["lead"]),
        )
        done = await build(MockModel([text("done")]), c2).resume(paused.run_id, decisions=[decision])
        assert done.status == "completed" and executed == ["O-1"]
    finally:
        await c1.close()
        await c2.close()
