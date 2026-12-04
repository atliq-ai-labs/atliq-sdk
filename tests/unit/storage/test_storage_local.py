"""Session stores, checkpointers and budget ledgers that need no server: in-memory, file and SQLite."""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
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

from atliq.agents.budgets import InMemoryBudgetLedger
from atliq.agents.budgets_sql import SQLiteBudgetLedger
from atliq.agents.checkpoint import FileCheckpointer, InMemoryCheckpointer, SQLiteCheckpointer
from atliq.agents.sessions import InMemorySessionStore, SQLiteSessionStore

# --- sessions -----------------------------------------------------------------------------------


@pytest.fixture(params=["memory", "sqlite", "sqlite-memory"])
async def session_store(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Any]:
    if request.param == "memory":
        yield InMemorySessionStore()
    elif request.param == "sqlite":
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        yield store
        await store.close()
    else:
        store = SQLiteSessionStore(":memory:")
        yield store
        await store.close()


async def test_session_store_contract(session_store: Any) -> None:
    await session_contract(session_store)


async def test_sqlite_sessions_are_shared_between_instances(tmp_path: Path) -> None:
    path = tmp_path / "shared" / "sessions.db"  # the directory is created on demand
    a, b = SQLiteSessionStore(path), SQLiteSessionStore(path)
    await a.append("s", sample_messages()[:2])
    await b.append("s", sample_messages()[2:])
    assert await a.load("s") == sample_messages()
    await a.close()
    await b.close()


async def test_sqlite_sessions_survive_reopening(tmp_path: Path) -> None:
    path = tmp_path / "s.db"
    first = SQLiteSessionStore(path)
    await first.append("s", sample_messages())
    await first.close()
    assert await SQLiteSessionStore(path).load("s") == sample_messages()


# --- checkpointers ------------------------------------------------------------------------------


@pytest.fixture(params=["memory", "file", "sqlite", "sqlite-memory"])
async def checkpointer(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Any]:
    if request.param == "memory":
        yield InMemoryCheckpointer()
    elif request.param == "file":
        yield FileCheckpointer(tmp_path / "ckpt")
    elif request.param == "sqlite":
        ckpt = SQLiteCheckpointer(tmp_path / "ckpt.db")
        yield ckpt
        await ckpt.close()
    else:
        ckpt = SQLiteCheckpointer(":memory:")
        yield ckpt
        await ckpt.close()


async def test_checkpointer_contract(checkpointer: Any) -> None:
    await checkpointer_contract(checkpointer)


async def test_sqlite_checkpointer_is_shared_between_instances(tmp_path: Path) -> None:
    a, b = SQLiteCheckpointer(tmp_path / "c.db"), SQLiteCheckpointer(tmp_path / "c.db")
    await a.save(sample_state("run_x"))
    loaded = await b.load("run_x")
    assert loaded is not None and loaded.run_id == "run_x"
    await b.delete("run_x")
    assert await a.load("run_x") is None
    await a.close()
    await b.close()


# --- budget ledgers -----------------------------------------------------------------------------

LedgerFactory = Callable[[], Any]


@pytest.fixture(params=["memory", "sqlite", "sqlite-memory"])
async def ledger(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[Any]:
    if request.param == "memory":
        yield InMemoryBudgetLedger()
    elif request.param == "sqlite":
        led = SQLiteBudgetLedger(tmp_path / "ledger.db")
        yield led
        await led.close()
    else:
        led = SQLiteBudgetLedger(":memory:")
        yield led
        await led.close()


async def test_ledger_contract(ledger: Any) -> None:
    await ledger_contract(ledger)


async def test_ledger_concurrency(ledger: Any) -> None:
    await ledger_concurrency_contract(ledger)


async def test_sqlite_ledger_reservations_survive_across_instances(tmp_path: Path) -> None:
    """A reservation made by one process can be reconciled by another: reservations are rows."""
    from atliq.agents.budgets import Amounts

    path = tmp_path / "ledger.db"
    first = SQLiteBudgetLedger(path)
    rid = await first.reserve("t", "day", "d1", {"total_tokens": 100.0}, Amounts(60, 0, 0.0, 1))
    await first.close()

    second = SQLiteBudgetLedger(path)
    assert (await second.used("t", "day", "d1")).total_tokens == 60
    await second.reconcile(rid, Amounts(10, 5, 0.0, 1))
    assert (await second.used("t", "day", "d1")).total_tokens == 15
    await second.close()


async def test_sqlite_ledger_concurrent_across_instances(tmp_path: Path) -> None:
    """Separate ledger objects on one file (as separate processes would be) still respect the limit."""
    import asyncio

    from atliq.agents.budgets import Amounts
    from atliq.errors import BudgetExceeded

    path = tmp_path / "ledger.db"
    ledgers = [SQLiteBudgetLedger(path) for _ in range(4)]

    async def attempt(i: int) -> bool:
        try:
            await ledgers[i % 4].reserve("t", "day", "d", {"total_tokens": 100.0}, Amounts(10, 0, 0.0, 1))
            return True
        except BudgetExceeded:
            return False

    results = await asyncio.gather(*(attempt(i) for i in range(30)))
    assert sum(results) == 10
    assert (await ledgers[0].used("t", "day", "d")).total_tokens == 100
    for led in ledgers:
        await led.close()


# --- lazy imports -------------------------------------------------------------------------------


def test_sql_backends_are_importable_from_their_packages() -> None:
    from atliq.agents import budgets, checkpoint, sessions

    assert sessions.SQLiteSessionStore is SQLiteSessionStore
    assert checkpoint.SQLiteCheckpointer is SQLiteCheckpointer
    assert budgets.SQLiteBudgetLedger is SQLiteBudgetLedger
    assert sessions.PostgresSessionStore.__name__ == "PostgresSessionStore"
    assert checkpoint.PostgresCheckpointer.__name__ == "PostgresCheckpointer"
    assert budgets.PostgresBudgetLedger.__name__ == "PostgresBudgetLedger"


def test_postgres_without_psycopg_explains_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from atliq.agents._postgres import require_psycopg

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in ("psycopg", "psycopg_pool"):
            raise ImportError("no psycopg")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"atliq-sdk\[postgres\]"):
        require_psycopg()


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows defaults to the Proactor event loop")
def test_postgres_pool_explains_the_windows_event_loop_problem() -> None:
    import asyncio

    from atliq.agents._postgres import PgPool

    async def attempt() -> None:
        await PgPool("postgresql://unused/db", [])._ensure()

    loop = asyncio.ProactorEventLoop()  # type: ignore[attr-defined,unused-ignore]
    try:
        with pytest.raises(RuntimeError, match="ProactorEventLoop"):
            loop.run_until_complete(attempt())
    finally:
        loop.close()
