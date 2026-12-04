"""SQL budget ledgers: ``SQLiteBudgetLedger`` and ``PostgresBudgetLedger``.

Both implement the :class:`~atliq.agents.budgets.BudgetLedger` protocol. Usage per ``(scope, window, bucket)``
is one row; every reservation is a row too, so it survives across processes until it is reconciled or
released. ``reserve`` checks the limits and adds the amounts in a single transaction (``BEGIN IMMEDIATE`` in
SQLite, a row lock in Postgres), so concurrent callers can never push the total past a limit.
"""

from __future__ import annotations

import os
import sqlite3
import uuid

from atliq.agents._postgres import PgPool
from atliq.agents._sqlite import SQLiteDB
from atliq.agents.budgets import Amounts
from atliq.errors import BudgetExceeded

__all__ = ["PostgresBudgetLedger", "SQLiteBudgetLedger"]

SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS atliq_budget_usage (
    scope         TEXT    NOT NULL,
    win           TEXT    NOT NULL,
    bucket        TEXT    NOT NULL,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cost          REAL    NOT NULL DEFAULT 0,
    model_calls   INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (scope, win, bucket)
);
CREATE TABLE IF NOT EXISTS atliq_budget_reservations (
    id            TEXT PRIMARY KEY,
    scope         TEXT    NOT NULL,
    win           TEXT    NOT NULL,
    bucket        TEXT    NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost          REAL    NOT NULL,
    model_calls   INTEGER NOT NULL
);
"""

PG_SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS atliq_budget_usage (
        scope         text   NOT NULL,
        win           text   NOT NULL,
        bucket        text   NOT NULL,
        input_tokens  bigint NOT NULL DEFAULT 0,
        output_tokens bigint NOT NULL DEFAULT 0,
        cost          double precision NOT NULL DEFAULT 0,
        model_calls   bigint NOT NULL DEFAULT 0,
        PRIMARY KEY (scope, win, bucket)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS atliq_budget_reservations (
        id            text PRIMARY KEY,
        scope         text   NOT NULL,
        win           text   NOT NULL,
        bucket        text   NOT NULL,
        input_tokens  bigint NOT NULL,
        output_tokens bigint NOT NULL,
        cost          double precision NOT NULL,
        model_calls   bigint NOT NULL
    )
    """,
]


def _check(scope: str, current: Amounts, amounts: Amounts, limits: dict[str, float]) -> Amounts:
    projected = current.plus(amounts)
    for kind, limit in limits.items():
        if projected.get(kind) > limit:
            raise BudgetExceeded(kind, limit, projected.get(kind), scope)
    return projected


class SQLiteBudgetLedger:
    """A budget ledger in a SQLite file shared by every process that opens it."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._db = SQLiteDB(path, SQLITE_SCHEMA)

    async def reserve(
        self, scope: str, window: str, bucket: str, limits: dict[str, float], amounts: Amounts
    ) -> str:
        rid = uuid.uuid4().hex

        def op(conn: sqlite3.Connection) -> str:
            conn.execute(
                "INSERT OR IGNORE INTO atliq_budget_usage (scope, win, bucket) VALUES (?, ?, ?)", (scope, window, bucket)
            )
            row = conn.execute(
                "SELECT input_tokens, output_tokens, cost, model_calls FROM atliq_budget_usage "
                "WHERE scope = ? AND win = ? AND bucket = ?",
                (scope, window, bucket),
            ).fetchone()
            projected = _check(scope, Amounts(*row), amounts, limits)
            conn.execute(
                "UPDATE atliq_budget_usage SET input_tokens = ?, output_tokens = ?, cost = ?, model_calls = ? "
                "WHERE scope = ? AND win = ? AND bucket = ?",
                (projected.input_tokens, projected.output_tokens, projected.cost, projected.model_calls, scope, window, bucket),
            )
            conn.execute(
                "INSERT INTO atliq_budget_reservations "
                "(id, scope, win, bucket, input_tokens, output_tokens, cost, model_calls) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (rid, scope, window, bucket, amounts.input_tokens, amounts.output_tokens, amounts.cost, amounts.model_calls),
            )
            return rid

        return await self._db.arun(op, write=True)

    def _settle(self, conn: sqlite3.Connection, reservation_id: str, actual: Amounts) -> None:
        row = conn.execute(
            "SELECT scope, win, bucket, input_tokens, output_tokens, cost, model_calls "
            "FROM atliq_budget_reservations WHERE id = ?",
            (reservation_id,),
        ).fetchone()
        if row is None:
            return
        scope, win, bucket = row[0], row[1], row[2]
        delta = actual.minus(Amounts(*row[3:]))
        conn.execute("DELETE FROM atliq_budget_reservations WHERE id = ?", (reservation_id,))
        conn.execute(
            "UPDATE atliq_budget_usage SET input_tokens = input_tokens + ?, output_tokens = output_tokens + ?, "
            "cost = cost + ?, model_calls = model_calls + ? WHERE scope = ? AND win = ? AND bucket = ?",
            (delta.input_tokens, delta.output_tokens, delta.cost, delta.model_calls, scope, win, bucket),
        )

    async def reconcile(self, reservation_id: str, actual: Amounts) -> None:
        await self._db.arun(lambda conn: self._settle(conn, reservation_id, actual), write=True)

    async def release(self, reservation_id: str) -> None:
        await self._db.arun(lambda conn: self._settle(conn, reservation_id, Amounts()), write=True)

    async def used(self, scope: str, window: str, bucket: str) -> Amounts:
        def op(conn: sqlite3.Connection) -> Amounts:
            row = conn.execute(
                "SELECT input_tokens, output_tokens, cost, model_calls FROM atliq_budget_usage "
                "WHERE scope = ? AND win = ? AND bucket = ?",
                (scope, window, bucket),
            ).fetchone()
            return Amounts(*row) if row else Amounts()

        return await self._db.arun(op)

    async def close(self) -> None:
        self._db.close()


class PostgresBudgetLedger:
    """A budget ledger in PostgreSQL (extra ``postgres``). ``reserve`` locks the usage row
    (``SELECT ... FOR UPDATE``) so concurrent reservations are serialised per bucket."""

    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 10) -> None:
        self._pg = PgPool(dsn, PG_SCHEMA, min_size=min_size, max_size=max_size)

    async def ensure_schema(self) -> None:
        """Create ``atliq_budget_usage`` and ``atliq_budget_reservations`` now (idempotent): call it at start-up."""
        await self._pg.ensure_schema()

    async def reserve(
        self, scope: str, window: str, bucket: str, limits: dict[str, float], amounts: Amounts
    ) -> str:
        rid = uuid.uuid4().hex
        async with self._pg.transaction() as conn:
            await conn.execute(
                "INSERT INTO atliq_budget_usage (scope, win, bucket) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                (scope, window, bucket),
            )
            cur = await conn.execute(
                "SELECT input_tokens, output_tokens, cost, model_calls FROM atliq_budget_usage "
                "WHERE scope = %s AND win = %s AND bucket = %s FOR UPDATE",
                (scope, window, bucket),
            )
            row = await cur.fetchone()
            projected = _check(scope, Amounts(int(row[0]), int(row[1]), float(row[2]), int(row[3])), amounts, limits)
            await conn.execute(
                "UPDATE atliq_budget_usage SET input_tokens = %s, output_tokens = %s, cost = %s, model_calls = %s "
                "WHERE scope = %s AND win = %s AND bucket = %s",
                (projected.input_tokens, projected.output_tokens, projected.cost, projected.model_calls, scope, window, bucket),
            )
            await conn.execute(
                "INSERT INTO atliq_budget_reservations "
                "(id, scope, win, bucket, input_tokens, output_tokens, cost, model_calls) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                (rid, scope, window, bucket, amounts.input_tokens, amounts.output_tokens, amounts.cost, amounts.model_calls),
            )
        return rid

    async def _settle(self, reservation_id: str, actual: Amounts) -> None:
        async with self._pg.transaction() as conn:
            cur = await conn.execute(
                "DELETE FROM atliq_budget_reservations WHERE id = %s "
                "RETURNING scope, win, bucket, input_tokens, output_tokens, cost, model_calls",
                (reservation_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return
            delta = actual.minus(Amounts(int(row[3]), int(row[4]), float(row[5]), int(row[6])))
            await conn.execute(
                "UPDATE atliq_budget_usage SET input_tokens = input_tokens + %s, output_tokens = output_tokens + %s, "
                "cost = cost + %s, model_calls = model_calls + %s WHERE scope = %s AND win = %s AND bucket = %s",
                (delta.input_tokens, delta.output_tokens, delta.cost, delta.model_calls, row[0], row[1], row[2]),
            )

    async def reconcile(self, reservation_id: str, actual: Amounts) -> None:
        await self._settle(reservation_id, actual)

    async def release(self, reservation_id: str) -> None:
        await self._settle(reservation_id, Amounts())

    async def used(self, scope: str, window: str, bucket: str) -> Amounts:
        async with self._pg.transaction() as conn:
            cur = await conn.execute(
                "SELECT input_tokens, output_tokens, cost, model_calls FROM atliq_budget_usage "
                "WHERE scope = %s AND win = %s AND bucket = %s",
                (scope, window, bucket),
            )
            row = await cur.fetchone()
        return Amounts(int(row[0]), int(row[1]), float(row[2]), int(row[3])) if row else Amounts()

    async def close(self) -> None:
        await self._pg.close()
