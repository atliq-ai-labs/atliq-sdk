"""``SQLiteCheckpointer``: run states in a SQLite file."""

from __future__ import annotations

import os
import sqlite3

from atliq.agents._sqlite import SQLiteDB
from atliq.agents.state import RunState

__all__ = ["SQLiteCheckpointer"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS atliq_checkpoints (
    run_id     TEXT PRIMARY KEY,
    status     TEXT NOT NULL,
    state      TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class SQLiteCheckpointer:
    """One row per run (``RunState`` as JSON), upserted on every save. A run can be resumed from another
    process that opens the same file."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._db = SQLiteDB(path, SCHEMA)

    async def save(self, state: RunState) -> None:
        raw = state.to_json()
        row = (state.run_id, state.status, raw, state.updated_at.isoformat())

        def op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "INSERT INTO atliq_checkpoints (run_id, status, state, updated_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET status = excluded.status, state = excluded.state, "
                "updated_at = excluded.updated_at",
                row,
            )

        await self._db.arun(op, write=True)

    async def load(self, run_id: str) -> RunState | None:
        def op(conn: sqlite3.Connection) -> str | None:
            r = conn.execute("SELECT state FROM atliq_checkpoints WHERE run_id = ?", (run_id,)).fetchone()
            return None if r is None else str(r[0])

        raw = await self._db.arun(op)
        return RunState.from_json(raw) if raw is not None else None

    async def delete(self, run_id: str) -> None:
        def op(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM atliq_checkpoints WHERE run_id = ?", (run_id,))

        await self._db.arun(op, write=True)

    async def close(self) -> None:
        self._db.close()
