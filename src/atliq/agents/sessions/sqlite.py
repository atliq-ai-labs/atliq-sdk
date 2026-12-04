"""``SQLiteSessionStore``: conversation memory in a SQLite file."""

from __future__ import annotations

import os
import sqlite3

from atliq.agents._sqlite import SQLiteDB
from atliq.agents.models.base import Message

__all__ = ["SQLiteSessionStore"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS atliq_session_messages (
    session_id TEXT    NOT NULL,
    seq        INTEGER NOT NULL,
    message    TEXT    NOT NULL,
    PRIMARY KEY (session_id, seq)
);
"""


class SQLiteSessionStore:
    """Stores messages as JSON rows ``(session_id, seq)``. The file and tables are created on first use;
    several processes can share the file."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self._db = SQLiteDB(path, SCHEMA)

    async def load(self, session_id: str) -> list[Message]:
        def op(conn: sqlite3.Connection) -> list[str]:
            rows = conn.execute(
                "SELECT message FROM atliq_session_messages WHERE session_id = ? ORDER BY seq", (session_id,)
            ).fetchall()
            return [r[0] for r in rows]

        return [Message.model_validate_json(raw) for raw in await self._db.arun(op)]

    async def append(self, session_id: str, messages: list[Message]) -> None:
        if not messages:
            return
        payload = [m.model_dump_json() for m in messages]

        def op(conn: sqlite3.Connection) -> None:
            (nxt,) = conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 FROM atliq_session_messages WHERE session_id = ?", (session_id,)
            ).fetchone()
            conn.executemany(
                "INSERT INTO atliq_session_messages (session_id, seq, message) VALUES (?, ?, ?)",
                [(session_id, nxt + i, raw) for i, raw in enumerate(payload)],
            )

        await self._db.arun(op, write=True)

    async def replace(self, session_id: str, messages: list[Message]) -> None:
        payload = [m.model_dump_json() for m in messages]

        def op(conn: sqlite3.Connection) -> None:
            conn.execute("DELETE FROM atliq_session_messages WHERE session_id = ?", (session_id,))
            conn.executemany(
                "INSERT INTO atliq_session_messages (session_id, seq, message) VALUES (?, ?, ?)",
                [(session_id, i, raw) for i, raw in enumerate(payload)],
            )

        await self._db.arun(op, write=True)

    async def close(self) -> None:
        self._db.close()
