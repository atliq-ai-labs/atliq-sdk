"""``PostgresSessionStore``: conversation memory in PostgreSQL (extra ``postgres``)."""

from __future__ import annotations

from atliq.agents._postgres import PgPool, jsonb
from atliq.agents.models.base import Message

__all__ = ["PostgresSessionStore"]

SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS atliq_session_messages (
        session_id text    NOT NULL,
        seq        integer NOT NULL,
        message    jsonb   NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (session_id, seq)
    )
    """
]


class PostgresSessionStore:
    """Messages as ``jsonb`` rows ``(session_id, seq)``. Tables are created on first use; appends to one
    session are serialised with an advisory lock so concurrent writers never collide on ``seq``.

    Call ``await store.close()`` when done to close the connection pool.
    """

    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 5) -> None:
        self._pg = PgPool(dsn, SCHEMA, min_size=min_size, max_size=max_size)

    async def ensure_schema(self) -> None:
        """Create the session tables now (idempotent): call it at start-up."""
        await self._pg.ensure_schema()

    async def load(self, session_id: str) -> list[Message]:
        async with self._pg.transaction() as conn:
            cur = await conn.execute(
                "SELECT message FROM atliq_session_messages WHERE session_id = %s ORDER BY seq", (session_id,)
            )
            rows = await cur.fetchall()
        return [Message.model_validate(r[0]) for r in rows]

    async def append(self, session_id: str, messages: list[Message]) -> None:
        if not messages:
            return
        async with self._pg.transaction() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (session_id,))
            cur = await conn.execute(
                "SELECT COALESCE(MAX(seq), -1) + 1 FROM atliq_session_messages WHERE session_id = %s", (session_id,)
            )
            row = await cur.fetchone()
            nxt = int(row[0]) if row else 0
            for i, m in enumerate(messages):
                await conn.execute(
                    "INSERT INTO atliq_session_messages (session_id, seq, message) VALUES (%s, %s, %s)",
                    (session_id, nxt + i, jsonb(m.model_dump(mode="json"))),
                )

    async def replace(self, session_id: str, messages: list[Message]) -> None:
        async with self._pg.transaction() as conn:
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (session_id,))
            await conn.execute("DELETE FROM atliq_session_messages WHERE session_id = %s", (session_id,))
            for i, m in enumerate(messages):
                await conn.execute(
                    "INSERT INTO atliq_session_messages (session_id, seq, message) VALUES (%s, %s, %s)",
                    (session_id, i, jsonb(m.model_dump(mode="json"))),
                )

    async def close(self) -> None:
        await self._pg.close()
