"""``PostgresCheckpointer``: run states in PostgreSQL (extra ``postgres``)."""

from __future__ import annotations

from atliq.agents._postgres import PgPool, jsonb
from atliq.agents.state import RunState

__all__ = ["PostgresCheckpointer"]

SCHEMA = [
    """
    CREATE TABLE IF NOT EXISTS atliq_checkpoints (
        run_id     text PRIMARY KEY,
        status     text  NOT NULL,
        state      jsonb NOT NULL,
        updated_at timestamptz NOT NULL DEFAULT now()
    )
    """
]


class PostgresCheckpointer:
    """One ``jsonb`` row per run, upserted on every save. Call ``await checkpointer.close()`` when done."""

    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 5) -> None:
        self._pg = PgPool(dsn, SCHEMA, min_size=min_size, max_size=max_size)

    async def ensure_schema(self) -> None:
        """Create ``atliq_checkpoints`` now (idempotent): call it at start-up."""
        await self._pg.ensure_schema()

    async def save(self, state: RunState) -> None:
        async with self._pg.transaction() as conn:
            await conn.execute(
                "INSERT INTO atliq_checkpoints (run_id, status, state, updated_at) VALUES (%s, %s, %s, now()) "
                "ON CONFLICT (run_id) DO UPDATE SET status = EXCLUDED.status, state = EXCLUDED.state, "
                "updated_at = now()",
                (state.run_id, state.status, jsonb(state.model_dump(mode="json"))),
            )

    async def load(self, run_id: str) -> RunState | None:
        async with self._pg.transaction() as conn:
            cur = await conn.execute("SELECT state FROM atliq_checkpoints WHERE run_id = %s", (run_id,))
            row = await cur.fetchone()
        return RunState.model_validate(row[0]) if row else None

    async def delete(self, run_id: str) -> None:
        async with self._pg.transaction() as conn:
            await conn.execute("DELETE FROM atliq_checkpoints WHERE run_id = %s", (run_id,))

    async def close(self) -> None:
        await self._pg.close()
