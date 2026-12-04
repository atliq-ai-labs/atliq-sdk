"""A lazily created psycopg3 connection pool shared by the Postgres stores.

Nothing here imports psycopg at import time, so ``import atliq`` works without the ``postgres`` extra.
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

__all__ = ["PgPool", "jsonb", "require_psycopg"]

WINDOWS_LOOP_HINT = (
    "psycopg's async mode cannot run on the Windows ProactorEventLoop (the default there). Run your program with "
    "asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop) or set "
    "asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy()) before starting the loop."
)

INSTALL_HINT = "PostgreSQL support needs psycopg: install it with  pip install 'atliq-sdk[postgres]'"


def require_psycopg() -> Any:
    try:
        import psycopg
        import psycopg_pool  # noqa: F401
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc
    return psycopg


def jsonb(value: Any) -> Any:
    """Wrap a JSON-serializable value for a ``jsonb`` parameter."""
    require_psycopg()
    from psycopg.types.json import Jsonb

    return Jsonb(value)


class PgPool:
    """An ``AsyncConnectionPool`` opened on first use, with the schema created idempotently."""

    def __init__(self, dsn: str, schema_statements: list[str], *, min_size: int = 1, max_size: int = 5) -> None:
        self.dsn = dsn
        self._schema = schema_statements
        self._min = min_size
        self._max = max_size
        self._pool: Any = None
        self._lock: asyncio.Lock | None = None

    def __repr__(self) -> str:  # the DSN may hold a password
        return f"{type(self).__name__}(...)"

    async def ensure_schema(self) -> None:
        """Open the pool and create the tables now (idempotent), instead of on first use."""
        await self._ensure()

    async def _ensure(self) -> Any:
        if self._pool is not None:
            return self._pool
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            if self._pool is None:
                require_psycopg()
                if sys.platform == "win32" and type(asyncio.get_running_loop()).__name__ == "ProactorEventLoop":
                    raise RuntimeError(WINDOWS_LOOP_HINT)
                from psycopg_pool import AsyncConnectionPool

                pool = AsyncConnectionPool(self.dsn, min_size=self._min, max_size=self._max, open=False)
                await pool.open(wait=True)
                try:
                    async with pool.connection() as conn, conn.transaction():
                        # serialise concurrent first use from several processes
                        await conn.execute("SELECT pg_advisory_xact_lock(727274)")
                        for statement in self._schema:
                            await conn.execute(statement)
                except BaseException:
                    await pool.close()
                    raise
                self._pool = pool
        return self._pool

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Any]:
        """A connection inside a transaction (committed on success, rolled back on error)."""
        pool = await self._ensure()
        async with pool.connection() as conn, conn.transaction():
            yield conn

    async def close(self) -> None:
        if self._pool is not None:
            pool, self._pool = self._pool, None
            await pool.close()
