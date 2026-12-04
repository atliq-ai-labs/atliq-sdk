"""A small SQLite runner shared by the SQLite session store, checkpointer and budget ledger.

Each call opens its own connection (WAL mode, a busy timeout) and runs in a worker thread, so the event loop
never blocks and several processes can share one database file. ``":memory:"`` keeps one shared connection.
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

__all__ = ["SQLiteDB"]

T = TypeVar("T")


class SQLiteDB:
    def __init__(self, path: str | os.PathLike[str], schema: str) -> None:
        self.path = str(path)
        self._schema = schema
        self._memory = self.path == ":memory:"
        self._lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._shared: sqlite3.Connection | None = None
        self._ready = False
        if not self._memory:
            Path(self.path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        if self._memory:
            if self._shared is None:
                self._shared = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
            return self._shared
        conn = sqlite3.connect(self.path, timeout=30.0, isolation_level=None, check_same_thread=False)
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    @staticmethod
    def _retry_locked(fn: Callable[[], T], attempts: int = 400, delay: float = 0.025) -> T:
        """Retry while another connection holds the lock: ``PRAGMA journal_mode`` and DDL do not honour
        the busy timeout when several processes or threads initialise one file at the same time."""
        for attempt in range(attempts):
            try:
                return fn()
            except sqlite3.OperationalError as exc:
                if ("locked" not in str(exc) and "busy" not in str(exc)) or attempt == attempts - 1:
                    raise
                time.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _init(self, conn: sqlite3.Connection) -> None:
        if self._ready:
            return
        with self._init_lock:
            if self._ready:
                return
            if not self._memory:
                self._retry_locked(lambda: conn.execute("PRAGMA journal_mode = WAL"))
            self._retry_locked(lambda: conn.executescript(self._schema))
            self._ready = True

    def run(self, fn: Callable[[sqlite3.Connection], T], *, write: bool = False) -> T:
        """Run ``fn(conn)`` in one transaction (``BEGIN IMMEDIATE`` for writes) and commit it."""
        with self._lock if self._memory else _NoLock():
            conn = self._connect()
            try:
                self._init(conn)
                conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                try:
                    result = fn(conn)
                except BaseException:
                    conn.execute("ROLLBACK")
                    raise
                conn.execute("COMMIT")
                return result
            finally:
                if not self._memory:
                    conn.close()

    async def arun(self, fn: Callable[[sqlite3.Connection], T], *, write: bool = False) -> T:
        return await asyncio.to_thread(self.run, fn, write=write)

    def close(self) -> None:
        if self._shared is not None:
            self._shared.close()
            self._shared = None
            self._ready = False


class _NoLock:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None
