"""Session stores."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from atliq.agents.sessions.base import SessionStore
from atliq.agents.sessions.compaction import Compaction
from atliq.agents.sessions.memory import InMemorySessionStore

if TYPE_CHECKING:  # pragma: no cover
    from atliq.agents.sessions.postgres import PostgresSessionStore
    from atliq.agents.sessions.sqlite import SQLiteSessionStore

__all__ = [
    "Compaction",
    "InMemorySessionStore",
    "PostgresSessionStore",
    "SQLiteSessionStore",
    "SessionStore",
]


def __getattr__(name: str) -> Any:
    if name == "SQLiteSessionStore":
        from atliq.agents.sessions.sqlite import SQLiteSessionStore

        return SQLiteSessionStore
    if name == "PostgresSessionStore":
        from atliq.agents.sessions.postgres import PostgresSessionStore

        return PostgresSessionStore
    raise AttributeError(name)
