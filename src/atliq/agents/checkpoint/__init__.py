"""Checkpointers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from atliq.agents.checkpoint.base import Checkpointer, InMemoryCheckpointer
from atliq.agents.checkpoint.file import FileCheckpointer

if TYPE_CHECKING:  # pragma: no cover
    from atliq.agents.checkpoint.postgres import PostgresCheckpointer
    from atliq.agents.checkpoint.sqlite import SQLiteCheckpointer

__all__ = [
    "Checkpointer",
    "FileCheckpointer",
    "InMemoryCheckpointer",
    "PostgresCheckpointer",
    "SQLiteCheckpointer",
]


def __getattr__(name: str) -> Any:
    if name == "SQLiteCheckpointer":
        from atliq.agents.checkpoint.sqlite import SQLiteCheckpointer

        return SQLiteCheckpointer
    if name == "PostgresCheckpointer":
        from atliq.agents.checkpoint.postgres import PostgresCheckpointer

        return PostgresCheckpointer
    raise AttributeError(name)
