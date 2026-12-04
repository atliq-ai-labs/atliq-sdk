"""``InMemorySessionStore``."""

from __future__ import annotations

import asyncio

from atliq.agents.models.base import Message

__all__ = ["InMemorySessionStore"]


class InMemorySessionStore:
    """Process-local session store. Messages are copied in and out, so callers cannot mutate history."""

    def __init__(self) -> None:
        self._sessions: dict[str, list[Message]] = {}
        self._lock = asyncio.Lock()

    async def load(self, session_id: str) -> list[Message]:
        async with self._lock:
            return [m.model_copy(deep=True) for m in self._sessions.get(session_id, [])]

    async def append(self, session_id: str, messages: list[Message]) -> None:
        async with self._lock:
            self._sessions.setdefault(session_id, []).extend(m.model_copy(deep=True) for m in messages)

    async def replace(self, session_id: str, messages: list[Message]) -> None:
        async with self._lock:
            self._sessions[session_id] = [m.model_copy(deep=True) for m in messages]

    def sessions(self) -> list[str]:
        return sorted(self._sessions)
