"""``SessionStore``: conversation memory across runs."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from atliq.agents.models.base import Message

__all__ = ["SessionStore"]


@runtime_checkable
class SessionStore(Protocol):
    """Stores the messages of a conversation. A run with ``session="s1"`` loads the history and appends
    the new messages."""

    async def load(self, session_id: str) -> list[Message]: ...

    async def append(self, session_id: str, messages: list[Message]) -> None: ...

    async def replace(self, session_id: str, messages: list[Message]) -> None: ...
