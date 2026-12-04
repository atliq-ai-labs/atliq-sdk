"""``Checkpointer``: persists :class:`RunState` so a run can be resumed, even in another process."""

from __future__ import annotations

import asyncio
from typing import Protocol, runtime_checkable

from atliq.agents.state import RunState

__all__ = ["Checkpointer", "InMemoryCheckpointer"]


@runtime_checkable
class Checkpointer(Protocol):
    """Written after every model turn and every completed tool call."""

    async def save(self, state: RunState) -> None: ...

    async def load(self, run_id: str) -> RunState | None: ...


class InMemoryCheckpointer:
    """Process-local checkpointer. States are stored as JSON, so a load returns an independent copy."""

    def __init__(self) -> None:
        self._states: dict[str, str] = {}
        self._lock = asyncio.Lock()
        self.saves = 0

    async def save(self, state: RunState) -> None:
        async with self._lock:
            self._states[state.run_id] = state.to_json()
            self.saves += 1

    async def load(self, run_id: str) -> RunState | None:
        async with self._lock:
            raw = self._states.get(run_id)
        return RunState.from_json(raw) if raw is not None else None
