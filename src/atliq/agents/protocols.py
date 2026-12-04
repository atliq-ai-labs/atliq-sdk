"""``AgentLike``: the shared protocol of ``Agent``, ``Workflow`` and ``RemoteAgent``."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, Protocol, runtime_checkable

from atliq.agents.approvals.request import ApprovalDecision
from atliq.agents.events import Event

__all__ = ["AgentLike"]


@runtime_checkable
class AgentLike(Protocol):
    """Code that accepts an ``AgentLike`` works against a local agent, a workflow or an agent deployed on
    AgentBuilder."""

    name: str

    async def run(self, input: Any, **kwargs: Any) -> Any: ...

    def run_sync(self, input: Any, **kwargs: Any) -> Any: ...

    def run_stream(self, input: Any, **kwargs: Any) -> AsyncIterator[Event]: ...

    async def resume(self, state_or_run_id: Any, decisions: Sequence[ApprovalDecision] = (), **kwargs: Any) -> Any: ...
