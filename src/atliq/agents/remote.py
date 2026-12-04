"""``RemoteAgent``: an agent deployed on AgentBuilder, used like a local one.

``RemoteAgent`` implements :class:`~atliq.agents.protocols.AgentLike`, so code written against a local
``Agent`` or ``Workflow`` works against a deployed agent.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from atliq.agents.approvals.request import ApprovalDecision
from atliq.agents.client import Run
from atliq.agents.context import Principal
from atliq.agents.state import RunState
from atliq.connectors.base import run_sync

if TYPE_CHECKING:
    from atliq.agents.client import ApprovalRecord, Client

__all__ = ["RemoteAgent", "RunHandle"]

_SUPPORTED = {"principal", "wait", "conversation_id", "session", "metadata", "idempotency_key", "stream"}


class RunHandle:
    """A run started on the platform. Attribute access reads the latest known :class:`Run` record
    (``handle.status``, ``handle.output``); ``await handle.result()`` polls until it finishes."""

    def __init__(self, agent: RemoteAgent, run: Run) -> None:
        self._agent = agent
        self.run = run

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or name == "run":
            raise AttributeError(name)
        return getattr(self.run, name)

    @property
    def id(self) -> str:
        return self.run.id

    async def refresh(self) -> Run:
        self.run = await self._agent.client.runs.get(self.run.id)
        return self.run

    async def result(self, timeout: float = 300.0, poll_interval: float = 1.0) -> Run:
        """The finished run. Returns at once when the run is already finished (for example after
        ``wait=`` on ``run``); otherwise polls. A run that is ``waiting_approval`` is returned as well:
        it will not progress until someone decides. Raises ``RunTimeout``."""
        if self.run.terminal or self.run.awaiting_approval:
            return self.run
        self.run = await self._agent.client.runs.wait(self.run.id, timeout, poll_interval)
        return self.run

    async def cancel(self) -> Run:
        self.run = await self._agent.client.runs.cancel(self.run.id)
        return self.run

    async def approvals(self, status: str | None = "pending") -> list[ApprovalRecord]:
        page = await self._agent.client.approvals.list(status=status, run_id=self.run.id)
        return page.items

    def events(self) -> AsyncIterator[Any]:
        return self._agent.client.runs.events(self.run.id)

    def __repr__(self) -> str:
        return f"RunHandle(id={self.run.id!r}, status={self.run.status!r})"



class RemoteAgent:
    """``client.agent("refund-helper")``::

        run = await remote.run({"order_id": "O-1042"}, principal=Principal("u7", roles=["care"]), wait=20)
        run.status, run.output          # the server waited up to 20 s
        handle = await remote.run({...})  # no wait: poll with `await handle.result()`
    """

    def __init__(self, client: Client, agent_id: str) -> None:
        self.client = client
        self.agent_id = agent_id
        self.name = agent_id

    async def run(
        self,
        input: Any,
        *,
        principal: Principal | Mapping[str, Any] | None = None,
        wait: float | None = None,
        conversation_id: str | None = None,
        session: str | None = None,
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        stream: Callable[[Any], Any] | None = None,
        **unsupported: Any,
    ) -> RunHandle:
        """Start a run (``runs.create``). With ``wait`` the server holds the response up to that many seconds.
        ``session`` is the local-agent name for ``conversation_id``. ``stream`` receives the run's events while
        this call waits for the run to finish. Arguments that cannot cross the wire (``deps``, ``budget``,
        ``run_id``) raise ``TypeError``."""
        if unsupported:
            raise TypeError(
                f"unsupported argument(s) for a remote agent: {', '.join(sorted(unsupported))} "
                f"(supported: {', '.join(sorted(_SUPPORTED))})"
            )
        run = await self.client.runs.create(
            self.agent_id,
            input,
            conversation_id=conversation_id or session,
            metadata=metadata,
            principal=principal,
            wait=wait,
            idempotency_key=idempotency_key,
        )
        handle = RunHandle(self, run)
        if stream is not None:
            import inspect

            async for event in self.client.runs.events(run.id):
                out = stream(event)
                if inspect.isawaitable(out):
                    await out
            await handle.refresh()
        return handle

    def run_sync(self, input: Any, **kwargs: Any) -> RunHandle:
        return run_sync(self.run(input, **kwargs))

    async def run_stream(self, input: Any, **kwargs: Any) -> AsyncIterator[Any]:
        """Start a run and yield its events (``Event`` objects, or ``RawEvent`` for unknown types)."""
        kwargs.pop("wait", None)
        handle = await self.run(input, **kwargs)
        async for event in self.client.runs.events(handle.id):
            yield event

    async def resume(
        self,
        state_or_run_id: str | Run | RunHandle | RunState,
        decisions: Sequence[ApprovalDecision] = (),
        *,
        wait: float | None = None,
        **kwargs: Any,
    ) -> RunHandle:
        """Submit approval ``decisions`` through ``approvals.decide`` and return the run. The platform keeps
        the run state, so only the run id is needed (a ``RunState`` or run record is accepted too). Decisions are
        made as the client's API key: the platform takes the approver's identity and roles from the key, so the
        ``approver`` of a decision is not sent."""
        if kwargs:
            raise TypeError(f"unsupported argument(s) for a remote agent: {', '.join(sorted(kwargs))}")
        if isinstance(state_or_run_id, str):
            run_id = state_or_run_id
        elif isinstance(state_or_run_id, RunHandle):
            run_id = state_or_run_id.id
        else:
            run_id = state_or_run_id.run_id if isinstance(state_or_run_id, RunState) else state_or_run_id.id
        for d in decisions:
            # the platform decides as the calling key (its name and roles); `d.approver` is not sent
            await self.client.approvals.decide(d.approval_id, d.decision, comment=d.comment, edits=d.edits)
        handle = RunHandle(self, await self.client.runs.get(run_id))
        if wait:
            handle.run = await self.client.runs.wait(run_id, timeout=wait)
        return handle

    def resume_sync(
        self, state_or_run_id: str | Run | RunHandle | RunState, decisions: Sequence[ApprovalDecision] = (), **kwargs: Any
    ) -> RunHandle:
        return run_sync(self.resume(state_or_run_id, decisions, **kwargs))

    def __repr__(self) -> str:
        return f"RemoteAgent(agent_id={self.agent_id!r}, base_url={self.client.base_url!r})"

