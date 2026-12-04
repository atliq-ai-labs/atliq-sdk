"""``RemoteAgent`` implements AgentLike over the client."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx

from atliq.agents import Principal
from atliq.agents.approvals import ApprovalDecision
from atliq.agents.client import Client, RawEvent
from atliq.agents.events import Event, RunFinished, TextDelta
from atliq.agents.protocols import AgentLike
from atliq.agents.remote import RemoteAgent, RunHandle
from atliq.agents.state import RunState
from atliq.errors import RunTimeout
from atliq.testing import FakeClock

BASE = "http://ab.test"
RUNNING = {"id": "r1", "agent_id": "refund-helper", "status": "running"}
DONE = {"id": "r1", "agent_id": "refund-helper", "status": "succeeded", "output": {"status": "refunded"}}


@pytest.fixture
def mock() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        yield router


@pytest.fixture
def remote(clock: FakeClock) -> RemoteAgent:
    return Client(BASE, "key", clock=clock).agent("refund-helper")


def sent(route: respx.Route) -> Any:
    return json.loads(route.calls.last.request.content)


def test_remote_agent_is_agent_like(remote: RemoteAgent) -> None:
    assert isinstance(remote, AgentLike)
    assert remote.name == "refund-helper" and remote.agent_id == "refund-helper"
    assert "key" not in repr(remote)


async def test_run_with_wait_returns_the_finished_run_without_polling(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    create = mock.post("/v1/agents/refund-helper/runs").respond(201, json=DONE)
    get = mock.get("/v1/runs/r1").respond(json=DONE)
    run = await remote.run({"order_id": "O-1042"}, principal=Principal("u7", roles=["care"]), wait=20)
    assert isinstance(run, RunHandle)
    assert run.status == "succeeded" and run.output == {"status": "refunded"} and run.id == "r1"
    assert sent(create)["principal"] == {"id": "u7", "roles": ["care"], "claims": {}}
    assert sent(create)["wait"] == 20
    assert (await run.result()).output == {"status": "refunded"}
    assert not get.called


async def test_run_without_wait_returns_a_handle_that_polls(mock: respx.MockRouter, remote: RemoteAgent, clock: FakeClock) -> None:
    create = mock.post("/v1/agents/refund-helper/runs").respond(201, json=RUNNING)
    get = mock.get("/v1/runs/r1").mock(side_effect=[httpx.Response(200, json=RUNNING), httpx.Response(200, json=DONE)])
    handle = await remote.run("refund order O-1")
    assert handle.status == "running"
    assert "wait" not in sent(create)
    finished = await handle.result(timeout=30, poll_interval=3)
    assert finished.status == "succeeded" and handle.status == "succeeded"
    assert get.call_count == 2 and clock.slept == [3]


async def test_result_times_out(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    mock.post("/v1/agents/refund-helper/runs").respond(201, json=RUNNING)
    mock.get("/v1/runs/r1").respond(json=RUNNING)
    handle = await remote.run("go")
    with pytest.raises(RunTimeout):
        await handle.result(timeout=2, poll_interval=1)


async def test_session_is_the_conversation_and_idempotency_key_is_forwarded(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    create = mock.post("/v1/agents/refund-helper/runs").respond(201, json=DONE)
    await remote.run("hi", session="conv-1", metadata={"a": 1}, idempotency_key="k-1")
    assert sent(create) == {"input": "hi", "conversation_id": "conv-1", "metadata": {"a": 1}}
    assert create.calls.last.request.headers["idempotency-key"] == "k-1"


async def test_arguments_that_cannot_cross_the_wire_are_rejected(remote: RemoteAgent) -> None:
    with pytest.raises(TypeError, match="deps"):
        await remote.run("hi", deps=object())
    with pytest.raises(TypeError, match="budget"):
        await remote.run("hi", budget=None)


async def test_handle_cancel_and_approvals(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    mock.post("/v1/agents/refund-helper/runs").respond(201, json=RUNNING)
    handle = await remote.run("go")
    listing = mock.get("/v1/approvals").respond(json={"data": [{"id": "apr_1", "status": "pending", "run_id": "r1"}, {"id": "apr_9", "status": "pending", "run_id": "r2"}]})
    pending = await handle.approvals()
    assert [a.id for a in pending] == ["apr_1"] and dict(listing.calls.last.request.url.params)["run_id"] == "r1"
    mock.post("/v1/runs/r1/cancel").respond(json={**RUNNING, "status": "cancelled"})
    assert (await handle.cancel()).status == "cancelled" and handle.status == "cancelled"


async def test_resume_submits_decisions_through_approvals(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    decide1 = mock.post("/v1/approvals/apr_1/decision").respond(json={"id": "apr_1", "status": "approved"})
    decide2 = mock.post("/v1/approvals/apr_2/decision").respond(json={"id": "apr_2", "status": "approved"})
    mock.get("/v1/runs/r1").respond(json=DONE)
    handle = await remote.resume(
        "r1",
        [
            ApprovalDecision(approval_id="apr_1", decision="approve", approver=Principal("u9", roles=["finance_lead"]), comment="ok"),
            ApprovalDecision(approval_id="apr_2", decision="edit", approver=Principal("u10"), edits={"amount": 4000}),
        ],
    )
    assert handle.status == "succeeded"
    # the platform decides as the calling key: the decision's approver is not sent
    assert sent(decide1) == {"decision": "approve", "comment": "ok"}
    assert sent(decide2)["edits"] == {"amount": 4000} and sent(decide2)["decision"] == "edit"


async def test_resume_accepts_a_run_state_or_handle(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    mock.get("/v1/runs/run_abc").respond(json={**DONE, "id": "run_abc"})
    state = RunState(run_id="run_abc", agent_name="refund-helper")
    assert (await remote.resume(state)).id == "run_abc"
    assert (await remote.resume(await remote.resume("run_abc"))).id == "run_abc"


async def test_resume_waits_when_asked(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    mock.post("/v1/approvals/apr_1/decision").respond(json={"id": "apr_1", "status": "approved"})
    mock.get("/v1/runs/r1").mock(side_effect=[httpx.Response(200, json=RUNNING), httpx.Response(200, json=RUNNING), httpx.Response(200, json=DONE)])
    handle = await remote.resume("r1", [ApprovalDecision(approval_id="apr_1", decision="approve", approver=Principal("u9"))], wait=60)
    assert handle.status == "succeeded"


SSE = (
    'event: text_delta\ndata: {"type":"text_delta","run_id":"r1","seq":1,"time":"2026-01-01T00:00:00Z","text":"hello"}\n\n'
    'event: mystery\ndata: {"x": 1}\n\n'
    'event: run_finished\ndata: {"type":"run_finished","run_id":"r1","seq":2,"time":"2026-01-01T00:00:01Z","status":"succeeded"}\n\n'
)


async def test_run_stream_yields_events(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    mock.post("/v1/agents/refund-helper/runs").respond(201, json=RUNNING)
    mock.get("/v1/runs/r1/events").respond(headers={"content-type": "text/event-stream"}, content=SSE.encode())
    events = [e async for e in remote.run_stream("go", wait=5)]  # wait is ignored: streaming is the wait
    assert [type(e) for e in events] == [TextDelta, RawEvent, RunFinished]
    assert isinstance(events[0], Event)


async def test_stream_handler_receives_events_and_the_handle_is_refreshed(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    mock.post("/v1/agents/refund-helper/runs").respond(201, json=RUNNING)
    mock.get("/v1/runs/r1/events").respond(headers={"content-type": "text/event-stream"}, content=SSE.encode())
    mock.get("/v1/runs/r1").respond(json=DONE)
    seen: list[Any] = []

    async def handler(event: Any) -> None:
        seen.append(event)

    handle = await remote.run("go", stream=handler)
    assert len(seen) == 3 and handle.status == "succeeded"


def test_run_sync(mock: respx.MockRouter, remote: RemoteAgent) -> None:
    mock.post("/v1/agents/refund-helper/runs").respond(201, json=DONE)
    handle = remote.run_sync("hi", wait=5)
    assert handle.status == "succeeded"
