"""``atliq.agents.Client``: request shapes and response parsing against the AgentBuilder API, errors, pagination and SSE."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from atliq.agents import Principal, RetryPolicy
from atliq.agents.client import Client, Deployment, RawEvent
from atliq.agents.events import RunFinished, RunStarted, TextDelta
from atliq.errors import (
    APIError,
    AuthError,
    ConflictError,
    ConnectionFailed,
    ForbiddenError,
    JobFailed,
    NotFoundError,
    RateLimitError,
    RunTimeout,
    ServerError,
    Timeout,
    ValidationError,
)
from atliq.testing import FakeClock

BASE = "http://ab.test"
FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "runner_project"


@pytest.fixture
def mock() -> Iterator[respx.MockRouter]:
    with respx.mock(base_url=BASE, assert_all_called=False) as router:
        yield router


@pytest.fixture
def client(clock: FakeClock) -> Client:
    return Client(BASE, "key-123", clock=clock)


def body(route: respx.Route) -> Any:
    return json.loads(route.calls.last.request.content)


def params(route: respx.Route) -> dict[str, str]:
    return dict(route.calls.last.request.url.params)


RUN = {"id": "r1", "agent_id": "refund-helper", "status": "succeeded", "output": {"ok": True}, "cost": 0.01}


# --------------------------------------------------------------------------- service


async def test_health_version_and_auth_header(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/health").respond(json={"status": "ok"})
    mock.get("/v1/version").respond(json={"version": "2.0.0"})
    assert await client.health() == {"status": "ok"}
    assert await client.version() == {"version": "2.0.0"}
    assert mock.calls.last.request.headers["authorization"] == "Bearer key-123"
    assert "key-123" not in repr(client)


# --------------------------------------------------------------------------- agents


async def test_agents_crud(mock: respx.MockRouter, client: Client) -> None:
    definition = {"apiVersion": "atliq.agentbuilder/v1", "kind": "Agent", "metadata": {"id": "refund-helper"}}
    create = mock.post("/v1/agents").respond(201, json={"id": "refund-helper", "live_version": 1, "source": "spec", "name": "Refund helper"})
    rec = await client.agents.create(definition)
    assert rec.id == "refund-helper" and rec.live_version == 1 and rec.version == 1 and rec.source == "spec"
    assert body(create) == definition

    listing = mock.get("/v1/agents").respond(json={"data": [{"id": "a"}, {"id": "b"}], "next_cursor": "c2"})
    page = await client.agents.list(limit=2, cursor="c1")
    assert [a.id for a in page.items] == ["a", "b"] and page.next_cursor == "c2"
    assert params(listing) == {"limit": "2", "cursor": "c1"}

    mock.get("/v1/agents/refund-helper").respond(json={"id": "refund-helper", "definition": definition, "extra_field": 1})
    got = await client.agents.get("refund-helper")
    assert got.definition == definition
    assert got.model_extra == {"extra_field": 1}  # unknown fields survive

    put = mock.put("/v1/agents/refund-helper").respond(json={"id": "refund-helper", "live_version": 2})
    assert (await client.agents.replace("refund-helper", definition, note="tighter limit")).version == 2
    assert body(put) == definition and params(put) == {"note": "tighter limit"}  # the body IS the document

    mock.delete("/v1/agents/refund-helper").respond(204)
    assert await client.agents.delete("refund-helper") is None

    mock.get("/v1/agents/refund-helper/versions").respond(json={"data": [{"version": 1, "note": "first"}, {"version": 2}], "next_cursor": None})
    assert [v.version for v in await client.agents.versions("refund-helper")] == [1, 2]
    mock.get("/v1/agents/refund-helper/versions/1").respond(json={"version": 1, "definition": definition})
    assert (await client.agents.get_version("refund-helper", 1)).definition == definition
    rb = mock.post("/v1/agents/refund-helper/rollback").respond(json={"id": "refund-helper", "live_version": 3})
    assert (await client.agents.rollback("refund-helper", 1)).version == 3 and body(rb) == {"version": 1}

    val = mock.post("/v1/agents/validate").respond(json={"errors": [{"path": "spec.model", "message": "unknown"}], "warnings": []})
    report = await client.agents.validate(definition)
    assert report["errors"][0]["path"] == "spec.model" and body(val) == definition


async def test_agents_export_downloads_and_unpacks(mock: respx.MockRouter, client: Client, tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("atliq.toml", "[project]\n")
        zf.writestr("src/x/agent.py", "agent = None\n")
    route = mock.post("/v1/agents/refund-helper/export").respond(content=buf.getvalue(), headers={"content-type": "application/zip"})
    data = await client.agents.export("refund-helper")
    assert data == buf.getvalue() and route.called and params(route) == {}
    await client.agents.export("refund-helper", version=3, include_run_samples=True)
    assert params(route) == {"version": "3", "include_run_samples": "true"}
    await client.agents.export("refund-helper", dest=tmp_path / "out")
    assert (tmp_path / "out" / "src" / "x" / "agent.py").read_text() == "agent = None\n"


async def test_agents_create_from_yaml_text(mock: respx.MockRouter, client: Client) -> None:
    route = mock.post("/v1/agents").respond(201, json={"id": "a", "live_version": 1})
    await client.agents.create("apiVersion: atliq.agentbuilder/v1\nkind: Agent\n")
    request = route.calls.last.request
    assert request.headers["content-type"] == "application/yaml" and request.content.startswith(b"apiVersion")


async def test_ids_are_url_quoted(mock: respx.MockRouter, client: Client) -> None:
    route = mock.get(url__regex=r"/v1/agents/.*").respond(json={"id": "a b/c"})
    await client.agents.get("a b/c")
    assert route.calls.last.request.url.raw_path == b"/v1/agents/a%20b%2Fc"


# --------------------------------------------------------------------------- runs


async def test_runs_create_posts_to_the_agent_with_principal_wait_and_idempotency_key(mock: respx.MockRouter, client: Client) -> None:
    route = mock.post("/v1/agents/refund-helper/runs").respond(202, json={**RUN, "status": "running"})
    run = await client.runs.create(
        "refund-helper",
        {"order_id": "O-1042"},
        conversation_id="c1",
        metadata={"channel": "web"},
        principal=Principal("u7", roles=["care"], claims={"tenant": "meridian"}),
        wait=20,
        idempotency_key="idem-1",
    )
    assert run.id == "r1" and run.status == "running" and not run.terminal
    assert body(route) == {
        "input": {"order_id": "O-1042"},
        "conversation_id": "c1",
        "metadata": {"channel": "web"},
        "principal": {"id": "u7", "roles": ["care"], "claims": {"tenant": "meridian"}},
        "wait": 20,
    }
    assert params(route) == {}
    assert route.calls.last.request.headers["idempotency-key"] == "idem-1"


async def test_runs_create_minimal_body(mock: respx.MockRouter, client: Client) -> None:
    route = mock.post("/v1/agents/a/runs").respond(json=RUN)
    await client.runs.create("a", "hello")
    assert body(route) == {"input": "hello"}
    assert params(route) == {} and "idempotency-key" not in route.calls.last.request.headers


async def test_run_object_fields_and_status_helpers(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/v1/runs/r1").respond(
        json={
            **RUN, "source": "spec", "version": 7, "current_step": "approve", "step_count": 3, "trace_id": "t" * 32,
            "principal": {"id": "u7", "roles": ["care"], "claims": {}}, "created_by": "ops-bot",
            "usage": {"input_tokens": 10, "output_tokens": 5, "model_calls": 1, "tool_calls": 2},
            "guardrails": [{"guardrail": "pii", "action": "redact"}], "active_ms": 120,
        }
    )
    run = await client.runs.get("r1")
    assert run.version == 7 and run.current_step == "approve" and run.usage and run.usage["tool_calls"] == 2
    assert run.principal and run.principal["id"] == "u7" and run.active_ms == 120 and run.created_by == "ops-bot"
    for status, terminal, waiting in [
        ("queued", False, False), ("running", False, False), ("waiting_approval", False, True),
        ("succeeded", True, False), ("failed", True, False), ("cancelled", True, False),
    ]:
        r = run.model_copy(update={"status": status})
        assert (r.terminal, r.awaiting_approval) == (terminal, waiting), status


async def test_runs_get_list_steps_cancel(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/v1/runs/r1").respond(json=RUN)
    run = await client.runs.get("r1")
    assert run.terminal and run.output == {"ok": True} and run.cost == 0.01

    listing = mock.get("/v1/runs").respond(json={"data": [RUN], "next_cursor": None})
    page = await client.runs.list(agent_id="refund-helper", status="failed", created_after="2026-01-01T00:00:00Z", limit=5)
    assert page.items[0].id == "r1" and page.next_cursor is None
    assert params(listing) == {"agent_id": "refund-helper", "status": "failed", "created_after": "2026-01-01T00:00:00Z", "limit": "5"}

    mock.get("/v1/runs/r1/steps").respond(
        json={"data": [{"id": "stp_1", "seq": 1, "step_id": "lookup", "type": "tool", "status": "succeeded", "attempt": 1,
                        "rendered_input": {"order_id": "O-1"}, "duration_ms": 12, "tool_calls": [{"id": "call_1"}]}]}
    )
    step = (await client.runs.steps("r1"))[0]
    assert step.step_id == "lookup" and step.rendered_input == {"order_id": "O-1"} and step.tool_calls == [{"id": "call_1"}]
    mock.post("/v1/runs/r1/cancel").respond(json={**RUN, "status": "cancelled"})
    assert (await client.runs.cancel("r1")).status == "cancelled"
    resume = mock.post("/v1/runs/r1/resume").respond(json={**RUN, "status": "queued"})
    assert (await client.runs.resume("r1")).status == "queued" and resume.called


async def test_run_logs_json_and_text(mock: respx.MockRouter, client: Client) -> None:
    route = mock.get("/v1/runs/r1/logs").respond(json={"lines": ["a", "b"]})
    assert (await client.runs.logs("r1")).lines == ["a", "b"]
    route.respond(text="one\ntwo\n", headers={"content-type": "text/plain"})
    assert (await client.runs.logs("r1")).lines == ["one", "two"]


PLATFORM_SSE = (
    'event: run.status\ndata: {"type":"run.status","status":"running"}\n\n'
    'event: step.started\ndata: {"type":"step.started","run_id":"r1","seq":2,"time":"2026-01-01T00:00:01Z","step_id":"lookup","step_type":"tool"}\n\n'
    'event: approval.requested\ndata: {"approval_id":"apr_1"}\n\n'
    'event: run.status\ndata: {"type":"run.status","status":"succeeded"}\n\n'
    'event: after_finish\ndata: {}\n\n'
)

SSE = (
    'event: run_started\ndata: {"type":"run_started","run_id":"r1","seq":1,"time":"2026-01-01T00:00:00Z","agent":"a"}\n\n'
    'event: custom_thing\ndata: {"foo": 1}\n\n'
    ": keep-alive\n\n"
    'event: text_delta\ndata: {"type":"text_delta","run_id":"r1","seq":2,"time":"2026-01-01T00:00:01Z","text":"hi"}\n\n'
    'event: run_finished\ndata: {"type":"run_finished","run_id":"r1","seq":3,"time":"2026-01-01T00:00:02Z","status":"completed","output":"ok"}\n\n'
    'event: after_finish\ndata: {}\n\n'
)


async def test_runs_events_parse_sse(mock: respx.MockRouter, client: Client) -> None:
    route = mock.get("/v1/runs/r1/events").respond(headers={"content-type": "text/event-stream"}, content=SSE.encode())
    events = [e async for e in client.runs.events("r1")]
    assert [type(e) for e in events] == [RunStarted, RawEvent, TextDelta, RunFinished]
    assert events[0].agent == "a" and events[2].text == "hi"  # type: ignore[union-attr]
    assert events[1].type == "custom_thing" and events[1].data == {"foo": 1}  # type: ignore[union-attr]
    assert events[3].output == "ok"  # type: ignore[union-attr]
    assert route.calls.last.request.headers["accept"] == "text/event-stream"


async def test_runs_events_platform_names_and_stop_at_final_status(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/v1/runs/r1/events").respond(headers={"content-type": "text/event-stream"}, content=PLATFORM_SSE.encode())
    events = [e async for e in client.runs.events("r1")]
    kinds = [(type(e).__name__, e.type) for e in events]
    assert kinds[0] == ("RawEvent", "run.status")  # no SDK model for run.status
    assert kinds[1][0] == "StepStarted"  # step.started maps to the SDK's step_started
    assert kinds[2] == ("RawEvent", "approval.requested")  # does not fit the SDK model: kept raw
    assert kinds[-1] == ("RawEvent", "run.status") and len(events) == 4  # stops after the final status


async def test_runs_events_stop_when_waiting_for_approval(mock: respx.MockRouter, client: Client) -> None:
    sse = 'event: run.status\ndata: {"type":"run.status","status":"waiting_approval"}\n\nevent: x\ndata: {}\n\n'
    mock.get("/v1/runs/r1/events").respond(headers={"content-type": "text/event-stream"}, content=sse.encode())
    assert [e.type async for e in client.runs.events("r1")] == ["run.status"]


async def test_runs_events_error_status_is_mapped(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/v1/runs/nope/events").respond(404, json={"error": {"code": "NOT_FOUND", "message": "no such run"}})
    with pytest.raises(NotFoundError):
        [e async for e in client.runs.events("nope")]


async def test_runs_wait_polls_until_finished(mock: respx.MockRouter, client: Client, clock: FakeClock) -> None:
    route = mock.get("/v1/runs/r1").mock(
        side_effect=[
            httpx.Response(200, json={**RUN, "status": "running"}),
            httpx.Response(200, json={**RUN, "status": "running"}),
            httpx.Response(200, json=RUN),
        ]
    )
    run = await client.runs.wait("r1", timeout=30, poll_interval=2)
    assert run.status == "succeeded" and route.call_count == 3
    assert clock.slept == [2, 2]


async def test_runs_wait_returns_when_waiting_for_approval(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/v1/runs/r1").respond(json={**RUN, "status": "waiting_approval"})
    assert (await client.runs.wait("r1")).awaiting_approval


async def test_runs_wait_times_out(mock: respx.MockRouter, client: Client) -> None:
    route = mock.get("/v1/runs/r1").respond(json={**RUN, "status": "running"})
    with pytest.raises(RunTimeout):
        await client.runs.wait("r1", timeout=3, poll_interval=1)
    assert route.call_count == 4


# --------------------------------------------------------------------------- approvals, tools, secrets, ...


async def test_approvals(mock: respx.MockRouter, client: Client) -> None:
    approval = {
        "id": "apr_1", "run_id": "r1", "step_id": "approve", "kind": "step", "status": "pending", "title": "Approve refund",
        "payload": {"amount": 6000}, "editable": ["amount"], "approvals_required": 2, "roles": ["finance_lead"],
        "separation_of_duties": True, "decisions": [{"approver": "u9", "decision": "approve"}],
    }
    listing = mock.get("/v1/approvals").respond(json={"data": [approval, {**approval, "id": "apr_2", "run_id": "other"}], "next_cursor": "n2"})
    page = await client.approvals.list(status="pending", run_id="r1", agent_id="refund-helper")
    assert [a.id for a in page.items] == ["apr_1"] and page.next_cursor == "n2"  # narrowed to the run
    first = page.items[0]
    assert first.roles == ["finance_lead"] and first.approvals_required == 2 and first.separation_of_duties is True
    assert first.editable == ["amount"] and first.decisions[0]["approver"] == "u9" and first.kind == "step"
    assert params(listing) == {"status": "pending", "run_id": "r1", "agent_id": "refund-helper", "limit": "50"}
    mock.get("/v1/approvals/apr_1").respond(json=approval)
    assert (await client.approvals.get("apr_1")).status == "pending"
    decide = mock.post("/v1/approvals/apr_1/decision").respond(json={**approval, "status": "edited", "decided_payload": {"amount": 4000}})
    out = await client.approvals.decide("apr_1", "edit", comment="ok", edits={"amount": 4000})
    assert out.status == "edited" and out.decided_payload == {"amount": 4000}
    assert body(decide) == {"decision": "edit", "comment": "ok", "edits": {"amount": 4000}}  # the approver is the calling key
    await client.approvals.decide("apr_1", "approve")
    assert body(decide) == {"decision": "approve"}


async def test_tools_are_addressed_by_name(mock: respx.MockRouter, client: Client) -> None:
    mock.post("/v1/tools").respond(201, json={"id": "tool_1", "name": "lookup_order", "type": "rest", "config": {"method": "GET"}})
    created = await client.tools.create({"name": "lookup_order", "type": "rest", "config": {"method": "GET"}})
    assert created.name == "lookup_order" and created.type == "rest" and created.config == {"method": "GET"}
    mock.get("/v1/tools").respond(json={"data": [{"id": "tool_1", "name": "lookup_order"}]})
    assert (await client.tools.list()).items[0].name == "lookup_order"
    mock.get("/v1/tools/lookup_order").respond(json={"id": "tool_1", "name": "lookup_order"})
    assert (await client.tools.get("lookup_order")).name == "lookup_order"
    put = mock.put("/v1/tools/lookup_order").respond(json={"name": "lookup_order", "description": "new"})
    assert (await client.tools.update("lookup_order", {"description": "new"})).description == "new" and body(put) == {"description": "new"}
    mock.delete("/v1/tools/lookup_order").respond(204)
    await client.tools.delete("lookup_order")
    test = mock.post("/v1/tools/lookup_order/test").respond(json={"result": {"total": 5}})
    assert await client.tools.test("lookup_order", {"order_id": "O-1"}) == {"result": {"total": 5}}
    assert body(test) == {"args": {"order_id": "O-1"}}
    mock.post("/v1/tools/docs/refresh").respond(json={"name": "docs", "discovered": [{"name": "search"}]})
    assert (await client.tools.refresh("docs")).discovered == [{"name": "search"}]


async def test_secrets_never_return_values(mock: respx.MockRouter, client: Client) -> None:
    put = mock.put("/v1/secrets/TOOLS_URL").respond(json={"name": "TOOLS_URL", "updated_at": "2026-01-01T00:00:00Z"})
    info = await client.secrets.put("TOOLS_URL", "http://tools:8810")
    assert info.name == "TOOLS_URL" and body(put) == {"value": "http://tools:8810"}
    assert "http://tools" not in repr(info)
    mock.get("/v1/secrets").respond(json={"data": [{"name": "TOOLS_URL"}, {"name": "RAG_KEY"}]})
    assert [s.name for s in await client.secrets.list()] == ["TOOLS_URL", "RAG_KEY"]
    mock.delete("/v1/secrets/RAG_KEY").respond(204)
    await client.secrets.delete("RAG_KEY")


async def test_conversations_models_and_budgets(mock: respx.MockRouter, client: Client) -> None:
    post = mock.post("/v1/conversations").respond(201, json={"id": "cnv_1", "agent_id": "a"})
    assert (await client.conversations.create("a")).id == "cnv_1"
    assert body(post) == {"agent_id": "a"}
    mock.get("/v1/conversations/cnv_1").respond(json={"id": "cnv_1", "agent_id": "a"})
    assert (await client.conversations.get("cnv_1")).agent_id == "a"
    mock.get("/v1/models").respond(json={"data": [{"alias": "default", "provider": "openai_compatible", "model": "m1"}, {"alias": "fast", "provider": "mock"}]})
    models = await client.models.list()
    assert [m.alias for m in models] == ["default", "fast"] and models[0].model == "m1"
    mock.get("/v1/budgets").respond(json={"data": [{"scope": "principal", "window": "day", "used": {"cost": 1.5}}]})
    assert (await client.budgets.list())[0]["window"] == "day"


# --------------------------------------------------------------------------- projects


async def test_projects_deploy_directory_uploads_a_zip(mock: respx.MockRouter, client: Client, tmp_path: Path) -> None:
    root = tmp_path / "proj"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("__pycache__"))
    route = mock.post("/v1/projects").respond(202, json={"id": "prj_1", "name": "runner-fixture", "versions": [{"version": 1, "status": "queued"}]})
    dep = await client.projects.deploy(root, validate=False)
    assert isinstance(dep, Deployment) and dep.id == "prj_1" and dep.version == 1
    request = route.calls.last.request
    assert request.headers["content-type"].startswith("multipart/form-data")
    raw = request.content
    assert b'name="name"' in raw and b"runner-fixture" in raw
    assert b'name="archive"' in raw and b"PK\x03\x04" in raw


async def test_projects_deploy_validates_first(mock: respx.MockRouter, client: Client, tmp_path: Path) -> None:
    from atliq.errors import ConfigurationError

    root = tmp_path / "proj"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("__pycache__"))
    (root / "requirements.lock").unlink()
    route = mock.post("/v1/projects").respond(202, json={"id": "p1"})
    with pytest.raises(ConfigurationError, match="requirements.lock"):
        await client.projects.deploy(root)
    assert not route.called  # nothing is uploaded for an invalid project


async def test_projects_deploy_zip_bytes_and_path(mock: respx.MockRouter, client: Client, tmp_path: Path) -> None:
    route = mock.post("/v1/projects").respond(202, json={"id": "p1", "version": 2})
    await client.projects.deploy(b"PK\x03\x04fake", name="my-project")
    assert b'name="name"' in route.calls.last.request.content and b"my-project" in route.calls.last.request.content
    archive = tmp_path / "bundle.zip"
    archive.write_bytes(b"PK\x03\x04other")
    await client.projects.deploy(archive)
    assert b'filename="bundle.zip"' in route.calls.last.request.content


async def test_deployment_wait(mock: respx.MockRouter, client: Client, clock: FakeClock) -> None:
    mock.post("/v1/projects").respond(202, json={"id": "p1", "version": 3, "status": "queued"})
    dep = await client.projects.deploy(b"PK\x03\x04x", name="my-project")
    versions = mock.get("/v1/projects/p1/versions").mock(
        side_effect=[
            httpx.Response(200, json={"data": [{"version": 2, "status": "ready"}, {"version": 3, "status": "building"}]}),
            httpx.Response(200, json={"data": [{"version": 3, "status": "ready"}]}),
        ]
    )
    done = await dep.wait(timeout=60, poll_interval=5)
    assert done.status == "ready" and versions.call_count == 2 and clock.slept == [5]


async def test_deployment_wait_failure_and_timeout(mock: respx.MockRouter, client: Client) -> None:
    mock.post("/v1/projects").respond(202, json={"id": "p1", "version": 1})
    dep = await client.projects.deploy(b"PK\x03\x04x", name="my-project")
    mock.get("/v1/projects/p1/versions").respond(json={"data": [{"version": 1, "status": "failed", "error": "pip could not resolve"}]})
    with pytest.raises(JobFailed, match="pip could not resolve"):
        await dep.wait()
    mock.get("/v1/projects/p1/versions").respond(json={"data": [{"version": 1, "status": "building"}]})
    with pytest.raises(RunTimeout):
        await dep.wait(timeout=2, poll_interval=1)


async def test_deployment_without_a_version_waits_for_the_newest_build(mock: respx.MockRouter, client: Client) -> None:
    mock.post("/v1/projects").respond(202, json={"id": "p1", "name": "x"})
    dep = await client.projects.deploy(b"PK\x03\x04x")
    assert dep.version is None
    mock.get("/v1/projects/p1/versions").respond(json={"data": [{"version": 1, "status": "ready"}, {"version": 2, "status": "ready"}]})
    assert (await dep.wait()).version == 2


async def test_projects_list_get_delete_versions_rollback_logs(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/v1/projects").respond(json={"data": [{"id": "p1", "name": "refund-helper", "live_version": 2}], "next_cursor": "n"})
    page = await client.projects.list()
    assert page.items[0].live_version == 2 and page.next_cursor == "n"
    mock.get("/v1/projects/p1").respond(json={"id": "p1", "live_version": 2, "versions": [{"version": 1, "status": "ready"}, {"version": 2, "status": "ready"}]})
    got = await client.projects.get("p1")
    assert got.id == "p1" and got.versions is not None and [v.version for v in got.versions] == [1, 2]
    mock.delete("/v1/projects/p1").respond(204)
    await client.projects.delete("p1")
    mock.get("/v1/projects/p1/versions").respond(json={"data": [{"version": 1, "status": "ready", "archive_sha256": "ab"}]})
    versions = await client.projects.versions("p1")
    assert versions[0].status == "ready" and versions[0].archive_sha256 == "ab"
    mock.get("/v1/projects/p1/versions/2").respond(json={"version": 2, "status": "failed", "build_log": "step 1\nstep 2\n", "error": "boom"})
    one = await client.projects.get_version("p1", 2)
    assert one.build_log == "step 1\nstep 2\n" and one.error == "boom"
    rb = mock.post("/v1/projects/p1/rollback").respond(json={"id": "p1", "live_version": 1})
    assert (await client.projects.rollback("p1", 1)).live_version == 1 and body(rb) == {"version": 1}

    # the build log of a version: the given one, else the live one
    chunk = await client.projects.logs("p1", version=2)
    assert chunk.lines == ["step 1", "step 2"] and chunk.status == "failed"
    mock.get("/v1/projects/p1/versions/2").respond(json={"version": 2, "status": "ready", "build_log": "live log"})
    assert (await client.projects.logs("p1")).lines == ["live log"]  # live_version is 2


async def test_project_logs_without_a_live_version_use_the_newest(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/v1/projects/p1").respond(json={"id": "p1", "live_version": None, "versions": [{"version": 1}, {"version": 3}]})
    mock.get("/v1/projects/p1/versions/3").respond(json={"version": 3, "status": "building", "build_log": "partial"})
    chunk = await client.projects.logs("p1")
    assert chunk.lines == ["partial"] and chunk.status == "building"


# --------------------------------------------------------------------------- errors


@pytest.mark.parametrize(
    ("status", "payload", "headers", "exc"),
    [
        (401, {"error": {"code": "INVALID_API_KEY", "message": "unknown key"}}, {}, AuthError),
        (403, {"error": {"code": "FORBIDDEN", "message": "admin only", "details": {"required_role": "admin"}}}, {}, ForbiddenError),
        (403, {"error": {"code": "APPROVER_NOT_ALLOWED", "message": "needs finance_lead", "details": {"reason": "missing role"}}}, {}, ForbiddenError),
        (404, {"error": {"code": "AGENT_NOT_FOUND", "message": "no such agent"}}, {}, NotFoundError),
        (409, {"error": {"code": "ALREADY_DECIDED", "message": "decided"}}, {}, ConflictError),
        (409, {"error": {"code": "NOT_A_SPEC_AGENT", "message": "project agent"}}, {}, ConflictError),
        (422, {"error": {"code": "VALIDATION_ERROR", "message": "invalid", "details": [{"path": "spec.model", "message": "unknown alias"}]}}, {}, ValidationError),
        (422, {"detail": [{"loc": ["body", "agent_id"], "msg": "field required"}]}, {}, ValidationError),
        (429, {"error": {"code": "RATE_LIMITED", "message": "slow down"}}, {"Retry-After": "7"}, RateLimitError),
        (502, {"error": {"code": "LLM_UNAVAILABLE", "message": "gateway down"}}, {}, ServerError),
        (500, "plain text failure", {}, ServerError),
        (418, {"error": {"code": "TEAPOT", "message": "short and stout"}}, {}, APIError),
    ],
)
async def test_error_mapping(mock: respx.MockRouter, client: Client, status: int, payload: Any, headers: dict[str, str], exc: type[APIError]) -> None:
    kwargs = {"json": payload} if isinstance(payload, dict) else {"text": payload}
    mock.get("/v1/runs/r1").respond(status, headers={**headers, "X-Request-Id": "req-9"}, **kwargs)
    with pytest.raises(exc) as err:
        await client.runs.get("r1")
    e = err.value
    assert type(e) is exc and e.status == status and e.request_id == "req-9"
    if isinstance(payload, dict) and "error" in payload:
        assert e.code == payload["error"]["code"] and e.message == payload["error"]["message"]


async def test_error_attributes(mock: respx.MockRouter, client: Client) -> None:
    route = mock.get("/v1/runs/r1")
    route.respond(403, json={"error": {"code": "FORBIDDEN", "message": "x", "details": {"required_role": "admin"}, "request_id": "req_1"}})
    with pytest.raises(ForbiddenError) as forbidden:
        await client.runs.get("r1")
    assert forbidden.value.required_role == "admin" and forbidden.value.code == "FORBIDDEN"
    assert forbidden.value.details == {"required_role": "admin"} and forbidden.value.request_id == "req_1"

    route.respond(429, headers={"Retry-After": "7"}, json={"error": {"code": "RATE_LIMITED", "message": "x"}})
    with pytest.raises(RateLimitError) as limited:
        await client.runs.get("r1")
    assert limited.value.retry_after == 7.0

    route.respond(429, json={"error": {"code": "RATE_LIMITED", "message": "x"}})
    with pytest.raises(RateLimitError) as no_header:
        await client.runs.get("r1")
    assert no_header.value.retry_after is None

    route.respond(422, json={"error": {"code": "VALIDATION_ERROR", "message": "invalid", "details": [{"path": "spec.tools[0]", "message": "unknown tool"}]}})
    with pytest.raises(ValidationError) as invalid:
        await client.runs.get("r1")
    assert invalid.value.code == "VALIDATION_ERROR" and invalid.value.details == [{"path": "spec.tools[0]", "message": "unknown tool"}]


async def test_transport_failures(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/health").mock(side_effect=httpx.ConnectError("refused"))
    with pytest.raises(ConnectionFailed) as conn:
        await client.health()
    assert not isinstance(conn.value, Timeout)
    mock.get("/health").mock(side_effect=httpx.ReadTimeout("slow"))
    with pytest.raises(Timeout):
        await client.health()


async def test_no_retries_by_default_and_opt_in_retries(mock: respx.MockRouter, clock: FakeClock) -> None:
    route = mock.get("/health").respond(503, json={"error": {"code": "DOWN", "message": "x"}})
    plain = Client(BASE, "k", clock=clock)
    with pytest.raises(ServerError):
        await plain.health()
    assert route.call_count == 1

    route.side_effect = [
        httpx.Response(503, json={"error": {"code": "DOWN", "message": "x"}}),
        httpx.Response(429, headers={"Retry-After": "9"}, json={"error": {"code": "RL", "message": "x"}}),
        httpx.Response(200, json={"status": "ok"}),
    ]
    retrying = Client(BASE, "k", clock=clock, retry=RetryPolicy(max_attempts=3))
    assert await retrying.health() == {"status": "ok"}
    assert route.call_count == 4 and clock.slept[-1] >= 9  # Retry-After respected


# --------------------------------------------------------------------------- sync view


def test_sync_view(mock: respx.MockRouter, client: Client) -> None:
    mock.get("/v1/runs/r1").respond(json=RUN)
    mock.get("/health").respond(json={"status": "ok"})
    sync = client.sync()
    assert sync.health() == {"status": "ok"}
    assert sync.runs.get("r1").id == "r1"
