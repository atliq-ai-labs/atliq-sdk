"""``Client``: the Atliq AgentBuilder API, one method per endpoint.

The client mirrors the platform and does no client-side validation of request contents: the server's answer
(``ValidationError`` for a 422, and so on) is the validation. Response models follow the AgentBuilder object
shapes (runs, approvals, projects...) and keep fields this SDK version does not know about.
"""

from __future__ import annotations

import builtins
import os
from collections.abc import AsyncIterator, Mapping
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, SecretStr, model_validator

from atliq._transport import Page, SyncProxy, Transport
from atliq.agents.context import Principal
from atliq.agents.events import Event, RunFinished, event_from_dict
from atliq.agents.projects import prepare_project, unpack_zip
from atliq.agents.retry import RetryPolicy
from atliq.clock import Clock
from atliq.errors import JobFailed, RunTimeout

if TYPE_CHECKING:
    from atliq.agents.remote import RemoteAgent

__all__ = [
    "AgentRecord",
    "AgentVersion",
    "ApprovalRecord",
    "Client",
    "Conversation",
    "Deployment",
    "LogChunk",
    "ModelInfo",
    "Project",
    "ProjectVersion",
    "RawEvent",
    "Run",
    "RunStep",
    "SecretInfo",
    "ToolRecord",
]

T = TypeVar("T", bound=BaseModel)

#: Run statuses after which a run no longer changes (``queued``, ``running`` and ``waiting_approval`` do not
#: qualify; a run waiting for approval continues once someone decides).
TERMINAL_RUN_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
WAITING_APPROVAL = "waiting_approval"


class _Out(BaseModel):
    """Responses keep fields this SDK version does not know about (``extra="allow"``)."""

    model_config = ConfigDict(extra="allow")


class AgentRecord(_Out):
    """An agent: a spec agent (``source == "spec"``, with its live ``definition``) or a code project's agent."""

    id: str
    name: str | None = None
    description: str | None = None
    live_version: int | None = None
    source: str | None = None
    project_id: str | None = None
    definition: dict[str, Any] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @property
    def version(self) -> int | None:
        """The live version number."""
        return self.live_version


class AgentVersion(_Out):
    version: int
    agent_id: str | None = None
    definition: dict[str, Any] | None = None
    note: str | None = None
    created_by: str | None = None
    created_at: datetime | None = None


class Run(_Out):
    """A run. ``status`` is ``queued``, ``running``, ``waiting_approval``, ``succeeded``, ``failed`` or
    ``cancelled``; ``usage`` is ``{input_tokens, output_tokens, model_calls, tool_calls}``."""

    id: str
    agent_id: str | None = None
    source: str | None = None
    version: int | None = None
    status: str
    input: Any = None
    output: Any = None
    error: Any = None
    principal: dict[str, Any] | None = None
    current_step: str | None = None
    step_count: int | None = None
    conversation_id: str | None = None
    metadata: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None
    cost: float | None = None
    guardrails: list[Any] | None = None
    active_ms: int | None = None
    trace_id: str | None = None
    created_by: str | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_RUN_STATUSES

    @property
    def awaiting_approval(self) -> bool:
        return self.status == WAITING_APPROVAL


class RunStep(_Out):
    """One step of a spec run, with its rendered input, output and (when present) its model and tool calls."""

    id: str | None = None
    run_id: str | None = None
    seq: int | None = None
    step_id: str | None = None
    type: str | None = None
    status: str | None = None
    attempt: int | None = None
    rendered_input: Any = None
    output: Any = None
    error: Any = None
    tool_calls: list[Any] = Field(default_factory=list)
    model_calls: list[Any] = Field(default_factory=list)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_ms: int | None = None


class RawEvent(BaseModel):
    """An event this SDK version has no model for (or one that failed to parse)."""

    type: str
    data: Any = None
    id: str | None = None


class ApprovalRecord(_Out):
    """A human decision requested by a policy. ``decisions`` lists ``{approver, roles, decision, comment,
    edits, at}`` as they arrive; ``status`` is ``pending`` until the required approvals exist."""

    id: str
    run_id: str | None = None
    step_id: str | None = None
    kind: str | None = None
    status: str
    title: str | None = None
    summary: str | None = None
    payload: dict[str, Any] | None = None
    editable: list[str] | None = None
    evidence: Any = None
    approvals_required: int | None = None
    roles: list[str] = Field(default_factory=list)
    separation_of_duties: bool | None = None
    decisions: list[dict[str, Any]] = Field(default_factory=list)
    decision_comment: str | None = None
    decided_payload: Any = None
    expires_at: datetime | None = None
    created_at: datetime | None = None
    decided_at: datetime | None = None


class ToolRecord(_Out):
    """A registry tool (``type`` is ``rest``, ``mcp`` or ``knowledge``); addressed by ``name``."""

    id: str | None = None
    name: str
    type: str | None = None
    description: str | None = None
    config: dict[str, Any] | None = None
    input_schema: dict[str, Any] | None = None
    discovered: Any = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class SecretInfo(_Out):
    """A secret's metadata. Values are write-only: the platform never returns them."""

    name: str
    created_at: datetime | None = None
    updated_at: datetime | None = None


class ProjectVersion(_Out):
    """A build of a code project: ``status`` is ``queued``, ``building``, ``ready`` or ``failed``."""

    version: int
    project_id: str | None = None
    status: str | None = None
    manifest: dict[str, Any] | None = None
    archive_sha256: str | None = None
    build_log: str | None = None
    error: str | None = None
    created_by: str | None = None
    created_at: datetime | None = None
    built_at: datetime | None = None


class Project(_Out):
    id: str
    name: str | None = None
    description: str | None = None
    live_version: int | None = None
    versions: list[ProjectVersion] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


class LogChunk(_Out):
    """Log lines (a project version's build log, or a run's runner log)."""

    lines: list[str] = Field(default_factory=list)
    status: str | None = None


class Conversation(_Out):
    id: str
    agent_id: str | None = None
    created_at: datetime | None = None


class ModelInfo(_Out):
    """A configured model alias (no secrets)."""

    alias: str | None = None
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_s: float | None = None
    supports_json_schema: bool | None = None
    fallback: list[str] | None = None

    @model_validator(mode="before")
    @classmethod
    def _alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "alias" not in data:
            for key in ("id", "name"):
                if isinstance(data.get(key), str):
                    return {**data, "alias": data[key]}
        return data


class Deployment(_Out):
    """The result of ``projects.deploy``: ``id`` is the project, ``version`` the build that was started.
    ``await deployment.wait()`` blocks until the build is ``ready``."""

    id: str
    name: str | None = None
    version: int | None = None
    status: str | None = None
    error: str | None = None
    _projects: Projects | None = PrivateAttr(default=None)

    async def wait(self, timeout: float = 600.0, poll_interval: float = 2.0) -> Deployment:
        """Poll until the version is ``ready``. Raises ``JobFailed`` when the build failed and
        ``RunTimeout`` when ``timeout`` elapsed first."""
        if self._projects is None:
            raise RuntimeError("this Deployment is not attached to a client")
        clock = self._projects._t.clock
        deadline = clock.monotonic() + timeout
        while True:
            versions = await self._projects.versions(self.id)
            wanted: int | None = self.version if self.version is not None else max((v.version for v in versions), default=None)
            current = next((v for v in versions if v.version == wanted), None)
            if current is not None:
                self.version, self.status, self.error = current.version, current.status, current.error
                if current.status == "ready":
                    return self
                if current.status == "failed":
                    raise JobFailed(f"build of {self.name or self.id} v{self.version} failed: {current.error or 'see the build log'}", self)
            if clock.monotonic() >= deadline:
                raise RunTimeout(f"deployment {self.id} v{self.version} not ready after {timeout:g}s")
            await clock.sleep(min(poll_interval, max(deadline - clock.monotonic(), 0.0)))


# --------------------------------------------------------------------------- helpers


def _items(data: Any) -> builtins.list[Any]:
    """The list in a listing response: ``{"data": [...]}`` (the platform's shape), ``{"items": [...]}`` or a bare list."""
    if isinstance(data, builtins.list):
        return data
    if isinstance(data, dict):
        for key in ("data", "items"):
            if isinstance(data.get(key), builtins.list):
                return data[key]  # type: ignore[no-any-return]
    return []


def _page(data: Any, model: type[T]) -> Page[T]:
    """A ``Page`` from ``{"data": [...], "next_cursor": ...}`` (a bare list is accepted too)."""
    cursor = data.get("next_cursor") if isinstance(data, dict) else None
    return Page[T](items=[model.model_validate(i) for i in _items(data)], next_cursor=cursor)


def _json_body(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


def principal_dict(principal: Principal | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``{id, roles, claims}`` for a request body."""
    if principal is None:
        return None
    if isinstance(principal, Principal):
        return {"id": principal.id, "roles": list(principal.roles), "claims": dict(principal.claims)}
    return {"id": principal["id"], "roles": list(principal.get("roles", ())), "claims": dict(principal.get("claims", {}))}


def _quote(value: str) -> str:
    from urllib.parse import quote

    return quote(value, safe="")


def _log_chunk(response: httpx.Response) -> LogChunk:
    if "json" in response.headers.get("content-type", ""):
        data = response.json()
        if isinstance(data, builtins.list):
            return LogChunk(lines=[str(x) for x in data])
        if isinstance(data, dict):
            if isinstance(data.get("lines"), builtins.list):
                return LogChunk.model_validate(data)
            text = data.get("logs", data.get("log", data.get("text")))
            if isinstance(text, str):
                return LogChunk(lines=text.splitlines(), status=data.get("status"))
        return LogChunk()
    return LogChunk(lines=response.text.splitlines())


#: Platform event types are dotted (``step.started``); the SDK's own event models use underscores.
def _event_type(name: str) -> str:
    return name.replace(".", "_")


class _Resource:
    def __init__(self, transport: Transport) -> None:
        self._t = transport


# --------------------------------------------------------------------------- resources


class Agents(_Resource):
    async def create(self, definition: dict[str, Any] | BaseModel | str) -> AgentRecord:
        """Create a spec agent from a document (a mapping, a model, or YAML/JSON text). Version 1 is live at once."""
        if isinstance(definition, str):
            response = await self._t.request(
                "POST", "/v1/agents", content=definition.encode("utf-8"), headers={"Content-Type": "application/yaml"}
            )
            return AgentRecord.model_validate(response.json())
        return AgentRecord.model_validate(await self._t.json("POST", "/v1/agents", json=_json_body(definition)))

    async def list(self, limit: int = 50, cursor: str | None = None) -> Page[AgentRecord]:
        return _page(await self._t.json("GET", "/v1/agents", params={"limit": limit, "cursor": cursor}), AgentRecord)

    async def get(self, id: str) -> AgentRecord:
        return AgentRecord.model_validate(await self._t.json("GET", f"/v1/agents/{_quote(id)}"))

    async def replace(self, id: str, definition: dict[str, Any] | BaseModel, note: str | None = None) -> AgentRecord:
        """Replace the document: the next version is created and **live immediately**."""
        return AgentRecord.model_validate(
            await self._t.json("PUT", f"/v1/agents/{_quote(id)}", json=_json_body(definition), params={"note": note})
        )

    async def delete(self, id: str) -> None:
        await self._t.json("DELETE", f"/v1/agents/{_quote(id)}")

    async def versions(self, id: str) -> builtins.list[AgentVersion]:
        data = await self._t.json("GET", f"/v1/agents/{_quote(id)}/versions")
        return [AgentVersion.model_validate(v) for v in _items(data)]

    async def get_version(self, id: str, n: int) -> AgentVersion:
        return AgentVersion.model_validate(await self._t.json("GET", f"/v1/agents/{_quote(id)}/versions/{n}"))

    async def rollback(self, id: str, n: int) -> AgentRecord:
        """A new version equal to version ``n``, made live."""
        return AgentRecord.model_validate(await self._t.json("POST", f"/v1/agents/{_quote(id)}/rollback", json={"version": n}))

    async def validate(self, definition: dict[str, Any] | BaseModel) -> dict[str, Any]:
        """The server's validation report; an invalid definition is a report, not an exception."""
        out = await self._t.json("POST", "/v1/agents/validate", json=_json_body(definition))
        return out if isinstance(out, dict) else {"result": out}

    async def export(
        self,
        id: str,
        dest: str | os.PathLike[str] | None = None,
        version: int | None = None,
        include_run_samples: bool = False,
    ) -> bytes:
        """Download the project zip (the same project ``atliq export agent`` writes). ``version`` selects a
        version (default: live). With ``dest`` the zip is also unpacked there."""
        response = await self._t.request(
            "POST",
            f"/v1/agents/{_quote(id)}/export",
            params={"version": version, "include_run_samples": True if include_run_samples else None},
            headers={"Accept": "application/zip, application/octet-stream"},
        )
        data = response.content
        if dest is not None:
            unpack_zip(data, dest)
        return data


class Runs(_Resource):
    async def create(
        self,
        agent_id: str,
        input: Any,
        conversation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        principal: Principal | Mapping[str, Any] | None = None,
        wait: float | None = None,
        idempotency_key: str | None = None,
    ) -> Run:
        """Start a run (``POST /v1/agents/{id}/runs``). With ``wait`` (0 to 30 seconds) the server holds the
        response until the run finishes or the time is up; the returned run may still be ``running``.
        ``idempotency_key`` is sent as the ``Idempotency-Key`` header: a repeated key returns the original run."""
        body: dict[str, Any] = {"input": _json_body(input)}
        if conversation_id is not None:
            body["conversation_id"] = conversation_id
        if metadata is not None:
            body["metadata"] = metadata
        if principal is not None:
            body["principal"] = principal_dict(principal)
        if wait is not None:
            body["wait"] = wait
        headers = {"Idempotency-Key": idempotency_key} if idempotency_key else None
        data = await self._t.json(
            "POST",
            f"/v1/agents/{_quote(agent_id)}/runs",
            json=body,
            headers=headers,
            timeout_s=(self._t.timeout_s + wait) if wait else None,
        )
        return Run.model_validate(data)

    async def get(self, id: str) -> Run:
        return Run.model_validate(await self._t.json("GET", f"/v1/runs/{_quote(id)}"))

    async def list(
        self,
        agent_id: str | None = None,
        status: str | None = None,
        created_after: datetime | str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> Page[Run]:
        params = {
            "agent_id": agent_id,
            "status": status,
            "created_after": created_after.isoformat() if isinstance(created_after, datetime) else created_after,
            "limit": limit,
            "cursor": cursor,
        }
        return _page(await self._t.json("GET", "/v1/runs", params=params), Run)

    async def steps(self, id: str) -> builtins.list[RunStep]:
        data = await self._t.json("GET", f"/v1/runs/{_quote(id)}/steps")
        return [RunStep.model_validate(s) for s in _items(data)]

    async def cancel(self, id: str) -> Run:
        return Run.model_validate(await self._t.json("POST", f"/v1/runs/{_quote(id)}/cancel"))

    async def resume(self, id: str) -> Run:
        """Resume a failed project run from its last stored state."""
        return Run.model_validate(await self._t.json("POST", f"/v1/runs/{_quote(id)}/resume"))

    async def logs(self, id: str) -> LogChunk:
        """The runner's log of a project run."""
        return _log_chunk(await self._t.request("GET", f"/v1/runs/{_quote(id)}/logs"))

    async def events(self, id: str) -> AsyncIterator[Event | RawEvent]:
        """The run's events as they happen (server-sent events). Event types the SDK has a model for parse into
        ``atliq.agents.events`` (platform names such as ``step.started`` map to ``step_started``); anything else,
        including ``run.status``, is a :class:`RawEvent`. The iterator ends after ``RunFinished`` or a
        ``run.status`` event that says the run finished or is waiting for an approval."""
        async for sse in self._t.stream_sse("GET", f"/v1/runs/{_quote(id)}/events"):
            try:
                payload = sse.json()
            except ValueError:
                yield RawEvent(type=sse.event, data=sse.data, id=sse.id)
                continue
            if not isinstance(payload, dict):
                yield RawEvent(type=sse.event, data=payload, id=sse.id)
                continue
            name = str(payload.get("type") or (sse.event if sse.event != "message" else ""))
            if name == "run.status":
                yield RawEvent(type=name, data=payload, id=sse.id)
                inner = payload.get("data")
                status = payload.get("status") or (inner.get("status") if isinstance(inner, dict) else None)
                if status in TERMINAL_RUN_STATUSES or status == WAITING_APPROVAL:
                    return
                continue
            try:
                event = event_from_dict({**payload, "type": _event_type(name)})
            except Exception:
                yield RawEvent(type=name or sse.event, data=payload, id=sse.id)
                continue
            yield event
            if isinstance(event, RunFinished):
                return

    async def wait(self, id: str, timeout: float = 300.0, poll_interval: float = 1.0) -> Run:
        """Poll until the run is finished (``succeeded``, ``failed``, ``cancelled``) or is
        ``waiting_approval`` (it will not progress until someone decides). Raises ``RunTimeout``."""
        clock = self._t.clock
        deadline = clock.monotonic() + timeout
        while True:
            run = await self.get(id)
            if run.terminal or run.awaiting_approval:
                return run
            if clock.monotonic() >= deadline:
                raise RunTimeout(f"run {id} still '{run.status}' after {timeout:g}s")
            await clock.sleep(min(poll_interval, max(deadline - clock.monotonic(), 0.0)))


class Approvals(_Resource):
    async def list(
        self,
        status: str | None = None,
        run_id: str | None = None,
        agent_id: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> Page[ApprovalRecord]:
        """Approvals. The platform filters by ``status`` and ``agent_id``; ``run_id`` is sent as well and the
        returned page is also narrowed to that run on this side, so a server that ignores it still gives the
        right answer (follow ``next_cursor`` to see later pages)."""
        params = {"status": status, "run_id": run_id, "agent_id": agent_id, "limit": limit, "cursor": cursor}
        page = _page(await self._t.json("GET", "/v1/approvals", params=params), ApprovalRecord)
        if run_id is not None:
            page = Page[ApprovalRecord](items=[a for a in page.items if a.run_id == run_id], next_cursor=page.next_cursor)
        return page

    async def get(self, id: str) -> ApprovalRecord:
        return ApprovalRecord.model_validate(await self._t.json("GET", f"/v1/approvals/{_quote(id)}"))

    async def decide(
        self,
        id: str,
        decision: str,
        comment: str | None = None,
        edits: dict[str, Any] | None = None,
    ) -> ApprovalRecord:
        """``decision`` is ``approve``, ``reject`` or ``edit`` (``edits`` may change only the approval's
        ``editable`` fields). The approver is the calling key: its name and roles are checked by the server
        (``ForbiddenError`` with code ``APPROVER_NOT_ALLOWED``; ``ConflictError`` ``ALREADY_DECIDED``)."""
        body: dict[str, Any] = {"decision": decision}
        if comment is not None:
            body["comment"] = comment
        if edits is not None:
            body["edits"] = edits
        return ApprovalRecord.model_validate(await self._t.json("POST", f"/v1/approvals/{_quote(id)}/decision", json=body))


class Tools(_Resource):
    """Registry tools are addressed by name."""

    async def create(self, definition: dict[str, Any] | BaseModel) -> ToolRecord:
        return ToolRecord.model_validate(await self._t.json("POST", "/v1/tools", json=_json_body(definition)))

    async def list(self, limit: int = 50, cursor: str | None = None) -> Page[ToolRecord]:
        return _page(await self._t.json("GET", "/v1/tools", params={"limit": limit, "cursor": cursor}), ToolRecord)

    async def get(self, name: str) -> ToolRecord:
        return ToolRecord.model_validate(await self._t.json("GET", f"/v1/tools/{_quote(name)}"))

    async def update(self, name: str, definition: dict[str, Any] | BaseModel) -> ToolRecord:
        return ToolRecord.model_validate(await self._t.json("PUT", f"/v1/tools/{_quote(name)}", json=_json_body(definition)))

    async def delete(self, name: str) -> None:
        await self._t.json("DELETE", f"/v1/tools/{_quote(name)}")

    async def test(self, name: str, args: dict[str, Any] | None = None) -> Any:
        """Call the tool once with ``args`` and return the server's result."""
        return await self._t.json("POST", f"/v1/tools/{_quote(name)}/test", json={"args": args or {}})

    async def refresh(self, name: str) -> ToolRecord:
        """Re-discover an MCP server's tools."""
        return ToolRecord.model_validate(await self._t.json("POST", f"/v1/tools/{_quote(name)}/refresh"))


class Secrets(_Resource):
    async def put(self, name: str, value: str | SecretStr) -> SecretInfo:
        secret = value.get_secret_value() if isinstance(value, SecretStr) else value
        return SecretInfo.model_validate(await self._t.json("PUT", f"/v1/secrets/{_quote(name)}", json={"value": secret}))

    async def list(self) -> builtins.list[SecretInfo]:
        """Secret names and times (never values)."""
        return [SecretInfo.model_validate(s) for s in _items(await self._t.json("GET", "/v1/secrets"))]

    async def delete(self, name: str) -> None:
        await self._t.json("DELETE", f"/v1/secrets/{_quote(name)}")


class Projects(_Resource):
    async def deploy(self, path_or_zip: str | os.PathLike[str] | bytes, name: str | None = None, *, validate: bool = True) -> Deployment:
        """Upload a code project (``POST /v1/projects``, multipart ``archive``). A directory is validated
        (manifest, ``requirements.lock``, dry import of the entrypoint) and packaged first (``validate=False``
        skips the dry import); a ``.zip`` path or bytes is uploaded as is. The platform builds the environment
        from the lock file and registers the agent under ``name`` (default: the manifest's ``project.name``)."""
        if isinstance(path_or_zip, (bytes, bytearray)):
            archive, filename, project_name = bytes(path_or_zip), "project.zip", name
        else:
            p = os.fspath(path_or_zip)
            if os.path.isdir(p):
                manifest, archive = prepare_project(p, dry_import=validate)
                filename, project_name = f"{manifest.project.name}.zip", name or manifest.project.name
            else:
                with open(p, "rb") as fh:
                    archive = fh.read()
                filename, project_name = os.path.basename(p), name
        data = {"name": project_name} if project_name else None
        response = await self._t.json(
            "POST", "/v1/projects", files={"archive": (filename, archive, "application/zip")}, data=data
        )
        deployment = Deployment.model_validate(response)
        if deployment.version is None and isinstance(response, dict):
            listed = response.get("versions")
            numbers: builtins.list[int] = (
                [n for v in listed if isinstance(v, dict) and isinstance(n := v.get("version"), int)]
                if isinstance(listed, builtins.list)
                else []
            )
            if numbers:
                deployment.version = max(numbers)
        deployment._projects = self
        return deployment

    async def list(self, limit: int = 50, cursor: str | None = None) -> Page[Project]:
        return _page(await self._t.json("GET", "/v1/projects", params={"limit": limit, "cursor": cursor}), Project)

    async def get(self, id: str) -> Project:
        """The project with its versions."""
        return Project.model_validate(await self._t.json("GET", f"/v1/projects/{_quote(id)}"))

    async def delete(self, id: str) -> None:
        await self._t.json("DELETE", f"/v1/projects/{_quote(id)}")

    async def versions(self, id: str) -> builtins.list[ProjectVersion]:
        data = await self._t.json("GET", f"/v1/projects/{_quote(id)}/versions")
        return [ProjectVersion.model_validate(v) for v in _items(data)]

    async def get_version(self, id: str, n: int) -> ProjectVersion:
        """One version, with its build log."""
        return ProjectVersion.model_validate(await self._t.json("GET", f"/v1/projects/{_quote(id)}/versions/{n}"))

    async def rollback(self, id: str, version: int) -> Project:
        """Make an earlier ``ready`` version live."""
        return Project.model_validate(await self._t.json("POST", f"/v1/projects/{_quote(id)}/rollback", json={"version": version}))

    async def logs(self, id: str, version: int | None = None) -> LogChunk:
        """The build log of a version (default: the live version, else the newest)."""
        if version is None:
            project = await self.get(id)
            version = project.live_version
            if version is None:
                numbers = [v.version for v in (project.versions or await self.versions(id))]
                if not numbers:
                    return LogChunk()
                version = max(numbers)
        found = await self.get_version(id, version)
        return LogChunk(lines=(found.build_log or "").splitlines(), status=found.status)


class Conversations(_Resource):
    async def create(self, agent_id: str) -> Conversation:
        return Conversation.model_validate(await self._t.json("POST", "/v1/conversations", json={"agent_id": agent_id}))

    async def get(self, id: str) -> Conversation:
        return Conversation.model_validate(await self._t.json("GET", f"/v1/conversations/{_quote(id)}"))


class Models(_Resource):
    async def list(self) -> builtins.list[ModelInfo]:
        """The configured model aliases (no secrets)."""
        return [ModelInfo.model_validate(m) for m in _items(await self._t.json("GET", "/v1/models"))]


class Budgets(_Resource):
    async def list(self) -> builtins.list[dict[str, Any]]:
        """Budget windows with their usage."""
        return [dict(w) for w in _items(await self._t.json("GET", "/v1/budgets"))]


# --------------------------------------------------------------------------- client


class Client:
    """The AgentBuilder API. ``Client(base_url, api_key)``; every endpoint is one method on a resource group
    (``client.runs.create(...)``, ``client.approvals.decide(...)``). Async first; ``client.sync()`` gives a
    synchronous view."""

    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr | None = None,
        *,
        timeout_s: float = 30.0,
        retry: RetryPolicy | None = None,
        client: httpx.AsyncClient | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._t = Transport(base_url, api_key, timeout_s=timeout_s, retry=retry, client=client, clock=clock)
        self.agents = Agents(self._t)
        self.runs = Runs(self._t)
        self.approvals = Approvals(self._t)
        self.tools = Tools(self._t)
        self.secrets = Secrets(self._t)
        self.projects = Projects(self._t)
        self.conversations = Conversations(self._t)
        self.models = Models(self._t)
        self.budgets = Budgets(self._t)

    @property
    def base_url(self) -> str:
        return self._t.base_url

    async def health(self) -> dict[str, Any]:
        """``GET /health``."""
        out = await self._t.json("GET", "/health")
        return out if isinstance(out, dict) else {"status": out}

    async def version(self) -> dict[str, Any]:
        """``GET /v1/version``: the service version, the SDK version it runs and the supported MCP revisions."""
        out = await self._t.json("GET", "/v1/version")
        return out if isinstance(out, dict) else {"version": out}

    def agent(self, agent_id: str) -> RemoteAgent:
        """A :class:`~atliq.agents.remote.RemoteAgent` for a deployed agent (implements ``AgentLike``)."""
        from atliq.agents.remote import RemoteAgent

        return RemoteAgent(self, agent_id)

    def sync(self) -> Any:
        """A synchronous view: ``Client(...).sync().runs.create(...)`` blocks and returns the result."""
        return SyncProxy(self)

    async def aclose(self) -> None:
        await self._t.aclose()

    async def __aenter__(self) -> Client:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    def __repr__(self) -> str:
        return f"Client(base_url={self.base_url!r})"
