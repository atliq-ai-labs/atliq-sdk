"""MCP over Streamable HTTP: every MCP tool becomes a :class:`Tool`.

This is a small built-in client (``initialize``, ``tools/list``, ``tools/call``) that speaks JSON-RPC over
HTTP POST and accepts both JSON and SSE responses. It negotiates the protocol revision, trying
``2026-07-28`` first and falling back to ``2025-11-25``. Calls carry the same headers as REST calls, and put
the idempotency key, ``traceparent`` and the signed principal in ``_meta``.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import Field, SecretStr

from atliq.agents.context import RunContext
from atliq.agents.rest import call_headers
from atliq.agents.tools import SideEffects, Tool
from atliq.connectors.base import Toolkit
from atliq.connectors.config import ConnectorConfig, HealthStatus
from atliq.errors import ConnectorError, ToolError
from atliq.version import __version__

__all__ = ["McpClient", "McpTool", "McpToolkit", "PROTOCOL_VERSIONS", "expand_mcp_url"]

PROTOCOL_VERSIONS = ("2026-07-28", "2025-11-25")


def expand_mcp_url(url: str) -> str:
    """``mcp://host:port/path`` is shorthand for ``http://host:port/path``."""
    if url.startswith("mcp://"):
        return "http://" + url[len("mcp://") :]
    if url.startswith("mcps://"):
        return "https://" + url[len("mcps://") :]
    return url


class McpClient:
    """JSON-RPC over Streamable HTTP."""

    def __init__(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.url = expand_mcp_url(url)
        self.headers = dict(headers or {})
        self._client = client
        self._owns_client = client is None
        self.timeout_s = timeout_s
        self._ids = itertools.count(1)
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self.server_info: dict[str, Any] = {}

    async def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client

    def _base_headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **self.headers}
        if self.protocol_version:
            h["MCP-Protocol-Version"] = self.protocol_version
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        return h

    @staticmethod
    def _parse_body(response: httpx.Response, request_id: int | None) -> dict[str, Any]:
        ctype = response.headers.get("content-type", "")
        if "text/event-stream" in ctype:
            for block in response.text.split("\n\n"):
                data_lines = [ln[5:].strip() for ln in block.splitlines() if ln.startswith("data:")]
                if not data_lines:
                    continue
                try:
                    msg = json.loads("\n".join(data_lines))
                except json.JSONDecodeError:
                    continue
                if isinstance(msg, dict) and msg.get("id") == request_id:
                    return msg
            raise ConnectorError("MCP server closed the stream without a response", retryable=True)
        try:
            msg = response.json()
        except ValueError as exc:
            raise ConnectorError(f"MCP server returned invalid JSON: {response.text[:200]}") from exc
        if isinstance(msg, list):  # a batch response: find ours
            msg = next((m for m in msg if m.get("id") == request_id), {})
        return msg  # type: ignore[no-any-return]

    async def rpc(
        self, method: str, params: dict[str, Any] | None = None, *, extra_headers: dict[str, str] | None = None
    ) -> Any:
        request_id = next(self._ids)
        body = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}}
        client = await self._http()
        response = await client.post(
            self.url, json=body, headers={**self._base_headers(), **(extra_headers or {})}, timeout=self.timeout_s
        )
        if response.status_code >= 400:
            raise ConnectorError(
                f"MCP server returned {response.status_code}: {response.text[:300]}",
                retryable=response.status_code == 429 or response.status_code >= 500,
            )
        sid = response.headers.get("mcp-session-id")
        if sid:
            self.session_id = sid
        msg = self._parse_body(response, request_id)
        if "error" in msg:
            err = msg["error"] or {}
            raise ConnectorError(f"MCP error {err.get('code')}: {err.get('message')}")
        return msg.get("result")

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        client = await self._http()
        body: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params:
            body["params"] = params
        response = await client.post(self.url, json=body, headers=self._base_headers(), timeout=self.timeout_s)
        if response.status_code >= 400:
            raise ConnectorError(f"MCP server returned {response.status_code} for {method}")

    async def initialize(self) -> dict[str, Any]:
        """Negotiate the revision and open the session."""
        last: Exception | None = None
        for version in PROTOCOL_VERSIONS:
            self.protocol_version = None
            try:
                result = await self.rpc(
                    "initialize",
                    {
                        "protocolVersion": version,
                        "capabilities": {},
                        "clientInfo": {"name": "atliq-sdk", "version": __version__},
                    },
                )
            except ConnectorError as exc:
                last = exc
                continue
            agreed = (result or {}).get("protocolVersion", version)
            if agreed not in PROTOCOL_VERSIONS:
                last = ConnectorError(f"MCP server speaks unsupported revision {agreed}")
                continue
            self.protocol_version = agreed
            self.server_info = (result or {}).get("serverInfo", {})
            await self.notify("notifications/initialized")
            return dict(result or {})
        raise ConnectorError(f"MCP initialize failed: {last}")

    async def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            result = await self.rpc("tools/list", {"cursor": cursor} if cursor else {})
            tools.extend((result or {}).get("tools", []))
            cursor = (result or {}).get("nextCursor")
            if not cursor:
                return tools

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        meta: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"name": name, "arguments": arguments}
        if meta:
            params["_meta"] = meta
        return dict((await self.rpc("tools/call", params, extra_headers=extra_headers)) or {})

    async def close(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None


class McpTool(Tool):
    """One tool of an MCP server."""

    def __init__(self, client: McpClient, remote_name: str, definition: dict[str, Any], prefix: str = "", **options: Any) -> None:
        annotations = definition.get("annotations") or {}
        read_only = bool(annotations.get("readOnlyHint", False))
        side_effects: SideEffects = "read" if read_only else "write"
        schema = definition.get("inputSchema") or {"type": "object", "properties": {}}
        if schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}
        super().__init__(
            prefix + remote_name,
            definition.get("description") or definition.get("title") or "",
            schema,
            side_effects=options.pop("side_effects", side_effects),
            idempotent=options.pop("idempotent", True if annotations.get("idempotentHint") else None),
            **options,
        )
        self._client = client
        self.remote_name = remote_name

    async def call(self, ctx: RunContext[Any], arguments: dict[str, Any]) -> Any:
        meta: dict[str, Any] = {"atliq/run-id": ctx.run_id, "atliq/step-id": ctx.step_id, "atliq/attempt": ctx.attempt}
        if self.sends_idempotency_key and ctx.idempotency_key:
            meta["atliq/idempotency-key"] = ctx.idempotency_key
        if ctx.traceparent:
            meta["traceparent"] = ctx.traceparent
        if self.forward_principal and ctx.principal_token:
            meta["atliq/principal"] = ctx.principal_token
        result = await self._client.call_tool(self.remote_name, arguments, meta, call_headers(self, ctx))
        text_parts = [c.get("text", "") for c in result.get("content", []) if c.get("type") == "text"]
        if result.get("isError"):
            raise ToolError("\n".join(text_parts) or "MCP tool reported an error")
        if result.get("structuredContent") is not None:
            return result["structuredContent"]
        if len(text_parts) == 1:
            return text_parts[0]
        return "\n".join(text_parts) if text_parts else None


class McpToolkit(Toolkit):
    """``{toolkit: mcp, config: {url, headers, tool_prefix}}``: every tool of an MCP server.

    Tools are discovered in ``setup`` (the agent runs it before the first run), not at construction or import.
    """

    name = "mcp"
    version = "1.0.0"
    capabilities = {"tools": "discovered"}

    class Config(ConnectorConfig):
        url: str
        headers: dict[str, SecretStr] = Field(default_factory=dict)
        tool_prefix: str | None = None
        timeout_s: float = 30.0
        forward_principal: bool = False
        send_idempotency_key: bool = False

    def __init__(self, config: ConnectorConfig | dict[str, Any] | None = None, *, client: httpx.AsyncClient | None = None, **kw: Any) -> None:
        super().__init__(config, **kw)
        self._http_client = client
        self._mcp: McpClient | None = None
        self._tools: list[Tool] = []

    async def setup(self) -> None:
        cfg: Any = self.config
        self._mcp = McpClient(
            cfg.url,
            {k: v.get_secret_value() for k, v in cfg.headers.items()},
            client=self._http_client,
            timeout_s=cfg.timeout_s,
        )
        await self._mcp.initialize()
        self._tools = [
            McpTool(
                self._mcp,
                d["name"],
                d,
                prefix=cfg.tool_prefix or "",
                forward_principal=cfg.forward_principal,
                send_idempotency_key=cfg.send_idempotency_key,
                timeout_s=cfg.timeout_s,
            )
            for d in await self._mcp.list_tools()
        ]

    def tools(self) -> Sequence[Tool]:
        return list(self._tools)

    async def health(self) -> HealthStatus:
        if self._mcp is None:
            return HealthStatus(ok=False, detail="not set up")
        try:
            await self._mcp.rpc("ping")
        except ConnectorError as exc:
            return HealthStatus(ok=False, detail=str(exc))
        return HealthStatus(ok=True)

    async def close(self) -> None:
        if self._mcp is not None:
            await self._mcp.close()
            self._mcp = None
            self._tools = []


def _unused() -> Sequence[Any]:  # pragma: no cover - keeps ``Sequence`` imported for annotations above
    return ()
