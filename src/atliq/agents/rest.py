"""``RestTool`` and the ``rest`` toolkit.

Every REST call carries ``X-Atliq-Run-Id``, ``X-Atliq-Step-Id``, ``X-Atliq-Attempt`` and, for tools that can
change state, ``Idempotency-Key``; a ``traceparent`` is propagated, and tools with ``forward_principal=True``
also send ``X-Atliq-Principal``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

import httpx
from pydantic import BaseModel, Field, SecretStr

from atliq.agents.context import RunContext
from atliq.agents.retry import RetryPolicy
from atliq.agents.tools import SideEffects, Tool
from atliq.agents.workflow.expressions import ExpressionError, render_value
from atliq.connectors.base import Toolkit
from atliq.connectors.config import ConnectorConfig
from atliq.errors import ToolError

__all__ = ["HttpToolError", "RestTool", "RestToolConfig", "RestToolkit", "call_headers", "select_path"]

_NO_BODY = {"GET", "HEAD", "DELETE", "OPTIONS"}
_URL_PARAM = re.compile(r"(?<!\{)\{(\w+)\}(?!\})")  # {param}, but not the {{ ... }} of a template
_ARG_REF = re.compile(r"args\.(\w+)")
_PATH_TOKEN = re.compile(r"""\.(\*|[A-Za-z_][\w-]*)|\[(\*|-?\d+|'[^']*'|"[^"]*")\]""")

Secrets = Mapping[str, str] | Callable[[], Mapping[str, str]]


def select_path(data: Any, path: str) -> Any:
    """Select part of a JSON value with a small JSONPath subset: ``$``, ``.key``, ``['key']``, ``[0]`` (negative
    indexes count from the end) and ``.*`` / ``[*]``. A path with a wildcard returns a list; any other path
    returns the one value it names, or ``None`` when nothing matches."""
    rest = path.strip()
    if rest.startswith("$"):
        rest = rest[1:]
    elif rest and not rest.startswith((".", "[")):
        rest = "." + rest
    nodes: list[Any] = [data]
    multi = False
    pos = 0
    while pos < len(rest):
        match = _PATH_TOKEN.match(rest, pos)
        if match is None:
            raise ToolError(f"unsupported response_path {path!r}")
        pos = match.end()
        key: str | None = None
        index: int | None = None
        if match.group(1) is not None:
            key = match.group(1)
        else:
            token = match.group(2)
            if token == "*":
                key = "*"
            elif token[0] in "'\"":
                key = token[1:-1]
            else:
                index = int(token)
        found: list[Any] = []
        for node in nodes:
            if key == "*":
                multi = True
                found.extend(node.values() if isinstance(node, dict) else node if isinstance(node, list) else [])
            elif key is not None:
                if isinstance(node, dict) and key in node:
                    found.append(node[key])
            elif isinstance(node, list) and index is not None and -len(node) <= index < len(node):
                found.append(node[index])
        nodes = found
    if multi:
        return nodes
    return nodes[0] if nodes else None


class HttpToolError(ToolError):
    """A tool's HTTP call returned a non-2xx status. Retries are decided by ``RetryPolicy.retry_on``
    (``Http5xx``, ``Http429``) from ``status``; ``retry_after`` carries the ``Retry-After`` header."""

    def __init__(self, message: str, status: int, retry_after: float | None = None) -> None:
        super().__init__(message, retryable=False)
        self.status = status
        self.retry_after = retry_after


def call_headers(tool: Tool, ctx: RunContext[Any]) -> dict[str, str]:
    """The headers every REST and MCP call carries."""
    headers = {
        "X-Atliq-Run-Id": ctx.run_id,
        "X-Atliq-Step-Id": ctx.step_id,
        "X-Atliq-Attempt": str(ctx.attempt),
    }
    if tool.sends_idempotency_key and ctx.idempotency_key:
        headers["Idempotency-Key"] = ctx.idempotency_key
    if ctx.traceparent:
        headers["traceparent"] = ctx.traceparent
    if tool.forward_principal and ctx.principal_token:
        headers["X-Atliq-Principal"] = ctx.principal_token
    return headers


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after")
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


class RestTool(Tool):
    """A tool that calls an HTTP endpoint.

    ``url`` may contain ``{param}`` placeholders filled from the arguments. For ``GET``, ``HEAD`` and
    ``DELETE`` the remaining arguments become the query string; otherwise they are the JSON body, or the
    rendered ``body`` template (``{"order": "{{ args.order_id }}"}``) when one is given.

    ``url``, ``headers``, ``query`` and ``body`` are templates: ``{{ args.name }}`` is an argument (URL-encoded
    inside ``url``) and ``{{ secrets.name }}`` a secret, looked up in ``secrets`` (a mapping, or a function
    returning one so values are read at call time) and never written to errors or logs. A ``query`` template
    replaces the "remaining arguments" query string. ``response_path`` (a JSONPath such as ``$.data.items``,
    see :func:`select_path`) selects a part of a JSON response.
    """

    def __init__(
        self,
        name: str,
        method: str,
        url: str,
        params_schema: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        body: dict[str, Any] | None = None,
        *,
        description: str = "",
        client: httpx.AsyncClient | None = None,
        timeout_s: float = 30.0,
        retry: RetryPolicy | None = None,
        side_effects: SideEffects | None = None,
        idempotent: bool | None = None,
        requires_approval: Any = False,
        forward_principal: bool = False,
        send_idempotency_key: bool = False,
        sequential: bool = False,
        query: dict[str, Any] | None = None,
        response_path: str | None = None,
        secrets: Secrets | None = None,
    ) -> None:
        method = method.upper()
        super().__init__(
            name,
            description,
            params_schema or {"type": "object", "properties": {}},
            timeout_s=timeout_s,
            retry=retry,
            side_effects=side_effects or ("read" if method in ("GET", "HEAD", "OPTIONS") else "write"),
            idempotent=idempotent,
            requires_approval=requires_approval,
            forward_principal=forward_principal,
            send_idempotency_key=send_idempotency_key,
            sequential=sequential,
        )
        self.method = method
        self.url = url
        self.headers = dict(headers or {})
        self.body = body
        self.query = dict(query) if query is not None else None
        self.response_path = response_path
        self._secrets = secrets
        self._client = client

    def _render(self, value: Any, variables: dict[str, Any]) -> Any:
        try:
            return render_value(value, variables)
        except ExpressionError as exc:  # the message names the missing name, never a value
            raise ToolError(f"tool '{self.name}': cannot render its configuration: {exc}") from exc

    def _secret_values(self) -> dict[str, str]:
        source = self._secrets() if callable(self._secrets) else self._secrets
        return dict(source or {})

    async def call(self, ctx: RunContext[Any], arguments: dict[str, Any]) -> Any:
        args = dict(arguments)
        secrets = self._secret_values()
        variables: dict[str, Any] = {"args": arguments, "input": arguments, "secrets": secrets}
        url = self.url
        for placeholder in _URL_PARAM.findall(url):
            if placeholder not in args:
                raise ToolError(f"missing argument '{placeholder}' for url {self.url}")
            url = url.replace("{" + placeholder + "}", quote(str(args.pop(placeholder)), safe=""))
        if "{{" in url:
            for ref in _ARG_REF.findall(url):
                args.pop(ref, None)  # used in the path: not repeated in the query string or body
            quoted = {k: quote(str(v), safe="") for k, v in arguments.items()}
            url = str(self._render(url, {"args": quoted, "secrets": secrets}))
        headers = {**{k: str(self._render(v, variables)) for k, v in self.headers.items()}, **call_headers(self, ctx)}
        params: dict[str, Any] | None = None
        json_body: Any = None
        if self.query is not None:
            rendered_query = self._render(self.query, variables)
            params = {k: v for k, v in rendered_query.items() if v is not None} or None
        if self.method in _NO_BODY:
            if self.query is None:
                params = {k: v for k, v in args.items() if v is not None} or None
        elif self.body is not None:
            json_body = self._render(self.body, variables)
        else:
            json_body = args
        if "?" in url:  # a query string written into the URL is kept (httpx would replace it with ``params``)
            url, _, fixed = url.partition("?")
            params = {**dict(httpx.QueryParams(fixed)), **(params or {})} or None
        request = dict(method=self.method, url=url, params=params, json=json_body, headers=headers, timeout=self.timeout_s)
        if self._client is not None:
            response = await self._client.request(**request)
        else:
            async with httpx.AsyncClient() as client:
                response = await client.request(**request)
        if response.status_code >= 400:
            raise HttpToolError(
                f"{self.method} {self.url} returned {response.status_code}: {response.text[:300]}",
                response.status_code,
                _retry_after(response),
            )
        if response.status_code == 204 or not response.content:
            return None
        if "json" in response.headers.get("content-type", ""):
            try:
                parsed = response.json()
            except ValueError:
                return response.text
            return select_path(parsed, self.response_path) if self.response_path else parsed
        return response.text


class RestToolConfig(BaseModel):
    name: str
    method: str = "GET"
    url: str
    description: str = ""
    params_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    headers: dict[str, SecretStr] = Field(default_factory=dict)
    body: dict[str, Any] | None = None
    query: dict[str, Any] | None = None
    response_path: str | None = None
    side_effects: SideEffects | None = None
    idempotent: bool | None = None
    timeout_s: float = 30.0
    forward_principal: bool = False
    send_idempotency_key: bool = False


class RestToolkit(Toolkit):
    """``{toolkit: rest, config: {tools: [...]}}``: REST tools described in configuration."""

    name = "rest"
    version = "1.0.0"
    capabilities = {"tools": "static"}

    class Config(ConnectorConfig):
        tools: list[RestToolConfig] = Field(default_factory=list)
        base_url: str | None = None

    def __init__(self, config: ConnectorConfig | dict[str, Any] | None = None, *, client: httpx.AsyncClient | None = None, **kw: Any) -> None:
        super().__init__(config, **kw)
        self._client = client

    def tools(self) -> Sequence[Tool]:
        cfg: Any = self.config
        out: list[Tool] = []
        for t in cfg.tools:
            url = t.url if re.match(r"^https?://", t.url) or not cfg.base_url else cfg.base_url.rstrip("/") + "/" + t.url.lstrip("/")
            out.append(
                RestTool(
                    t.name,
                    t.method,
                    url,
                    t.params_schema,
                    {k: v.get_secret_value() for k, v in t.headers.items()},
                    t.body,
                    query=t.query,
                    response_path=t.response_path,
                    description=t.description,
                    client=self._client,
                    timeout_s=t.timeout_s,
                    side_effects=t.side_effects,
                    idempotent=t.idempotent,
                    forward_principal=t.forward_principal,
                    send_idempotency_key=t.send_idempotency_key,
                )
            )
        return out
