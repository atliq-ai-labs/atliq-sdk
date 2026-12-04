"""Shared HTTP transport for the product clients (AgentBuilder and Enterprise RAG).

One place for: authentication, opt-in retries, error mapping, SSE parsing, ``Page`` and a
generic synchronous proxy. The clients mirror the platform APIs and do no client-side validation of
request contents.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import random
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import httpx
from pydantic import BaseModel, Field, SecretStr

from atliq.agents.retry import RetryPolicy, is_retryable, retry_after_of
from atliq.clock import Clock, SystemClock
from atliq.connectors.base import run_sync
from atliq.errors import (
    APIError,
    AuthError,
    ConflictError,
    ConnectionFailed,
    ForbiddenError,
    NotFoundError,
    RateLimitError,
    ServerError,
    Timeout,
    ValidationError,
)

__all__ = [
    "Page",
    "SSEEvent",
    "SyncProxy",
    "Transport",
    "error_from_response",
    "parse_sse_lines",
]

T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    """A page of a listing. Pass ``next_cursor`` as ``cursor`` to get the next one."""

    items: list[T] = Field(default_factory=list)
    next_cursor: str | None = None


@dataclass
class SSEEvent:
    event: str
    data: str
    id: str | None = None

    def json(self) -> Any:
        return json.loads(self.data)


def parse_sse_lines(lines: Iterable[str]) -> Iterable[SSEEvent]:
    """Parse server-sent-event lines into events (comments and keep-alives are skipped)."""
    event = "message"
    data: list[str] = []
    last_id: str | None = None
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data:
                yield SSEEvent(event, "\n".join(data), last_id)
            event, data = "message", []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if field == "event":
            event = value
        elif field == "data":
            data.append(value)
        elif field == "id":
            last_id = value
    if data:
        yield SSEEvent(event, "\n".join(data), last_id)


def _body_fields(response: httpx.Response) -> tuple[str | None, str, Any, str | None, dict[str, Any]]:
    """``(code, message, details, request_id, raw)`` from an error body, tolerating several shapes:
    ``{"error": {...}}``, ``{"code", "message", "details"}`` and FastAPI's ``{"detail": ...}``."""
    request_id = response.headers.get("x-request-id")
    try:
        body = response.json()
    except ValueError:
        return None, response.text[:500], None, request_id, {}
    if not isinstance(body, dict):
        return None, str(body)[:500], body, request_id, {}
    err: dict[str, Any] = body["error"] if isinstance(body.get("error"), dict) else body
    code = err.get("code")
    message = err.get("message")
    details = err.get("details")
    if message is None and "detail" in body:
        detail = body["detail"]
        if isinstance(detail, list):
            details, message = detail, "request validation failed"
        elif isinstance(detail, dict):
            code = code or detail.get("code")
            message = detail.get("message") or json.dumps(detail)
            details = detail.get("details")
        else:
            message = str(detail)
    request_id = str(err.get("request_id") or body.get("request_id") or request_id or "") or None
    return (str(code) if code is not None else None), str(message or response.reason_phrase or ""), details, request_id, err


def error_from_response(response: httpx.Response) -> APIError:
    """Map a non-2xx response to the SDK's exception."""
    status = response.status_code
    code, message, details, request_id, raw = _body_fields(response)
    if status == 401:
        return AuthError(status, code, message, details, request_id)
    if status == 403:
        return ForbiddenError(
            status, code or "FORBIDDEN", message, details, request_id,
            required_role=raw.get("required_role") or (details.get("required_role") if isinstance(details, dict) else None),
        )
    if status == 404:
        return NotFoundError(status, code, message, details, request_id)
    if status == 409:
        return ConflictError(status, code, message, details, request_id)
    if status == 422:
        return ValidationError(status, code, message, details, request_id)
    if status == 429:
        retry_after: float | None = None
        header = response.headers.get("retry-after")
        if header:
            try:
                retry_after = float(header)
            except ValueError:
                retry_after = None
        if retry_after is None and isinstance(raw.get("retry_after"), (int, float)):
            retry_after = float(raw["retry_after"])
        return RateLimitError(status, code, message, details, request_id, retry_after=retry_after)
    if status >= 500:
        return ServerError(status, code, message, details, request_id)
    return APIError(status, code, message, details, request_id)


class Transport:
    """An authenticated async HTTP client with opt-in retries and error mapping.

    ``api_key`` is sent as ``Authorization: Bearer <key>`` (``auth_header`` changes the header; an
    ``X-API-Key`` style header takes the bare key with ``auth_scheme=None``). Nothing is retried unless
    ``retry`` is given.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
        client: httpx.AsyncClient | None = None,
        retry: RetryPolicy | None = None,
        clock: Clock | None = None,
        auth_header: str = "Authorization",
        auth_scheme: str | None = "Bearer",
        rng: random.Random | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._key = api_key if isinstance(api_key, SecretStr) or api_key is None else SecretStr(api_key)
        self.headers = dict(headers or {})
        self.timeout_s = timeout_s
        self._client = client
        self._owns_client = client is None
        self.retry = retry
        self.clock: Clock = clock or SystemClock()
        self.auth_header = auth_header
        self.auth_scheme = auth_scheme
        self._rng = rng

    def __repr__(self) -> str:
        return f"Transport(base_url={self.base_url!r})"  # never shows the key

    def _headers(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        h = {"Accept": "application/json", **self.headers, **(extra or {})}
        if self._key is not None:
            secret = self._key.get_secret_value()
            h[self.auth_header] = f"{self.auth_scheme} {secret}" if self.auth_scheme else secret
        return h

    async def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient()
        return self._client

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        json: Any = None,
        data: Mapping[str, Any] | None = None,
        files: Any = None,
        headers: Mapping[str, str] | None = None,
        content: bytes | None = None,
        timeout_s: float | None = None,
    ) -> httpx.Response:
        """One request (with retries only if a policy was given). Non-2xx raises the mapped ``APIError``;
        transport failures raise ``Timeout`` or ``ConnectionFailed``."""
        url = path if path.startswith(("http://", "https://")) else f"{self.base_url}/{path.lstrip('/')}"
        clean_params = {k: v for k, v in (params or {}).items() if v is not None} or None
        attempt = 1
        while True:
            try:
                client = await self._http()
                response = await client.request(
                    method,
                    url,
                    params=clean_params,
                    json=json,
                    data=data,
                    files=files,
                    content=content,
                    headers=self._headers(headers),
                    timeout=timeout_s or self.timeout_s,
                )
                if response.status_code >= 400:
                    raise error_from_response(response)
                return response
            except httpx.TimeoutException as exc:
                err: Exception = Timeout(f"{method} {url} timed out")
                err.__cause__ = exc
            except httpx.TransportError as exc:
                err = ConnectionFailed(f"{method} {url} failed: {exc}")
                err.__cause__ = exc
            except APIError as exc:
                err = exc
            if self.retry is None or attempt >= self.retry.max_attempts or not is_retryable(err, self.retry):
                raise err
            delay = self.retry.backoff.delay(attempt, self._rng)
            if self.retry.respect_retry_after:
                delay = max(delay, retry_after_of(err) or 0.0)
            await self.clock.sleep(delay)
            attempt += 1

    async def json(self, method: str, path: str, **kw: Any) -> Any:
        response = await self.request(method, path, **kw)
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    async def stream_sse(
        self, method: str, path: str, *, params: Mapping[str, Any] | None = None, json: Any = None, headers: Mapping[str, str] | None = None
    ) -> AsyncIterator[SSEEvent]:
        """Server-sent events from an endpoint (the platform's run events)."""
        url = path if path.startswith(("http://", "https://")) else f"{self.base_url}/{path.lstrip('/')}"
        client = await self._http()
        try:
            async with client.stream(
                method,
                url,
                params={k: v for k, v in (params or {}).items() if v is not None} or None,
                json=json,
                headers=self._headers({"Accept": "text/event-stream", **(headers or {})}),
                timeout=httpx.Timeout(self.timeout_s, read=None),
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise error_from_response(response)
                buffer: list[str] = []
                async for line in response.aiter_lines():
                    if line == "":
                        for ev in parse_sse_lines([*buffer, ""]):
                            yield ev
                        buffer = []
                    else:
                        buffer.append(line)
                if buffer:
                    for ev in parse_sse_lines([*buffer, ""]):
                        yield ev
        except httpx.TimeoutException as exc:
            raise Timeout(f"{method} {url} timed out") from exc
        except httpx.TransportError as exc:
            raise ConnectionFailed(f"{method} {url} failed: {exc}") from exc

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None


class SyncProxy:
    """Synchronous view of an async client: coroutine methods run to completion, async generators
    are collected into lists, and nested resources (``client.collections``) are wrapped too."""

    def __init__(self, target: Any) -> None:
        object.__setattr__(self, "_target", target)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if inspect.iscoroutinefunction(attr):
            return lambda *a, **kw: run_sync(attr(*a, **kw))
        if inspect.isasyncgenfunction(attr):

            def collect(*a: Any, **kw: Any) -> list[Any]:
                async def gather() -> list[Any]:
                    return [x async for x in attr(*a, **kw)]

                return run_sync(gather())

            return collect
        if callable(attr) or name.startswith("_") or isinstance(attr, (str, int, float, bool, bytes, type(None), dict, list, tuple)):
            return attr
        return SyncProxy(attr)

    def __repr__(self) -> str:
        return f"SyncProxy({self._target!r})"


_ = asyncio
