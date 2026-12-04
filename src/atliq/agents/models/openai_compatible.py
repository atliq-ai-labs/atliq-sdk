"""``OpenAICompatible``: ``/chat/completions`` with native tool calling and JSON-schema output."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
from pydantic import Field, SecretStr

from atliq.agents.models.base import (
    Message,
    ModelDelta,
    ModelResponse,
    ModelSettings,
    ToolCall,
    ToolSpec,
    Usage,
)
from atliq.connectors.base import ModelConnector
from atliq.connectors.config import ConnectorConfig
from atliq.errors import ConnectionFailed, ModelError, Timeout

__all__ = ["OpenAICompatible"]


def _to_wire(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.role == "tool":
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.text})
        elif m.role == "assistant" and m.tool_calls:
            out.append(
                {
                    "role": "assistant",
                    "content": m.content if m.content else None,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                        }
                        for tc in m.tool_calls
                    ],
                }
            )
        else:
            out.append({"role": m.role, "content": m.content if m.content is not None else ""})
    return out


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {"__invalid_json__": str(raw)}
    return value if isinstance(value, dict) else {"value": value}


class OpenAICompatible(ModelConnector):
    """Talks to any server that implements the OpenAI chat completions API (a gateway, vLLM, Ollama...).

    ``supports_native_output`` says whether the server honours ``response_format`` JSON schemas; when it
    does not, the agent asks for structured output through a ``final_result`` tool instead.

    As a connector it is registered as ``model`` / ``openai_compatible``. On an instance ``name`` is the model
    name (the ``Model`` protocol), while ``connector_name`` carries the registered identity.
    """

    connector_name = "openai_compatible"
    version = "1.0.0"
    capabilities = {"tools": True, "streaming": True, "native_output": True}

    class Config(ConnectorConfig):
        base_url: str
        api_key: SecretStr | None = None
        model: str = "default"
        timeout_s: float = 60.0
        headers: dict[str, SecretStr] = Field(default_factory=dict)
        supports_native_output: bool = True
        extra_body: dict[str, Any] = Field(default_factory=dict)

    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr | None = None,
        model: str = "default",
        *,
        timeout_s: float = 60.0,
        headers: dict[str, str] | dict[str, SecretStr] | None = None,
        client: httpx.AsyncClient | None = None,
        supports_native_output: bool = True,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        cfg = self.Config(
            base_url=base_url,
            api_key=api_key if api_key else None,
            model=model,
            timeout_s=timeout_s,
            headers=dict(headers or {}),
            supports_native_output=supports_native_output,
            extra_body=dict(extra_body or {}),
        )
        super().__init__(cfg)
        self.base_url = cfg.base_url.rstrip("/")
        self._api_key = cfg.api_key
        self.name = cfg.model
        self.timeout_s = cfg.timeout_s
        self.headers = {k: v.get_secret_value() for k, v in cfg.headers.items()}
        self._client = client
        self.supports_native_output = cfg.supports_native_output
        self.extra_body = dict(cfg.extra_body)

    def __repr__(self) -> str:  # never shows the key
        return f"OpenAICompatible(base_url={self.base_url!r}, model={self.name!r})"

    # -- request building --------------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", **self.headers}
        if self._api_key is not None:
            h["Authorization"] = f"Bearer {self._api_key.get_secret_value()}"
        return h

    def _body(self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.name, "messages": _to_wire(messages), **self.extra_body}
        if tools:
            body["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools
            ]
            if settings.tool_choice in ("auto", "required", "none"):
                body["tool_choice"] = settings.tool_choice
            elif settings.tool_choice:
                body["tool_choice"] = {"type": "function", "function": {"name": settings.tool_choice}}
            if settings.parallel_tool_calls is not None:
                body["parallel_tool_calls"] = settings.parallel_tool_calls
        if settings.temperature is not None:
            body["temperature"] = settings.temperature
        if settings.max_tokens is not None:
            body["max_tokens"] = settings.max_tokens
        if settings.seed is not None:
            body["seed"] = settings.seed
        if settings.output_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": settings.output_name, "schema": settings.output_schema, "strict": False},
            }
        if stream:
            body["stream"] = True
            body["stream_options"] = {"include_usage": True}
        return body

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        message = response.text[:500]
        try:
            data = response.json()
            err = data.get("error")
            message = err.get("message", message) if isinstance(err, dict) else (err or message)
        except Exception:
            pass
        retry_after: float | None = None
        header = response.headers.get("retry-after")
        if header:
            try:
                retry_after = float(header)
            except ValueError:
                retry_after = None
        status = response.status_code
        raise ModelError(
            f"model server returned {status}: {message}",
            status=status,
            retryable=status == 429 or status >= 500,
            retry_after=retry_after,
        )

    async def _post(self, body: dict[str, Any]) -> httpx.Response:
        timeout = httpx.Timeout(self.timeout_s)
        try:
            if self._client is not None:
                return await self._client.post(
                    f"{self.base_url}/chat/completions", json=body, headers=self._headers(), timeout=timeout
                )
            async with httpx.AsyncClient() as client:
                return await client.post(
                    f"{self.base_url}/chat/completions", json=body, headers=self._headers(), timeout=timeout
                )
        except httpx.TimeoutException as exc:
            raise Timeout(f"model request timed out: {exc}") from exc
        except httpx.TransportError as exc:
            raise ConnectionFailed(f"model request failed: {exc}") from exc

    # -- protocol --------------------------------------------------------------------------------

    async def request(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse:
        response = await self._post(self._body(messages, tools, settings, stream=False))
        self._raise_for_status(response)
        try:
            data = response.json()
            choice = data["choices"][0]
            msg = choice["message"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ModelError(f"unexpected response from model server: {response.text[:200]}") from exc
        calls = [
            ToolCall(
                id=tc.get("id") or f"call_{i}",
                name=tc["function"]["name"],
                arguments=_parse_arguments(tc["function"].get("arguments")),
            )
            for i, tc in enumerate(msg.get("tool_calls") or [])
        ]
        usage_raw = data.get("usage") or {}
        usage = Usage(
            input_tokens=int(usage_raw.get("prompt_tokens", 0)),
            output_tokens=int(usage_raw.get("completion_tokens", 0)),
            model_calls=1,
        )
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return ModelResponse(
            text=content or None,
            tool_calls=calls,
            usage=usage,
            model=data.get("model", self.name),
            finish_reason=choice.get("finish_reason"),
            raw=data,
        )

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> AsyncIterator[ModelDelta]:
        body = self._body(messages, tools, settings, stream=True)
        timeout = httpx.Timeout(self.timeout_s)
        owned = self._client is None
        client = self._client or httpx.AsyncClient()
        try:
            async with client.stream(
                "POST", f"{self.base_url}/chat/completions", json=body, headers=self._headers(), timeout=timeout
            ) as response:
                if response.status_code >= 400:
                    await response.aread()
                    self._raise_for_status(response)
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    usage_raw = chunk.get("usage")
                    if usage_raw:
                        yield ModelDelta(
                            usage=Usage(
                                input_tokens=int(usage_raw.get("prompt_tokens", 0)),
                                output_tokens=int(usage_raw.get("completion_tokens", 0)),
                                model_calls=1,
                            )
                        )
                    for choice in chunk.get("choices") or []:
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            yield ModelDelta(text=delta["content"])
                        for tc in delta.get("tool_calls") or []:
                            fn = tc.get("function") or {}
                            yield ModelDelta(
                                tool_call_index=tc.get("index", 0),
                                tool_call_id=tc.get("id"),
                                tool_call_name=fn.get("name"),
                                tool_call_arguments=fn.get("arguments"),
                            )
                        if choice.get("finish_reason"):
                            yield ModelDelta(finish_reason=choice["finish_reason"])
        except httpx.TimeoutException as exc:
            raise Timeout(f"model stream timed out: {exc}") from exc
        except httpx.TransportError as exc:
            raise ConnectionFailed(f"model stream failed: {exc}") from exc
        finally:
            if owned:
                await client.aclose()
