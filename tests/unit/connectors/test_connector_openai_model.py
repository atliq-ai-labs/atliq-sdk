"""``OpenAICompatible`` as a ``ModelConnector``: registry identity, wire format, errors, streaming, spans."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
import respx

from atliq.agents.models import OpenAICompatible
from atliq.agents.models.base import Message, ModelSettings, ToolSpec
from atliq.connectors import ModelConnector, registry
from atliq.errors import ConnectionFailed, ModelError, Timeout
from atliq.testing import ModelConnectorTests
from atliq.testing.connectors import capture_connector_spans

BASE = "http://llm.test/v1"
KEY = "sk-live-secret-key-98765"

COMPLETION = {
    "model": "gpt-test",
    "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
}

SSE = (
    'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
    'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_9","function":{"name":"add","arguments":"{\\"a\\":"}}]}}]}\n\n'
    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]}}]}\n\n'
    'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n\n'
    'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3}}\n\n'
    "data: [DONE]\n\n"
)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


class TestIdentity:
    def test_is_a_model_connector_registered_as_openai_compatible(self) -> None:
        assert issubclass(OpenAICompatible, ModelConnector)
        assert registry.get("model", "openai_compatible") is OpenAICompatible
        assert OpenAICompatible.identity() == "openai_compatible"

    def test_name_is_the_model_name_on_instances(self) -> None:
        m = OpenAICompatible(BASE, KEY, "gpt-test")
        assert m.name == "gpt-test"
        assert OpenAICompatible(BASE).name == "default"

    def test_keeps_the_documented_constructor_and_attributes(self) -> None:
        client = httpx.AsyncClient()
        m = OpenAICompatible(
            base_url=BASE + "/",
            api_key=KEY,
            model="m",
            timeout_s=5,
            headers={"X-Team": "a"},
            client=client,
            supports_native_output=False,
            extra_body={"top_p": 0.5},
        )
        assert (m.base_url, m.timeout_s, m.headers, m.supports_native_output, m.extra_body) == (
            BASE,
            5.0,
            {"X-Team": "a"},
            False,
            {"top_p": 0.5},
        )
        assert m._client is client

    def test_secrets_stay_out_of_repr_and_config(self) -> None:
        m = OpenAICompatible(BASE, KEY, "m", headers={"Authorization": "Bearer header-secret-123"})
        for text in (repr(m), str(m), repr(m.config), m.config.model_dump_json()):
            assert KEY not in text and "header-secret-123" not in text

    def test_create_through_the_registry_resolves_env(self) -> None:
        reg = registry.ConnectorRegistry(env={"LLM_KEY": KEY})
        m = reg.create("model", "openai_compatible", {"base_url": BASE, "api_key": "${LLM_KEY}", "model": "gpt-test"})
        assert isinstance(m, OpenAICompatible) and m.name == "gpt-test"
        assert m._api_key is not None and m._api_key.get_secret_value() == KEY

    def test_config_schema_is_exposed(self) -> None:
        props = registry.info("model", "openai_compatible").config_schema["properties"]  # type: ignore[index]
        assert {"base_url", "api_key", "model", "timeout_s", "headers"} <= set(props)


class TestWireFormat:
    @respx.mock
    def test_request_sends_openai_chat_completions(self) -> None:
        route = respx.post(f"{BASE}/chat/completions").mock(return_value=httpx.Response(200, json=COMPLETION))
        m = OpenAICompatible(BASE, KEY, "gpt-test", extra_body={"top_p": 0.9}, headers={"X-Team": "a"})
        tool = ToolSpec(name="add", description="Add.", parameters={"type": "object", "properties": {"a": {"type": "integer"}}})
        response = run(
            m.request(
                [Message.system("sys"), Message.user("hi")],
                [tool],
                ModelSettings(temperature=0.2, max_tokens=50, seed=7, parallel_tool_calls=False, output_schema={"type": "object"}),
            )
        )
        assert response.text == "hello" and response.usage.input_tokens == 5 and response.model == "gpt-test"
        req = route.calls.last.request
        assert req.headers["authorization"] == f"Bearer {KEY}" and req.headers["x-team"] == "a"
        body = json.loads(req.content)
        assert body["model"] == "gpt-test" and body["temperature"] == 0.2 and body["max_tokens"] == 50
        assert body["seed"] == 7 and body["parallel_tool_calls"] is False and body["top_p"] == 0.9
        assert body["tools"][0]["function"]["name"] == "add"
        assert body["response_format"]["type"] == "json_schema"
        assert body["messages"] == [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]

    @respx.mock
    def test_tool_calls_round_trip(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'}}],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        route = respx.post(f"{BASE}/chat/completions").mock(return_value=httpx.Response(200, json=payload))
        m = OpenAICompatible(BASE)
        response = run(m.request([Message.user("1+2")], [], ModelSettings()))
        assert response.tool_calls[0].name == "add" and response.tool_calls[0].arguments == {"a": 1, "b": 2}
        history = [
            Message.user("1+2"),
            Message.assistant(None, response.tool_calls),
            Message.tool("call_1", "add", "3"),
        ]
        run(m.request(history, [], ModelSettings()))
        sent = json.loads(route.calls.last.request.content)["messages"]
        assert sent[1]["tool_calls"][0]["function"]["arguments"] == '{"a": 1, "b": 2}'
        assert sent[2] == {"role": "tool", "tool_call_id": "call_1", "content": "3"}

    @respx.mock
    def test_streaming_assembles_text_tool_calls_and_usage(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(200, content=SSE, headers={"content-type": "text/event-stream"})
        )

        async def go() -> list[Any]:
            return [d async for d in OpenAICompatible(BASE).stream([Message.user("x")], [], ModelSettings())]

        deltas = run(go())
        assert "".join(d.text or "" for d in deltas) == "Hello"
        assert "".join(d.tool_call_arguments or "" for d in deltas) == '{"a":1}'
        assert any(d.usage and d.usage.input_tokens == 7 for d in deltas)
        assert any(d.finish_reason == "tool_calls" for d in deltas)


class TestFailures:
    @respx.mock
    @pytest.mark.parametrize(("status", "retryable"), [(429, True), (500, True), (503, True), (400, False), (401, False)])
    def test_http_errors_carry_status_and_retryability(self, status: int, retryable: bool) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            return_value=httpx.Response(status, json={"error": {"message": "nope"}}, headers={"retry-after": "7"})
        )
        with pytest.raises(ModelError) as exc:
            run(OpenAICompatible(BASE).request([Message.user("x")], [], ModelSettings()))
        assert exc.value.status == status and exc.value.retryable is retryable
        assert "nope" in str(exc.value) and exc.value.retry_after == 7.0

    @respx.mock
    def test_timeouts_and_connection_errors_use_sdk_exceptions(self) -> None:
        m = OpenAICompatible(BASE)
        respx.post(f"{BASE}/chat/completions").mock(side_effect=httpx.ReadTimeout("slow"))
        with pytest.raises(Timeout):
            run(m.request([Message.user("x")], [], ModelSettings()))
        respx.post(f"{BASE}/chat/completions").mock(side_effect=httpx.ConnectError("down"))
        with pytest.raises(ConnectionFailed):
            run(m.request([Message.user("x")], [], ModelSettings()))

    @respx.mock
    def test_garbage_response(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(return_value=httpx.Response(200, text="<html>"))
        with pytest.raises(ModelError, match="unexpected response"):
            run(OpenAICompatible(BASE).request([Message.user("x")], [], ModelSettings()))


class TestTracing:
    @respx.mock
    def test_request_and_stream_are_traced_as_connector_calls(self) -> None:
        respx.post(f"{BASE}/chat/completions").mock(
            side_effect=lambda req: httpx.Response(200, content=SSE, headers={"content-type": "text/event-stream"})
            if json.loads(req.content).get("stream")
            else httpx.Response(200, json=COMPLETION)
        )
        m = OpenAICompatible(BASE, KEY, "gpt-test")
        with capture_connector_spans() as exporter:
            run(m.request([Message.user("x")], [], ModelSettings()))

            async def go() -> None:
                _ = [d async for d in m.stream([Message.user("x")], [], ModelSettings())]

            run(go())
        spans = exporter.get_finished_spans()
        assert [s.name for s in spans] == ["atliq.connector model.openai_compatible"] * 2
        assert all(dict(s.attributes)["atliq.connector.name"] == "openai_compatible" for s in spans)
        assert KEY not in str([dict(s.attributes) for s in spans])


# --------------------------------------------------------------------------- the conformance suite


def _handler(request: httpx.Request) -> httpx.Response:
    if json.loads(request.content).get("stream"):
        return httpx.Response(200, content=SSE, headers={"content-type": "text/event-stream"})
    return httpx.Response(200, json=COMPLETION)


class TestOpenAICompatibleConformance(ModelConnectorTests):
    @pytest.fixture
    def connector_factory(self) -> Any:
        def build(overrides: dict[str, Any] | None = None) -> OpenAICompatible:
            kwargs: dict[str, Any] = {"base_url": BASE, "api_key": KEY, "model": "gpt-test"}
            kwargs.update(overrides or {})
            return OpenAICompatible(client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)), **kwargs)

        return build

    @pytest.fixture
    def invalid_config(self) -> dict[str, Any]:
        return {"timeout_s": "soon"}
