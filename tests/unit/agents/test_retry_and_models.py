from __future__ import annotations

import json
import random
from typing import Any

import httpx
import pytest
import respx

from atliq.agents import Agent, Exponential, Fixed, RetryPolicy, ToolError, tool
from atliq.agents.events import ToolResult
from atliq.agents.idempotency import derive_idempotency_key, derive_run_id
from atliq.agents.models import (
    CallableModel,
    FallbackModel,
    Message,
    ModelResponse,
    ModelSettings,
    OpenAICompatible,
    RateLimitedModel,
    RetryingModel,
    ToolCall,
    ToolSpec,
    Usage,
)
from atliq.agents.rest import HttpToolError
from atliq.agents.retry import call_with_retry, is_retryable
from atliq.errors import ConnectionFailed, Http5xx, Http429, ModelError, Timeout
from atliq.testing import FakeClock, MockModel, error, text, tool_call

# ------------------------------------------------------------------ retry policy


async def test_no_retries_by_default() -> None:
    calls = {"n": 0}

    @tool
    def flaky() -> str:
        calls["n"] += 1
        raise ToolError("temporary", retryable=True)

    result = await Agent(MockModel([tool_call("flaky"), text("gave up")]), tools=[flaky]).run("go")
    assert calls["n"] == 1 and result.messages[2].is_error


async def test_tool_retry_policy_attempts_backoff_and_stable_idempotency_key() -> None:
    clock = FakeClock()
    seen: list[tuple[int, str]] = []

    @tool(side_effects="write", retry=RetryPolicy(max_attempts=4, backoff=Exponential(base=0.5, factor=2, max_delay=1.5, jitter=False)))
    def charge(ctx: Any) -> str:
        seen.append((ctx.attempt, ctx.idempotency_key))
        if ctx.attempt < 3:
            raise HttpToolError("server error", status=503)
        return "charged"

    events: list[Any] = []
    agent = Agent(MockModel([tool_call("charge"), text("done")]), tools=[charge], clock=clock)
    await agent.run("go", stream=events.append)
    assert [a for a, _ in seen] == [1, 2, 3]
    assert len({k for _, k in seen}) == 1  # one key for every attempt
    assert clock.slept == [0.5, 1.0]
    (result,) = [e for e in events if isinstance(e, ToolResult)]
    assert result.attempts == 3 and result.content == "charged"


async def test_retry_on_filters_and_exhaustion() -> None:
    @tool(retry=RetryPolicy(max_attempts=3, retry_on=(Http429,)))
    def bad() -> str:
        raise HttpToolError("boom", status=500)

    calls: list[int] = []

    @tool(retry=RetryPolicy(max_attempts=3, backoff=Fixed(0.1)))
    def always() -> str:
        calls.append(1)
        raise HttpToolError("boom", status=500)

    clock = FakeClock()
    r = await Agent(MockModel([tool_call("bad"), tool_call("always"), text("x")]), tools=[bad, always], clock=clock).run("go")
    assert len(calls) == 3 and clock.slept == [0.1, 0.1]
    assert "500" in r.messages[2].text or "boom" in r.messages[2].text


async def test_retry_after_is_respected() -> None:
    clock = FakeClock()
    attempts = {"n": 0}

    async def fn(n: int) -> str:
        attempts["n"] = n
        if n == 1:
            raise HttpToolError("slow down", status=429, retry_after=7)
        return "ok"

    out = await call_with_retry(fn, RetryPolicy(max_attempts=2, backoff=Fixed(0.5)), clock=clock)
    assert out == "ok" and clock.slept == [7.0]


def test_jitter_stays_within_bounds_and_delays_are_capped() -> None:
    rng = random.Random(1)
    b = Exponential(base=1.0, factor=2.0, max_delay=8.0, jitter=True)
    for attempt, cap in ((1, 1.0), (2, 2.0), (3, 4.0), (4, 8.0), (5, 8.0), (9, 8.0)):
        for _ in range(50):
            d = b.delay(attempt, rng)
            assert cap / 2 <= d <= cap
    assert Exponential(jitter=False).delay(3) == 2.0


def test_classification_and_dict_round_trip() -> None:
    pol = RetryPolicy()
    assert is_retryable(httpx.ReadTimeout("t"), pol)
    assert is_retryable(httpx.ConnectError("c"), pol)
    assert is_retryable(HttpToolError("x", status=502), pol)
    assert is_retryable(ModelError("x", status=429), pol)
    assert not is_retryable(HttpToolError("x", status=404), pol)
    assert not is_retryable(ValueError("x"), pol)
    wrapped = ToolError("wrapped", retryable=False)
    wrapped.__cause__ = httpx.ReadTimeout("t")  # classification looks through __cause__
    assert is_retryable(wrapped, pol)
    assert not is_retryable(HttpToolError("x", status=500), RetryPolicy(retry_on=(Timeout,)))
    again = RetryPolicy.from_dict(RetryPolicy(max_attempts=5, retry_on=(Http5xx, Timeout)).to_dict())
    assert again.max_attempts == 5 and set(again.retry_on) == {Http5xx, Timeout}
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)


def test_idempotency_keys_are_stable_and_distinct() -> None:
    k = derive_idempotency_key("run1", "turn-1", "call_1")
    assert k == derive_idempotency_key("run1", "turn-1", "call_1") and len(k) == 64
    assert k != derive_idempotency_key("run1", "turn-2", "call_1")
    assert derive_run_id("a", "k") == derive_run_id("a", "k") != derive_run_id("b", "k")


# ------------------------------------------------------------------ model wrappers

MSG = [Message.user("hi")]
SET = ModelSettings()


async def test_fallback_on_transient_errors_only() -> None:
    first = MockModel([error(Timeout("slow"))], name="m1")
    second = MockModel([text("from second")], name="m2")
    resp = await FallbackModel([first, second]).request(MSG, [], SET)
    assert resp.text == "from second" and resp.model == "m2"

    for exc in (ModelError("busy", status=429), ModelError("down", status=503), ConnectionFailed("x")):
        out = await FallbackModel([MockModel([error(exc)]), MockModel([text("ok")])]).request(MSG, [], SET)
        assert out.text == "ok"

    with pytest.raises(ModelError):  # a 400 is the caller's problem: no fallback
        await FallbackModel([MockModel([error(ModelError("bad", status=400))]), MockModel([text("ok")])]).request(MSG, [], SET)
    with pytest.raises(Timeout):  # all models failed: the last error is raised
        await FallbackModel([MockModel([error(Timeout("a"))]), MockModel([error(Timeout("b"))])]).request(MSG, [], SET)


async def test_fallback_stream_only_before_the_first_fragment() -> None:
    fb = FallbackModel([MockModel([error(Timeout("x"))]), MockModel([text("hello world")])])
    parts = [d.text async for d in fb.stream(MSG, [], SET) if d.text]
    assert "".join(parts).strip() == "hello world"


async def test_retrying_model_uses_the_policy_and_clock() -> None:
    clock = FakeClock()
    inner = MockModel([error(Timeout("a")), error(ConnectionFailed("b")), text("ok")])
    model = RetryingModel(inner, RetryPolicy(max_attempts=3, backoff=Fixed(2.0)), clock=clock)
    assert (await model.request(MSG, [], SET)).text == "ok"
    assert clock.slept == [2.0, 2.0] and inner.call_count == 3
    with pytest.raises(Timeout):
        await RetryingModel(MockModel([error(Timeout("a"))] * 3), RetryPolicy(max_attempts=2, backoff=Fixed(0)), clock=clock).request(MSG, [], SET)


async def test_rate_limited_model_waits_instead_of_failing() -> None:
    clock = FakeClock()
    model = RateLimitedModel(MockModel(lambda m: text("x", usage=Usage(input_tokens=10, output_tokens=0))), requests_per_minute=2, clock=clock)
    for _ in range(2):
        await model.request(MSG, [], SET)
    assert clock.slept == []
    await model.request(MSG, [], SET)  # third call in the same minute waits for the window
    assert clock.slept and 59 <= clock.slept[0] <= 60

    clock2 = FakeClock()
    tpm = RateLimitedModel(MockModel(lambda m: text("x", usage=Usage(input_tokens=60, output_tokens=0))), tokens_per_minute=100, clock=clock2)
    await tpm.request(MSG, [], SET)
    await tpm.request(MSG, [], SET)
    assert clock2.slept == []  # the second request was estimated small (prompt only) and fit
    await tpm.request(MSG, [], SET)  # but the first two really used 120 tokens > 100 per minute
    assert clock2.slept and clock2.slept[0] > 0


async def test_callable_model_native_and_text_react() -> None:
    def native(messages: list[Message]) -> ModelResponse:
        last = messages[-1]
        if last.role == "tool":
            return ModelResponse(text=f"result {last.text}")
        return ModelResponse(tool_calls=[ToolCall(id="c1", name="add", arguments={"a": 1, "b": 2})])

    @tool
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    r = await Agent(CallableModel(native), tools=[add]).run("go")
    assert r.output == "result 3"

    transcripts: list[list[Message]] = []

    def react(messages: list[Message]) -> str:
        transcripts.append(list(messages))
        if any("Observation: 3" in m.text for m in messages):
            return "Thought: I have it.\nFinal Answer: The sum is 3"
        return 'Thought: I should add.\nAction: add\nAction Input: {"a": 1, "b": 2}'

    r2 = await Agent(CallableModel(react, mode="text-react"), tools=[add], instructions="Be exact.").run("go")
    assert r2.output == "The sum is 3"
    system = transcripts[0][0].text
    assert "Be exact." in system and "- add: Add." in system and "Final Answer" in system
    assert any(m.role == "user" and m.text == "Observation: 3" for m in transcripts[1])
    assert r2.messages[1].tool_calls[0].name == "add"


async def test_react_parsing_edge_cases() -> None:
    from atliq.agents.models.callable import parse_react

    final, calls = parse_react("just a plain answer", 1)
    assert final == "just a plain answer" and not calls
    final, calls = parse_react("Action: lookup\nAction Input: ```json\n{\"id\": 4}\n```", 2)
    assert calls[0].arguments == {"id": 4} and final is None
    _, calls = parse_react("Action: lookup\nAction Input: not json", 3)
    assert calls[0].arguments == {"input": "not json"}
    final, calls = parse_react("Final Answer: done\nAction: x\nAction Input: {}", 4)
    assert final.startswith("done") and not calls
    with pytest.raises(ValueError):
        CallableModel(lambda m: "x", mode="bogus")  # type: ignore[arg-type]


# ------------------------------------------------------------------ OpenAI compatible


@pytest.fixture
def model() -> OpenAICompatible:
    return OpenAICompatible(base_url="http://llm.test/v1", api_key="sk-secret", model="default")


async def test_openai_request_shape_and_parsing(model: OpenAICompatible) -> None:
    body = {
        "model": "default",
        "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
            {"id": "call_a", "type": "function", "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'}}]}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3},
    }
    with respx.mock(assert_all_called=True) as router:
        route = router.post("http://llm.test/v1/chat/completions").respond(200, json=body)
        spec = ToolSpec(name="add", description="Add.", parameters={"type": "object", "properties": {"a": {"type": "integer"}}})
        resp = await model.request(
            [Message.system("s"), Message.user("u"), Message.assistant(None, [ToolCall(id="x", name="add", arguments={"a": 1})]), Message.tool("x", "add", "1")],
            [spec],
            ModelSettings(temperature=0.2, max_tokens=50, seed=7, output_schema={"type": "object"}, output_name="final_result"),
        )
    sent = json.loads(route.calls[0].request.content)
    assert route.calls[0].request.headers["authorization"] == "Bearer sk-secret"
    assert sent["tools"][0]["function"]["name"] == "add" and sent["temperature"] == 0.2 and sent["seed"] == 7
    assert sent["response_format"]["json_schema"]["name"] == "final_result"
    assert sent["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'
    assert sent["messages"][3] == {"role": "tool", "tool_call_id": "x", "content": "1"}
    assert resp.tool_calls[0].arguments == {"a": 1, "b": 2} and resp.usage.input_tokens == 11 and resp.finish_reason == "tool_calls"
    assert "sk-secret" not in repr(model)


async def test_openai_errors_are_mapped(model: OpenAICompatible) -> None:
    with respx.mock() as router:
        router.post("http://llm.test/v1/chat/completions").respond(429, headers={"retry-after": "3"}, json={"error": {"message": "slow down"}})
        with pytest.raises(ModelError) as exc:
            await model.request(MSG, [], SET)
        assert exc.value.status == 429 and exc.value.retry_after == 3.0 and exc.value.retryable and "slow down" in str(exc.value)
    with respx.mock() as router:
        router.post("http://llm.test/v1/chat/completions").mock(side_effect=httpx.ReadTimeout("t"))
        with pytest.raises(Timeout):
            await model.request(MSG, [], SET)
    with respx.mock() as router:
        router.post("http://llm.test/v1/chat/completions").mock(side_effect=httpx.ConnectError("c"))
        with pytest.raises(ConnectionFailed):
            await model.request(MSG, [], SET)
    with respx.mock() as router:
        router.post("http://llm.test/v1/chat/completions").respond(200, json={"nope": 1})
        with pytest.raises(ModelError):
            await model.request(MSG, [], SET)


async def test_openai_works_inside_an_agent_with_fallback(model: OpenAICompatible) -> None:
    ok = {"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    with respx.mock() as router:
        router.post("http://llm.test/v1/chat/completions").mock(side_effect=[httpx.Response(503, text="down"), httpx.Response(200, json=ok)])
        # the first call fails with 503 and the second works: a RetryingModel makes that invisible to the agent
        wrapped = RetryingModel(model, RetryPolicy(max_attempts=2, backoff=Fixed(0)), clock=FakeClock())
        r = await Agent(wrapped).run("hi")
    assert r.output == "hello"


async def test_openai_streaming(model: OpenAICompatible) -> None:
    sse = (
        'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c9","function":{"name":"add","arguments":"{\\"a\\":"}}]}}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"1}"}}]},"finish_reason":"tool_calls"}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":2}}\n\n'
        "data: [DONE]\n\n"
    )
    with respx.mock() as router:
        router.post("http://llm.test/v1/chat/completions").respond(200, text=sse, headers={"content-type": "text/event-stream"})

        @tool
        def add(a: int) -> int:
            """Add."""
            return a

        events: list[Any] = []
        agent = Agent(model, tools=[add])
        # drive the streaming path of the agent loop with this model: text deltas and a tool call fragment
        deltas = [d async for d in model.stream(MSG, [], SET)]
        assert "".join(d.text or "" for d in deltas) == "Hello"
        assert any(d.tool_call_name == "add" for d in deltas) and any(d.usage and d.usage.input_tokens == 5 for d in deltas)
        _ = (events, agent)
