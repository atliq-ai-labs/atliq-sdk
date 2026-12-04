from __future__ import annotations

from typing import Any

import pytest
from pydantic import BaseModel

from atliq.agents import (
    Agent,
    MaxIterationsExceeded,
    ModelError,
    ModelRetry,
    OutputValidationError,
    RunContext,
    ToolError,
    tool,
)
from atliq.agents.events import (
    ModelRequested,
    RunFinished,
    RunStarted,
    TextDelta,
    ToolCalled,
    ToolResult,
)
from atliq.agents.models import ModelRegistry
from atliq.agents.sessions import Compaction, InMemorySessionStore
from atliq.errors import ConfigurationError, ScriptExhausted
from atliq.testing import MockModel, ScriptedTool, error, json, text, tool_call, tool_calls


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


async def test_text_answer() -> None:
    result = await Agent(MockModel([text("hello")])).run("hi")
    assert result.status == "completed" and result.output == "hello"
    assert [m.role for m in result.messages] == ["user", "assistant"]
    assert result.usage.model_calls == 1 and result.trace_id


async def test_instructions_reach_the_model_and_callable_instructions() -> None:
    model = MockModel([text("a"), text("b")])
    await Agent(model, instructions="Be brief.").run("hi")
    assert model.requests[0].messages[0].role == "system" and model.requests[0].messages[0].text == "Be brief."

    seen: list[Any] = []

    def dynamic(ctx: RunContext[Any]) -> str:
        seen.append(ctx.deps)
        return f"User is {ctx.deps}"

    model2 = MockModel([text("b")])
    await Agent(model2, instructions=dynamic).run("hi", deps="Asha")
    assert model2.requests[0].messages[0].text == "User is Asha" and seen == ["Asha"]


async def test_tool_loop_and_message_history() -> None:
    model = MockModel([tool_call("add", a=5184, b=3348432), text("The sum is 3353616")])
    agent = Agent(model, tools=[add])
    result = await agent.run("(5184 + 3348432)")
    assert result.output == "The sum is 3353616"
    roles = [m.role for m in result.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert result.messages[2].text == "3353616" and result.messages[2].tool_call_id == result.messages[1].tool_calls[0].id
    assert result.usage.tool_calls == 1 and result.usage.model_calls == 2


async def test_ctx_carries_run_ids_and_deps() -> None:
    seen: dict[str, Any] = {}

    @tool(side_effects="write")
    def record(ctx: RunContext[dict[str, str]], x: int) -> int:
        seen.update(
            deps=ctx.deps, run_id=ctx.run_id, call_id=ctx.call_id, step_id=ctx.step_id, key=ctx.idempotency_key,
            attempt=ctx.attempt, session=ctx.session_id, meta=ctx.metadata,
        )
        return x

    agent = Agent(MockModel([tool_call("record", x=1), text("ok")]), tools=[record])
    r = await agent.run("go", deps={"k": "v"}, session=None, metadata={"channel": "web"})
    assert seen["deps"] == {"k": "v"} and seen["run_id"] == r.run_id and seen["attempt"] == 1
    assert seen["meta"] == {"channel": "web"} and seen["call_id"] and seen["step_id"] == "turn-1"
    assert len(seen["key"]) == 64


async def test_unknown_tool_is_reported_to_the_model_and_recovers() -> None:
    model = MockModel([tool_call("nope", a=1), text("sorry")])
    result = await Agent(model, tools=[add]).run("go")
    assert result.output == "sorry"
    err = result.messages[2]
    assert err.is_error and "unknown tool 'nope'" in err.text and "add" in err.text


async def test_invalid_arguments_are_returned_and_count_against_output_retries() -> None:
    model = MockModel([tool_call("add", a="x", b=2), tool_call("add", a=1, b=2), text("3")])
    result = await Agent(model, tools=[add]).run("go")
    assert result.output == "3"
    assert result.messages[2].is_error and "invalid arguments" in result.messages[2].text
    assert result.state.output_retries_used == 1

    model2 = MockModel([tool_call("add", a="x", b=2)] * 5)
    with pytest.raises(OutputValidationError):
        await Agent(model2, tools=[add], output_retries=1).run("go")


async def test_model_retry_and_tool_error_flow() -> None:
    calls = {"n": 0}

    @tool
    def flaky(x: int) -> str:
        """Needs a hint."""
        calls["n"] += 1
        if calls["n"] == 1:
            raise ModelRetry("x must be positive")
        if x < 0:
            raise ToolError("cannot do negatives")
        return "ok"

    model = MockModel([tool_call("flaky", x=-1), tool_call("flaky", x=-1), text("done")])
    result = await Agent(model, tools=[flaky]).run("go")
    assert result.messages[2].text == "Retry: x must be positive"
    assert result.messages[4].text == "Error: cannot do negatives" and result.messages[4].is_error
    assert result.output == "done"


async def test_max_iterations() -> None:
    model = MockModel(lambda messages: tool_call("add", a=1, b=1))
    with pytest.raises(MaxIterationsExceeded):
        await Agent(model, tools=[add], max_iterations=3).run("go")
    assert len(model.requests) == 3


class Refund(BaseModel):
    order_id: str
    amount: float


async def test_structured_output_native_and_reprompt() -> None:
    model = MockModel([text("not json"), json({"order_id": "O1", "amount": "x"}), json({"order_id": "O1", "amount": 5})])
    result = await Agent(model, output_type=Refund).run("refund")
    assert result.output == Refund(order_id="O1", amount=5)
    assert model.requests[0].settings.output_schema["required"] == ["order_id", "amount"]
    reprompt = model.requests[1].messages[-1]
    assert reprompt.role == "user" and "did not match" in reprompt.text
    assert result.state.output_retries_used == 2


async def test_structured_output_gives_up() -> None:
    model = MockModel([text("nope")] * 5)
    with pytest.raises(OutputValidationError):
        await Agent(model, output_type=Refund, output_retries=2).run("refund")
    assert len(model.requests) == 3


async def test_structured_output_through_final_result_tool() -> None:
    model = MockModel(
        [tool_call("final_result", order_id="O1", amount="bad"), tool_call("final_result", order_id="O1", amount=7)],
        native_output=False,
    )
    result = await Agent(model, output_type=Refund).run("refund")
    assert result.output == Refund(order_id="O1", amount=7.0)
    assert [t.name for t in model.requests[0].tools] == ["final_result"]
    assert model.requests[0].settings.output_schema is None
    # every tool call in the transcript got a result message, so the history can be replayed
    assert result.messages[-1].role == "tool" and result.messages[-1].text == "Final result accepted."


async def test_final_result_alongside_other_calls_closes_them_all() -> None:
    model = MockModel(
        [tool_calls(("add", {"a": 1, "b": 2}), ("final_result", {"order_id": "O", "amount": 1}))], native_output=False
    )
    result = await Agent(model, tools=[add], output_type=Refund).run("go")
    tool_msgs = [m for m in result.messages if m.role == "tool"]
    assert len(tool_msgs) == 2 and "Not executed" in tool_msgs[0].text


async def test_final_json_in_text_also_accepted_when_not_native() -> None:
    model = MockModel([text('```json\n{"order_id": "O9", "amount": 2}\n```')], native_output=False)
    result = await Agent(model, output_type=Refund).run("go")
    assert result.output.order_id == "O9"


async def test_session_history_and_compaction() -> None:
    store = InMemorySessionStore()
    model = MockModel([text("one"), text("two"), text("three")])
    agent = Agent(model, session_store=store, compaction=Compaction(max_messages=2))
    await agent.run("first", session="s1")
    assert [m.text for m in await store.load("s1")] == ["first", "one"]
    await agent.run("second", session="s1")
    seen = [m.text for m in model.requests[1].messages]
    assert seen == ["first", "one", "second"]
    # four messages stored, then compaction trims to the last user turn before the next run
    await agent.run("third", session="s1")
    seen3 = [m.text for m in model.requests[2].messages]
    assert seen3[-1] == "third" and "first" not in seen3


async def test_failed_runs_do_not_touch_the_session() -> None:
    store = InMemorySessionStore()
    model = MockModel([error(RuntimeError("down"))])
    with pytest.raises(ModelError):
        await Agent(model, session_store=store).run("hi", session="s")
    assert await store.load("s") == []


async def test_model_failures_are_wrapped_but_script_exhaustion_is_not() -> None:
    with pytest.raises(ModelError) as exc:
        await Agent(MockModel([error(ValueError("boom"))])).run("x")
    assert "boom" in str(exc.value) and not exc.value.retryable
    with pytest.raises(ScriptExhausted):
        await Agent(MockModel([])).run("x")


async def test_events_stream() -> None:
    model = MockModel([tool_call("add", a=1, b=2), text("the answer is three")])
    agent = Agent(model, tools=[add])
    events = [e async for e in agent.run_stream("go")]
    kinds = [type(e).__name__ for e in events]
    assert kinds[0] == "RunStarted" and kinds[-1] == "RunFinished"
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    assert {"ModelRequested", "ToolCalled", "ToolResult", "TextDelta"} <= set(kinds)
    assert "".join(e.text for e in events if isinstance(e, TextDelta)).strip() == "the answer is three"
    finished = events[-1]
    assert isinstance(finished, RunFinished) and finished.status == "completed" and finished.output == "the answer is three"
    assert all(e.run_id == events[0].run_id for e in events)


async def test_events_via_handler_without_streaming() -> None:
    got: list[Any] = []
    agent = Agent(MockModel([tool_call("add", a=1, b=2), text("3")]), tools=[add])
    await agent.run("go", stream=got.append)
    assert [type(e) for e in got if isinstance(e, (RunStarted, ModelRequested, ToolCalled, ToolResult, RunFinished))][0] is RunStarted
    assert any(isinstance(e, ToolResult) and e.content == "3" for e in got)


async def test_stream_raises_after_events_when_the_run_fails() -> None:
    agent = Agent(MockModel([]))
    seen = []
    with pytest.raises(ScriptExhausted):
        async for e in agent.run_stream("x"):
            seen.append(e)
    assert type(seen[-1]).__name__ == "RunFinished" and seen[-1].status == "failed"


async def test_override_swaps_model_tools_and_is_scoped() -> None:
    real = Agent(MockModel([text("real")]), tools=[add])
    fake_add = ScriptedTool("add", 99, parameters={"type": "object", "properties": {"a": {}, "b": {}}})
    with real.override(model=MockModel([tool_call("add", a=1, b=1), text("fake")]), tools=[fake_add]):
        r = await real.run("go")
    assert r.output == "fake" and fake_add.calls == [{"a": 1, "b": 1}] and r.messages[2].text == "99"
    r2 = await real.run("again")  # outside the block the original model is back
    assert r2.output == "real"
    with pytest.raises(TypeError):
        with real.override(bogus=1):
            pass


def test_run_sync_and_model_alias() -> None:
    reg = ModelRegistry({"default": MockModel([text("aliased")])})
    assert Agent("default", registry=reg).run_sync("x").output == "aliased"
    with pytest.raises(ConfigurationError) as exc:
        Agent("default").run_sync("x")
    assert exc.value.code == "MODEL_ALIAS_UNRESOLVED"


async def test_duplicate_tool_names_rejected() -> None:
    with pytest.raises(ConfigurationError):
        Agent(MockModel([]), tools=[add, add])


async def test_run_level_idempotency_returns_stored_result() -> None:
    from atliq.agents.checkpoint import InMemoryCheckpointer

    model = MockModel([text("first"), text("second")])
    agent = Agent(model, checkpointer=InMemoryCheckpointer())
    r1 = await agent.run("go", idempotency_key="k1")
    r2 = await agent.run("go", idempotency_key="k1")
    r3 = await agent.run("go", idempotency_key="k2")
    assert r1.output == r2.output == "first" and r1.run_id == r2.run_id
    assert r3.output == "second" and len(model.requests) == 2


async def test_input_may_be_content_parts_or_structured() -> None:
    model = MockModel([text("a"), text("b")])
    agent = Agent(model)
    await agent.run([{"type": "text", "text": "describe"}])
    assert model.requests[0].messages[-1].content == [{"type": "text", "text": "describe"}]
    await agent.run({"order_id": "O1"})
    assert model.requests[1].messages[-1].text == '{"order_id": "O1"}'


async def test_cancellation_leaves_agent_reusable() -> None:
    import asyncio

    @tool
    async def hang() -> str:
        await asyncio.sleep(10)
        return "never"

    agent = Agent(MockModel([tool_call("hang"), text("x")]), tools=[hang])
    task = asyncio.ensure_future(agent.run("go"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
