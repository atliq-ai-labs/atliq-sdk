from __future__ import annotations

import asyncio
from typing import Any, Optional

import pytest
from pydantic import BaseModel

from atliq.agents import Agent, ModelRetry, RunContext, ToolError, tool
from atliq.agents.tools import FunctionTool, ToolArgumentError, parse_docstring, serialize_result
from atliq.testing import MockModel, text, tool_call


class Address(BaseModel):
    city: str
    zip: str = "00000"


def test_schema_from_hints_and_google_docstring() -> None:
    @tool
    def ship(order_id: str, qty: int = 1, address: Optional[Address] = None) -> dict[str, Any]:
        """Ship an order.

        Longer text that is not the description.

        Args:
            order_id: The order identifier.
            qty: How many units.
        """
        return {}

    assert ship.name == "ship"
    assert ship.description == "Ship an order."
    props = ship.parameters["properties"]
    assert props["order_id"] == {"description": "The order identifier.", "type": "string"}
    assert props["qty"]["description"] == "How many units."
    assert ship.parameters["required"] == ["order_id"]
    assert ship.parameters["additionalProperties"] is False
    assert "title" not in ship.parameters


def test_numpy_docstring() -> None:
    def f(a: int, b: str) -> str:
        """Do it.

        Parameters
        ----------
        a : int
            The first.
        b : str
            The second
            on two lines.
        """
        return b

    summary, params = parse_docstring(f.__doc__)
    assert summary == "Do it."
    assert params == {"a": "The first.", "b": "The second on two lines."}


def test_ctx_parameter_is_not_in_the_schema() -> None:
    @tool
    async def t(ctx: RunContext[Any], x: int) -> int:
        """Echo."""
        return x

    assert list(t.parameters["properties"]) == ["x"]
    assert t.takes_ctx


def test_options_and_defaults() -> None:
    @tool(name="renamed", description="custom", timeout_s=5, side_effects="write")
    def w(a: int) -> int:
        return a

    assert (w.name, w.description, w.timeout_s, w.side_effects) == ("renamed", "custom", 5, "write")
    assert w.idempotent is False  # write tools default to non-idempotent
    assert w.sends_idempotency_key

    @tool
    def r(a: int) -> int:
        return a

    assert (r.side_effects, r.idempotent, r.timeout_s, r.sequential) == ("read", True, 30, False)
    assert not r.sends_idempotency_key

    @tool(side_effects="write", idempotent=True)
    def declared(a: int) -> int:
        return a

    assert declared.idempotent is True


def test_invalid_side_effects_rejected() -> None:
    with pytest.raises(ValueError):
        FunctionTool(lambda a: a, side_effects="bogus")  # type: ignore[arg-type]


def test_varargs_rejected() -> None:
    def bad(*args: int) -> None: ...

    with pytest.raises(TypeError):
        FunctionTool(bad)


async def test_tool_directly_callable_and_invoke_validates() -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    assert add(1, 2) == 3
    ctx = RunContext(deps=None, run_id="r")
    assert await add.invoke(ctx, {"a": 1, "b": 2}) == 3
    with pytest.raises(ToolArgumentError) as exc:
        await add.invoke(ctx, {"a": "x"})
    assert "a:" in exc.value.message and "b:" in exc.value.message
    with pytest.raises(ToolArgumentError):
        await add.invoke(ctx, {"a": 1, "b": 2, "c": 3})  # extra arguments are rejected


async def test_nested_model_arguments_arrive_as_models() -> None:
    seen: list[Any] = []

    @tool
    def f(address: Address) -> str:
        seen.append(address)
        return address.city

    out = await f.invoke(RunContext(deps=None, run_id="r"), {"address": {"city": "Pune"}})
    assert out == "Pune" and isinstance(seen[0], Address) and seen[0].zip == "00000"


async def test_sync_tools_run_in_a_thread_and_timeout() -> None:
    import time

    @tool(timeout_s=0.05)
    def slow() -> str:
        time.sleep(0.3)
        return "late"

    with pytest.raises(ToolError) as exc:
        await slow.invoke(RunContext(deps=None, run_id="r"), {})
    assert exc.value.retryable and "timed out" in exc.value.message


async def test_exception_mapping() -> None:
    import httpx

    @tool
    def boom() -> None:
        raise ValueError("nope")

    @tool
    def net() -> None:
        raise httpx.ConnectError("down")

    @tool
    def asked() -> None:
        raise ModelRetry("try x")

    ctx = RunContext(deps=None, run_id="r")
    with pytest.raises(ToolError) as e1:
        await boom.invoke(ctx, {})
    assert not e1.value.retryable and "ValueError: nope" in e1.value.message
    with pytest.raises(ToolError) as e2:
        await net.invoke(ctx, {})
    assert e2.value.retryable
    with pytest.raises(ModelRetry):
        await asked.invoke(ctx, {})


def test_serialize_result() -> None:
    assert serialize_result("plain") == "plain"
    assert serialize_result({"a": 1}) == '{"a": 1}'
    assert serialize_result(Address(city="X")) == '{"city": "X", "zip": "00000"}'
    assert serialize_result(None) == "null"


async def test_agent_tool_decorator_forms_and_lock() -> None:
    agent = Agent(MockModel([text("ok")]))

    @agent.tool
    def a() -> str:
        """A."""
        return "a"

    @agent.tool(side_effects="none")
    def b() -> str:
        """B."""
        return "b"

    assert sorted(agent.all_tools()) == ["a", "b"]
    await agent.run("x")
    from atliq.errors import AgentLocked

    with pytest.raises(AgentLocked):
        agent.add_tool(lambda: 1)
    with pytest.raises(AgentLocked):

        @agent.tool
        def c() -> str:
            return "c"


async def test_parallel_tool_calls_run_concurrently_and_sequential_does_not() -> None:
    from atliq.testing import tool_calls

    order: list[str] = []

    @tool
    async def slow(tag: str) -> str:
        order.append("start " + tag)
        await asyncio.sleep(0.05)
        order.append("end " + tag)
        return tag

    model = MockModel([tool_calls(("slow", {"tag": "a"}), ("slow", {"tag": "b"})), text("done")])
    agent = Agent(model, tools=[slow])
    await agent.run("go")
    assert order[:2] == ["start a", "start b"]  # both started before either finished

    order.clear()

    @tool(sequential=True)
    async def one_by_one(tag: str) -> str:
        order.append("start " + tag)
        await asyncio.sleep(0.01)
        order.append("end " + tag)
        return tag

    model2 = MockModel([tool_calls(("one_by_one", {"tag": "a"}), ("one_by_one", {"tag": "b"})), text("done")])
    await Agent(model2, tools=[one_by_one]).run("go")
    assert order == ["start a", "end a", "start b", "end b"]


async def test_tool_call_to_model_includes_schema() -> None:
    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers."""
        return a + b

    model = MockModel([tool_call("add", a=1, b=2), text("3")])
    await Agent(model, tools=[add]).run("1+2")
    spec = model.requests[0].tools[0]
    assert spec.name == "add" and spec.description == "Add two numbers."
    assert spec.parameters["properties"]["a"]["type"] == "integer"
