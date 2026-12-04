"""``RestTool`` templates (``args.*`` and ``secrets.*``), ``query`` and ``response_path``."""

from __future__ import annotations

import json
from typing import Any

import pytest
import respx

from atliq.agents import Agent
from atliq.agents.rest import RestTool, select_path
from atliq.testing import MockModel, text, tool_call

SCHEMA = {"type": "object", "properties": {"order_id": {"type": "string"}, "q": {"type": "string"}}, "required": ["order_id"]}


async def run_tool(tool: RestTool, **arguments: Any) -> Any:
    agent = Agent(MockModel([tool_call(tool.name, **arguments), text("done")]), tools=[tool])
    return await agent.run("go")


async def test_url_template_encodes_args_and_does_not_repeat_them() -> None:
    tool = RestTool("lookup", "GET", "http://tools.test/orders/{{ args.order_id }}/items", SCHEMA)
    with respx.mock() as router:
        route = router.get("http://tools.test/orders/O%2F1%20x/items").respond(200, json={"ok": True})
        result = await run_tool(tool, order_id="O/1 x", q="shoes")
    assert not result.messages[2].is_error
    assert dict(route.calls[0].request.url.params) == {"q": "shoes"}  # order_id is in the path, not the query


async def test_secrets_in_headers_are_read_at_call_time_and_never_shown_in_errors() -> None:
    store = {"token": "s3cr3t-value"}
    tool = RestTool(
        "lookup", "GET", "http://tools.test/x?key={{ secrets.token }}", SCHEMA,
        headers={"Authorization": "Bearer {{ secrets.token }}"}, secrets=lambda: store,
    )
    with respx.mock() as router:
        route = router.get(url__regex=r"http://tools\.test/x.*").respond(500, text="boom")
        result = await run_tool(tool, order_id="a")
        assert route.calls[0].request.headers["authorization"] == "Bearer s3cr3t-value"
        assert route.calls[0].request.url.params["key"] == "s3cr3t-value"
    message = result.messages[2].text
    assert result.messages[2].is_error and "500" in message
    assert "s3cr3t-value" not in message  # the error names the URL template, not the rendered URL
    assert "s3cr3t-value" not in repr(tool)

    store["token"] = "rotated"  # a callable is consulted on every call
    with respx.mock() as router:
        route = router.get(url__regex=r"http://tools\.test/x.*").respond(200, json={})
        await run_tool(tool, order_id="a")
        assert route.calls[0].request.headers["authorization"] == "Bearer rotated"


async def test_a_missing_secret_is_a_tool_error_that_names_it() -> None:
    tool = RestTool("lookup", "GET", "http://tools.test/x", SCHEMA, headers={"X-Key": "{{ secrets.absent }}"}, secrets={})
    with respx.mock(assert_all_called=False) as router:
        route = router.get("http://tools.test/x").respond(200, json={})
        result = await run_tool(tool, order_id="a")
    assert result.messages[2].is_error and "absent" in result.messages[2].text and not route.called


async def test_query_template_replaces_the_remaining_arguments() -> None:
    tool = RestTool(
        "search", "GET", "http://tools.test/search", SCHEMA,
        query={"term": "{{ args.q }}", "key": "{{ secrets.k }}", "fixed": "1", "skipped": None}, secrets={"k": "kk"},
    )
    with respx.mock() as router:
        route = router.get("http://tools.test/search").respond(200, json={})
        await run_tool(tool, order_id="a", q="boots")
    assert dict(route.calls[0].request.url.params) == {"term": "boots", "key": "kk", "fixed": "1"}  # order_id is not added


async def test_query_with_a_body() -> None:
    tool = RestTool("create", "POST", "http://tools.test/t", SCHEMA, query={"v": "2"}, body={"id": "{{ args.order_id }}", "by": "{{ secrets.who }}"}, secrets={"who": "bot"})
    with respx.mock() as router:
        route = router.post("http://tools.test/t").respond(200, json={})
        await run_tool(tool, order_id="a")
    assert dict(route.calls[0].request.url.params) == {"v": "2"} and json.loads(route.calls[0].request.content) == {"id": "a", "by": "bot"}


async def test_response_path_selects_a_part_of_the_response() -> None:
    tool = RestTool("lookup", "GET", "http://tools.test/x", SCHEMA, response_path="$.data.items[0].name")
    with respx.mock() as router:
        router.get("http://tools.test/x").respond(200, json={"data": {"items": [{"name": "boots"}, {"name": "shoes"}]}})
        result = await run_tool(tool, order_id="a")
    assert result.messages[2].text == "boots"
    wild = RestTool("lookup", "GET", "http://tools.test/x", SCHEMA, response_path="$.data.items[*].name")
    with respx.mock() as router:
        router.get("http://tools.test/x").respond(200, json={"data": {"items": [{"name": "boots"}, {"name": "shoes"}]}})
        result = await run_tool(wild, order_id="a")
    assert json.loads(result.messages[2].text) == ["boots", "shoes"]


async def test_no_response_path_returns_the_whole_body() -> None:
    tool = RestTool("lookup", "GET", "http://tools.test/x", SCHEMA)
    with respx.mock() as router:
        router.get("http://tools.test/x").respond(200, json={"a": 1})
        result = await run_tool(tool, order_id="a")
    assert json.loads(result.messages[2].text) == {"a": 1}


DOC = {"data": {"items": [{"name": "a", "tags": ["x", "y"]}, {"name": "b", "tags": []}], "count": 2}, "odd key": 5, "list": [1, 2, 3]}


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("$", DOC),
        ("$.data.count", 2),
        ("data.count", 2),
        ("$['data']['count']", 2),
        ('$["odd key"]', 5),
        ("$.list[0]", 1),
        ("$.list[-1]", 3),
        ("$.list[5]", None),
        ("$.missing.deeper", None),
        ("$.data.items[*].name", ["a", "b"]),
        ("$.data.items[0].tags[*]", ["x", "y"]),
        ("$.data.*", [[{"name": "a", "tags": ["x", "y"]}, {"name": "b", "tags": []}], 2]),
        ("$.data.count.nope", None),
    ],
)
def test_select_path(path: str, expected: Any) -> None:
    assert select_path(DOC, path) == expected


def test_select_path_rejects_unsupported_syntax() -> None:
    from atliq.errors import ToolError

    with pytest.raises(ToolError, match="unsupported"):
        select_path(DOC, "$..name")
    with pytest.raises(ToolError, match="unsupported"):
        select_path(DOC, "$.items[?(@.a)]")
