from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest
import respx

from atliq.agents import Agent, Principal, PrincipalSigner, RetryPolicy, verify_principal
from atliq.agents.mcp import McpClient, McpToolkit
from atliq.agents.rest import RestTool, RestToolkit
from atliq.agents.retry import Fixed
from atliq.errors import ConfigurationError, ConnectorError, InvalidPrincipal
from atliq.testing import FakeClock, MockModel, text, tool_call

KEY = b"super-secret-key"
TRACEPARENT = re.compile(r"^00-[0-9a-f]{32}-[0-9a-f]{16}-01$")


# ------------------------------------------------------------------ principal tokens


def test_sign_and_verify_round_trip() -> None:
    signer = PrincipalSigner(KEY, ttl_s=60)
    token = signer.sign(Principal("u7", ["care", "ops"], {"tenant": "meridian"}), run_id="run1", agent="refund-helper")
    p = verify_principal(token, KEY)
    assert p.id == "u7" and p.roles == ("care", "ops") and p.claims == {"tenant": "meridian"}
    import base64

    claims = json.loads(base64.urlsafe_b64decode(token.split(".")[1] + "=="))
    assert {"sub", "roles", "claims", "run_id", "agent", "iss", "iat", "exp"} <= set(claims)
    assert claims["run_id"] == "run1" and claims["agent"] == "refund-helper" and claims["exp"] - claims["iat"] == 60
    assert "super-secret" not in repr(signer)


def test_verification_rejects_bad_tokens() -> None:
    now = [1000.0]
    signer = PrincipalSigner(KEY, ttl_s=300, now=lambda: now[0])
    token = signer.sign(Principal("u"), run_id="r", agent="a")
    with pytest.raises(InvalidPrincipal, match="signature"):
        verify_principal(token, b"another-key", now=lambda: now[0])
    head, body, sig = token.split(".")
    other_body = signer.sign(Principal("admin"), run_id="r", agent="a").split(".")[1]
    with pytest.raises(InvalidPrincipal, match="signature"):  # a valid body with somebody else's signature
        verify_principal(f"{head}.{other_body}.{sig}", KEY, now=lambda: now[0])
    with pytest.raises(InvalidPrincipal, match="malformed"):
        verify_principal(f"{head}.{body}x.{sig}", KEY, now=lambda: now[0])
    with pytest.raises(InvalidPrincipal, match="issuer"):
        verify_principal(token, KEY, issuer="someone-else", now=lambda: now[0])
    now[0] += 301
    with pytest.raises(InvalidPrincipal, match="expired"):
        verify_principal(token, KEY, now=lambda: now[0])
    now[0] = 1000.0 + 100
    with pytest.raises(InvalidPrincipal, match="older"):
        verify_principal(token, KEY, max_age_s=50, now=lambda: now[0])
    for junk in ("", "a.b", "a.b.c.d", "not a token"):
        with pytest.raises(InvalidPrincipal):
            verify_principal(junk, KEY)
    with pytest.raises(ValueError):
        PrincipalSigner(b"")


def test_forward_principal_needs_a_signer() -> None:
    tool = RestTool("t", "POST", "http://tools.test/t", forward_principal=True)
    with pytest.raises(ConfigurationError) as exc:
        Agent(MockModel([]), tools=[tool])
    assert exc.value.code == "PRINCIPAL_SIGNER_REQUIRED"
    Agent(MockModel([]), tools=[tool], principal_signer=PrincipalSigner(KEY))
    with pytest.raises(ConfigurationError):
        Agent(MockModel([])).add_mcp("http://mcp.test/mcp", forward_principal=True)


# ------------------------------------------------------------------ REST tools


SCHEMA = {"type": "object", "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}}, "required": ["order_id"]}


async def test_rest_tool_headers_idempotency_trace_and_principal() -> None:
    signer = PrincipalSigner(KEY)
    refund = RestTool("refund", "POST", "http://tools.test/orders/{order_id}/refund", SCHEMA, forward_principal=True, side_effects="write")
    lookup = RestTool("lookup", "GET", "http://tools.test/orders/{order_id}", SCHEMA)
    agent = Agent(
        MockModel([tool_call("lookup", order_id="O 1"), tool_call("refund", order_id="O1", amount=9.5), text("done")]),
        tools=[lookup, refund],
        principal_signer=signer,
    )
    with respx.mock() as router:
        get = router.get("http://tools.test/orders/O%201").respond(200, json={"total": 100})
        post = router.post("http://tools.test/orders/O1/refund").respond(200, json={"ok": True})
        result = await agent.run("refund it", principal=Principal("u7", ["care"]))
    assert result.output == "done"

    g = get.calls[0].request.headers
    assert g["x-atliq-run-id"] == result.run_id and g["x-atliq-step-id"] == "turn-1" and g["x-atliq-attempt"] == "1"
    assert "idempotency-key" not in g  # read tools do not send one
    assert "x-atliq-principal" not in g  # not forwarded unless asked
    assert TRACEPARENT.match(g["traceparent"])

    p = post.calls[0].request.headers
    assert len(p["idempotency-key"]) == 64  # write tools always send the derived key
    assert json.loads(post.calls[0].request.content) == {"amount": 9.5}  # path parameter consumed, rest is the body
    assert verify_principal(p["x-atliq-principal"], KEY).id == "u7"
    assert TRACEPARENT.match(p["traceparent"]) and p["traceparent"].split("-")[1] == result.trace_id


async def test_rest_idempotency_key_forced_and_stable_across_retries() -> None:
    tool = RestTool("poke", "GET", "http://tools.test/poke", SCHEMA, send_idempotency_key=True, retry=RetryPolicy(max_attempts=3, backoff=Fixed(0)))
    agent = Agent(MockModel([tool_call("poke", order_id="a"), text("ok")]), tools=[tool], clock=FakeClock())
    with respx.mock() as router:
        route = router.get("http://tools.test/poke").mock(side_effect=[httpx.Response(500), httpx.Response(503), httpx.Response(200, json={"ok": 1})])
        r = await agent.run("go")
    keys = {c.request.headers["idempotency-key"] for c in route.calls}
    attempts = [c.request.headers["x-atliq-attempt"] for c in route.calls]
    assert len(keys) == 1 and attempts == ["1", "2", "3"] and r.messages[2].text == '{"ok": 1}'
    assert dict(route.calls[0].request.url.params) == {"order_id": "a"}


async def test_rest_errors_become_tool_errors_with_status() -> None:
    tool = RestTool("lookup", "GET", "http://tools.test/x", {"type": "object", "properties": {}})
    agent = Agent(MockModel([tool_call("lookup"), text("sorry")]), tools=[tool])
    with respx.mock() as router:
        router.get("http://tools.test/x").respond(404, text="no such order")
        r = await agent.run("go")
    assert r.messages[2].is_error and "404" in r.messages[2].text and "no such order" in r.messages[2].text


async def test_rest_body_template_and_toolkit_config() -> None:
    kit = RestToolkit(
        {
            "base_url": "http://tools.test",
            "tools": [
                {
                    "name": "create_ticket",
                    "method": "POST",
                    "url": "/tickets",
                    "description": "Create a ticket.",
                    "params_schema": {"type": "object", "properties": {"subject": {"type": "string"}}, "required": ["subject"]},
                    "body": {"title": "{{ args.subject }}", "source": "agent"},
                    "headers": {"X-Api-Key": "abc"},
                }
            ],
        }
    )
    assert "abc" not in repr(kit) and "abc" not in repr(kit.config)
    (tool,) = kit.tools()
    assert tool.side_effects == "write" and tool.name == "create_ticket"
    agent = Agent(MockModel([tool_call("create_ticket", subject="Broken"), text("ok")]), tools=list(kit.tools()))
    with respx.mock() as router:
        route = router.post("http://tools.test/tickets").respond(201, json={"id": 5})
        await agent.run("go")
    assert json.loads(route.calls[0].request.content) == {"title": "Broken", "source": "agent"}
    assert route.calls[0].request.headers["x-api-key"] == "abc"


# ------------------------------------------------------------------ MCP


def mcp_server(router: respx.MockRouter, *, sse: bool = False, versions: tuple[str, ...] = ("2026-07-28", "2025-11-25")) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"body": body, "headers": dict(request.headers)})
        method = body["method"]
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "initialize":
            requested = body["params"]["protocolVersion"]
            if requested not in versions:
                return httpx.Response(400, json={"error": "unsupported protocol version"})
            result: dict[str, Any] = {"protocolVersion": requested, "serverInfo": {"name": "fake"}, "capabilities": {}}
        elif method == "tools/list":
            result = {"tools": [
                {"name": "search", "description": "Search docs.", "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}, "annotations": {"readOnlyHint": True}},
                {"name": "create", "description": "Create a thing.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}}},
            ]}
        elif method == "tools/call":
            if body["params"]["name"] == "search":
                result = {"content": [{"type": "text", "text": f"found {body['params']['arguments']['q']}"}]}
            else:
                result = {"content": [{"type": "text", "text": "boom"}], "isError": True}
        else:
            result = {}
        message = {"jsonrpc": "2.0", "id": body["id"], "result": result}
        headers = {"mcp-session-id": "sess-1"} if method == "initialize" else {}
        if sse:
            return httpx.Response(200, headers={**headers, "content-type": "text/event-stream"}, text=f"event: message\ndata: {json.dumps(message)}\n\n")
        return httpx.Response(200, json=message, headers=headers)

    router.post("http://mcp.test/mcp").mock(side_effect=handler)
    return seen


@pytest.mark.parametrize("sse", [False, True])
async def test_mcp_tools_discovered_at_first_run_and_called(sse: bool) -> None:
    agent = Agent(MockModel([tool_call("docs_search", q="refunds"), tool_call("docs_create", name="x"), text("done")]))
    agent.add_mcp("mcp://mcp.test/mcp".replace("mcp://", "http://"), headers={"Authorization": "Bearer t"}, tool_prefix="docs_")
    with respx.mock() as router:
        seen = mcp_server(router, sse=sse)
        assert not seen  # nothing at construction
        r = await agent.run("go", principal=Principal("u1"))
    methods = [s["body"]["method"] for s in seen]
    assert methods[:3] == ["initialize", "notifications/initialized", "tools/list"]
    assert seen[0]["body"]["params"]["protocolVersion"] == "2026-07-28"
    tools = agent.all_tools()
    assert tools["docs_search"].side_effects == "read" and tools["docs_create"].side_effects == "write"
    calls = [s for s in seen if s["body"]["method"] == "tools/call"]
    search, create = calls
    assert search["headers"]["authorization"] == "Bearer t" and search["headers"]["mcp-session-id"] == "sess-1"
    assert search["headers"]["x-atliq-run-id"] == r.run_id and "idempotency-key" not in search["headers"]
    assert search["body"]["params"]["name"] == "search" and TRACEPARENT.match(search["body"]["params"]["_meta"]["traceparent"])
    assert len(create["headers"]["idempotency-key"]) == 64
    assert create["body"]["params"]["_meta"]["atliq/idempotency-key"] == create["headers"]["idempotency-key"]
    assert r.messages[2].text == "found refunds"
    assert r.messages[4].is_error and "boom" in r.messages[4].text


async def test_mcp_principal_in_meta() -> None:
    agent = Agent(MockModel([tool_call("search", q="x"), text("ok")]), principal_signer=PrincipalSigner(KEY))
    agent.add_mcp("http://mcp.test/mcp", forward_principal=True)
    with respx.mock() as router:
        seen = mcp_server(router)
        await agent.run("go", principal=Principal("u9", ["care"]))
    call = [s for s in seen if s["body"]["method"] == "tools/call"][0]
    token = call["body"]["params"]["_meta"]["atliq/principal"]
    assert verify_principal(token, KEY).id == "u9" and call["headers"]["x-atliq-principal"] == token


async def test_mcp_version_fallback_and_failure() -> None:
    with respx.mock() as router:
        seen = mcp_server(router, versions=("2025-11-25",))
        client = McpClient("http://mcp.test/mcp")
        await client.initialize()
        assert client.protocol_version == "2025-11-25"
        assert [s["body"]["params"]["protocolVersion"] for s in seen if s["body"]["method"] == "initialize"] == ["2026-07-28", "2025-11-25"]
    with respx.mock() as router:
        mcp_server(router, versions=("1999-01-01",))
        with pytest.raises(ConnectorError):
            await McpClient("http://mcp.test/mcp").initialize()


async def test_mcp_toolkit_connector_lifecycle() -> None:
    with respx.mock() as router:
        mcp_server(router)
        kit = McpToolkit({"url": "http://mcp.test/mcp", "headers": {"Authorization": "Bearer hush"}})
        assert "hush" not in repr(kit)
        await kit.ensure_setup()
        await kit.ensure_setup()  # idempotent
        assert {t.name for t in kit.tools()} == {"search", "create"}
        assert (await kit.health()).ok
        await kit.close()
