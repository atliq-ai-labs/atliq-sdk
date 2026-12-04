from __future__ import annotations

import pytest

from atliq.errors import ConfigurationError
from atliq.guardrails.catalog import ToolAllowlist, ToolArgs
from atliq.guardrails.catalog.tools import check_rules


async def test_allowlist(make_ctx) -> None:  # type: ignore[no-untyped-def]
    g = ToolAllowlist(tools=["lookup_order", "issue_*"])
    ctx = make_ctx("tool_input")
    assert (await g.check(ctx, {"tool": "lookup_order", "arguments": {}})).action == "allow"
    assert (await g.check(ctx, {"tool": "issue_refund", "arguments": {}})).action == "allow"
    result = await g.check(ctx, {"tool": "delete_all", "arguments": {}})
    assert result.action == "block"
    assert result.details["tool"] == "delete_all"
    assert (await g.check(ctx, "lookup_order")).action == "allow"  # bare tool name
    assert g.to_spec() == {"name": "tool_allowlist", "config": {"tools": ["lookup_order", "issue_*"]}}


async def test_tool_args_rules(make_ctx) -> None:  # type: ignore[no-untyped-def]
    g = ToolArgs(
        "issue_refund",
        {
            "amount": {"maximum": 5000, "minimum": 1},
            "currency": {"enum": ["INR", "USD"]},
            "reason": {"regex": r"^[a-z ]+$", "max_length": 40},
            "order.id": {"regex": r"^O-\d+$"},
        },
    )
    ctx = make_ctx("tool_input")
    ok = {"tool": "issue_refund", "arguments": {"amount": 100, "currency": "INR", "reason": "damaged item", "order": {"id": "O-1"}}}
    assert (await g.check(ctx, ok)).action == "allow"
    bad = {"tool": "issue_refund", "arguments": {"amount": 9000, "currency": "EUR", "reason": "Bad!", "order": {"id": "x"}}}
    result = await g.check(ctx, bad)
    assert result.action == "block"
    assert len(result.details["violations"]) == 4
    # other tools are not constrained
    assert (await g.check(ctx, {"tool": "lookup_order", "arguments": {"amount": 10**9}})).action == "allow"


async def test_tool_args_glob_and_required(make_ctx) -> None:  # type: ignore[no-untyped-def]
    g = ToolArgs("issue_*", {"reason": {"required": True}})
    ctx = make_ctx("tool_input")
    assert (await g.check(ctx, {"tool": "issue_refund", "arguments": {}})).action == "block"
    assert (await g.check(ctx, {"tool": "issue_refund", "arguments": {"reason": "x"}})).action == "allow"


def test_numeric_rules_reject_non_numbers_and_bools() -> None:
    assert check_rules({"n": "7"}, {"n": {"maximum": 10}})
    assert check_rules({"n": True}, {"n": {"maximum": 10}})
    assert not check_rules({"n": 7}, {"n": {"maximum": 10}})


@pytest.mark.parametrize(
    ("value", "ok"),
    [
        ("/data/reports/q1.csv", True),
        ("/data", True),
        ("/data/../etc/passwd", False),
        ("/etc/passwd", False),
        ("/database/x", False),  # a prefix of the name is not the directory
        ("\\data\\x", True),
    ],
)
def test_path_allowlist(value: str, ok: bool) -> None:
    assert (not check_rules({"path": value}, {"path": {"path_allowlist": ["/data"]}})) is ok


def test_unknown_rule_is_a_configuration_error() -> None:
    with pytest.raises(ConfigurationError, match="unknown rule"):
        ToolArgs("t", {"a": {"maxmum": 1}})
