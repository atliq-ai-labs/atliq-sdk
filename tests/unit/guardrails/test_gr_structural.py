from __future__ import annotations

import re

import pytest
from pydantic import BaseModel

from atliq.errors import ConfigurationError, NotSpecCompatible
from atliq.guardrails.catalog import MaxLength, Regex, Schema


class Refund(BaseModel):
    order_id: str
    amount: float


# --- Schema ------------------------------------------------------------------------------------


async def test_schema_accepts_instances_dicts_and_json(make_ctx) -> None:  # type: ignore[no-untyped-def]
    g = Schema(Refund)
    ctx = make_ctx("output")
    assert (await g.check(ctx, Refund(order_id="O1", amount=5))).action == "allow"
    assert (await g.check(ctx, {"order_id": "O1", "amount": 5})).action == "allow"
    assert (await g.check(ctx, '{"order_id": "O1", "amount": 5}')).action == "allow"


async def test_schema_blocks_with_errors(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await Schema(Refund).check(make_ctx("output"), {"order_id": "O1"})
    assert result.action == "block"
    assert any("amount" in e for e in result.details["errors"])
    bad_json = await Schema(Refund).check(make_ctx("output"), "not json")
    assert bad_json.action == "block" and "not valid JSON" in (bad_json.reason or "")


async def test_json_schema_form_is_spec_compatible(make_ctx) -> None:  # type: ignore[no-untyped-def]
    schema = {"type": "object", "required": ["id"], "properties": {"id": {"type": "integer"}}}
    g = Schema(json_schema=schema)
    assert (await g.check(make_ctx("output"), {"id": 3})).action == "allow"
    assert (await g.check(make_ctx("output"), {"id": "x"})).action == "block"
    assert g.to_spec() == {"name": "schema", "config": {"json_schema": schema}}
    with pytest.raises(NotSpecCompatible):
        Schema(Refund).to_spec()


def test_schema_needs_something_to_validate() -> None:
    with pytest.raises(ConfigurationError):
        Schema()
    with pytest.raises(ConfigurationError):
        Schema(model=dict)  # type: ignore[arg-type]


# --- Regex -------------------------------------------------------------------------------------


async def test_regex_deny_and_allow(make_ctx) -> None:  # type: ignore[no-untyped-def]
    ctx = make_ctx("output")
    deny = Regex(deny=[r"\bpassword\b", re.compile(r"secret\d+")])
    assert (await deny.check(ctx, "the password is hunter2")).action == "block"
    assert (await deny.check(ctx, "see secret42")).action == "block"
    assert (await deny.check(ctx, "all fine")).action == "allow"

    allow = Regex(allow=[r"^\d{4}$"])
    assert (await allow.check(ctx, "1234")).action == "allow"
    result = await allow.check(ctx, "12345x")
    assert result.action == "block" and "none of the allowed" in (result.reason or "")


async def test_regex_ignore_case_and_nested_payloads(make_ctx) -> None:  # type: ignore[no-untyped-def]
    g = Regex(deny=["forbidden"], ignore_case=True)
    assert (await g.check(make_ctx("output"), {"a": ["ok", "FORBIDDEN word"]})).action == "block"
    assert g.to_spec()["config"]["deny"] == ["forbidden"]


def test_regex_rejects_invalid_patterns() -> None:
    with pytest.raises(re.error):
        Regex(deny=["("])


# --- MaxLength ---------------------------------------------------------------------------------


async def test_max_length_chars_and_tokens(make_ctx) -> None:  # type: ignore[no-untyped-def]
    ctx = make_ctx("output")
    assert (await MaxLength(chars=10).check(ctx, "0123456789")).action == "allow"
    over = await MaxLength(chars=10).check(ctx, "0123456789x")
    assert over.action == "block" and over.details["chars"] == 11
    assert (await MaxLength(tokens=2).check(ctx, "12345678")).action == "allow"  # 8 chars ~ 2 tokens
    assert (await MaxLength(tokens=2).check(ctx, "123456789")).action == "block"


async def test_max_length_truncate(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await MaxLength(chars=5, action="truncate").check(make_ctx("output"), "abcdefghij")
    assert result.action == "replace" and result.payload == "abcde"
    # a structured payload cannot be truncated: it blocks
    assert (await MaxLength(chars=3, action="truncate").check(make_ctx("output"), {"a": "abcdef"})).action == "block"


def test_max_length_needs_a_limit() -> None:
    with pytest.raises(ConfigurationError):
        MaxLength()
