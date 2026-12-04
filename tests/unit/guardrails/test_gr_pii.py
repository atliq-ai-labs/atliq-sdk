from __future__ import annotations

import re

import pytest
from gr_data import load_data
from pydantic import BaseModel

from atliq.errors import NotSpecCompatible
from atliq.guardrails.catalog import PII
from atliq.guardrails.catalog.pii import (
    find_entities,
    luhn_valid,
    redact_text,
    verhoeff_checksum,
    verhoeff_valid,
)

DATA = load_data("pii.json")
LABELS = {
    "email": "[EMAIL]",
    "phone": "[PHONE]",
    "card": "[CARD]",
    "passport": "[PASSPORT]",
    "pan": "[PAN]",
    "aadhaar": "[AADHAAR]",
    "ip": "[IP]",
}
POSITIVE = [(entity, text) for entity, texts in DATA["positive"].items() for text in texts]


@pytest.mark.parametrize(("entity", "text"), POSITIVE)
def test_detects_each_entity(entity: str, text: str) -> None:
    found = [e for e, _, _ in find_entities(text)]
    assert found == [entity], text


@pytest.mark.parametrize(("entity", "text"), POSITIVE)
def test_redaction_uses_the_entity_label(entity: str, text: str) -> None:
    out, counts = redact_text(text)
    assert LABELS[entity] in out
    assert counts == {entity: 1}


@pytest.mark.parametrize("text", DATA["negative"])
def test_no_false_positives(text: str) -> None:
    assert find_entities(text) == []
    assert redact_text(text)[0] == text


def test_checksums() -> None:
    assert luhn_valid("4111111111111111") and not luhn_valid("4111111111111112")
    base = "98765432101"
    assert verhoeff_valid(base + verhoeff_checksum(base))
    assert not verhoeff_valid("234567890123")


def test_card_beats_overlapping_phone_and_aadhaar() -> None:
    # a 16 digit card contains digit runs a phone or Aadhaar pattern could grab
    assert [e for e, _, _ in find_entities("4111 1111 1111 1111")] == ["card"]


def test_entities_option_limits_detection() -> None:
    text = "mail a@b.co or call 9876543210"
    assert redact_text(text, ("email",))[0] == "mail [EMAIL] or call 9876543210"


async def test_redact_action_rewrites_payload_and_reports_counts(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await PII().check(make_ctx("input"), "mail a@b.co and c@d.io, call 9876543210")
    assert result.action == "redact"
    assert result.payload == "mail [EMAIL] and [EMAIL], call [PHONE]"
    assert result.details == {"email": 2, "phone": 1}
    assert not result.tripwire


async def test_nothing_found_allows(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await PII().check(make_ctx("input"), "nothing sensitive here")
    assert result.action == "allow"


async def test_block_action_trips(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await PII(action="block").check(make_ctx("input"), "card 4111111111111111")
    assert result.action == "block"
    assert result.tripwire
    assert result.details == {"card": 1}


async def test_walks_dicts_lists_and_models(make_ctx) -> None:  # type: ignore[no-untyped-def]
    ctx = make_ctx("output")

    class Out(BaseModel):
        name: str
        contact: str
        n: int

    result = await PII().check(ctx, Out(name="Ann", contact="ann@example.com", n=3))
    assert isinstance(result.payload, Out)
    assert result.payload.contact == "[EMAIL]" and result.payload.n == 3

    result = await PII().check(ctx, {"a": ["x@y.zz", {"b": "ok"}], "c": 5})
    assert result.payload == {"a": ["[EMAIL]", {"b": "ok"}], "c": 5}


async def test_content_parts_skip_images(make_ctx) -> None:  # type: ignore[no-untyped-def]
    parts = [
        {"type": "text", "text": "my mail is a@b.co"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,4111111111111111AAAA"}},
    ]
    result = await PII().check(make_ctx("input"), parts)
    assert result.payload[0]["text"] == "my mail is [EMAIL]"
    assert result.payload[1] == parts[1]


async def test_tool_input_only_rewrites_arguments(make_ctx) -> None:  # type: ignore[no-untyped-def]
    payload = {"tool": "send_mail", "arguments": {"to": "a@b.co", "body": "hi"}}
    result = await PII().check(make_ctx("tool_input", tool="send_mail"), payload)
    assert result.payload == {"tool": "send_mail", "arguments": {"to": "[EMAIL]", "body": "hi"}}


async def test_extra_patterns(make_ctx) -> None:  # type: ignore[no-untyped-def]
    g = PII(entities=("email",), extra_patterns={"employee_id": r"EMP\d{5}"})
    result = await g.check(make_ctx("output"), "EMP12345 wrote to a@b.co")
    assert result.payload == "[EMPLOYEE_ID] wrote to [EMAIL]"
    assert g.to_spec()["config"]["extra_patterns"] == {"employee_id": r"EMP\d{5}"}


def test_compiled_extra_patterns_are_not_spec_compatible() -> None:
    g = PII(extra_patterns={"x": re.compile("X+")})
    with pytest.raises(NotSpecCompatible):
        g.to_spec()


def test_unknown_entity_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown PII entities"):
        PII(entities=("email", "dna"))
