from __future__ import annotations

import pytest
from gr_data import load_data

from atliq.guardrails.catalog import Secrets
from atliq.guardrails.catalog.secrets import find_secrets, redact_secrets

DATA = load_data("secrets.json")
POSITIVE = [(kind, text) for kind, texts in DATA["positive"].items() for text in texts]


@pytest.mark.parametrize(("kind", "text"), POSITIVE)
def test_detects_each_kind(kind: str, text: str) -> None:
    kinds = [k for k, _, _ in find_secrets(text)]
    assert kind in kinds, (kind, kinds)


@pytest.mark.parametrize("text", DATA["negative"])
def test_no_false_positives(text: str) -> None:
    assert find_secrets(text) == []


def test_redaction_keeps_the_label_of_assignments() -> None:
    out, counts = redact_secrets("password = Zx9$kLm2Qw7!pRt4 and key AKIAIOSFODNN7EXAMPLE")
    assert out == "password = [SECRET] and key [SECRET]"
    assert counts == {"generic_secret": 1, "aws_access_key": 1}


async def test_default_action_blocks(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await Secrets().check(make_ctx("tool_output"), "token ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8")
    assert result.action == "block" and result.tripwire
    assert result.details == {"github_token": 1}


async def test_redact_action(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await Secrets(action="redact").check(make_ctx("output"), {"note": "key AKIAIOSFODNN7EXAMPLE", "n": 1})
    assert result.action == "redact"
    assert result.payload == {"note": "key [SECRET]", "n": 1}


async def test_clean_payload_allows(make_ctx) -> None:  # type: ignore[no-untyped-def]
    assert (await Secrets().check(make_ctx("output"), "all good")).action == "allow"


async def test_private_key_is_removed_whole(make_ctx) -> None:  # type: ignore[no-untyped-def]
    pem = DATA["positive"]["private_key"][0]
    result = await Secrets(action="redact").check(make_ctx("output"), f"here:\n{pem}\nbye")
    assert result.payload == "here:\n[SECRET]\nbye"
