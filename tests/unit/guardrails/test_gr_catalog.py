"""The catalog registry, spec round trips and connector behaviour of every guardrail."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from atliq.connectors.base import GuardrailConnector
from atliq.errors import ConfigurationError, ConnectorNotFound, NotSpecCompatible
from atliq.guardrails import CATALOG, Guardrail, Guardrails, create
from atliq.guardrails.catalog import (
    PII,
    ContentSafety,
    Grounding,
    MaxLength,
    PromptInjection,
    Regex,
    Schema,
    Secrets,
    ToolAllowlist,
    ToolArgs,
    Topic,
)
from atliq.testing import MockModel

SPEC_FORMS: dict[str, dict[str, object]] = {
    "pii": {"entities": ["email", "card"], "action": "block"},
    "prompt_injection": {"sensitivity": "high", "mode": "heuristic"},
    "topic": {"allow": ["refunds"], "deny": ["politics"], "method": "embedding", "threshold": 0.3},
    "content_safety": {"categories": ["hate", "violence"], "threshold": 0.7},
    "grounding": {"mode": "citations", "min_support": 0.8},
    "schema": {"json_schema": {"type": "object"}},
    "regex": {"deny": ["foo"], "allow": [], "ignore_case": True},
    "max_length": {"chars": 100, "action": "truncate"},
    "secrets": {"action": "redact"},
    "tool_allowlist": {"tools": ["a", "b"]},
    "tool_args": {"tool": "refund", "rules": {"amount": {"maximum": 10}}},
}


def test_catalog_names() -> None:
    assert set(CATALOG) == {
        "pii", "prompt_injection", "topic", "content_safety", "grounding", "schema", "regex",
        "max_length", "secrets", "tool_allowlist", "tool_args",
    }  # fmt: skip
    assert set(SPEC_FORMS) == set(CATALOG)


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_every_entry_is_a_guardrail_connector(name: str) -> None:
    cls = CATALOG[name]
    assert issubclass(cls, GuardrailConnector)
    assert cls.name == name and cls.kind == "guardrail"
    g = create(name, SPEC_FORMS[name])
    assert isinstance(g, Guardrail)
    assert g.name == name


@pytest.mark.parametrize("name", sorted(CATALOG))
def test_spec_round_trip(name: str) -> None:
    g = create(name, SPEC_FORMS[name])
    spec = g.to_spec()  # type: ignore[attr-defined]
    assert spec["name"] == name
    again = create(spec["name"], spec["config"])
    assert again.to_spec() == spec  # type: ignore[attr-defined]
    for key, value in SPEC_FORMS[name].items():
        assert spec["config"][key] == value


@pytest.mark.parametrize("name", sorted(CATALOG))
async def test_lifecycle(name: str) -> None:
    g = create(name, SPEC_FORMS[name])
    await g.setup()  # type: ignore[attr-defined]
    await g.setup()  # type: ignore[attr-defined]  # idempotent
    assert (await g.health()).ok  # type: ignore[attr-defined]
    await g.close()  # type: ignore[attr-defined]
    await g.close()  # type: ignore[attr-defined]


def test_unknown_name_lists_the_catalog() -> None:
    with pytest.raises(ConnectorNotFound, match="pii"):
        create("nope")


@pytest.mark.parametrize(
    ("name", "config"),
    [
        ("pii", {"action": "explode"}),
        ("pii", {"entities": ["dna"]}),
        ("pii", {"colour": "red"}),
        ("max_length", {}),
        ("tool_allowlist", {}),
        ("topic", {}),
        ("schema", {}),
    ],
)
def test_invalid_config_is_a_configuration_error(name: str, config: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        create(name, config)


def test_code_only_configurations_are_not_spec_compatible() -> None:
    class M(BaseModel):
        x: int

    for g in (
        Schema(M),
        PromptInjection(mode="llm", model=MockModel([])),
        ContentSafety(model=MockModel([])),
        Grounding(mode="llm", model=MockModel([])),
        Topic(allow=["a"], method="llm", model=MockModel([])),
    ):
        with pytest.raises(NotSpecCompatible):
            g.to_spec()
    # an alias string is fine
    assert ContentSafety(model="fast").to_spec()["config"]["model"] == "fast"


def test_uses_model_flags() -> None:
    assert ContentSafety().uses_model
    assert PromptInjection(mode="llm").uses_model and not PromptInjection().uses_model
    assert Grounding(mode="llm").uses_model and not Grounding().uses_model
    assert Topic(allow=["a"]).uses_model and not Topic(allow=["a"], method="embedding").uses_model
    for g in (PII(), Secrets(), Regex(deny=["x"]), MaxLength(chars=1), ToolAllowlist(["a"]), ToolArgs("t", {})):
        assert not g.uses_model
    assert Guardrails(input=[PII()]).uses_model() is False
    assert Guardrails(output=[Grounding(mode="llm")]).uses_model() is True


def test_secret_values_are_not_in_repr() -> None:
    # catalog configs hold no credentials, but the connector repr must stay free of them anyway
    assert "AKIA" not in repr(Secrets())
    assert "PII(" in repr(PII())


async def test_guardrails_container_accepts_bare_catalog_entries() -> None:
    g = Guardrails(input=[PII(), PromptInjection()], output=[Secrets()], tool_input=[ToolAllowlist(["a"])], tool_output=[PII()])
    assert [p.name for p in g.input] == ["pii", "prompt_injection"]
    assert [p.name for p in g.tool_input] == ["tool_allowlist"]
