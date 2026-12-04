"""The guardrail catalog. Spec documents refer to entries by name."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError as PydanticValidationError

from atliq.errors import ConfigurationError, ConnectorNotFound
from atliq.guardrails.base import Guardrail
from atliq.guardrails.catalog.grounding import Grounding
from atliq.guardrails.catalog.injection import PromptInjection
from atliq.guardrails.catalog.pii import PII
from atliq.guardrails.catalog.safety import ContentSafety
from atliq.guardrails.catalog.schema import MaxLength, Regex, Schema
from atliq.guardrails.catalog.secrets import Secrets
from atliq.guardrails.catalog.tools import ToolAllowlist, ToolArgs
from atliq.guardrails.catalog.topic import Topic

__all__ = [
    "CATALOG",
    "PII",
    "ContentSafety",
    "Grounding",
    "MaxLength",
    "PromptInjection",
    "Regex",
    "Schema",
    "Secrets",
    "ToolAllowlist",
    "ToolArgs",
    "Topic",
    "create",
]

#: catalog name -> class (the names spec documents use)
CATALOG: dict[str, type] = {
    "pii": PII,
    "prompt_injection": PromptInjection,
    "topic": Topic,
    "content_safety": ContentSafety,
    "grounding": Grounding,
    "schema": Schema,
    "regex": Regex,
    "max_length": MaxLength,
    "secrets": Secrets,
    "tool_allowlist": ToolAllowlist,
    "tool_args": ToolArgs,
}


def create(name: str, config: dict[str, Any] | None = None) -> Guardrail:
    """Build a catalog guardrail from its spec form: ``create("pii", {"action": "redact"})``.

    Unknown names raise ``ConnectorNotFound`` (listing the catalog); a config that does not validate
    raises ``ConfigurationError``.
    """
    try:
        cls = CATALOG[name]
    except KeyError:
        raise ConnectorNotFound(f"unknown guardrail '{name}'; the catalog has: {', '.join(sorted(CATALOG))}") from None
    try:
        instance: Guardrail = cls(**(config or {}))
    except PydanticValidationError as exc:
        problems = "; ".join((".".join(str(p) for p in e["loc"]) or "<config>") + ": " + e["msg"] for e in exc.errors())
        raise ConfigurationError(f"invalid config for guardrail '{name}': {problems}", "INVALID_CONFIG") from exc
    except TypeError as exc:
        raise ConfigurationError(f"invalid config for guardrail '{name}': {exc}", "INVALID_CONFIG") from exc
    return instance
