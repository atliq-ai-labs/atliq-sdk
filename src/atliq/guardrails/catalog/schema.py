"""``schema``, ``regex`` and ``max_length``: structural checks on a payload."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any, Literal

import jsonschema
from pydantic import BaseModel, field_validator
from pydantic import ValidationError as PydanticValidationError

from atliq.connectors.config import ConnectorConfig
from atliq.errors import ConfigurationError, NotSpecCompatible
from atliq.guardrails._text import iter_payload_strings
from atliq.guardrails.base import GuardrailResult
from atliq.guardrails.catalog._base import CatalogGuardrail
from atliq.guardrails.context import GuardrailContext

__all__ = ["MaxLength", "Regex", "Schema"]


class Schema(CatalogGuardrail):
    """The payload must validate against a Pydantic model (``Schema(MyModel)``, code only) or a JSON
    schema (``Schema(json_schema={...})``, also usable in specs).

    A payload may be a model instance, a dict, or a JSON string. Failures block and list the errors in
    ``details["errors"]``.
    """

    name = "schema"

    class Config(ConnectorConfig):
        model: Any | None = None
        json_schema: dict[str, Any] | None = None

    def __init__(self, model: type[BaseModel] | None = None, json_schema: dict[str, Any] | None = None) -> None:
        if model is None and json_schema is None:
            raise ConfigurationError("Schema needs a Pydantic model or a json_schema", "INVALID_CONFIG")
        if model is not None and not (isinstance(model, type) and issubclass(model, BaseModel)):
            raise ConfigurationError("Schema(model=...) must be a Pydantic BaseModel subclass", "INVALID_CONFIG")
        if json_schema is not None:
            jsonschema.Draft202012Validator.check_schema(json_schema)
        super().__init__(config=self.Config(model=model, json_schema=json_schema))

    def _spec_config(self) -> dict[str, Any]:
        cfg: Any = self.config
        if cfg.model is not None:
            raise NotSpecCompatible("config.model", "a Pydantic class cannot be written to a spec; use json_schema")
        return {"json_schema": cfg.json_schema}

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        cfg: Any = self.config
        data = payload
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError as exc:
                return GuardrailResult.block(f"output is not valid JSON: {exc.msg}", errors=[exc.msg])
        errors: list[str] = []
        if cfg.model is not None:
            try:
                if isinstance(data, cfg.model):
                    pass
                elif isinstance(data, BaseModel):
                    cfg.model.model_validate(data.model_dump())
                else:
                    cfg.model.model_validate(data)
            except PydanticValidationError as exc:
                errors += [(".".join(str(p) for p in e["loc"]) or "<root>") + ": " + e["msg"] for e in exc.errors()]
        if cfg.json_schema is not None:
            instance = data.model_dump(mode="json") if isinstance(data, BaseModel) else data
            validator = jsonschema.Draft202012Validator(cfg.json_schema)
            errors += [(".".join(str(p) for p in e.path) or "<root>") + ": " + e.message for e in sorted(validator.iter_errors(instance), key=lambda e: list(e.path))]
        if errors:
            return GuardrailResult.block("payload does not match the schema: " + "; ".join(errors[:5]), errors=errors)
        return GuardrailResult.allow()


class Regex(CatalogGuardrail):
    """Pattern rules over the payload's text: block when any ``deny`` pattern is found; when ``allow``
    patterns are given, block unless at least one of them is found. Patterns use ``re.search``."""

    name = "regex"

    class Config(ConnectorConfig):
        deny: list[str] = []
        allow: list[str] = []
        ignore_case: bool = False

        @field_validator("deny", "allow")
        @classmethod
        def _compile(cls, value: list[str]) -> list[str]:
            for p in value:
                re.compile(p)
            return value

    def __init__(
        self,
        deny: Sequence[str | re.Pattern[str]] = (),
        allow: Sequence[str | re.Pattern[str]] = (),
        ignore_case: bool = False,
    ) -> None:
        super().__init__(
            config=self.Config(
                deny=[p.pattern if isinstance(p, re.Pattern) else p for p in deny],
                allow=[p.pattern if isinstance(p, re.Pattern) else p for p in allow],
                ignore_case=ignore_case,
            )
        )
        cfg: Any = self.config
        flags = re.I if cfg.ignore_case else 0
        self._deny = [re.compile(p, flags) for p in cfg.deny]
        self._allow = [re.compile(p, flags) for p in cfg.allow]

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        texts = list(iter_payload_strings(ctx, payload))
        for pattern in self._deny:
            for t in texts:
                m = pattern.search(t)
                if m:
                    return GuardrailResult.block(f"matched a denied pattern: {pattern.pattern}", pattern=pattern.pattern, match=m.group()[:80])
        if self._allow and not any(p.search(t) for p in self._allow for t in texts):
            return GuardrailResult.block("matched none of the allowed patterns", patterns=[p.pattern for p in self._allow])
        return GuardrailResult.allow()


class MaxLength(CatalogGuardrail):
    """Length limits on the payload's text, in ``chars`` and/or ``tokens`` (estimated as 4 characters per
    token). ``action="block"`` (default) blocks; ``"truncate"`` cuts a text payload to the limit."""

    name = "max_length"

    class Config(ConnectorConfig):
        chars: int | None = None
        tokens: int | None = None
        action: Literal["block", "truncate"] = "block"

    def __init__(
        self, chars: int | None = None, tokens: int | None = None, action: Literal["block", "truncate"] = "block"
    ) -> None:
        if chars is None and tokens is None:
            raise ConfigurationError("MaxLength needs chars= or tokens=", "INVALID_CONFIG")
        super().__init__(config=self.Config(chars=chars, tokens=tokens, action=action))

    def _limit_chars(self) -> int:
        cfg: Any = self.config
        limits = []
        if cfg.chars is not None:
            limits.append(cfg.chars)
        if cfg.tokens is not None:
            limits.append(cfg.tokens * 4)
        return int(min(limits))

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        cfg: Any = self.config
        texts = list(iter_payload_strings(ctx, payload))
        total = sum(len(t) for t in texts)
        est_tokens = (total + 3) // 4
        over_chars = cfg.chars is not None and total > cfg.chars
        over_tokens = cfg.tokens is not None and est_tokens > cfg.tokens
        details: dict[str, Any] = {"chars": total, "tokens": est_tokens}
        if not (over_chars or over_tokens):
            return GuardrailResult.allow(**details)
        if cfg.action == "truncate" and isinstance(payload, str):
            return GuardrailResult.replace(payload[: self._limit_chars()], "text truncated to the limit", **details)
        return GuardrailResult.block(f"payload is too long ({total} characters, about {est_tokens} tokens)", **details)
