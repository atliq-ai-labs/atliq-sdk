"""``tool_allowlist`` and ``tool_args``: guardrails for tool calls."""

from __future__ import annotations

import fnmatch
import posixpath
import re
from collections.abc import Mapping, Sequence
from typing import Any

from atliq.connectors.config import ConnectorConfig
from atliq.errors import ConfigurationError
from atliq.guardrails.base import GuardrailResult
from atliq.guardrails.catalog._base import CatalogGuardrail
from atliq.guardrails.context import GuardrailContext

__all__ = ["RULE_KEYS", "ToolAllowlist", "ToolArgs", "check_rules"]

RULE_KEYS = {"maximum", "minimum", "enum", "regex", "path_allowlist", "max_length", "min_length", "required"}


def _tool_of(ctx: GuardrailContext, payload: Any) -> tuple[str | None, dict[str, Any]]:
    """``(tool name, arguments)`` of a tool-input payload (``{"tool", "arguments"}``) or of a bare tool name."""
    if isinstance(payload, Mapping):
        args = payload.get("arguments")
        return payload.get("tool") or ctx.tool, dict(args) if isinstance(args, Mapping) else {}
    if isinstance(payload, str):
        return payload, {}
    return ctx.tool, {}


class ToolAllowlist(CatalogGuardrail):
    """Blocks calls to tools outside ``tools`` (names or ``fnmatch`` globs). Use it as a tool-input
    guardrail; ``on_block="tool_error"`` lets the model see which tools are allowed and carry on."""

    name = "tool_allowlist"
    capabilities = {"placements": {"tool_input"}}

    class Config(ConnectorConfig):
        tools: list[str]

    def __init__(self, tools: Sequence[str]) -> None:
        super().__init__(config=self.Config(tools=list(tools)))

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        cfg: Any = self.config
        tool, _ = _tool_of(ctx, payload)
        if tool is None:
            return GuardrailResult.block("tool call without a tool name", allowed=cfg.tools)
        if any(fnmatch.fnmatchcase(tool, pattern) for pattern in cfg.tools):
            return GuardrailResult.allow(tool=tool)
        return GuardrailResult.block(f"tool '{tool}' is not in the allowlist", tool=tool, allowed=cfg.tools)


def _lookup(args: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    cur: Any = args
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _path_ok(value: str, allowed: Sequence[str]) -> bool:
    norm = posixpath.normpath(value.replace("\\", "/"))
    if ".." in norm.split("/"):
        return False
    for root in allowed:
        base = posixpath.normpath(root.replace("\\", "/"))
        if norm == base or norm.startswith(base.rstrip("/") + "/"):
            return True
    return False


def check_rules(args: Mapping[str, Any], rules: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Violations of ``rules`` (``{"amount": {"maximum": 5000}}``) by ``args``; a rule only applies when its
    argument is present unless it says ``required``."""
    problems: list[str] = []
    for path, rule in rules.items():
        present, value = _lookup(args, path)
        if not present or value is None:
            if rule.get("required"):
                problems.append(f"{path}: is required")
            continue
        if "maximum" in rule and (not isinstance(value, (int, float)) or isinstance(value, bool) or value > rule["maximum"]):
            problems.append(f"{path}: {value!r} is above the maximum {rule['maximum']}")
        if "minimum" in rule and (not isinstance(value, (int, float)) or isinstance(value, bool) or value < rule["minimum"]):
            problems.append(f"{path}: {value!r} is below the minimum {rule['minimum']}")
        if "enum" in rule and value not in rule["enum"]:
            problems.append(f"{path}: {value!r} is not one of {list(rule['enum'])}")
        if "regex" in rule and not (isinstance(value, str) and re.search(rule["regex"], value)):
            problems.append(f"{path}: {value!r} does not match {rule['regex']}")
        if "max_length" in rule and (not hasattr(value, "__len__") or len(value) > rule["max_length"]):
            problems.append(f"{path}: longer than {rule['max_length']}")
        if "min_length" in rule and (not hasattr(value, "__len__") or len(value) < rule["min_length"]):
            problems.append(f"{path}: shorter than {rule['min_length']}")
        if "path_allowlist" in rule and not (isinstance(value, str) and _path_ok(value, rule["path_allowlist"])):
            problems.append(f"{path}: {value!r} is outside the allowed paths {list(rule['path_allowlist'])}")
    return problems


class ToolArgs(CatalogGuardrail):
    """Per-argument constraints for one tool (``tool`` may be a glob).

    ``rules`` maps an argument path (dotted for nested values) to constraints: ``maximum``, ``minimum``,
    ``enum``, ``regex``, ``max_length``, ``min_length``, ``path_allowlist`` (directories; ``..`` traversal is
    rejected) and ``required``. Calls to other tools pass.
    """

    name = "tool_args"
    capabilities = {"placements": {"tool_input"}}

    class Config(ConnectorConfig):
        tool: str
        rules: dict[str, dict[str, Any]]

    def __init__(self, tool: str, rules: Mapping[str, Mapping[str, Any]]) -> None:
        for path, rule in rules.items():
            unknown = set(rule) - RULE_KEYS
            if unknown:
                raise ConfigurationError(
                    f"unknown rule(s) {sorted(unknown)} for argument '{path}'; known: {sorted(RULE_KEYS)}", "INVALID_CONFIG"
                )
            if "regex" in rule:
                re.compile(rule["regex"])
        super().__init__(config=self.Config(tool=tool, rules={k: dict(v) for k, v in rules.items()}))

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        cfg: Any = self.config
        tool, args = _tool_of(ctx, payload)
        if tool is None or not fnmatch.fnmatchcase(tool, cfg.tool):
            return GuardrailResult.allow()
        problems = check_rules(args, cfg.rules)
        if problems:
            return GuardrailResult.block(f"arguments of '{tool}' violate the rules: " + "; ".join(problems), tool=tool, violations=problems)
        return GuardrailResult.allow(tool=tool)
