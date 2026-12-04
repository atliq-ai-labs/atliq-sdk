"""``secrets``: detect API keys, tokens and private keys in outputs and tool results."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Literal

from atliq.connectors.config import ConnectorConfig
from atliq.guardrails._text import iter_payload_strings, map_payload
from atliq.guardrails.base import GuardrailResult
from atliq.guardrails.catalog._base import CatalogGuardrail
from atliq.guardrails.context import GuardrailContext

__all__ = ["SECRET_KINDS", "Secrets", "find_secrets", "redact_secrets"]


def _entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


# kind -> (pattern, group holding the secret (0 = whole match), minimum entropy or None)
_PATTERNS: dict[str, tuple[re.Pattern[str], int, float | None]] = {
    "private_key": (
        re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----(?:.*?-----END (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----|[\s\S]*)",
            re.S,
        ),
        0,
        None,
    ),
    "aws_access_key": (re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA|AGPA|AIDA|AROA)[A-Z0-9]{16}(?![A-Z0-9])"), 0, None),
    "aws_secret_key": (
        re.compile(r"(?i)aws[_\-\s]?secret[_\-\s]?(?:access[_\-\s]?)?key\s*[:=]\s*['\"]?([A-Za-z0-9/+=]{40})(?![A-Za-z0-9/+=])"),
        1,
        None,
    ),
    "github_token": (re.compile(r"(?<![A-Za-z0-9_])(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})"), 0, None),
    "slack_token": (re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{10,}"), 0, None),
    "stripe_key": (re.compile(r"(?<![A-Za-z0-9_])(?:sk|rk|pk)_live_[0-9A-Za-z]{16,}"), 0, None),
    "google_api_key": (re.compile(r"(?<![A-Za-z0-9_-])AIza[0-9A-Za-z_\-]{35}(?![A-Za-z0-9_-])"), 0, None),
    "llm_api_key": (re.compile(r"(?<![A-Za-z0-9_-])sk-(?:ant-|proj-|live-)?[A-Za-z0-9_\-]{20,}"), 0, 3.0),
    "jwt": (re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), 0, None),
    "azure_storage_key": (re.compile(r"(?i)AccountKey=([A-Za-z0-9+/]{40,}={0,2})"), 1, None),
    "bearer_token": (re.compile(r"(?i)\bBearer\s+([A-Za-z0-9\-._~+/]{20,}=*)"), 1, 3.0),
    "connection_string": (re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqps?)://[^\s:/@]+:([^\s@/]{3,})@"), 1, None),
    "generic_secret": (
        re.compile(r"(?i)\b(?:api[_\-]?key|secret(?:[_\-]?key)?|access[_\-]?token|auth[_\-]?token|client[_\-]?secret|passwd|password|pwd)\b\s*[:=]\s*['\"]?([A-Za-z0-9/_\-+=.!@#$%^&*]{12,})"),
        1,
        3.0,
    ),
}

SECRET_KINDS: tuple[str, ...] = tuple(_PATTERNS)


def find_secrets(text: str) -> list[tuple[str, int, int]]:
    """Non-overlapping ``(kind, start, end)`` spans of secrets in ``text``, ordered by position."""
    found: list[tuple[int, int, int, str]] = []  # (priority, start, end, kind)
    for priority, (kind, (pattern, group, min_entropy)) in enumerate(_PATTERNS.items()):
        for m in pattern.finditer(text):
            value = m.group(group)
            if min_entropy is not None and _entropy(value) < min_entropy:
                continue
            if kind == "generic_secret" and value.lower() in {"password", "changeme", "placeholder", "yourpassword"}:
                continue
            found.append((priority, m.start(group), m.end(group), kind))
    found.sort(key=lambda f: (f[0], -(f[2] - f[1]), f[1]))
    kept: list[tuple[int, int, int, str]] = []
    for f in found:
        if all(f[2] <= k[1] or f[1] >= k[2] for k in kept):
            kept.append(f)
    kept.sort(key=lambda f: f[1])
    return [(k[3], k[1], k[2]) for k in kept]


def redact_secrets(text: str) -> tuple[str, Counter[str]]:
    counts: Counter[str] = Counter()
    out = text
    for kind, start, end in reversed(find_secrets(text)):
        out = out[:start] + "[SECRET]" + out[end:]
        counts[kind] += 1
    return out, counts


class Secrets(CatalogGuardrail):
    """Detects secrets: cloud keys, API keys, access tokens, JWTs, private keys, credentials in connection
    strings and ``password=...`` style assignments (the last group needs a high-entropy value).

    ``action="block"`` (default) stops the run: a secret in an output or a tool result is a leak.
    ``"redact"`` replaces the secret with ``[SECRET]`` and continues. ``details`` holds counts per kind.
    """

    name = "secrets"
    capabilities = {"placements": {"input", "output", "tool_input", "tool_output"}}

    class Config(ConnectorConfig):
        action: Literal["block", "redact"] = "block"

    def __init__(self, action: Literal["block", "redact"] = "block") -> None:
        super().__init__(config=self.Config(action=action))

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        cfg: Any = self.config
        counts: Counter[str] = Counter()
        if cfg.action == "block":
            for s in iter_payload_strings(ctx, payload):
                counts.update(k for k, _, _ in find_secrets(s))
            if not counts:
                return GuardrailResult.allow()
            details: dict[str, Any] = dict(counts)
            return GuardrailResult.block("secret found: " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())), **details)

        def rewrite(s: str) -> str:
            new, c = redact_secrets(s)
            counts.update(c)
            return new

        rewritten = map_payload(ctx, payload, rewrite)
        if not counts:
            return GuardrailResult.allow()
        return GuardrailResult.redact(rewritten, "secret redacted: " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())), **counts)
