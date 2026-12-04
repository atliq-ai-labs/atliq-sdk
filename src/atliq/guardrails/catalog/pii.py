"""``pii``: detect and redact personal data with validated regular expressions."""

from __future__ import annotations

import ipaddress
import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import field_validator

from atliq.connectors.config import ConnectorConfig
from atliq.errors import NotSpecCompatible
from atliq.guardrails._text import iter_payload_strings, map_payload
from atliq.guardrails.base import GuardrailResult
from atliq.guardrails.catalog._base import CatalogGuardrail
from atliq.guardrails.context import GuardrailContext

__all__ = ["ALL_ENTITIES", "DEFAULT_ENTITIES", "PII", "find_entities", "luhn_valid", "redact_text", "verhoeff_valid"]

DEFAULT_ENTITIES: tuple[str, ...] = ("email", "phone", "card", "passport", "pan", "aadhaar", "ip")
ALL_ENTITIES = DEFAULT_ENTITIES

# --------------------------------------------------------------------------- validators


def luhn_valid(digits: str) -> bool:
    """Luhn checksum (payment cards)."""
    if not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


_VD = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_VP = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]
_VINV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(digits: str) -> bool:
    """Verhoeff checksum (Aadhaar numbers)."""
    if not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return c == 0


def verhoeff_checksum(digits: str) -> str:
    """The Verhoeff check digit to append to ``digits`` (used to build valid test numbers)."""
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VD[c][_VP[(i + 1) % 8][int(ch)]]
    return str(_VINV[c])


# --------------------------------------------------------------------------- matchers


@dataclass(frozen=True)
class _Found:
    entity: str
    start: int
    end: int
    priority: int


_EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])")
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])")
_AADHAAR = re.compile(r"(?<!\d)(?<!\d[ -])[2-9]\d{3}([ -]?)\d{4}\1\d{4}(?![ -]?\d)")
_PAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])")
_PASSPORT_IN = re.compile(r"(?<![A-Za-z0-9])[A-PR-WY][1-9]\d{6}(?![A-Za-z0-9])")
_PASSPORT_CTX = re.compile(
    r"(?i)\bpassport(?:\s*(?:no\.?|number|num|#))?\s*[:#\-]?\s*(?P<num>(?=[A-Z0-9]*\d)[A-Z0-9]{6,9})(?![A-Za-z0-9])"
)
_IPV4 = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\d.])")
_IPV6 = re.compile(r"(?<![\w:])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?![\w:])")
_PHONE = re.compile(r"(?<![\w+])\+?\(?\d[\d ()\-]{8,18}\d(?![\w])")
_DATE_LIKE = re.compile(r"^\d{4}-\d{2}-\d{2}|^\d{2}[-/]\d{2}[-/]\d{4}")
_PAN_TYPES = set("ABCFGHLJPT")


def _find_email(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _EMAIL.finditer(text)]


def _find_card(text: str) -> list[tuple[int, int]]:
    out = []
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and luhn_valid(digits):
            out.append(m.span())
    return out


def _find_aadhaar(text: str) -> list[tuple[int, int]]:
    out = []
    for m in _AADHAAR.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if len(digits) == 12 and verhoeff_valid(digits):
            out.append(m.span())
    return out


def _find_pan(text: str) -> list[tuple[int, int]]:
    return [m.span() for m in _PAN.finditer(text) if m.group()[3] in _PAN_TYPES]


def _find_passport(text: str) -> list[tuple[int, int]]:
    spans = [m.span() for m in _PASSPORT_IN.finditer(text)]
    spans += [m.span("num") for m in _PASSPORT_CTX.finditer(text)]
    return spans


def _find_ip(text: str) -> list[tuple[int, int]]:
    out = [m.span() for m in _IPV4.finditer(text)]
    for m in _IPV6.finditer(text):
        candidate = m.group()
        if candidate.count(":") < 2:
            continue
        try:
            ipaddress.IPv6Address(candidate)
        except ValueError:
            continue
        out.append(m.span())
    return out


def _find_phone(text: str) -> list[tuple[int, int]]:
    out = []
    for m in _PHONE.finditer(text):
        raw = m.group().rstrip(" -(")
        digits = re.sub(r"\D", "", raw)
        if not 10 <= len(digits) <= 15 or _DATE_LIKE.match(raw):
            continue
        has_plus = raw.startswith("+")
        formatted = bool(re.search(r"[ ()\-]", raw))
        if not has_plus and not formatted and not (len(digits) == 10 and digits[0] in "6789"):
            continue  # a bare run of digits is only a phone number when it looks like an Indian mobile
        groups = [g for g in re.split(r"[^\d]+", raw.lstrip("+")) if g]
        if len(groups) >= 2 and any(len(g) < 3 for g in groups[-2:]):
            continue
        out.append((m.start(), m.start() + len(raw)))
    return out


_FINDERS: dict[str, tuple[Callable[[str], list[tuple[int, int]]], int, str]] = {
    # entity: (finder, priority: lower wins an overlap, replacement label)
    "card": (_find_card, 0, "[CARD]"),
    "aadhaar": (_find_aadhaar, 1, "[AADHAAR]"),
    "pan": (_find_pan, 2, "[PAN]"),
    "passport": (_find_passport, 3, "[PASSPORT]"),
    "email": (_find_email, 4, "[EMAIL]"),
    "ip": (_find_ip, 5, "[IP]"),
    "phone": (_find_phone, 6, "[PHONE]"),
}


def find_entities(
    text: str,
    entities: Sequence[str] = DEFAULT_ENTITIES,
    extra_patterns: Mapping[str, re.Pattern[str]] | None = None,
) -> list[tuple[str, int, int]]:
    """Non-overlapping ``(entity, start, end)`` matches in ``text``, ordered by position.

    When two entities overlap the one with the stricter validation wins (card, Aadhaar and PAN before
    email, IP and phone), then the longer span.
    """
    found: list[_Found] = []
    for entity in entities:
        finder, priority, _label = _FINDERS[entity]
        found.extend(_Found(entity, s, e, priority) for s, e in finder(text))
    for i, (name, pattern) in enumerate((extra_patterns or {}).items()):
        found.extend(_Found(name, m.start(), m.end(), -1 - i) for m in pattern.finditer(text) if m.end() > m.start())
    found.sort(key=lambda f: (f.priority, -(f.end - f.start), f.start))
    kept: list[_Found] = []
    for f in found:
        if all(f.end <= k.start or f.start >= k.end for k in kept):
            kept.append(f)
    kept.sort(key=lambda f: f.start)
    return [(f.entity, f.start, f.end) for f in kept]


def _label(entity: str) -> str:
    if entity in _FINDERS:
        return _FINDERS[entity][2]
    return "[" + re.sub(r"\W+", "_", entity).upper() + "]"


def redact_text(
    text: str,
    entities: Sequence[str] = DEFAULT_ENTITIES,
    extra_patterns: Mapping[str, re.Pattern[str]] | None = None,
) -> tuple[str, Counter[str]]:
    """``text`` with every match replaced by its label (``[EMAIL]``...), and the counts per entity."""
    matches = find_entities(text, entities, extra_patterns)
    counts: Counter[str] = Counter()
    out = text
    for entity, start, end in reversed(matches):
        out = out[:start] + _label(entity) + out[end:]
        counts[entity] += 1
    return out, counts


class PII(CatalogGuardrail):
    """Detects emails, phone numbers, payment cards, passports, PAN, Aadhaar and IP addresses.

    Matches are validated (Luhn for cards, Verhoeff for Aadhaar, the PAN entity letter, IP parsing) to keep
    false positives down. ``action="redact"`` replaces matches with ``[EMAIL]``, ``[PHONE]``, ``[CARD]``,
    ``[PASSPORT]``, ``[PAN]``, ``[AADHAAR]``, ``[IP]``; ``"block"`` stops the run. ``details`` holds the
    entity counts (``{"email": 2, "phone": 1}``). ``extra_patterns`` maps a name to a regular expression
    (redacted as ``[NAME]``).
    """

    name = "pii"
    capabilities = {"placements": {"input", "output", "tool_input", "tool_output"}}

    class Config(ConnectorConfig):
        entities: tuple[str, ...] = DEFAULT_ENTITIES
        action: Literal["redact", "block"] = "redact"
        extra_patterns: dict[str, Any] | None = None

        @field_validator("entities")
        @classmethod
        def _known(cls, value: tuple[str, ...]) -> tuple[str, ...]:
            unknown = [e for e in value if e not in _FINDERS]
            if unknown:
                raise ValueError(f"unknown PII entities {unknown}; known: {sorted(_FINDERS)}")
            return value

    def __init__(
        self,
        entities: Sequence[str] = DEFAULT_ENTITIES,
        action: Literal["redact", "block"] = "redact",
        extra_patterns: Mapping[str, str | re.Pattern[str]] | None = None,
    ) -> None:
        super().__init__(
            config=self.Config(
                entities=tuple(entities),
                action=action,
                extra_patterns=dict(extra_patterns) if extra_patterns else None,
            )
        )
        cfg: Any = self.config
        self._patterns: dict[str, re.Pattern[str]] = {
            n: (p if isinstance(p, re.Pattern) else re.compile(p)) for n, p in (cfg.extra_patterns or {}).items()
        }

    def _spec_config(self) -> dict[str, Any]:
        cfg: Any = self.config
        if any(not isinstance(p, str) for p in (cfg.extra_patterns or {}).values()):
            raise NotSpecCompatible("config.extra_patterns", "compiled patterns cannot be written to a spec; use strings")
        return {k: v for k, v in {"entities": list(cfg.entities), "action": cfg.action, "extra_patterns": cfg.extra_patterns}.items() if v is not None}

    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult:
        cfg: Any = self.config
        counts: Counter[str] = Counter()
        if cfg.action == "block":
            for s in iter_payload_strings(ctx, payload):
                _, c = redact_text(s, cfg.entities, self._patterns)
                counts.update(c)
            if not counts:
                return GuardrailResult.allow()
            found: dict[str, Any] = dict(counts)
            return GuardrailResult.block("personal data found: " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())), **found)

        def rewrite(s: str) -> str:
            new, c = redact_text(s, cfg.entities, self._patterns)
            counts.update(c)
            return new

        rewritten = map_payload(ctx, payload, rewrite)
        if not counts:
            return GuardrailResult.allow()
        return GuardrailResult.redact(rewritten, "personal data redacted: " + ", ".join(f"{k} x{v}" for k, v in sorted(counts.items())), **counts)
