"""Chunk and document metadata rules of the stored schema.

Stored metadata values are strings or lists of strings. Numbers and dates are stored in their string form and
any other value type is rejected (the service answers 422 ``VALIDATION_ERROR``). Chunk metadata always holds the
document's metadata plus the system keys ``doc_id``, ``title``, ``source`` (the document's ``external_id``, if
any) and ``content_type``; callers cannot override the system keys.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, time
from typing import Any

from atliq.errors import AtliqError

__all__ = ["SYSTEM_KEYS", "InvalidMetadata", "normalize_metadata", "system_metadata"]

SYSTEM_KEYS = ("doc_id", "title", "source", "content_type")


class InvalidMetadata(AtliqError, ValueError):
    """A metadata value is not a string, a number, a date or a list of those. ``key`` names the offender."""

    def __init__(self, message: str, key: str | None = None) -> None:
        super().__init__(message)
        self.key = key


def _scalar(key: str, value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):  # a bool is an int in Python but not a number in JSON
        raise InvalidMetadata(f"metadata '{key}': booleans are not allowed (use the strings 'true' / 'false')", key)
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    raise InvalidMetadata(
        f"metadata '{key}': a value must be a string, a number, a date or a list of those, not {type(value).__name__}", key
    )


def normalize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, str | list[str]]:
    """The stored form of ``metadata``: ``{key: "text"}`` or ``{key: ["text", ...]}``. Raises
    :class:`InvalidMetadata` (a ``ValueError``) for any other value type."""
    out: dict[str, str | list[str]] = {}
    for key, value in (metadata or {}).items():
        if not isinstance(key, str):
            raise InvalidMetadata(f"metadata keys must be strings, got {key!r}")
        if isinstance(value, (list, tuple, set, frozenset)):
            items = sorted(value, key=str) if isinstance(value, (set, frozenset)) else list(value)
            out[key] = [_scalar(key, v) for v in items]
        else:
            out[key] = _scalar(key, value)
    return out


def system_metadata(
    doc_id: str | None, title: str | None, external_id: str | None, content_type: str | None
) -> dict[str, str]:
    """The system keys of a chunk's metadata (keys without a value are left out)."""
    pairs = (("doc_id", doc_id), ("title", title), ("source", external_id), ("content_type", content_type))
    return {key: value for key, value in pairs if value}
