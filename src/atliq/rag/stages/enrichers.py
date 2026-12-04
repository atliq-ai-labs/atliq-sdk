"""Enrichers: add metadata to chunks. ``enrich(document, chunk) -> dict[str, str]``."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from atliq.errors import ConfigurationError, NotSpecCompatible
from atliq.rag.protocols import Chunk, Document
from atliq.rag.util import call_maybe_async

__all__ = ["CallableEnricher", "Enricher", "MetadataFromPath", "StaticMetadata", "apply_enrichers"]


@runtime_checkable
class Enricher(Protocol):
    def enrich(self, document: Document, chunk: Chunk) -> Any: ...


def _expand(template: str) -> str:
    """``$1`` / ``${1}`` / ``$name`` group references to the ``\\g<...>`` form ``re`` understands."""
    return re.sub(r"\$\{?(\w+)\}?", lambda m: f"\\g<{m.group(1)}>", template)


class MetadataFromPath:
    """Metadata from the document path with regular expressions.

    Each rule is ``{"path_regex": "/policies/([^/]+)/", "set": {"doc_type": "$1"}}``. The pattern is searched in
    ``"/" + document.source`` (falling back to the file name), so a leading ``/`` anchors at the root.
    """

    def __init__(self, rules: Sequence[Mapping[str, Any]]) -> None:
        self.rules: list[dict[str, Any]] = []
        self._compiled: list[tuple[re.Pattern[str], dict[str, str]]] = []
        for i, rule in enumerate(rules):
            try:
                pattern = re.compile(rule["path_regex"])
                assignments = dict(rule["set"])
            except KeyError as exc:
                raise ConfigurationError(f"metadata rule {i} needs 'path_regex' and 'set' (missing {exc})") from exc
            except re.error as exc:
                raise ConfigurationError(f"metadata rule {i}: invalid path_regex: {exc}") from exc
            self.rules.append({"path_regex": rule["path_regex"], "set": assignments})
            self._compiled.append((pattern, {k: _expand(str(v)) for k, v in assignments.items()}))

    def enrich(self, document: Document, chunk: Chunk) -> dict[str, str]:
        path = "/" + (document.source or document.filename or "").lstrip("/")
        out: dict[str, str] = {}
        for pattern, assignments in self._compiled:
            m = pattern.search(path)
            if m:
                for key, template in assignments.items():
                    out[key] = m.expand(template)
        return out

    def to_spec(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.rules]


class StaticMetadata:
    """The same metadata for every chunk."""

    def __init__(self, metadata: Mapping[str, Any]) -> None:
        self.metadata = dict(metadata)

    def enrich(self, document: Document, chunk: Chunk) -> dict[str, Any]:
        return dict(self.metadata)

    def to_spec(self) -> dict[str, Any]:
        return dict(self.metadata)


class CallableEnricher:
    """An enricher from ``fn(document, chunk) -> dict`` (sync or async)."""

    def __init__(self, fn: Callable[[Document, Chunk], Any]) -> None:
        self.fn = fn

    def enrich(self, document: Document, chunk: Chunk) -> Any:
        return self.fn(document, chunk)

    def to_spec(self) -> Any:
        raise NotSpecCompatible("enrichers", "a callable enricher cannot be written to a spec")


async def apply_enrichers(enrichers: Sequence[Any], document: Document, chunk: Chunk) -> dict[str, Any]:
    """Run enrichers in order; later ones win on conflicts."""
    out: dict[str, Any] = {}
    for e in enrichers:
        result = await call_maybe_async(e.enrich, document, chunk)
        if result:
            out.update(result)
    return out
