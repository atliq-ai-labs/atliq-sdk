"""Tracing: the :class:`Tracer` protocol and the tracers that ship with the SDK."""

from __future__ import annotations

import contextlib
import contextvars
import os
import time
from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "ConsoleTracer",
    "NullTracer",
    "OtelTracer",
    "RecordingTracer",
    "SpanData",
    "SpanHandle",
    "Tracer",
    "format_traceparent",
    "parse_traceparent",
]


def _new_trace_id() -> str:
    return os.urandom(16).hex()


def _new_span_id() -> str:
    return os.urandom(8).hex()


def format_traceparent(trace_id: str, span_id: str) -> str:
    return f"00-{trace_id}-{span_id}-01"


def parse_traceparent(value: str | None) -> tuple[str, str] | None:
    """``(trace_id, parent_span_id)`` of a W3C ``traceparent`` or ``None`` when malformed."""
    if not value:
        return None
    parts = value.strip().split("-")
    if len(parts) != 4 or len(parts[1]) != 32 or len(parts[2]) != 16:
        return None
    return parts[1], parts[2]


def _clean(value: Any) -> Any:
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, (str, bool, int, float)) for v in value):
        return list(value)
    return str(value)


@runtime_checkable
class SpanHandle(Protocol):
    trace_id: str
    span_id: str

    @property
    def traceparent(self) -> str: ...

    def set_attribute(self, key: str, value: Any) -> None: ...

    def add_event(self, name: str, attributes: Mapping[str, Any] | None = None) -> None: ...

    def record_exception(self, exc: BaseException) -> None: ...


@runtime_checkable
class Tracer(Protocol):
    """Creates spans. ``capture_content`` controls whether prompts, arguments and results are attached."""

    capture_content: bool

    def span(
        self, name: str, attributes: Mapping[str, Any] | None = None, *, traceparent: str | None = None
    ) -> AbstractContextManager[SpanHandle]: ...

    def current_traceparent(self) -> str | None: ...


@dataclass
class SpanData:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    start: float = 0.0
    end: float | None = None
    exception: str | None = None
    depth: int = 0

    @property
    def traceparent(self) -> str:
        return format_traceparent(self.trace_id, self.span_id)

    # SpanHandle ---------------------------------------------------------------------------------
    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = _clean(value)

    def add_event(self, name: str, attributes: Mapping[str, Any] | None = None) -> None:
        self.events.append((name, {k: _clean(v) for k, v in (attributes or {}).items()}))

    def record_exception(self, exc: BaseException) -> None:
        self.exception = f"{type(exc).__name__}: {exc}"

    @property
    def duration_s(self) -> float:
        return (self.end if self.end is not None else time.monotonic()) - self.start


_current: contextvars.ContextVar[SpanData | None] = contextvars.ContextVar("atliq_current_span", default=None)


class _LocalTracer:
    """Span bookkeeping without OpenTelemetry (trace and span ids, parenting through a contextvar)."""

    capture_content: bool = False

    def __init__(self, capture_content: bool = False) -> None:
        self.capture_content = capture_content

    def _on_end(self, span: SpanData) -> None:  # pragma: no cover - hook
        return None

    @contextlib.contextmanager
    def span(
        self, name: str, attributes: Mapping[str, Any] | None = None, *, traceparent: str | None = None
    ) -> Iterator[SpanData]:
        parent = _current.get()
        remote = parse_traceparent(traceparent)
        if parent is not None:
            trace_id, parent_id = parent.trace_id, parent.span_id
        elif remote is not None:
            trace_id, parent_id = remote
        else:
            trace_id, parent_id = _new_trace_id(), None
        data = SpanData(
            name, trace_id, _new_span_id(), parent_id, start=time.monotonic(), depth=parent.depth + 1 if parent is not None else 0
        )
        for k, v in (attributes or {}).items():
            data.set_attribute(k, v)
        token = _current.set(data)
        try:
            yield data
        except BaseException as exc:
            data.record_exception(exc)
            raise
        finally:
            data.end = time.monotonic()
            _current.reset(token)
            self._on_end(data)

    def current_traceparent(self) -> str | None:
        cur = _current.get()
        return cur.traceparent if cur is not None else None


class NullTracer(_LocalTracer):
    """The default: keeps ids (so runs have a ``trace_id``) but records and exports nothing."""


class RecordingTracer(_LocalTracer):
    """Keeps finished spans in ``spans`` (tests)."""

    def __init__(self, capture_content: bool = False) -> None:
        super().__init__(capture_content)
        self.spans: list[SpanData] = []

    def _on_end(self, span: SpanData) -> None:
        self.spans.append(span)

    def named(self, prefix: str) -> list[SpanData]:
        return [s for s in self.spans if s.name.startswith(prefix)]


from atliq.tracing.console import ConsoleTracer  # noqa: E402
from atliq.tracing.otel import OtelTracer  # noqa: E402
