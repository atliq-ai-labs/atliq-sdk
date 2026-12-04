"""``OtelTracer``: OpenTelemetry spans following the GenAI agent conventions.

Only ``opentelemetry-api`` is required: without an SDK or exporter configured the spans are no-ops. Install
the ``otel`` extra for the SDK and the OTLP exporter.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, Mapping
from typing import Any

from opentelemetry import trace
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from atliq.version import __version__

__all__ = ["OtelTracer"]

_propagator = TraceContextTextMapPropagator()


def _clean(value: Any) -> Any:
    if isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)) and all(isinstance(v, (str, bool, int, float)) for v in value):
        return list(value)
    return str(value)


class _OtelSpan:
    def __init__(self, span: trace.Span) -> None:
        self._span = span
        ctx = span.get_span_context()
        if ctx.is_valid:
            self.trace_id = format(ctx.trace_id, "032x")
            self.span_id = format(ctx.span_id, "016x")
        else:  # no SDK configured: keep ids so that runs still have a trace_id
            self.trace_id = os.urandom(16).hex()
            self.span_id = os.urandom(8).hex()

    @property
    def traceparent(self) -> str:
        return f"00-{self.trace_id}-{self.span_id}-01"

    def set_attribute(self, key: str, value: Any) -> None:
        self._span.set_attribute(key, _clean(value))

    def add_event(self, name: str, attributes: Mapping[str, Any] | None = None) -> None:
        self._span.add_event(name, {k: _clean(v) for k, v in (attributes or {}).items()})

    def record_exception(self, exc: BaseException) -> None:
        self._span.record_exception(exc)


class OtelTracer:
    """Creates OpenTelemetry spans: ``invoke_agent {name}``, ``chat {model}``, ``execute_tool {tool}``,
    ``retrieval {pipeline}``, ``atliq.guardrail {name}``, ``atliq.approval {tool}``.

    Prompts, arguments and results are attached only with ``capture_content=True``. A ``traceparent`` passed to
    ``span`` continues that trace (a resumed run continues its original trace).
    """

    def __init__(self, tracer_provider: Any | None = None, capture_content: bool = False) -> None:
        provider = tracer_provider or trace.get_tracer_provider()
        self._tracer = provider.get_tracer("atliq", __version__)
        self.capture_content = capture_content
        self._current_tp: list[str] = []

    @contextlib.contextmanager
    def span(
        self, name: str, attributes: Mapping[str, Any] | None = None, *, traceparent: str | None = None
    ) -> Iterator[_OtelSpan]:
        context = _propagator.extract({"traceparent": traceparent}) if traceparent else None
        attrs = {k: _clean(v) for k, v in (attributes or {}).items()}
        with self._tracer.start_as_current_span(name, context=context, attributes=attrs) as span:
            handle = _OtelSpan(span)
            self._current_tp.append(handle.traceparent)
            try:
                yield handle
            finally:
                self._current_tp.pop()

    def current_traceparent(self) -> str | None:
        span = trace.get_current_span()
        ctx = span.get_span_context()
        if ctx.is_valid:
            return f"00-{format(ctx.trace_id, '032x')}-{format(ctx.span_id, '016x')}-01"
        return self._current_tp[-1] if self._current_tp else None
