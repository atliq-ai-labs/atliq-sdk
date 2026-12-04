"""Spans of the retrieval path (OpenTelemetry GenAI conventions).

``retrieval {collection}`` carries ``gen_ai.operation.name = retrieval``, ``gen_ai.data_source.id`` and
``gen_ai.retrieval.top_k``; its children are ``embed`` and ``db.query``. The answer step is ``chat {model}``.
Spans go to the ``Tracer`` held by ``PipelineContext.trace`` (an agent run's tracer, ``RecordingTracer`` in
tests) and otherwise to the OpenTelemetry API, so they appear wherever a tracer provider is configured. Query
text and excerpts are attached only when content capture is on.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping
from typing import Any

from opentelemetry import trace as otel_trace

from atliq import __version__

__all__ = [
    "DATA_SOURCE_ID",
    "OPERATION",
    "QUERY_TEXT",
    "TOP_K",
    "capture_content",
    "span",
]

OPERATION = "gen_ai.operation.name"
DATA_SOURCE_ID = "gen_ai.data_source.id"
TOP_K = "gen_ai.retrieval.top_k"
QUERY_TEXT = "gen_ai.retrieval.query.text"  # only with content capture


def _tracer_of(ctx: Any) -> Any | None:
    trace_handle = getattr(ctx, "trace", None)
    return trace_handle if trace_handle is not None and hasattr(trace_handle, "span") else None


def capture_content(ctx: Any, default: bool = False) -> bool:
    """Whether query text and excerpts may be attached to spans."""
    tracer = _tracer_of(ctx)
    return bool(getattr(tracer, "capture_content", False)) or default


@contextlib.contextmanager
def span(name: str, attributes: Mapping[str, Any] | None = None, ctx: Any = None) -> Iterator[Any]:
    """A span named ``name``; the handle supports ``set_attribute``."""
    tracer = _tracer_of(ctx)
    attrs = {k: v for k, v in (attributes or {}).items() if v is not None}
    if tracer is not None:
        with tracer.span(name, attrs) as handle:
            yield handle
        return
    with otel_trace.get_tracer("atliq.rag", __version__).start_as_current_span(name, attributes=attrs) as handle:
        yield handle
