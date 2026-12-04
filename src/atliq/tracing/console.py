"""``ConsoleTracer``: prints finished spans as an indented tree, for local development."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, TextIO

if TYPE_CHECKING:
    from atliq.tracing import SpanData

from atliq.tracing import _LocalTracer

__all__ = ["ConsoleTracer"]


class ConsoleTracer(_LocalTracer):
    """Writes one line per finished span (children before parents) to ``stream`` (stderr by default)."""

    def __init__(self, stream: TextIO | None = None, capture_content: bool = False) -> None:
        super().__init__(capture_content)
        self._stream = stream

    def _on_end(self, span: SpanData) -> None:
        depth = span.depth
        attrs = " ".join(f"{k}={v}" for k, v in span.attributes.items() if k != "gen_ai.operation.name")
        status = f" ERROR {span.exception}" if span.exception else ""
        out = self._stream or sys.stderr
        out.write(f"{'  ' * depth}[{span.duration_s * 1000:7.1f} ms] {span.name} {attrs}{status}\n")
        for name, ev in span.events:
            out.write(f"{'  ' * (depth + 1)}* {name} {ev}\n")
