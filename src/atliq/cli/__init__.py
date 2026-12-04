"""The ``atliq`` command line. Install the extra: ``pip install 'atliq-sdk[cli]'``."""

from __future__ import annotations

try:
    import rich  # noqa: F401
    import typer  # noqa: F401
except ImportError as exc:  # pragma: no cover - exercised by installing without the extra
    raise ImportError(
        "the atliq command line needs typer and rich: pip install 'atliq-sdk[cli]'"
    ) from exc

__all__: list[str] = []
