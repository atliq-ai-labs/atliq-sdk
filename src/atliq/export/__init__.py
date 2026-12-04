"""Export: render complete project repositories from spec documents.

``render_agent_project`` and ``render_pipeline_project`` are the single implementation behind the platforms'
Export endpoints and the CLI. Rendering is deterministic: the same spec gives the same bytes.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from atliq.export._files import ProjectFiles
    from atliq.export.agent_project import render_agent_project, sample_agent_spec
    from atliq.export.pipeline_project import render_pipeline_project, sample_pipeline_spec

_LAZY = {
    "ProjectFiles": "atliq.export._files",
    "render_agent_project": "atliq.export.agent_project",
    "sample_agent_spec": "atliq.export.agent_project",
    "render_pipeline_project": "atliq.export.pipeline_project",
    "sample_pipeline_spec": "atliq.export.pipeline_project",
}

__all__ = [
    "ProjectFiles",
    "render_agent_project",
    "render_pipeline_project",
    "sample_agent_spec",
    "sample_pipeline_spec",
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'atliq.export' has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
