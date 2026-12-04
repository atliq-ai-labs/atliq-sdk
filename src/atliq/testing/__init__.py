"""``atliq.testing``: mocks, datasets, evaluators and eval runners.

Heavier parts load on first use, so importing ``atliq.testing`` stays cheap.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from atliq.testing.mock import (
    FakeClock,
    MockModel,
    RecordedRequest,
    Scripted,
    ScriptedTool,
    error,
    json,
    override_tools,
    text,
    tool_call,
    tool_calls,
)

if TYPE_CHECKING:  # pragma: no cover
    from atliq.testing.evals import Case, CaseResult, Dataset, EvalReport, EvalRunner
    from atliq.testing.evaluators import (
        Contains,
        Exact,
        GuardrailOutcome,
        JsonSchema,
        LLMJudge,
        MaxCost,
        MaxLatency,
        ToolTrajectory,
    )
    from atliq.testing.retrieval import (
        MRR,
        ContextPrecision,
        HitRateAtK,
        NDCGAtK,
        RecallAtK,
        RetrievalCase,
        RetrievalDataset,
        RetrievalEvalRunner,
    )

# name -> submodule that defines it
_LAZY: dict[str, str] = {
    **dict.fromkeys(["Case", "CaseResult", "Dataset", "EvalReport", "EvalRunner"], "atliq.testing.evals"),
    **dict.fromkeys(
        ["Exact", "Contains", "JsonSchema", "ToolTrajectory", "GuardrailOutcome", "LLMJudge", "MaxCost", "MaxLatency"],
        "atliq.testing.evaluators",
    ),
    **dict.fromkeys(
        [
            "RetrievalCase",
            "RetrievalDataset",
            "RetrievalEvalRunner",
            "RecallAtK",
            "HitRateAtK",
            "MRR",
            "NDCGAtK",
            "ContextPrecision",
        ],
        "atliq.testing.retrieval",
    ),
    **dict.fromkeys(
        [
            "SourceConnectorTests",
            "ParserConnectorTests",
            "ChunkerConnectorTests",
            "EmbedderConnectorTests",
            "IndexConnectorTests",
            "RetrieverConnectorTests",
            "RerankerConnectorTests",
            "ModelConnectorTests",
            "ToolkitTests",
            "GuardrailConnectorTests",
        ],
        "atliq.testing.connectors",
    ),
}

__all__ = [
    "MRR",
    "Case",
    "CaseResult",
    "ChunkerConnectorTests",
    "Contains",
    "ContextPrecision",
    "Dataset",
    "EmbedderConnectorTests",
    "EvalReport",
    "EvalRunner",
    "Exact",
    "FakeClock",
    "GuardrailConnectorTests",
    "GuardrailOutcome",
    "HitRateAtK",
    "IndexConnectorTests",
    "JsonSchema",
    "LLMJudge",
    "MaxCost",
    "MaxLatency",
    "MockModel",
    "ModelConnectorTests",
    "NDCGAtK",
    "ParserConnectorTests",
    "RecallAtK",
    "RecordedRequest",
    "RerankerConnectorTests",
    "RetrievalCase",
    "RetrievalDataset",
    "RetrievalEvalRunner",
    "RetrieverConnectorTests",
    "Scripted",
    "ScriptedTool",
    "SourceConnectorTests",
    "ToolTrajectory",
    "ToolkitTests",
    "error",
    "json",
    "override_tools",
    "text",
    "tool_call",
    "tool_calls",
]


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'atliq.testing' has no attribute {name!r}")
    return getattr(importlib.import_module(module), name)
