"""The JSON Schema of the agent spec, generated from the Pydantic models.

``python -m atliq.agents.spec.schema`` rewrites the shipped ``agent.schema.json``.
"""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

from atliq.agents.spec.models import AgentSpec

__all__ = ["agent_schema", "load_shipped_schema", "write_schema"]

SCHEMA_ID = "https://atliq.ai/schemas/agent.schema.json"


def agent_schema() -> dict[str, Any]:
    """The schema as generated from the models right now."""
    schema = AgentSpec.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["$id"] = SCHEMA_ID
    schema["title"] = "Atliq agent spec (atliq.agentbuilder/v1)"
    return schema


def load_shipped_schema() -> dict[str, Any]:
    """The schema file that ships with the wheel."""
    text = resources.files("atliq.agents.spec").joinpath("agent.schema.json").read_text(encoding="utf-8")
    loaded: dict[str, Any] = json.loads(text)
    return loaded


def write_schema(path: Path | None = None) -> Path:
    target = path or Path(__file__).with_name("agent.schema.json")
    target.write_text(json.dumps(agent_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":  # pragma: no cover
    print(write_schema())
