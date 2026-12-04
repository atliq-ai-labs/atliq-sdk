"""Path tests for spec workflows: enumerate the paths through a workflow graph and run each one.

``enumerate_paths(spec)`` lists every cycle-free path from the start step to an ``end`` step.
``scripted_overrides(spec, path)`` builds what ``workflow.override(...)`` needs to follow a path with no
network: a ``MockModel`` that answers each ``llm``/``agent`` step, scripted tools whose results contain every
field the templates read, forced branch choices and forced approval decisions. ``run_path`` runs it.

Exported projects use these helpers for their generated tests (one test per path).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from jinja2 import nodes

from atliq.agents.result import RunResult
from atliq.agents.workflow.expressions import _ENV, walk_templates
from atliq.testing.mock import MockModel, Scripted, ScriptedTool, text
from atliq.testing.mock import json as mock_json

__all__ = [
    "WorkflowPath",
    "enumerate_paths",
    "referenced_fields",
    "run_path",
    "sample_from_schema",
    "sample_input",
    "scripted_overrides",
]


@dataclass
class WorkflowPath:
    """One route through the graph. ``choices`` and ``approvals`` list the decision taken each time the step
    is visited."""

    steps: list[str]
    end: str
    choices: dict[str, list[str]] = field(default_factory=dict)
    approvals: dict[str, list[str]] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return " > ".join(self.steps)


def _steps_of(spec: Mapping[str, Any] | Any) -> tuple[str, list[dict[str, Any]]]:
    doc = spec.to_spec() if hasattr(spec, "to_spec") else spec
    wf = doc["spec"]["workflow"]
    return str(wf["start"]), list(wf["steps"])


def enumerate_paths(spec: Mapping[str, Any] | Any, limit: int = 64) -> list[WorkflowPath]:
    """Every cycle-free path from the start step to an ``end`` step (at most ``limit`` of them).

    A branch contributes one path per case and one for the default; an approval step one for approval and, when
    it has ``on_reject``, one for rejection.
    """
    start, steps = _steps_of(spec)
    by_id = {s["id"]: s for s in steps}
    order = [s["id"] for s in steps]
    out: list[WorkflowPath] = []

    def following(step: dict[str, Any]) -> list[tuple[str, dict[str, str]]]:
        t = step["type"]
        if t == "end":
            return []
        if t == "branch":
            targets = [c["next"] for c in step["cases"]] + [step["default"]]
            return [(n, {"choice": n}) for n in dict.fromkeys(targets)]
        nxt = step.get("next") or (order[order.index(step["id"]) + 1] if order.index(step["id"]) + 1 < len(order) else None)
        result: list[tuple[str, dict[str, str]]] = []
        if nxt:
            result.append((nxt, {"approval": "approve"} if t == "approval" else {}))
        if t == "approval" and step.get("on_reject"):
            result.append((step["on_reject"], {"approval": "reject"}))
        return result

    def walk(step_id: str, path: list[str], choices: dict[str, list[str]], approvals: dict[str, list[str]]) -> None:
        if len(out) >= limit:
            return
        step = by_id[step_id]
        path = [*path, step_id]
        if step["type"] == "end":
            out.append(WorkflowPath(path, step_id, copy.deepcopy(choices), copy.deepcopy(approvals)))
            return
        for nxt, tag in following(step):
            if nxt in path:  # no loops: a cycle is not a path to an end
                continue
            c, a = copy.deepcopy(choices), copy.deepcopy(approvals)
            if "choice" in tag:
                c.setdefault(step_id, []).append(tag["choice"])
            if "approval" in tag:
                a.setdefault(step_id, []).append(tag["approval"])
            walk(nxt, path, c, a)

    walk(start, [], {}, {})
    return out


def sample_from_schema(schema: Mapping[str, Any] | None) -> Any:
    """A small value that satisfies ``schema`` (placeholders for tests; not random)."""
    if not schema:
        return "example"
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    for key in ("oneOf", "anyOf"):
        if schema.get(key):
            return sample_from_schema(schema[key][0])
    t = schema.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), t[0])
    if t == "object" or "properties" in schema:
        props = schema.get("properties", {})
        return {k: sample_from_schema(v) for k, v in props.items()}
    if t == "array":
        return [sample_from_schema(schema.get("items"))]
    if t == "integer":
        return 1
    if t == "number":
        return 1.0
    if t == "boolean":
        return True
    if t == "null":
        return None
    return "example"


def sample_input(spec: Mapping[str, Any] | Any) -> Any:
    doc = spec.to_spec() if hasattr(spec, "to_spec") else spec
    return sample_from_schema(doc["spec"].get("input_schema"))


def referenced_fields(spec: Mapping[str, Any] | Any) -> dict[str, dict[str, Any]]:
    """``{step_id: nested dict}`` of the fields templates read from ``steps.<id>.output...``."""
    doc = spec.to_spec() if hasattr(spec, "to_spec") else spec
    found: dict[str, dict[str, Any]] = {}
    for _, template in walk_templates(doc["spec"]["workflow"]):
        try:
            tree = _ENV.parse(template)
        except Exception:
            continue
        for node in tree.find_all((nodes.Getattr, nodes.Getitem)):
            chain: list[str] = []
            cur: Any = node
            while isinstance(cur, (nodes.Getattr, nodes.Getitem)):
                if isinstance(cur, nodes.Getattr):
                    chain.append(cur.attr)
                elif isinstance(cur.arg, nodes.Const):
                    chain.append(str(cur.arg.value))
                else:
                    break
                cur = cur.node
            if not (isinstance(cur, nodes.Name) and cur.name == "steps") or len(chain) < 3:
                continue
            chain.reverse()  # [step_id, "output", field, ...]
            if chain[1] != "output":
                continue
            target = found.setdefault(chain[0], {})
            for part in chain[2:-1]:
                nxt = target.get(part)
                if not isinstance(nxt, dict):
                    nxt = {}
                    target[part] = nxt
                target = nxt
            if chain[-1] != "output" and len(chain) > 2:
                target.setdefault(chain[-1], 1)
    return found


def scripted_overrides(spec: Mapping[str, Any] | Any, path: WorkflowPath | None = None) -> dict[str, Any]:
    """Keyword arguments for ``workflow.override(**...)`` that make the workflow follow ``path`` offline."""
    doc = spec.to_spec() if hasattr(spec, "to_spec") else spec
    start, steps = _steps_of(doc)
    path = path or (enumerate_paths(doc, limit=1) or [WorkflowPath([start], start)])[0]
    by_id = {s["id"]: s for s in steps}
    fields = referenced_fields(doc)

    model_script: list[Scripted] = []
    for sid in path.steps:
        step = by_id[sid]
        if step["type"] == "llm" or step["type"] == "agent":
            out = step.get("output") or {}
            if out.get("format") == "json":
                model_script.append(mock_json(sample_from_schema(out.get("schema"))))
            else:
                model_script.append(text("ok"))

    tools: list[ScriptedTool] = []
    seen: set[str] = set()
    for step in steps:
        if step["type"] == "tool" and step["tool"] not in seen:
            seen.add(step["tool"])
            result = fields.get(step["id"]) or {"ok": True}
            tools.append(
                ScriptedTool(step["tool"], result, side_effects="write" if "refund" in step["tool"] else "read")
            )
    return {
        # named after the spec's model alias, so price tables keyed by alias apply to the scripted model
        "model": MockModel(model_script, name=str(doc["spec"].get("model", "default"))),
        "tools": tools,
        "branch_choices": {k: list(v) for k, v in path.choices.items()},
        "approval_decisions": {k: list(v) for k, v in path.approvals.items()},
    }


async def run_path(
    workflow: Any, path: WorkflowPath, input: Any = None, spec: Mapping[str, Any] | None = None, **run_kwargs: Any
) -> RunResult[Any]:
    """Run ``workflow`` along ``path`` (see :func:`scripted_overrides`). The returned result's
    ``state.workflow["outputs"]`` lists the steps that ran, in order. Pass ``spec`` when the workflow cannot
    write its own (for example when it uses tools from a toolkit)."""
    doc = spec if spec is not None else workflow.to_spec()
    overrides = scripted_overrides(doc, path)
    with workflow.override(**overrides):
        result: RunResult[Any] = await workflow.run(input if input is not None else sample_input(doc), **run_kwargs)
    return result


def executed_steps(result: RunResult[Any]) -> list[str]:
    """The step ids a finished run executed, in order."""
    wf = result.state.workflow or {}
    return list(wf.get("outputs", {}))


_ = (Callable, Iterable)
