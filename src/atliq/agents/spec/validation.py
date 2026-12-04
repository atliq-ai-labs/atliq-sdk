"""``validate_spec``: the validation checks (also behind ``POST /v1/agents/validate`` and
``atliq spec validate``)."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

import jsonschema
from jinja2 import meta
from pydantic import ValidationError as PydanticValidationError

from atliq.agents.spec.models import AgentSpec, ToolkitRef
from atliq.agents.spec.report import ValidationReport
from atliq.agents.workflow.expressions import (
    _ENV,
    ExpressionError,
    check_template,
    step_references,
    walk_templates,
)

__all__ = ["ALLOWED_ROOTS", "POLICY_ROOTS", "validate_spec"]

_STEP_TYPES = {"llm", "agent", "tool", "branch", "approval", "end"}
#: Variables templates may use; policy rules also see ``tool``, ``args`` and ``payload``.
ALLOWED_ROOTS = {"input", "steps", "run", "conversation", "principal", "metadata", "usage", "payload", "tool", "args"}
POLICY_ROOTS = ALLOWED_ROOTS
_SCOPE = re.compile(r"^(agent|key|principal|claim:[A-Za-z0-9_.-]+)$")


def _path(loc: Iterable[Any]) -> str:
    out = ""
    drop_next_tag = False
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
            drop_next_tag = True
            continue
        if drop_next_tag and part in _STEP_TYPES:
            drop_next_tag = False
            continue
        drop_next_tag = False
        out += ("." if out else "") + str(part)
    return out


def _schema_errors(exc: PydanticValidationError, report: ValidationReport) -> None:
    seen: set[tuple[str, str]] = set()
    for err in exc.errors():
        loc = list(err["loc"])
        # non-discriminated union branches add class names to the path (``tools.0.str``): drop them
        loc = [p for p in loc if p not in ("str", "ToolkitRef")]
        key = (_path(loc), err["msg"])
        if key in seen:
            continue
        seen.add(key)
        report.error(key[0] or "<document>", err["msg"], code=err["type"])


def _step_edges(step: Any, ids: list[str], index: int) -> list[str]:
    targets: list[str] = []
    if step.type == "branch":
        targets = [c.next for c in step.cases] + [step.default]
    elif step.type == "end":
        return []
    else:
        nxt = step.next
        if nxt is None and index + 1 < len(ids):
            nxt = ids[index + 1]
        if nxt is not None:
            targets.append(nxt)
        if step.type == "approval" and step.on_reject:
            targets.append(step.on_reject)
    return targets


def _check_templates(path: str, value: Any, report: ValidationReport, extra_roots: set[str] | None = None) -> list[tuple[str, str]]:
    """Parse every template in ``value``; returns ``(path, template)`` for the ones that parse."""
    ok: list[tuple[str, str]] = []
    roots = ALLOWED_ROOTS | (extra_roots or set())
    for p, text in walk_templates(value, path):
        try:
            check_template(text)
        except ExpressionError as exc:
            report.error(p, exc.message, code="TEMPLATE_SYNTAX")
            continue
        try:
            unknown = meta.find_undeclared_variables(_ENV.parse(text)) - roots
        except Exception:  # pragma: no cover - parse already succeeded
            unknown = set()
        for name in sorted(unknown):
            report.error(p, f"template uses unknown variable '{name}' (available: {', '.join(sorted(roots))})", code="UNKNOWN_VARIABLE")
        ok.append((p, text))
    return ok


def _policy_checks(path: str, policy: Any, report: ValidationReport) -> None:
    if policy is None:
        return
    for i, rule in enumerate(policy.rules):
        rp = f"{path}.rules[{i}]"
        _check_templates(f"{rp}.when", rule.when, report)
        outcomes = [rule.require is not None, rule.allow is not None, rule.deny is not None]
        if sum(outcomes) != 1:
            report.error(rp, "a rule needs exactly one of require, allow or deny", code="POLICY_RULE")
    default = policy.default
    if default == "allow":
        return
    if isinstance(default, Mapping) and len(default) == 1 and ("deny" in default or "require" in default):
        if "require" in default:
            from atliq.agents.spec.models import RequireSpec

            try:
                RequireSpec.model_validate(default["require"])
            except PydanticValidationError as exc:
                for err in exc.errors():
                    report.error(f"{path}.default.require.{_path(err['loc'])}".rstrip("."), err["msg"], code="POLICY_DEFAULT")
        return
    report.error(f"{path}.default", "must be 'allow', {deny: reason} or {require: {...}}", code="POLICY_DEFAULT")


def validate_spec(doc: Mapping[str, Any], known_tools: Iterable[str] | None = None) -> ValidationReport:
    """Validate an agent spec document.

    ``known_tools`` is the set of tool names the platform (or project) can resolve; when given, names in
    ``spec.tools`` must be in it (``mcp://`` shorthands and toolkit entries are always accepted). Errors make
    the spec invalid; warnings (unreachable steps, cycles, a step reading ``steps.<id>`` of a step that does
    not precede it on every path) do not.
    """
    report = ValidationReport()
    if not isinstance(doc, Mapping):
        report.error("<document>", "the spec must be a mapping", code="type")
        return report
    try:
        spec = AgentSpec.model_validate(doc)
    except PydanticValidationError as exc:
        _schema_errors(exc, report)
        return report

    body = spec.spec
    steps = body.workflow.steps
    base = "spec.workflow"

    # ids, targets -----------------------------------------------------------------------------
    ids = [s.id for s in steps]
    seen: set[str] = set()
    for i, sid in enumerate(ids):
        if sid in seen:
            report.error(f"{base}.steps[{i}].id", f"duplicate step id '{sid}'", code="DUPLICATE_STEP")
        seen.add(sid)
    idset = set(ids)
    if body.workflow.start not in idset:
        report.error(f"{base}.start", f"start step '{body.workflow.start}' does not exist", code="UNKNOWN_STEP")
    if not any(s.type == "end" for s in steps):
        report.error(f"{base}.steps", "the workflow needs at least one 'end' step", code="NO_END")

    edges: dict[str, list[str]] = {}
    for i, step in enumerate(steps):
        sp = f"{base}.steps[{i}]"
        targets = _step_edges(step, ids, i)
        edges[step.id] = targets
        if step.type == "branch":
            for j, case in enumerate(step.cases):
                if case.next not in idset:
                    report.error(f"{sp}.cases[{j}].next", f"unknown step '{case.next}'", code="UNKNOWN_STEP")
            if step.default not in idset:
                report.error(f"{sp}.default", f"unknown step '{step.default}'", code="UNKNOWN_STEP")
        elif step.type != "end":
            if step.next is not None and step.next not in idset:
                report.error(f"{sp}.next", f"unknown step '{step.next}'", code="UNKNOWN_STEP")
            if step.next is None and i + 1 >= len(steps):
                report.error(f"{sp}.next", "the last step must be an 'end' step or name a next step", code="MISSING_NEXT")
            if step.type == "approval" and step.on_reject and step.on_reject not in idset:
                report.error(f"{sp}.on_reject", f"unknown step '{step.on_reject}'", code="UNKNOWN_STEP")

    # tools --------------------------------------------------------------------------------------
    plain_tools = [t for t in body.tools if isinstance(t, str)]
    open_tools = any(isinstance(t, ToolkitRef) or t.startswith("mcp://") for t in body.tools)
    named = {t for t in plain_tools if not t.startswith("mcp://")}
    if known_tools is not None:
        known = set(known_tools)
        for i, t in enumerate(body.tools):
            if isinstance(t, str) and not t.startswith("mcp://") and t not in known:
                report.error(f"spec.tools[{i}]", f"unknown tool '{t}'", code="UNKNOWN_TOOL")
    for i, step in enumerate(steps):
        sp = f"{base}.steps[{i}]"
        if step.type == "tool" and not open_tools and step.tool not in named:
            report.error(f"{sp}.tool", f"tool '{step.tool}' is not listed in spec.tools", code="UNKNOWN_TOOL")
        if step.type == "agent" and step.tools is not None and not open_tools:
            for j, t in enumerate(step.tools):
                if t not in named:
                    report.error(f"{sp}.tools[{j}]", f"tool '{t}' is not listed in spec.tools", code="UNKNOWN_TOOL")

    # input schema ---------------------------------------------------------------------------------
    if body.input_schema is not None:
        try:
            jsonschema.Draft202012Validator.check_schema(body.input_schema)
        except jsonschema.SchemaError as exc:
            report.error("spec.input_schema", f"not a valid JSON Schema: {exc.message}", code="INPUT_SCHEMA")

    # templates -------------------------------------------------------------------------------------
    refs_by_step: dict[str, set[str]] = {}
    for i, step in enumerate(steps):
        sp = f"{base}.steps[{i}]"
        found: list[tuple[str, str]] = []
        if step.type in ("llm", "agent"):
            found += _check_templates(f"{sp}.prompt", step.prompt, report)
            found += _check_templates(f"{sp}.system", step.system, report) if step.system else []
            if step.output is not None and step.output.schema_ is not None:
                try:
                    jsonschema.Draft202012Validator.check_schema(step.output.schema_)
                except jsonschema.SchemaError as exc:
                    report.error(f"{sp}.output.schema", f"not a valid JSON Schema: {exc.message}", code="OUTPUT_SCHEMA")
        elif step.type == "tool":
            found += _check_templates(f"{sp}.args", step.args, report)
            _policy_checks(f"{sp}.approval", step.approval, report)
        elif step.type == "branch":
            for j, case in enumerate(step.cases):
                found += _check_templates(f"{sp}.cases[{j}].when", case.when, report)
        elif step.type == "approval":
            found += _check_templates(f"{sp}.title", step.title, report)
            found += _check_templates(f"{sp}.summary", step.summary, report)
            found += _check_templates(f"{sp}.payload", step.payload, report)
            _policy_checks(f"{sp}.policy", step.policy, report)
        elif step.type == "end":
            found += _check_templates(f"{sp}.output", step.output, report)
        refs: set[str] = set()
        for p, text in found:
            for ref in step_references(text):
                if ref not in idset:
                    report.error(p, f"template reads steps.{ref}, which is not a step of this workflow", code="UNKNOWN_STEP")
                else:
                    refs.add(ref)
        refs_by_step[step.id] = refs
    if body.approvals is not None:
        _policy_checks("spec.approvals.policy", body.approvals.policy, report)
    _check_templates("spec.instructions", body.instructions, report)

    # guardrails -------------------------------------------------------------------------------------
    if body.guardrails is not None:
        _guardrail_checks(body.guardrails, report)

    # budget windows -----------------------------------------------------------------------------------
    if body.budget is not None:
        for i, w in enumerate(body.budget.windows):
            if not _SCOPE.match(w.scope):
                report.error(f"spec.budget.windows[{i}].scope", "must be agent, key, principal or claim:<name>", code="BUDGET_SCOPE")

    # graph warnings --------------------------------------------------------------------------------------
    if body.workflow.start in idset:
        _graph_warnings(body.workflow.start, ids, edges, refs_by_step, report, base)
    return report


def _guardrail_checks(g: Any, report: ValidationReport) -> None:
    try:
        from atliq.guardrails.catalog import CATALOG
    except ImportError:  # pragma: no cover - the catalog ships with the SDK
        return
    for placement in ("input", "output", "tool_input", "tool_output"):
        for i, ref in enumerate(getattr(g, placement)):
            p = f"spec.guardrails.{placement}[{i}]"
            cls = CATALOG.get(ref.name)
            if cls is None:
                report.error(f"{p}.name", f"unknown guardrail '{ref.name}' (catalog: {', '.join(sorted(CATALOG))})", code="UNKNOWN_GUARDRAIL")
                continue
            config_model = getattr(cls, "Config", None)
            if config_model is not None:
                try:
                    config_model.model_validate(ref.config)
                except PydanticValidationError as exc:
                    for err in exc.errors():
                        report.error(f"{p}.config.{_path(err['loc'])}".rstrip("."), err["msg"], code="GUARDRAIL_CONFIG")


def _graph_warnings(
    start: str, ids: list[str], edges: dict[str, list[str]], refs: dict[str, set[str]], report: ValidationReport, base: str
) -> None:
    valid = set(ids)
    adj = {k: [t for t in v if t in valid] for k, v in edges.items()}
    reachable: set[str] = set()
    stack = [start]
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        stack.extend(adj.get(cur, []))
    for i, sid in enumerate(ids):
        if sid not in reachable:
            report.warn(f"{base}.steps[{i}]", f"step '{sid}' is unreachable from '{start}'", code="UNREACHABLE")

    # cycles (DFS with colours)
    colour: dict[str, int] = {}
    reported: set[str] = set()

    def dfs(node: str, path: list[str]) -> None:
        colour[node] = 1
        for nxt in adj.get(node, []):
            if colour.get(nxt, 0) == 0:
                dfs(nxt, [*path, node])
            elif colour.get(nxt) == 1:
                cycle = [*path[path.index(nxt) :], node, nxt] if nxt in path else [node, nxt]
                key = "->".join(sorted(set(cycle)))
                if key not in reported:
                    reported.add(key)
                    report.warn(f"{base}.steps", "cycle: " + " -> ".join(cycle), code="CYCLE")
        colour[node] = 2

    dfs(start, [])

    # steps.<id> reads must come from steps that precede on every path: dominator-style dataflow
    preds: dict[str, list[str]] = {sid: [] for sid in reachable}
    for src in reachable:
        for dst in adj.get(src, []):
            preds[dst].append(src)
    universe = set(reachable)
    before: dict[str, set[str]] = {sid: set(universe) for sid in reachable}
    before[start] = set()
    changed = True
    while changed:
        changed = False
        for sid in reachable:
            if sid == start:
                continue
            ps = preds[sid]
            new = set(universe) if not ps else set.intersection(*[before[p] | {p} for p in ps])
            if new != before[sid]:
                before[sid] = new
                changed = True
    index = {sid: i for i, sid in enumerate(ids)}
    for sid in reachable:
        for ref in sorted(refs.get(sid, set())):
            if ref not in before[sid]:
                report.warn(
                    f"{base}.steps[{index[sid]}]",
                    f"step '{sid}' reads steps.{ref}, which does not precede it on every path",
                    code="STEP_ORDER",
                )
