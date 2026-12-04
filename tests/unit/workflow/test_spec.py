from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import yaml

from atliq.agents.spec import ValidationReport, agent_schema, load_shipped_schema, validate_spec
from atliq.agents.workflow.expressions import (
    ExpressionError,
    check_template,
    evaluate_condition,
    render_string,
    render_value,
    step_references,
)

SPEC = yaml.safe_load((Path(__file__).parents[2] / "fixtures" / "specs" / "refund_helper.yaml").read_text(encoding="utf-8"))


def spec() -> dict[str, Any]:
    return copy.deepcopy(SPEC)  # type: ignore[no-any-return]


def errors(doc: dict[str, Any], **kw: Any) -> dict[str, str]:
    report = validate_spec(doc, **kw)
    return {e.path: e.message for e in report.errors}


def codes(report: ValidationReport) -> set[str]:
    return {i.code or "" for i in [*report.errors, *report.warnings]}


def test_the_prd_example_is_valid_and_matches_the_shipped_schema() -> None:
    report = validate_spec(spec(), known_tools={"lookup_order", "issue_refund"})
    assert report.ok and not report.errors, report.errors
    jsonschema.validate(spec(), load_shipped_schema())  # the shipped JSON Schema accepts it too


def test_shipped_schema_is_up_to_date() -> None:
    assert load_shipped_schema() == json.loads(json.dumps(agent_schema(), sort_keys=True)), (
        "run `python -m atliq.agents.spec.schema` to regenerate agent.schema.json"
    )


def test_schema_rejects_what_validation_rejects() -> None:
    doc = spec()
    doc["spec"]["workflow"]["steps"][0]["type"] = "teleport"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(doc, load_shipped_schema())
    assert errors(doc)


@pytest.mark.parametrize(
    ("mutate", "path", "needle"),
    [
        (lambda d: d["spec"]["workflow"]["steps"][0].update(next="ghost"), "spec.workflow.steps[0].next", "unknown step 'ghost'"),
        (lambda d: d["spec"]["workflow"].update(start="ghost"), "spec.workflow.start", "does not exist"),
        (lambda d: d["spec"]["workflow"]["steps"][1].update(id="lookup"), "spec.workflow.steps[1].id", "duplicate step id"),
        (lambda d: d["spec"]["workflow"]["steps"][2]["cases"][0].update(next="ghost"), "spec.workflow.steps[2].cases[0].next", "unknown step"),
        (lambda d: d["spec"]["workflow"]["steps"][2].update(default="ghost"), "spec.workflow.steps[2].default", "unknown step"),
        (lambda d: d["spec"]["workflow"]["steps"][3].update(on_reject="ghost"), "spec.workflow.steps[3].on_reject", "unknown step"),
        (lambda d: d["spec"]["workflow"]["steps"][0].update(tool="delete_everything"), "spec.workflow.steps[0].tool", "not listed in spec.tools"),
        (lambda d: d["spec"].update(tools=["lookup_order", "issue_refund", "mystery"]), "spec.tools[2]", "unknown tool 'mystery'"),
        (lambda d: d["spec"]["workflow"]["steps"][0]["args"].update(order_id="{{ input.order_id "), "spec.workflow.steps[0].args.order_id", "syntax"),
        (lambda d: d["spec"]["workflow"]["steps"][0]["args"].update(order_id="{{ secrets.key }}"), "spec.workflow.steps[0].args.order_id", "unknown variable 'secrets'"),
        (lambda d: d["spec"]["workflow"]["steps"][1].update(prompt="{{ steps.ghost.output.x }}"), "spec.workflow.steps[1].prompt", "not a step"),
        (lambda d: d["spec"].update(input_schema={"type": "wibble"}), "spec.input_schema", "not a valid JSON Schema"),
        (lambda d: d["spec"]["limits"].update(max_steps=500), "spec.limits.max_steps", "less than or equal to 200"),
        (lambda d: d["spec"]["limits"].update(timeout_s=0), "spec.limits.timeout_s", "greater than or equal to 1"),
        (lambda d: d["spec"]["budget"].update(on_exceed="shrug"), "spec.budget.on_exceed", "Input should be"),
        (lambda d: d["metadata"].update(id="X"), "metadata.id", "pattern"),
        (lambda d: d.update(kind="Pipeline"), "kind", "Input should be"),
        (lambda d: d["spec"]["workflow"]["steps"][3]["policy"]["rules"][0].pop("require"), "spec.workflow.steps[3].policy.rules[0]", "exactly one"),
        (lambda d: d["spec"]["workflow"]["steps"][3]["policy"].update(default="maybe"), "spec.workflow.steps[3].policy.default", "must be"),
        (lambda d: d["spec"]["workflow"]["steps"][3]["policy"]["rules"][0].update(when="{{ payload.amount > }}"), "spec.workflow.steps[3].policy.rules[0].when", "syntax"),
        (lambda d: d["spec"]["workflow"]["steps"].pop(), "spec.workflow.steps[2].cases[0].next", "unknown step 'done_no'"),
    ],
)
def test_validation_errors_carry_paths(mutate: Any, path: str, needle: str) -> None:
    doc = spec()
    mutate(doc)
    found = errors(doc, known_tools={"lookup_order", "issue_refund"})
    assert path in found, found
    assert needle in found[path], found[path]


def test_no_end_step_and_missing_next_on_last_step() -> None:
    doc = spec()
    doc["spec"]["workflow"]["steps"] = [s for s in doc["spec"]["workflow"]["steps"] if s["type"] != "end"]
    found = errors(doc)
    assert "spec.workflow.steps" in found and "end" in found["spec.workflow.steps"]


def test_unknown_guardrail_and_bad_config() -> None:
    doc = spec()
    doc["spec"]["guardrails"]["input"] = [{"name": "does_not_exist"}, {"name": "pii", "config": {"action": "explode"}}]
    found = errors(doc)
    assert "spec.guardrails.input[0].name" in found and "unknown guardrail" in found["spec.guardrails.input[0].name"]
    assert any(p.startswith("spec.guardrails.input[1].config") for p in found)
    ok = spec()
    ok["spec"]["guardrails"]["input"] = [{"name": "pii", "config": {"action": "redact"}}, {"name": "prompt_injection"}]
    assert validate_spec(ok).ok


def test_budget_window_scope_validation() -> None:
    doc = spec()
    doc["spec"]["budget"]["windows"] = [{"scope": "claim:tenant", "window": "day", "max_cost": 25.0}, {"scope": "galaxy", "window": "day"}]
    found = errors(doc)
    assert list(found) == ["spec.budget.windows[1].scope"]


def test_toolkit_and_mcp_entries_are_accepted() -> None:
    doc = spec()
    doc["spec"]["tools"] = ["mcp://tools.internal:8810/mcp", {"toolkit": "rest", "config": {"tools": []}}]
    assert validate_spec(doc, known_tools=set()).ok  # tool steps cannot be checked against opaque sources


def test_warnings_for_unreachable_steps_cycles_and_order() -> None:
    doc = spec()
    doc["spec"]["workflow"]["steps"].append({"id": "orphan", "type": "end", "output": {"x": 1}})
    report = validate_spec(doc)
    assert report.ok and any(w.code == "UNREACHABLE" and "orphan" in w.message for w in report.warnings)

    cyc = spec()
    cyc["spec"]["workflow"]["steps"][-1] = {"id": "done_no", "type": "branch", "cases": [{"when": "{{ true }}", "next": "lookup"}], "default": "done_ok"}
    assert any(w.code == "CYCLE" for w in validate_spec(cyc).warnings)

    order = spec()
    # `refund` reads steps.approve, but we make the router skip the approval on one path
    order["spec"]["workflow"]["steps"][2]["default"] = "refund"
    warn = [w for w in validate_spec(order).warnings if w.code == "STEP_ORDER"]
    assert warn and "steps.approve" in warn[0].message


def test_non_mapping_and_missing_fields() -> None:
    assert not validate_spec([]).ok  # type: ignore[arg-type]
    report = validate_spec({"apiVersion": "atliq.agentbuilder/v1", "kind": "Agent"})
    assert {e.path for e in report.errors} >= {"metadata", "spec"}


def test_report_raise_if_invalid() -> None:
    from atliq.errors import ConfigurationError

    r = ValidationReport()
    r.raise_if_invalid()
    r.error("a.b", "bad")
    r.error("c", "worse")
    with pytest.raises(ConfigurationError, match=r"a\.b: bad \(\+1 more\)"):
        r.raise_if_invalid()


# ------------------------------------------------------------------ templates


def test_native_rendering_keeps_types() -> None:
    v = {"input": {"n": 3, "items": [1, 2], "name": "Asha"}, "steps": {"a": {"output": {"ok": True}}}}
    assert render_string("{{ input.n }}", v) == 3
    assert render_string("{{ input.items }}", v) == [1, 2]
    assert render_string("{{ steps.a.output.ok }}", v) is True
    assert render_string("{{ input.n * 2 }}", v) == 6
    assert render_string("Hello {{ input.name }}!", v) == "Hello Asha!"
    assert render_string("n={{ input.n }}, items={{ input.items }}", v) == "n=3, items=[1, 2]"
    assert render_string("plain", v) == "plain"
    assert render_value({"a": "{{ input.n }}", "b": ["{{ input.name }}", 1]}, v) == {"a": 3, "b": ["Asha", 1]}
    assert evaluate_condition("{{ input.n > 2 }}", v) and not evaluate_condition("{{ not steps.a.output.ok }}", v)
    assert render_string("{{ input.name | upper }}", v) == "ASHA"


def test_templates_are_sandboxed() -> None:
    v = {"input": {"name": "x"}}
    for bad in ("{{ input.__class__ }}", "{{ ''.join(['a']) }}", "{{ range(3) }}", "{{ input.keys() }}", "{{ [].__len__() }}"):
        with pytest.raises(ExpressionError):
            render_string(bad, v)
    with pytest.raises(ExpressionError, match="does not exist"):
        render_string("{{ steps.later.output }}", {"steps": {}})  # only steps that already ran are visible
    with pytest.raises(ExpressionError):
        check_template("{{ oops")


def test_policy_conditions_are_lenient_about_missing_values() -> None:
    assert not evaluate_condition("{{ args.amount > 5 }}", {"args": {}}, lenient=True)
    assert evaluate_condition("{{ args.region != 'IN' }}", {"args": {}}, lenient=True)
    with pytest.raises(ExpressionError):
        evaluate_condition("{{ args.amount > 5 }}", {"args": {}})


def test_step_references() -> None:
    assert step_references("{{ steps.a.output.x }} and {{ steps['b'].output }}") == {"a", "b"}
    assert step_references("{{ input.x }}") == set()
    assert step_references("{{ broken") == set()
