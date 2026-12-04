from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pytest

from atliq.agents import Agent, Principal, tool
from atliq.guardrails import GuardrailResult, Guardrails, guardrail
from atliq.testing import (
    Case,
    Contains,
    Dataset,
    EvalRunner,
    Exact,
    GuardrailOutcome,
    JsonSchema,
    LLMJudge,
    MaxCost,
    MaxLatency,
    MockModel,
    ToolTrajectory,
    text,
    tool_call,
)
from atliq.testing import (
    json as mjson,
)
from atliq.testing.evals import EvalReport, evaluate_dataset_file


@tool
def add(a: int, b: int) -> int:
    """Add."""
    return a + b


def scripted_agent(answers: list[Any]) -> Agent[Any, Any]:
    return Agent(MockModel(answers), tools=[add])


async def run(agent: Agent[Any, Any], cases: list[Case], evaluators: list[Any]) -> EvalReport:
    return await EvalRunner(agent, Dataset(cases), evaluators).run()


async def test_exact_and_contains() -> None:
    agent = Agent(MockModel(lambda m: text("The answer is 42.")))
    rep = await run(agent, [Case("q1", expected="The answer is 42."), Case("q2", expected="43"), Case("q3")], [Exact(), Contains()])
    by_id = {c.case_id: c for c in rep.cases}
    assert by_id["case-1"].passed and not by_id["case-2"].passed
    assert by_id["case-3"].passed  # no expectation: the evaluators skip, the run succeeded
    assert rep.pass_rates() == {"exact": 0.5, "contains": 0.5}
    assert rep.total == 3 and rep.passed == 2 and rep.pass_rate == pytest.approx(2 / 3)
    contains = await run(agent, [Case("q", expected=["answer", "42"]), Case("q", expected=["nope"])], [Contains()])
    assert [c.passed for c in contains.cases] == [True, False]


async def test_json_schema_and_structured_output() -> None:
    agent = Agent(MockModel(lambda m: mjson({"n": 3})))
    schema = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}
    bad = {"type": "object", "required": ["m"]}
    assert (await run(agent, [Case("x")], [JsonSchema(schema)])).cases[0].passed
    assert not (await run(agent, [Case("x")], [JsonSchema(bad)])).cases[0].passed


async def test_tool_trajectory_strict_and_any() -> None:
    def make() -> Agent[Any, Any]:
        return scripted_agent([tool_call("add", a=1, b=2), tool_call("add", a=3, b=4), text("done")])

    strict = await run(make(), [Case("x")], [ToolTrajectory(["add", "add"])])
    assert strict.cases[0].passed
    wrong_order = await run(make(), [Case("x")], [ToolTrajectory([("add", {"a": 3}), ("add", {"a": 1})], order="strict")])
    assert not wrong_order.cases[0].passed
    anyorder = await run(make(), [Case("x")], [ToolTrajectory([("add", {"a": 3}), ("add", {"a": 1})], order="any")])
    assert anyorder.cases[0].passed
    too_few = await run(make(), [Case("x")], [ToolTrajectory(["add"], order="strict")])
    assert not too_few.cases[0].passed and "called" in too_few.cases[0].results[0].reason
    per_case = await run(make(), [Case("x", metadata={"expected_calls": ["add", "add"]})], [ToolTrajectory()])
    assert per_case.cases[0].passed


async def test_guardrail_outcome() -> None:
    @guardrail(placement="input")
    def blocker(payload: Any) -> GuardrailResult:
        return GuardrailResult.block("nope")

    agent = Agent(MockModel([text("never")]), guardrails=Guardrails(input=[blocker]))
    rep = await run(agent, [Case("hi")], [GuardrailOutcome("block")])
    assert rep.cases[0].passed and rep.cases[0].error_type == "GuardrailTripped"
    miss = await run(Agent(MockModel([text("fine")])), [Case("hi")], [GuardrailOutcome("block")])
    assert not miss.cases[0].passed


async def test_llm_judge_and_cost_and_latency() -> None:
    judge_model = MockModel([text('{"score": 0.9, "reason": "good"}'), text('{"score": 0.2, "reason": "bad"}'), text("not json")])
    agent = Agent(MockModel(lambda m: text("an answer")))
    judge = LLMJudge("Is it helpful?", judge_model)
    reports = [await run(agent, [Case("q")], [judge]) for _ in range(3)]
    assert [r.cases[0].passed for r in reports] == [True, False, False]
    assert reports[0].cases[0].results[0].score == 0.9 and "good" in reports[0].cases[0].results[0].reason
    assert "not valid JSON" in reports[2].cases[0].results[0].reason

    unpriced = await run(agent, [Case("q")], [MaxCost(1.0), MaxLatency(30.0)])
    results = {r.name: r for r in unpriced.cases[0].results}
    assert not results["max_cost"].passed and "unknown" in results["max_cost"].reason
    assert results["max_latency"].passed


async def test_errors_are_outcomes_and_evaluator_failures_are_reported() -> None:
    agent = Agent(MockModel([]))  # ScriptExhausted on every run
    rep = await run(agent, [Case("x", expected="y")], [Exact()])
    assert not rep.cases[0].passed and rep.cases[0].error_type == "ScriptExhausted"

    class Broken:
        name = "broken"

        async def evaluate(self, case: Any, outcome: Any) -> Any:
            raise RuntimeError("evaluator bug")

    rep2 = await run(Agent(MockModel([text("x")])), [Case("x")], [Broken()])
    assert not rep2.cases[0].passed and "evaluator bug" in rep2.cases[0].results[0].reason


async def test_concurrency_and_deps_and_principal() -> None:
    seen: list[Any] = []

    @tool
    def whoami(ctx: Any) -> str:
        seen.append((ctx.deps, ctx.principal.id if ctx.principal else None))
        return "ok"

    agent = Agent(MockModel(lambda m: tool_call("whoami") if m[-1].role == "user" else text("done")), tools=[whoami])
    cases = [Case("a", deps="D1", principal=Principal("u1")), Case("b", deps="D2", principal=Principal("u2"))]
    rep = await EvalRunner(agent, Dataset(cases), [Exact()], concurrency=2).run()
    assert sorted(seen) == [("D1", "u1"), ("D2", "u2")] and rep.pass_rate == 1.0


def test_jsonl_round_trip_and_report_formats(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        "# comment\n"
        + json.dumps({"id": "c1", "input": "2+2", "expected": "4", "tags": ["math"]})
        + "\n\n"
        + json.dumps({"input": "capital of France", "expected": "Paris", "principal": {"id": "u1", "roles": ["care"]}})
        + "\n",
        encoding="utf-8",
    )
    ds = Dataset.from_jsonl(path)
    assert [c.id for c in ds] == ["c1", "case-2"] and ds.cases[1].principal and ds.cases[1].principal.roles == ("care",)
    assert len(ds.filter("math")) == 1
    out = tmp_path / "out.jsonl"
    ds.to_jsonl(out)
    assert [c.input for c in Dataset.from_jsonl(out)] == ["2+2", "capital of France"]
    (tmp_path / "bad.jsonl").write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        Dataset.from_jsonl(tmp_path / "bad.jsonl")

    answers = {"2+2": "4", "capital of France": "Lyon"}
    agent = Agent(MockModel(lambda m: text(answers[m[-1].text])))
    report = evaluate_dataset_file(agent, path)
    assert (report.passed, report.failed) == (1, 1)
    data = json.loads(report.to_json())
    assert data["summary"]["pass_rate"] == 0.5 and data["cases"][1]["passed"] is False
    again = EvalReport.from_json(report.to_json())
    assert again.pass_rate == 0.5 and again.cases[1].results[0].reason.startswith("expected")
    suite = ET.fromstring(report.to_junit().split("?>", 1)[-1])
    assert suite.attrib["tests"] == "2" and suite.attrib["failures"] == "1"
    failing = [tc for tc in suite if tc.find("failure") is not None]
    assert len(failing) == 1 and "exact" in failing[0].find("failure").attrib["message"]  # type: ignore[union-attr]


async def test_report_diff() -> None:
    cases = [Case("a", expected="1", id="a"), Case("b", expected="2", id="b"), Case("c", expected="3", id="c")]
    before = await run(Agent(MockModel(lambda m: text({"a": "1", "b": "x", "c": "3"}[m[-1].text]))), cases, [Exact()])
    after = await run(Agent(MockModel(lambda m: text({"a": "x", "b": "2", "c": "3"}[m[-1].text]))), cases[:3], [Exact()])
    d = after.diff(before)
    assert d.regressions == ["a"] and d.fixes == ["b"] and d.pass_rate_delta == 0
    assert d.added == [] and d.removed == []
    smaller = await run(Agent(MockModel(lambda m: text("1"))), [Case("a", expected="1", id="a"), Case("z", expected="1", id="z")], [Exact()])
    d2 = smaller.diff(before)
    assert d2.added == ["z"] and d2.removed == ["b", "c"] and d2.cost_delta is None
    assert set(d2.to_dict()) >= {"pass_rate_delta", "regressions", "fixes"}
