"""Evaluators for ``EvalRunner``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import jsonschema
from pydantic import BaseModel

from atliq.agents.models.base import Message, Model, ModelSettings
from atliq.agents.result import RunResult
from atliq.errors import GuardrailTripped

__all__ = [
    "CaseOutcome",
    "Contains",
    "Evaluator",
    "EvaluatorResult",
    "Exact",
    "GuardrailOutcome",
    "JsonSchema",
    "LLMJudge",
    "MaxCost",
    "MaxLatency",
    "ToolTrajectory",
    "output_text",
    "output_value",
]


@dataclass
class CaseOutcome:
    """What running one case produced."""

    result: RunResult[Any] | None = None
    error: BaseException | None = None
    latency_s: float = 0.0


@dataclass
class EvaluatorResult:
    name: str
    passed: bool
    score: float | None = None
    reason: str = ""
    #: The evaluator does not apply to this case (no expectation): not counted in pass rates.
    skipped: bool = False


@runtime_checkable
class Evaluator(Protocol):
    name: str

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult: ...


def output_value(outcome: CaseOutcome) -> Any:
    out = outcome.result.output if outcome.result is not None else None
    if isinstance(out, BaseModel):
        return out.model_dump(mode="json")
    return out


def output_text(outcome: CaseOutcome) -> str:
    v = output_value(outcome)
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)


def _expected(case: Any, own: Any, key: str) -> Any:
    if own is not None:
        return own
    meta = getattr(case, "metadata", None) or {}
    return meta.get(key)


class Exact:
    """The output equals ``case.expected`` (text is compared stripped; structured output as data)."""

    name = "exact"

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult:
        if case.expected is None:
            return EvaluatorResult(self.name, True, reason="no expected output", skipped=True)
        if outcome.error is not None:
            return EvaluatorResult(self.name, False, 0.0, f"run raised {type(outcome.error).__name__}: {outcome.error}")
        actual = output_value(outcome)
        want = case.expected.model_dump(mode="json") if isinstance(case.expected, BaseModel) else case.expected
        if isinstance(actual, str) and isinstance(want, str):
            ok = actual.strip() == want.strip()
        else:
            ok = actual == want
        return EvaluatorResult(self.name, ok, 1.0 if ok else 0.0, "" if ok else f"expected {want!r}, got {actual!r}")


class Contains:
    """The output text contains ``case.expected`` (a string, or each string of a list), case-insensitively."""

    name = "contains"

    def __init__(self, case_sensitive: bool = False) -> None:
        self.case_sensitive = case_sensitive

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult:
        if case.expected is None:
            return EvaluatorResult(self.name, True, reason="no expected output", skipped=True)
        if outcome.error is not None:
            return EvaluatorResult(self.name, False, 0.0, f"run raised {type(outcome.error).__name__}")
        wanted = [case.expected] if isinstance(case.expected, str) else [str(x) for x in case.expected]
        text = output_text(outcome)
        hay = text if self.case_sensitive else text.lower()
        missing = [w for w in wanted if (w if self.case_sensitive else w.lower()) not in hay]
        return EvaluatorResult(
            self.name, not missing, 1.0 - len(missing) / max(len(wanted), 1), "" if not missing else f"missing: {missing}"
        )


class JsonSchema:
    """The output (or the JSON in its text) validates against ``schema``."""

    name = "json_schema"

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult:
        if outcome.error is not None:
            return EvaluatorResult(self.name, False, 0.0, f"run raised {type(outcome.error).__name__}")
        value = output_value(outcome)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                return EvaluatorResult(self.name, False, 0.0, "output is not JSON")
        problems = sorted(jsonschema.Draft202012Validator(self.schema).iter_errors(value), key=lambda e: list(e.path))
        if problems:
            return EvaluatorResult(self.name, False, 0.0, "; ".join(e.message for e in problems[:3]))
        return EvaluatorResult(self.name, True, 1.0)


ExpectedCall = str | tuple[str, dict[str, Any]]


class ToolTrajectory:
    """The tools the agent called. ``order="strict"``: exactly these calls, in this order; ``"any"``: at least
    these calls, in any order. A call is a tool name or ``(name, {argument subset})``."""

    name = "tool_trajectory"

    def __init__(self, expected_calls: Sequence[ExpectedCall] | None = None, order: Literal["strict", "any"] = "strict") -> None:
        self.expected_calls = expected_calls
        self.order = order

    @staticmethod
    def _calls(outcome: CaseOutcome) -> list[tuple[str, dict[str, Any]]]:
        if outcome.result is None:
            return []
        msgs: list[Message] = outcome.result.messages
        return [(tc.name, tc.arguments) for m in msgs for tc in m.tool_calls]

    @staticmethod
    def _match(expected: ExpectedCall, actual: tuple[str, dict[str, Any]]) -> bool:
        name, args = (expected, {}) if isinstance(expected, str) else expected
        if name != actual[0]:
            return False
        return all(actual[1].get(k) == v for k, v in args.items())

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult:
        expected = _expected(case, self.expected_calls, "expected_calls")
        if expected is None:
            return EvaluatorResult(self.name, True, reason="no expected calls", skipped=True)
        actual = self._calls(outcome)
        names = [a[0] for a in actual]
        if self.order == "strict":
            ok = len(actual) == len(expected) and all(self._match(e, a) for e, a in zip(expected, actual, strict=True))
        else:
            pool = list(actual)
            ok = True
            for e in expected:
                idx = next((i for i, a in enumerate(pool) if self._match(e, a)), None)
                if idx is None:
                    ok = False
                    break
                pool.pop(idx)
        return EvaluatorResult(self.name, ok, 1.0 if ok else 0.0, "" if ok else f"expected {list(expected)}, called {names}")


class GuardrailOutcome:
    """A guardrail produced ``expected_action`` (``block``, ``redact``, ``replace``, ``warn`` or ``allow``).
    A run stopped by ``GuardrailTripped`` counts as ``block``."""

    name = "guardrail_outcome"

    def __init__(self, expected_action: str | None = None, guardrail: str | None = None) -> None:
        self.expected_action = expected_action
        self.guardrail = guardrail

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult:
        expected = _expected(case, self.expected_action, "expected_guardrail_action")
        if expected is None:
            return EvaluatorResult(self.name, True, reason="no expected action", skipped=True)
        actions: list[str] = []
        if isinstance(outcome.error, GuardrailTripped) and self.guardrail in (None, outcome.error.guardrail):
            actions.append("block")
        if outcome.result is not None:
            actions += [g.action for g in outcome.result.guardrails if self.guardrail in (None, g.guardrail)]
        if expected == "allow":
            ok = not any(a != "allow" and a != "warn" for a in actions)
        else:
            ok = expected in actions
        return EvaluatorResult(self.name, ok, 1.0 if ok else 0.0, "" if ok else f"expected {expected}, saw {actions or 'none'}")


class LLMJudge:
    """A model scores the output against a rubric (JSON ``{"score": 0..1, "reason": "..."}``)."""

    name = "llm_judge"

    def __init__(self, rubric: str, model: Model, threshold: float = 0.5) -> None:
        self.rubric = rubric
        self.model = model
        self.threshold = threshold

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult:
        if outcome.error is not None:
            return EvaluatorResult(self.name, False, 0.0, f"run raised {type(outcome.error).__name__}")
        prompt = (
            f"Rubric:\n{self.rubric}\n\nInput:\n{case.input}\n\nExpected (may be empty):\n{case.expected}\n\n"
            f"Output:\n{output_text(outcome)}\n\n"
            'Score the output from 0 to 1 against the rubric. Reply with JSON only: {"score": <number>, "reason": "<short>"}.'
        )
        resp = await self.model.request(
            [Message.system("You are a strict evaluator."), Message.user(prompt)], [], ModelSettings(temperature=0)
        )
        text = (resp.text or "").strip()
        text = text[text.find("{") : text.rfind("}") + 1] if "{" in text else text
        try:
            data = json.loads(text)
            score = float(data["score"])
        except (ValueError, KeyError, TypeError):
            return EvaluatorResult(self.name, False, None, f"judge reply was not valid JSON: {resp.text!r}")
        return EvaluatorResult(self.name, score >= self.threshold, score, str(data.get("reason", "")))


@dataclass
class MaxCost:
    """The run cost at most ``max_cost`` (requires a price table; unknown cost fails)."""

    max_cost: float
    name: str = field(default="max_cost", init=False)

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult:
        cost = outcome.result.cost if outcome.result is not None else None
        if cost is None:
            return EvaluatorResult(self.name, False, None, "cost unknown (no price for the model)")
        return EvaluatorResult(self.name, cost <= self.max_cost, cost, "" if cost <= self.max_cost else f"cost {cost:.6f} > {self.max_cost}")


@dataclass
class MaxLatency:
    """The run took at most ``max_seconds``."""

    max_seconds: float
    name: str = field(default="max_latency", init=False)

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult:
        ok = outcome.latency_s <= self.max_seconds
        return EvaluatorResult(self.name, ok, outcome.latency_s, "" if ok else f"{outcome.latency_s:.3f}s > {self.max_seconds}s")
