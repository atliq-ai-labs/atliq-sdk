"""Datasets, ``EvalRunner`` and ``EvalReport``."""

from __future__ import annotations

import asyncio
import json
import statistics
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from atliq.agents.context import Principal
from atliq.agents.protocols import AgentLike
from atliq.connectors.base import run_sync
from atliq.errors import AtliqError
from atliq.testing.evaluators import CaseOutcome, Evaluator, EvaluatorResult, Exact, output_value

__all__ = [
    "Case",
    "CaseResult",
    "Dataset",
    "EvalReport",
    "EvalRunner",
    "ReportDiff",
    "evaluate_dataset_file",
]


@dataclass
class Case:
    """One evaluation case. ``deps`` is passed to ``run`` (not stored in JSONL)."""

    input: Any
    expected: Any = None
    tags: list[str] = field(default_factory=list)
    deps: Any = None
    principal: Principal | None = None
    id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> Case:
        principal = data.get("principal")
        return cls(
            input=data["input"],
            expected=data.get("expected"),
            tags=list(data.get("tags", [])),
            principal=Principal(**principal) if isinstance(principal, dict) else None,
            id=data.get("id") or f"case-{index + 1}",
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"id": self.id, "input": self.input}
        if self.expected is not None:
            out["expected"] = self.expected
        if self.tags:
            out["tags"] = self.tags
        if self.principal is not None:
            out["principal"] = {"id": self.principal.id, "roles": list(self.principal.roles), "claims": self.principal.claims}
        if self.metadata:
            out["metadata"] = self.metadata
        return out


class Dataset:
    """A list of cases, loadable from JSONL (one case per line)."""

    def __init__(self, cases: Iterable[Case] = (), name: str = "dataset") -> None:
        self.cases: list[Case] = list(cases)
        self.name = name
        for i, c in enumerate(self.cases):
            c.id = c.id or f"case-{i + 1}"

    def __iter__(self) -> Iterator[Case]:
        return iter(self.cases)

    def __len__(self) -> int:
        return len(self.cases)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> Dataset:
        p = Path(path)
        cases: list[Case] = []
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                cases.append(Case.from_dict(json.loads(line), len(cases)))
            except (json.JSONDecodeError, KeyError) as exc:
                raise ValueError(f"{p}:{n}: not a valid case ({exc})") from exc
        return cls(cases, name=p.stem)

    def to_jsonl(self, path: str | Path) -> None:
        Path(path).write_text("\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in self.cases) + "\n", encoding="utf-8")

    def filter(self, *tags: str) -> Dataset:
        return Dataset([c for c in self.cases if any(t in c.tags for t in tags)], self.name)


class CaseResult(BaseModel):
    case_id: str
    input: Any = None
    expected: Any = None
    tags: list[str] = Field(default_factory=list)
    output: Any = None
    status: str = "completed"
    error: str | None = None
    error_type: str | None = None
    latency_s: float = 0.0
    cost: float | None = None
    total_tokens: int = 0
    results: list[EvaluatorResultModel] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        applicable = [r for r in self.results if not r.skipped]
        return all(r.passed for r in applicable) and (self.error is None or any(r.passed and not r.skipped for r in applicable))


class EvaluatorResultModel(BaseModel):
    name: str
    passed: bool
    score: float | None = None
    reason: str = ""
    skipped: bool = False


CaseResult.model_rebuild()


@dataclass
class ReportDiff:
    """Change between two reports (``EvalReport.diff(previous)``)."""

    pass_rate_delta: float
    cost_delta: float | None
    latency_delta: float
    regressions: list[str]
    fixes: list[str]
    added: list[str]
    removed: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "pass_rate_delta": self.pass_rate_delta,
            "cost_delta": self.cost_delta,
            "latency_delta": self.latency_delta,
            "regressions": self.regressions,
            "fixes": self.fixes,
            "added": self.added,
            "removed": self.removed,
        }


class EvalReport(BaseModel):
    name: str = "eval"
    cases: list[CaseResult] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 1.0

    @property
    def total_cost(self) -> float | None:
        costs = [c.cost for c in self.cases if c.cost is not None]
        return sum(costs) if costs else None

    @property
    def latency_p50(self) -> float:
        return statistics.median([c.latency_s for c in self.cases]) if self.cases else 0.0

    @property
    def latency_p95(self) -> float:
        lat = sorted(c.latency_s for c in self.cases)
        if not lat:
            return 0.0
        return lat[min(len(lat) - 1, round(0.95 * (len(lat) - 1)))]

    def pass_rates(self) -> dict[str, float]:
        """Pass rate per evaluator (skipped results are not counted)."""
        totals: dict[str, list[bool]] = {}
        for c in self.cases:
            for r in c.results:
                if not r.skipped:
                    totals.setdefault(r.name, []).append(r.passed)
        return {k: sum(v) / len(v) for k, v in totals.items()}

    def summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": self.pass_rate,
            "pass_rates": self.pass_rates(),
            "total_cost": self.total_cost,
            "latency_p50_s": self.latency_p50,
            "latency_p95_s": self.latency_p95,
        }

    def to_json(self, indent: int | None = 2) -> str:
        data = {"summary": self.summary(), "cases": [{**c.model_dump(mode="json"), "passed": c.passed} for c in self.cases]}
        return json.dumps(data, indent=indent, ensure_ascii=False, default=str)

    @classmethod
    def from_json(cls, text: str) -> EvalReport:
        data = json.loads(text)
        cases = [CaseResult.model_validate({k: v for k, v in c.items() if k != "passed"}) for c in data["cases"]]
        return cls(name=data["summary"].get("name", "eval"), cases=cases)

    def to_junit(self) -> str:
        """JUnit XML: one test case per eval case, failures carry the evaluator reasons."""
        suite = ET.Element(
            "testsuite",
            name=self.name,
            tests=str(self.total),
            failures=str(self.failed),
            time=f"{sum(c.latency_s for c in self.cases):.3f}",
        )
        for c in self.cases:
            tc = ET.SubElement(suite, "testcase", classname=self.name, name=c.case_id, time=f"{c.latency_s:.3f}")
            if not c.passed:
                reasons = [f"{r.name}: {r.reason}" for r in c.results if not r.skipped and not r.passed]
                if c.error:
                    reasons.insert(0, f"{c.error_type}: {c.error}")
                fail = ET.SubElement(tc, "failure", message="; ".join(reasons)[:500] or "failed")
                fail.text = "\n".join(reasons)
        return ET.tostring(suite, encoding="unicode", xml_declaration=True)

    def diff(self, previous: EvalReport) -> ReportDiff:
        """What changed since ``previous``: pass rate, cost, latency and per-case regressions and fixes."""
        before = {c.case_id: c for c in previous.cases}
        after = {c.case_id: c for c in self.cases}
        regressions = sorted(i for i, c in after.items() if i in before and before[i].passed and not c.passed)
        fixes = sorted(i for i, c in after.items() if i in before and not before[i].passed and c.passed)
        cost_delta = (
            None if self.total_cost is None or previous.total_cost is None else self.total_cost - previous.total_cost
        )
        return ReportDiff(
            pass_rate_delta=self.pass_rate - previous.pass_rate,
            cost_delta=cost_delta,
            latency_delta=self.latency_p50 - previous.latency_p50,
            regressions=regressions,
            fixes=fixes,
            added=sorted(set(after) - set(before)),
            removed=sorted(set(before) - set(after)),
        )


class EvalRunner:
    """Runs every case of a dataset against ``target`` (any ``AgentLike``: an agent, a workflow or a remote
    agent) and scores the outcomes with the evaluators."""

    def __init__(
        self,
        target: AgentLike,
        dataset: Dataset | Iterable[Case],
        evaluators: Sequence[Evaluator] | None = None,
        concurrency: int = 4,
        name: str | None = None,
    ) -> None:
        self.target = target
        self.dataset = dataset if isinstance(dataset, Dataset) else Dataset(dataset)
        self.evaluators: list[Evaluator] = list(evaluators) if evaluators else [Exact()]
        self.concurrency = max(1, concurrency)
        self.name = name or self.dataset.name

    async def _run_case(self, case: Case) -> CaseResult:
        outcome = CaseOutcome()
        start = time.perf_counter()
        try:
            outcome.result = await self.target.run(case.input, deps=case.deps, principal=case.principal)
        except (AtliqError, Exception) as exc:  # a tripped guardrail or a failed run is a legitimate outcome
            outcome.error = exc
        outcome.latency_s = time.perf_counter() - start
        results: list[EvaluatorResultModel] = []
        for ev in self.evaluators:
            try:
                r: EvaluatorResult = await ev.evaluate(case, outcome)
            except Exception as exc:
                r = EvaluatorResult(getattr(ev, "name", type(ev).__name__), False, None, f"evaluator failed: {type(exc).__name__}: {exc}")
            results.append(EvaluatorResultModel(name=r.name, passed=r.passed, score=r.score, reason=r.reason, skipped=r.skipped))
        res = outcome.result
        return CaseResult(
            case_id=case.id or "case",
            input=case.input if _jsonable(case.input) else str(case.input),
            expected=case.expected if _jsonable(case.expected) else str(case.expected),
            tags=case.tags,
            output=output_value(outcome),
            status=res.status if res is not None else "error",
            error=str(outcome.error) if outcome.error is not None else None,
            error_type=type(outcome.error).__name__ if outcome.error is not None else None,
            latency_s=outcome.latency_s,
            cost=res.cost if res is not None else None,
            total_tokens=res.usage.total_tokens if res is not None else 0,
            results=results,
        )

    async def run(self) -> EvalReport:
        sem = asyncio.Semaphore(self.concurrency)

        async def guarded(case: Case) -> CaseResult:
            async with sem:
                return await self._run_case(case)

        results = await asyncio.gather(*(guarded(c) for c in self.dataset))
        return EvalReport(name=self.name, cases=list(results))

    def run_sync(self) -> EvalReport:
        return run_sync(self.run())


def _jsonable(value: Any) -> bool:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


def evaluate_dataset_file(
    target: AgentLike, path: str | Path, evaluators: Sequence[Evaluator] | None = None, concurrency: int = 4
) -> EvalReport:
    """Load a JSONL dataset and run it (synchronously). Used by ``atliq eval`` and the pytest plugin."""
    return EvalRunner(target, Dataset.from_jsonl(path), evaluators, concurrency).run_sync()
