"""Retrieval evaluation: cases, datasets, metrics and a runner that works on any pipeline or retriever.

A ``RetrievalCase`` lists what *should* come back (``relevant``): each entry is a string matched against a hit's
``document_id``, ``source`` or ``external_id`` metadata, or a mapping matched against the hit's metadata (and the
special keys ``document_id``, ``source``, ``external_id``). Binary relevance; every entry counts once however many
chunks of that document are retrieved.
"""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field

from atliq.agents.models.base import Message, Model, ModelSettings
from atliq.rag import filters as flt
from atliq.rag.protocols import Hit, PipelineContext

__all__ = [
    "MRR",
    "CaseScore",
    "ContextPrecision",
    "HitRateAtK",
    "Metric",
    "NDCGAtK",
    "RecallAtK",
    "ReportDiff",
    "RetrievalCase",
    "RetrievalDataset",
    "RetrievalEvalRunner",
    "RetrievalReport",
    "matched_entries",
]

Relevant = str | dict[str, Any]


class RetrievalCase(BaseModel):
    query: str
    relevant: list[Relevant]
    filters: dict[str, Any] | None = None
    #: runtime only (not saved to JSONL): who is asking, for hooks and access control
    ctx: PipelineContext | None = Field(default=None, exclude=True)
    tags: list[str] = Field(default_factory=list)

    model_config = {"arbitrary_types_allowed": True}


class RetrievalDataset:
    """A list of cases, loadable from and savable to JSONL (one case per line)."""

    def __init__(self, cases: Iterable[RetrievalCase] = ()) -> None:
        self.cases = list(cases)

    def __iter__(self) -> Iterator[RetrievalCase]:
        return iter(self.cases)

    def __len__(self) -> int:
        return len(self.cases)

    @classmethod
    def from_jsonl(cls, path: str | Path) -> RetrievalDataset:
        cases = []
        for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip():
                try:
                    cases.append(RetrievalCase.model_validate(json.loads(line)))
                except (ValueError, json.JSONDecodeError) as exc:
                    raise ValueError(f"{path}:{n}: invalid retrieval case: {exc}") from exc
        return cls(cases)

    def to_jsonl(self, path: str | Path) -> None:
        lines = [json.dumps(c.model_dump(mode="json", exclude_none=True), ensure_ascii=False) for c in self.cases]
        Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _external_id(hit: Hit) -> Any:
    """The document's ``external_id``: the ``external_id`` metadata key, else the ``source`` system key that the
    engine stores for it."""
    return hit.metadata.get("external_id") or hit.metadata.get("source")


def _entry_matches(hit: Hit, entry: Relevant) -> bool:
    if isinstance(entry, str):
        return entry in (hit.document_id, hit.source, _external_id(hit))
    special = {k: v for k, v in entry.items() if k in ("document_id", "source", "external_id")}
    rest = {k: v for k, v in entry.items() if k not in special}
    for key, value in special.items():
        actual = _external_id(hit) if key == "external_id" else getattr(hit, key, None)
        if actual != value:
            return False
    return flt.matches(hit.metadata, rest) if rest else True


def matched_entries(hit: Hit, relevant: Sequence[Relevant]) -> set[int]:
    """Indexes of the ``relevant`` entries this hit satisfies."""
    return {i for i, entry in enumerate(relevant) if _entry_matches(hit, entry)}


class Metric(Protocol):
    name: str

    async def score(self, case: RetrievalCase, hits: list[Hit]) -> float: ...


class RecallAtK:
    """Fraction of the relevant entries found in the top ``k`` hits."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.name = f"recall@{k}"

    async def score(self, case: RetrievalCase, hits: list[Hit]) -> float:
        if not case.relevant:
            return 1.0
        found: set[int] = set()
        for hit in hits[: self.k]:
            found |= matched_entries(hit, case.relevant)
        return len(found) / len(case.relevant)


class HitRateAtK:
    """1.0 when any of the top ``k`` hits is relevant, else 0.0."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.name = f"hit_rate@{k}"

    async def score(self, case: RetrievalCase, hits: list[Hit]) -> float:
        return 1.0 if any(matched_entries(h, case.relevant) for h in hits[: self.k]) else 0.0


class MRR:
    """Reciprocal rank of the first relevant hit (0 when none)."""

    name = "mrr"

    async def score(self, case: RetrievalCase, hits: list[Hit]) -> float:
        for rank, hit in enumerate(hits, start=1):
            if matched_entries(hit, case.relevant):
                return 1.0 / rank
        return 0.0


class NDCGAtK:
    """Normalized discounted cumulative gain with binary gain: a hit earns 1 for each relevant entry it
    satisfies that no earlier hit did. ``dcg = sum(gain_i / log2(i + 1))``; the ideal places
    ``min(len(relevant), k)`` entries at ranks 1.. ."""

    def __init__(self, k: int) -> None:
        self.k = k
        self.name = f"ndcg@{k}"

    async def score(self, case: RetrievalCase, hits: list[Hit]) -> float:
        if not case.relevant:
            return 1.0
        seen: set[int] = set()
        dcg = 0.0
        for rank, hit in enumerate(hits[: self.k], start=1):
            new = matched_entries(hit, case.relevant) - seen
            seen |= new
            dcg += len(new) / math.log2(rank + 1)
        ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(case.relevant), self.k) + 1))
        return dcg / ideal if ideal else 0.0


class ContextPrecision:
    """An LLM judge: the share of retrieved excerpts (top ``k``) the model considers relevant to the query.
    Needs no ``relevant`` labels. The model must reply with JSON ``{"verdicts": [true, false, ...]}``."""

    def __init__(self, model: Model, k: int = 5) -> None:
        self.model = model
        self.k = k
        self.name = f"context_precision@{k}"

    async def score(self, case: RetrievalCase, hits: list[Hit]) -> float:
        top = hits[: self.k]
        if not top:
            return 0.0
        excerpts = "\n\n".join(f"[{i}] {h.text[:800]}" for i, h in enumerate(top))
        response = await self.model.request(
            [
                Message.system(
                    "For each numbered excerpt, decide whether it helps answer the question. "
                    'Reply with JSON only: {"verdicts": [true, false, ...]} with one boolean per excerpt, in order.'
                ),
                Message.user(f"Question: {case.query}\n\nExcerpts:\n{excerpts}"),
            ],
            [],
            ModelSettings(temperature=0.0, max_tokens=20 + 8 * len(top)),
        )
        try:
            text = (response.text or "")
            verdicts = json.loads(text[text.index("{") : text.rindex("}") + 1])["verdicts"]
            flags = [bool(v) for v in verdicts][: len(top)]
        except (ValueError, KeyError, TypeError):
            return 0.0
        return sum(flags) / len(top)


class CaseScore(BaseModel):
    query: str
    scores: dict[str, float]
    hit_ids: list[str] = Field(default_factory=list)
    error: str | None = None


class ReportDiff(BaseModel):
    """Change from a previous run: ``metrics[name] = (before, after, delta)``; ``cases`` lists the queries whose
    scores moved."""

    metrics: dict[str, tuple[float, float, float]]
    cases: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def improved(self) -> bool:
        return all(d >= 0 for _, _, d in self.metrics.values()) and any(d > 0 for _, _, d in self.metrics.values())

    @property
    def regressed(self) -> bool:
        return any(d < -1e-12 for _, _, d in self.metrics.values())


class RetrievalReport(BaseModel):
    cases: list[CaseScore]
    means: dict[str, float]
    k: int

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.model_dump(mode="json"), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> RetrievalReport:
        return cls.model_validate(json.loads(text))

    def diff(self, previous: RetrievalReport) -> ReportDiff:
        """Compare with an earlier run, so a change in chunking, filters or retrievers shows its effect."""
        metrics = {
            name: (previous.means.get(name, 0.0), value, value - previous.means.get(name, 0.0))
            for name, value in self.means.items()
        }
        before = {c.query: c for c in previous.cases}
        moved: list[dict[str, Any]] = []
        for case in self.cases:
            old = before.get(case.query)
            if old is None:
                continue
            delta = {n: s - old.scores.get(n, 0.0) for n, s in case.scores.items()}
            if any(abs(d) > 1e-12 for d in delta.values()):
                moved.append({"query": case.query, "delta": delta})
        return ReportDiff(metrics=metrics, cases=moved)


class RetrievalEvalRunner:
    """Runs a dataset against ``target``: any ``PipelineLike`` (local, hosted) or a retriever (anything with
    ``retrieve(queries, filters, top_k, ctx)``, including custom connectors)."""

    def __init__(
        self,
        target: Any,
        dataset: RetrievalDataset | Iterable[RetrievalCase],
        metrics: Sequence[Metric],
        *,
        top_k: int | None = None,
        concurrency: int = 4,
    ) -> None:
        self.target = target
        self.dataset = dataset if isinstance(dataset, RetrievalDataset) else RetrievalDataset(dataset)
        self.metrics = list(metrics)
        ks = [getattr(m, "k", 0) for m in self.metrics]
        self.top_k = top_k or max([*ks, 10])
        self.concurrency = max(concurrency, 1)

    async def _hits(self, case: RetrievalCase) -> list[Hit]:
        ctx = case.ctx or PipelineContext()
        if hasattr(self.target, "query"):
            result = await self.target.query(case.query, top_k=self.top_k, filters=case.filters, ctx=ctx)
            return list(result.hits)
        hits = await self.target.retrieve([case.query], case.filters, self.top_k, ctx)
        return list(hits)

    async def run(self) -> RetrievalReport:
        sem = asyncio.Semaphore(self.concurrency)

        async def one(case: RetrievalCase) -> CaseScore:
            async with sem:
                try:
                    hits = await self._hits(case)
                    scores = {m.name: await m.score(case, hits) for m in self.metrics}
                    return CaseScore(query=case.query, scores=scores, hit_ids=[h.document_id for h in hits])
                except Exception as exc:
                    return CaseScore(
                        query=case.query, scores={m.name: 0.0 for m in self.metrics}, error=f"{type(exc).__name__}: {exc}"
                    )

        scored = await asyncio.gather(*(one(c) for c in self.dataset))
        means = {
            m.name: (sum(s.scores[m.name] for s in scored) / len(scored)) if scored else 0.0 for m in self.metrics
        }
        return RetrievalReport(cases=list(scored), means=means, k=self.top_k)

    def run_sync(self) -> RetrievalReport:
        from atliq.connectors.base import run_sync

        return run_sync(self.run())
