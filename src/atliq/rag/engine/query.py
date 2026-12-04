"""Query-side engine: reciprocal rank fusion and the retrieval parameters."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from atliq.rag.protocols import Hit

__all__ = [
    "DEFAULT_RRF_K",
    "DEFAULT_TOP_K",
    "MAX_TOP_K",
    "MIN_CANDIDATES",
    "MODES",
    "QUERY_PREFIX",
    "RRF",
    "candidate_count",
    "resolve_top_k",
    "rrf_fuse",
]

DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 8
#: the service's limit on ``top_k``
MAX_TOP_K = 50
MIN_CANDIDATES = 50
MODES = ("hybrid", "vector", "keyword")
#: prefix of query (not passage) embeddings for the BGE models
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def candidate_count(top_k: int) -> int:
    """``n = max(50, 4 * top_k)``: how many rows each retrieval branch fetches before fusion."""
    return max(MIN_CANDIDATES, 4 * top_k)


def resolve_top_k(top_k: int | None) -> int:
    """``top_k`` with the default (8); raises ``ValueError`` outside 1..50 (the service answers 422)."""
    if top_k is None:
        return DEFAULT_TOP_K
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}, got {top_k}")
    return top_k


def _text_key(hit: Hit) -> str:
    return hashlib.sha1(" ".join(hit.text.lower().split()).encode()).hexdigest()


@dataclass(frozen=True)
class RRF:
    """Reciprocal rank fusion: ``score(hit) = sum_i weight_i / (k + rank_i)`` over the rankings that contain
    the hit (``rank`` starts at 1). ``key`` says when two hits are the same: by ``chunk_id`` (default, for
    rankings from one index) or by normalized ``text`` (for rankings from different systems)."""

    k: int = DEFAULT_RRF_K
    key: Literal["chunk_id", "text"] = "chunk_id"

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError("RRF k must be at least 1")
        if self.key not in ("chunk_id", "text"):
            raise ValueError("RRF key must be 'chunk_id' or 'text'")

    def fuse(
        self,
        rankings: Sequence[Sequence[Hit]],
        weights: Sequence[float] | None = None,
        names: Sequence[str] | None = None,
    ) -> list[Hit]:
        return rrf_fuse(rankings, k=self.k, weights=weights, key=self.key, names=names)

    def to_spec(self) -> dict[str, object]:
        out: dict[str, object] = {"type": "rrf", "k": self.k}
        if self.key != "chunk_id":
            out["key"] = self.key
        return out


def rrf_fuse(
    rankings: Sequence[Sequence[Hit]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
    key: Literal["chunk_id", "text"] = "chunk_id",
    names: Sequence[str] | None = None,
) -> list[Hit]:
    """Fuse ranked hit lists. The result is ordered by descending fused score; each hit keeps the data of its
    first occurrence with ``score`` replaced by the fused score.

    ``names`` labels the rankings (``["vector", "keyword"]``): each hit then carries ``ranks`` (its best
    1-based rank per label) and ties are broken by the better ``vector`` rank (a higher vector score), then by
    first appearance. The ``ord`` tie-break is already in the rankings: the index orders equal
    scores by ``ord``.
    """
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must have one entry per ranking")
    if names is not None and len(names) != len(rankings):
        raise ValueError("names must have one entry per ranking")
    scores: dict[str, float] = {}
    first: dict[str, Hit] = {}
    order: list[str] = []
    ranks: dict[str, dict[str, int]] = {}
    for i, ranking in enumerate(rankings):
        w = 1.0 if weights is None else float(weights[i])
        for rank, hit in enumerate(ranking, start=1):
            ident = hit.chunk_id if key == "chunk_id" else _text_key(hit)
            if ident not in first:
                first[ident] = hit
                order.append(ident)
            scores[ident] = scores.get(ident, 0.0) + w / (k + rank)
            if names is not None:
                seen = ranks.setdefault(ident, {})
                seen[names[i]] = min(rank, seen.get(names[i], rank))
    position = {ident: i for i, ident in enumerate(order)}
    far = len(order) + 1_000_000

    def sort_key(ident: str) -> tuple[float, int, int]:
        # rounding makes sums that differ only in float addition order compare as the ties they are
        return (-round(scores[ident], 12), ranks.get(ident, {}).get("vector", far), position[ident])

    ordered = sorted(order, key=sort_key)
    out: list[Hit] = []
    for ident in ordered:
        update: dict[str, object] = {"score": scores[ident]}
        if names is not None:
            update["ranks"] = dict(ranks[ident])
        out.append(first[ident].model_copy(update=update))
    return out
