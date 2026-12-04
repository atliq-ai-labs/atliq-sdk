"""Query transforms: one query in, one or more queries out."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from atliq.agents.models.base import Message, Model, ModelRegistry, ModelSettings
from atliq.errors import NotSpecCompatible
from atliq.rag.protocols import PipelineContext
from atliq.rag.stages._base import ModelRef
from atliq.rag.util import call_maybe_async

__all__ = ["CallableTransform", "HyDE", "Identity", "MultiQuery", "QueryTransform", "Rewrite"]


@runtime_checkable
class QueryTransform(Protocol):
    def transform(self, query: str, ctx: PipelineContext | None) -> Any: ...


async def _ask(ref: ModelRef, system: str, user: str, max_tokens: int = 400) -> str:
    response = await ref.get().request(
        [Message.system(system), Message.user(user)], [], ModelSettings(temperature=0.0, max_tokens=max_tokens)
    )
    return (response.text or "").strip()


class _ModelTransform:
    type_name = ""

    def __init__(self, model: Model | str | None = None) -> None:
        self.model = ModelRef(model)

    def bind_models(self, registry: ModelRegistry | None) -> None:
        self.model.bind(registry)

    def to_spec(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type_name}
        alias = self.model.spec_alias(f"transforms[{self.type_name}].model")
        if alias:
            out["model"] = alias
        return out


class Identity:
    """Leaves the query as it is (the default)."""

    def transform(self, query: str, ctx: PipelineContext | None = None) -> list[str]:
        return [query]

    def to_spec(self) -> dict[str, Any]:
        return {"type": "identity"}


class Rewrite(_ModelTransform):
    """Rewrites the query into a clear, self-contained search query. Falls back to the original if the model
    returns nothing usable."""

    type_name = "rewrite"

    async def transform(self, query: str, ctx: PipelineContext | None = None) -> list[str]:
        text = await _ask(
            self.model,
            "Rewrite the user's question as one short, self-contained search query for a document index. "
            "Keep names, numbers and identifiers. Reply with the query only.",
            query,
            max_tokens=120,
        )
        first_line = text.strip().splitlines()[0] if text.strip() else ""
        return [first_line.strip().strip("\"'").strip() or query]


class MultiQuery(_ModelTransform):
    """The original query plus ``n`` rephrasings; results are fused by the retriever."""

    type_name = "multi_query"

    def __init__(self, model: Model | str | None = None, n: int = 3) -> None:
        super().__init__(model)
        if n < 1:
            raise ValueError("n must be at least 1")
        self.n = n

    def to_spec(self) -> dict[str, Any]:
        out = super().to_spec()
        out["n"] = self.n
        return out

    async def transform(self, query: str, ctx: PipelineContext | None = None) -> list[str]:
        text = await _ask(
            self.model,
            f"Write {self.n} different search queries that would find documents answering the user's question. "
            "Reply with a JSON array of strings only.",
            query,
        )
        variants: list[str] = []
        try:
            parsed = json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip())
            if isinstance(parsed, list):
                variants = [str(v).strip() for v in parsed if str(v).strip()]
        except json.JSONDecodeError:
            variants = [ln.strip(" -*0123456789.)\t\"") for ln in text.splitlines() if ln.strip()]
        out = [query]
        for v in variants[: self.n]:
            if v and v not in out:
                out.append(v)
        return out


class HyDE(_ModelTransform):
    """Hypothetical document embeddings: the model drafts a short answer passage; the passage is searched
    alongside the original query."""

    type_name = "hyde"

    async def transform(self, query: str, ctx: PipelineContext | None = None) -> list[str]:
        passage = await _ask(
            self.model,
            "Write a short passage (2-4 sentences) that could appear in a document answering the question. "
            "Do not mention that it is hypothetical.",
            query,
            max_tokens=250,
        )
        return [query, passage] if passage else [query]


class CallableTransform:
    """A transform from ``fn(query, ctx) -> str | list[str]`` (sync or async)."""

    def __init__(self, fn: Callable[[str, PipelineContext | None], Any]) -> None:
        self.fn = fn

    async def transform(self, query: str, ctx: PipelineContext | None = None) -> list[str]:
        result = await call_maybe_async(self.fn, query, ctx)
        return [result] if isinstance(result, str) else [str(r) for r in result]

    def to_spec(self) -> dict[str, Any]:
        raise NotSpecCompatible("transforms", "a callable transform cannot be written to a spec")
