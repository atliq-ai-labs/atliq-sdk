"""Rerankers: reorder retrieved hits."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from pydantic import Field

from atliq.agents.models.base import Message, Model, ModelRegistry, ModelSettings
from atliq.connectors.base import RerankerConnector
from atliq.connectors.config import ConnectorConfig
from atliq.errors import NotSpecCompatible
from atliq.rag.protocols import Hit, PipelineContext
from atliq.rag.stages._base import ModelRef, StageMixin
from atliq.rag.util import call_maybe_async

__all__ = ["CallableReranker", "LLMReranker", "NoRerank"]


class NoRerank(StageMixin, RerankerConnector):
    """Leaves the order as the retriever produced it (the default)."""

    name = "none"
    version = "1.0.0"

    class Config(ConnectorConfig):
        pass

    def __init__(self, *, config: ConnectorConfig | dict[str, Any] | None = None) -> None:
        super().__init__(self._make_config(config))

    async def rerank(self, query: str, hits: list[Hit], ctx: PipelineContext | None) -> list[Hit]:
        return hits


class LLMReranker(StageMixin, RerankerConnector):
    """Asks a model to score each passage 0-10 for the query and sorts by that score (the score replaces
    ``Hit.score``). If the model's reply cannot be parsed, the original order is kept."""

    name = "llm"
    version = "1.0.0"

    class Config(ConnectorConfig):
        model: str | None = None
        top_n: int | None = Field(default=None, ge=1)
        max_chars: int = Field(default=700, ge=50)

    def __init__(
        self,
        model: Model | str | None = None,
        top_n: int | None = None,
        max_chars: int = 700,
        *,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        alias = model if isinstance(model, str) else None
        cfg = self._make_config(config, model=alias, top_n=top_n, max_chars=max_chars)
        super().__init__(cfg)
        self.model = ModelRef(model if model is not None and not isinstance(model, str) else cfg.model)
        self.top_n: int | None = cfg.top_n
        self.max_chars: int = cfg.max_chars

    def bind_models(self, registry: ModelRegistry | None) -> None:
        self.model.bind(registry)

    def to_spec(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": "llm"}
        alias = self.model.spec_alias("rerank.model")
        if alias:
            out["model"] = alias
        if self.top_n is not None:
            out["top_n"] = self.top_n
        out["max_chars"] = self.max_chars
        return out

    async def rerank(self, query: str, hits: list[Hit], ctx: PipelineContext | None) -> list[Hit]:
        if len(hits) < 2:
            return hits
        passages = "\n\n".join(f"[{i}] {h.text[: self.max_chars]}" for i, h in enumerate(hits))
        response = await self.model.get().request(
            [
                Message.system(
                    "You rate how well passages answer a question. Reply with JSON only: "
                    '{"scores": [{"index": <int>, "score": <0-10>}, ...]} covering every passage.'
                ),
                Message.user(f"Question: {query}\n\nPassages:\n{passages}"),
            ],
            [],
            ModelSettings(temperature=0.0, max_tokens=40 + 24 * len(hits)),
        )
        scores = _parse_scores(response.text or "", len(hits))
        if scores is None:
            return hits
        order = sorted(range(len(hits)), key=lambda i: (-scores.get(i, 0.0), i))
        ranked = [hits[i].model_copy(update={"score": scores.get(i, 0.0)}) for i in order]
        return ranked[: self.top_n] if self.top_n else ranked


def _parse_scores(text: str, n: int) -> dict[int, float] | None:
    body = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    match = re.search(r"\{.*\}", body, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        items = data["scores"]
        out = {int(item["index"]): float(item["score"]) for item in items if 0 <= int(item["index"]) < n}
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None
    return out or None


class CallableReranker(RerankerConnector):
    """A reranker from ``fn(query, hits, ctx) -> list[Hit]`` (sync or async)."""

    name = "callable"
    version = "1.0.0"

    def __init__(self, fn: Callable[[str, list[Hit], PipelineContext | None], Any]) -> None:
        super().__init__()
        self.fn = fn

    def to_spec(self) -> dict[str, Any]:
        raise NotSpecCompatible("rerank", "a callable reranker cannot be written to a spec")

    async def rerank(self, query: str, hits: list[Hit], ctx: PipelineContext | None) -> list[Hit]:
        return list(await call_maybe_async(self.fn, query, hits, ctx))
