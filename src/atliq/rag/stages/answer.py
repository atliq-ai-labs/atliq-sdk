"""The answerer: a grounded answer with numbered citations."""

from __future__ import annotations

import json
import re
from typing import Any

from atliq.agents.models.base import Message, Model, ModelRegistry, ModelSettings
from atliq.rag.engine import telemetry
from atliq.rag.protocols import Answer, Citation, Hit, PipelineContext
from atliq.rag.stages._base import ModelRef
from atliq.rag.util import make_citation
from atliq.tracing import attributes as attr

__all__ = ["REFUSAL_TEXT", "SYSTEM_PROMPT", "NumberedCitationAnswerer", "cited_markers", "excerpt_label"]

#: the answer when retrieval finds nothing (the model is not called)
REFUSAL_TEXT = "I cannot find this in the indexed documents."

SYSTEM_PROMPT = (
    "You answer questions using only the numbered excerpts provided. Cite every claim with the excerpt number "
    "in square brackets, like [1]. If the excerpts do not contain the answer, say that you cannot find it. "
    "Do not use outside knowledge."
)

_MARKER = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def excerpt_label(n: int, hit: Hit) -> str:
    """``[1] (Billing FAQ, p. 2)``: the excerpt number, the document title and the page when there is one."""
    where = [p for p in (hit.document_title or hit.source, f"p. {hit.page}" if hit.page else None) if p]
    return f"[{n}]" + (f" ({', '.join(where)})" if where else "")


def cited_markers(text: str, count: int) -> list[int]:
    """The excerpt numbers ``[n]`` that the answer cites, in order of first appearance; numbers that do not
    refer to one of the ``count`` excerpts that were sent are ignored. The text itself is left unchanged."""
    seen: list[int] = []
    for match in _MARKER.finditer(text):
        for part in match.group(1).split(","):
            n = int(part.strip())
            if 1 <= n <= count and n not in seen:
                seen.append(n)
    return seen


class NumberedCitationAnswerer:
    """Builds the answer prompt from numbered excerpts, asks the model, and keeps only the citations that refer
    to an excerpt that was sent (markers that refer to nothing are not listed; the answer text is left
    unchanged). With no hits the model is not called and the answer is ``REFUSAL_TEXT``."""

    def __init__(
        self,
        model: Model | str | None = None,
        instructions: str = "",
        *,
        max_context_chars: int | None = None,
        refusal_text: str = REFUSAL_TEXT,
        temperature: float = 0.0,
        capture_content: bool = False,
    ) -> None:
        self.model = ModelRef(model)
        self.instructions = instructions
        #: optional cap on the excerpt text sent (every retrieved excerpt is sent: no cap by default)
        self.max_context_chars = max_context_chars
        self.refusal_text = refusal_text
        self.temperature = temperature
        self.capture_content = capture_content

    def bind_models(self, registry: ModelRegistry | None) -> None:
        self.model.bind(registry)

    def to_spec(self) -> dict[str, Any]:
        out: dict[str, Any] = {"instructions": self.instructions, "citations": "numbered"}
        alias = self.model.spec_alias("answer.model")
        if alias:
            out["model"] = alias
        return out

    def build_messages(self, question: str, hits: list[Hit], instructions: str | None = None) -> tuple[list[Message], list[Hit]]:
        used: list[Hit] = []
        lines: list[str] = []
        total = 0
        for hit in hits:
            line = f"{excerpt_label(len(used) + 1, hit)} {hit.text.strip()}"
            if self.max_context_chars is not None and used and total + len(line) > self.max_context_chars:
                break
            lines.append(line)
            used.append(hit)
            total += len(line)
        extra = (instructions if instructions is not None else self.instructions).strip()
        system = SYSTEM_PROMPT + (f"\n{extra}" if extra else "")
        user = "Excerpts:\n" + "\n".join(lines) + f"\nQuestion: {question}"
        return [Message.system(system), Message.user(user)], used

    async def answer(
        self,
        question: str,
        hits: list[Hit],
        ctx: PipelineContext | None = None,
        *,
        instructions: str | None = None,
        model: Model | None = None,
    ) -> Answer:
        if not hits:
            return Answer(question=question, answer=self.refusal_text, refused=True)
        messages, used = self.build_messages(question, hits, instructions)
        llm = self.model.get(model)
        with telemetry.span(attr.chat_span(llm.name), {attr.OPERATION: "chat", attr.REQUEST_MODEL: llm.name}, ctx) as span:
            response = await llm.request(messages, [], ModelSettings(temperature=self.temperature))
            span.set_attribute(attr.USAGE_INPUT_TOKENS, response.usage.input_tokens)
            span.set_attribute(attr.USAGE_OUTPUT_TOKENS, response.usage.output_tokens)
            if telemetry.capture_content(ctx, self.capture_content):
                span.set_attribute(attr.INPUT_MESSAGES, json.dumps([{"role": m.role, "content": m.content} for m in messages]))
        text = (response.text or "").strip()
        citations = [
            Citation(
                marker=n,
                chunk_id=used[n - 1].chunk_id,
                document_id=used[n - 1].document_id,
                document_title=used[n - 1].document_title,
                page=used[n - 1].page,
                snippet=used[n - 1].text[:200],
                citation=used[n - 1].citation or make_citation(used[n - 1].document_id, used[n - 1].page),
            )
            for n in cited_markers(text, len(used))
        ]
        return Answer(
            question=question, answer=text, citations=citations, hits=used, model=response.model or llm.name, usage=response.usage
        )
