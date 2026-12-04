"""``Compaction``: keeps session history within bounds, applied before each run."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from atliq.agents.budgets import estimate_prompt_tokens
from atliq.agents.models.base import Message, Model, ModelResponse, ModelSettings, content_text

__all__ = ["Compaction"]

SummaryCaller = Callable[[Model, list[Message], ModelSettings | None], Awaitable[ModelResponse]]

SUMMARY_PROMPT = (
    "Summarize the conversation so far for use as memory in later turns. Keep names, identifiers, decisions, "
    "numbers and open questions. Be concise."
)


@dataclass(frozen=True)
class Compaction:
    """Applied to the loaded history before each run.

    A history is compacted when it has more than ``max_messages`` messages or (when set) more than
    ``max_tokens`` estimated tokens. ``strategy="truncate"`` drops the oldest messages;
    ``"summarize"`` replaces them with a model-written summary (``model`` defaults to the agent's model).
    Tool calls are never split from their results.
    """

    max_messages: int = 40
    max_tokens: int | None = None
    strategy: Literal["truncate", "summarize"] = "truncate"
    model: Model | None = None

    def __post_init__(self) -> None:
        if self.max_messages < 2:
            raise ValueError("max_messages must be at least 2")
        if self.strategy not in ("truncate", "summarize"):
            raise ValueError("strategy must be 'truncate' or 'summarize'")

    def needs_compaction(self, messages: list[Message]) -> bool:
        if len(messages) > self.max_messages:
            return True
        return self.max_tokens is not None and estimate_prompt_tokens(messages) > self.max_tokens

    def _split(self, messages: list[Message]) -> tuple[list[Message], list[Message]]:
        """``(dropped, kept)``: keep a suffix that fits and starts on a user message."""
        keep = min(self.max_messages, len(messages))
        if self.max_tokens is not None:
            while keep > 1 and estimate_prompt_tokens(messages[-keep:]) > self.max_tokens:
                keep -= 1
        start = len(messages) - keep
        # never start with a tool result or an assistant turn that is cut off from its user message
        while start < len(messages) and messages[start].role != "user":
            start += 1
        if start >= len(messages):  # no user message in the tail: keep the tail as it is, minus orphan tool results
            start = len(messages) - keep
            while start < len(messages) and messages[start].role == "tool":
                start += 1
        return messages[:start], messages[start:]

    async def apply(
        self, messages: list[Message], *, default_model: Model | None = None, caller: SummaryCaller | None = None
    ) -> list[Message]:
        if not self.needs_compaction(messages):
            return messages
        dropped, kept = self._split(messages)
        if not dropped:
            return messages
        if self.strategy == "truncate":
            return kept
        model = self.model or default_model
        if model is None:
            raise ValueError("Compaction(strategy='summarize') needs a model")
        transcript = "\n".join(f"{m.role}: {content_text(m.content)}" for m in dropped if content_text(m.content))
        request = [Message.system(SUMMARY_PROMPT), Message.user(transcript)]
        response = await (caller(model, request, None) if caller else model.request(request, [], ModelSettings()))
        summary = Message.system("Summary of the earlier conversation:\n" + (response.text or "").strip())
        return [summary, *kept]
