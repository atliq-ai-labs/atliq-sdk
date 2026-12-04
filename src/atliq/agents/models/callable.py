"""``CallableModel``: wrap a plain function as a model.

In ``text-react`` mode the function only has to return text; this wrapper drives the Thought, Action,
Observation text protocol so that models without native tool calling can use tools.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal

from atliq.agents.budgets import estimate_prompt_tokens
from atliq.agents.models.base import (
    Message,
    ModelDelta,
    ModelResponse,
    ModelSettings,
    ToolCall,
    ToolSpec,
    Usage,
    content_text,
)

__all__ = ["CallableModel", "REACT_INSTRUCTIONS", "parse_react"]

REACT_INSTRUCTIONS = """You can use these tools:
{tools}

To use a tool, reply in exactly this format and then stop:
Thought: <your reasoning>
Action: <tool name>
Action Input: <JSON object with the arguments>

The tool result will be sent back as "Observation: <result>". You can then use another tool.
When you know the answer, reply in exactly this format:
Thought: <your reasoning>
Final Answer: <your answer>"""

_ACTION_RE = re.compile(r"Action\s*:\s*(?P<name>[^\n]+?)\s*\n\s*Action Input\s*:\s*(?P<input>.*?)(?=\n\s*Observation\s*:|\Z)", re.S | re.I)
_FINAL_RE = re.compile(r"Final Answer\s*:\s*(?P<answer>.*)\Z", re.S | re.I)


def _parse_arguments(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if not raw:
        return {}
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    for loader in (json.loads, ast.literal_eval):
        try:
            value = loader(raw)
        except Exception:
            continue
        if isinstance(value, dict):
            return value
    return {"input": raw}


def parse_react(text: str, counter: int) -> tuple[str | None, list[ToolCall]]:
    """Parse model text into ``(final_text, tool_calls)``.

    A ``Final Answer:`` wins over an ``Action:`` only when it comes first; text with neither is a final answer.
    """
    action = _ACTION_RE.search(text)
    final = _FINAL_RE.search(text)
    if action and (not final or action.start() < final.start()):
        call = ToolCall(
            id=f"react_{counter}", name=action.group("name").strip().strip("`'\""), arguments=_parse_arguments(action.group("input"))
        )
        return None, [call]
    if final:
        return final.group("answer").strip(), []
    return text.strip(), []


class CallableModel:
    """``CallableModel(fn, mode="native" | "text-react")``.

    * ``native``: ``fn(messages)`` returns a :class:`ModelResponse` (or plain text).
    * ``text-react``: ``fn(messages)`` returns text in the Thought/Action/Observation format.

    ``fn`` may be sync or async. A function taking three parameters also receives ``tools`` and ``settings``.
    """

    def __init__(
        self,
        fn: Callable[..., Any],
        mode: Literal["native", "text-react"] = "native",
        *,
        name: str = "callable",
    ) -> None:
        if mode not in ("native", "text-react"):
            raise ValueError("mode must be 'native' or 'text-react'")
        self.fn = fn
        self.mode = mode
        self.name = name
        self.supports_native_output = mode == "native"
        self._counter = 0
        self._arity = len(inspect.signature(fn).parameters)

    async def _call(self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings) -> Any:
        out = self.fn(messages, tools, settings) if self._arity >= 3 else self.fn(messages)
        if inspect.isawaitable(out):
            out = await out
        return out

    def _react_messages(self, messages: list[Message], tools: list[ToolSpec]) -> list[Message]:
        listing = "\n".join(
            f"- {t.name}: {t.description} Arguments (JSON schema): {json.dumps(t.parameters.get('properties', {}))}"
            for t in tools
        )
        out: list[Message] = []
        injected = False
        for m in messages:
            if m.role == "system" and not injected:
                out.append(Message.system(content_text(m.content) + "\n\n" + REACT_INSTRUCTIONS.format(tools=listing or "(none)")))
                injected = True
            elif m.role == "assistant" and m.tool_calls:
                lines = []
                for tc in m.tool_calls:
                    lines.append(f"Action: {tc.name}\nAction Input: {json.dumps(tc.arguments)}")
                prefix = content_text(m.content)
                out.append(Message.assistant((prefix + "\n" if prefix else "") + "\n".join(lines)))
            elif m.role == "tool":
                prefix = "Observation: Error: " if m.is_error else "Observation: "
                out.append(Message.user(prefix + content_text(m.content)))
            else:
                out.append(m)
        if not injected:
            out.insert(0, Message.system(REACT_INSTRUCTIONS.format(tools=listing or "(none)")))
        return out

    async def request(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse:
        if self.mode == "native":
            out = await self._call(messages, tools, settings)
            if isinstance(out, ModelResponse):
                resp = out
            elif isinstance(out, str):
                resp = ModelResponse(text=out)
            else:
                raise TypeError("native CallableModel functions must return ModelResponse or str")
            if resp.usage.total_tokens == 0:
                resp = resp.model_copy(
                    update={
                        "usage": Usage(
                            input_tokens=estimate_prompt_tokens(messages),
                            output_tokens=max(1, len(resp.text or "") // 4),
                        )
                    }
                )
            resp.usage.model_calls = 1
            resp.model = resp.model or self.name
            return resp
        # text-react
        prepared = self._react_messages(messages, tools)
        raw = await self._call(prepared, tools, settings)
        if isinstance(raw, ModelResponse):
            raw = raw.text or ""
        self._counter += 1
        final, calls = parse_react(str(raw), self._counter)
        # an Action naming an unknown tool is passed on; the agent returns the error as an Observation
        usage = Usage(input_tokens=estimate_prompt_tokens(prepared), output_tokens=max(1, len(str(raw)) // 4), model_calls=1)
        return ModelResponse(
            text=final,
            tool_calls=calls,
            usage=usage,
            model=self.name,
            finish_reason="tool_calls" if calls else "stop",
        )

    async def stream(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> AsyncIterator[ModelDelta]:
        resp = await self.request(messages, tools, settings)
        if resp.text:
            yield ModelDelta(text=resp.text)
        for i, tc in enumerate(resp.tool_calls):
            yield ModelDelta(
                tool_call_index=i, tool_call_id=tc.id, tool_call_name=tc.name, tool_call_arguments=json.dumps(tc.arguments)
            )
        yield ModelDelta(usage=resp.usage, finish_reason=resp.finish_reason)
