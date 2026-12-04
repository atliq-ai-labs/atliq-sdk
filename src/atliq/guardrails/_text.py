"""Helpers shared by the catalog guardrails: walking and rewriting the strings of a payload."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

if TYPE_CHECKING:
    from atliq.guardrails.context import GuardrailContext

__all__ = [
    "iter_payload_strings",
    "iter_strings",
    "map_payload",
    "map_strings",
    "parse_json_object",
    "payload_text",
]

#: ``type`` values of content parts whose strings are not text (image URLs, audio data...).
_BINARY_PART_TYPES = {"image_url", "image", "input_audio", "audio", "file", "input_image"}


def iter_strings(payload: Any) -> Iterator[str]:
    """Every string value inside ``payload`` (dict values, list items, Pydantic fields).

    Dict keys are not yielded. Content parts that are not text (``{"type": "image_url", ...}``) are skipped
    so that base64 image data is never scanned.
    """
    if isinstance(payload, str):
        yield payload
    elif isinstance(payload, BaseModel):
        yield from iter_strings(payload.model_dump())
    elif isinstance(payload, dict):
        ptype = payload.get("type")
        if isinstance(ptype, str) and ptype in _BINARY_PART_TYPES:
            return
        if ptype == "text" and isinstance(payload.get("text"), str):
            yield payload["text"]
            return
        for value in payload.values():
            yield from iter_strings(value)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            yield from iter_strings(item)


def map_strings(payload: Any, fn: Callable[[str], str]) -> Any:
    """A copy of ``payload`` with ``fn`` applied to every string (see :func:`iter_strings`).

    A Pydantic model is rebuilt with ``model_validate`` from its rewritten dump; if the rewritten values no
    longer validate, the rewritten dict is returned instead.
    """
    if isinstance(payload, str):
        return fn(payload)
    if isinstance(payload, BaseModel):
        rewritten = map_strings(payload.model_dump(), fn)
        try:
            return type(payload).model_validate(rewritten)
        except Exception:
            return rewritten
    if isinstance(payload, dict):
        ptype = payload.get("type")
        if isinstance(ptype, str) and ptype in _BINARY_PART_TYPES:
            return payload
        if ptype == "text" and isinstance(payload.get("text"), str):
            return {**payload, "text": fn(payload["text"])}
        return {k: map_strings(v, fn) for k, v in payload.items()}
    if isinstance(payload, list):
        return [map_strings(v, fn) for v in payload]
    if isinstance(payload, tuple):
        return tuple(map_strings(v, fn) for v in payload)
    return payload


def _is_tool_call_payload(ctx: GuardrailContext | None, payload: Any) -> bool:
    return (
        ctx is not None
        and ctx.placement == "tool_input"
        and isinstance(payload, dict)
        and "arguments" in payload
        and "tool" in payload
    )


def iter_payload_strings(ctx: GuardrailContext | None, payload: Any) -> Iterator[str]:
    """Like :func:`iter_strings`, but for a tool-input payload (``{"tool", "arguments"}``) only the
    arguments are scanned."""
    if _is_tool_call_payload(ctx, payload):
        yield from iter_strings(payload["arguments"])
    else:
        yield from iter_strings(payload)


def map_payload(ctx: GuardrailContext | None, payload: Any, fn: Callable[[str], str]) -> Any:
    """Like :func:`map_strings`, but a tool-input payload only has its ``arguments`` rewritten."""
    if _is_tool_call_payload(ctx, payload):
        return {**payload, "arguments": map_strings(payload["arguments"], fn)}
    return map_strings(payload, fn)


def payload_text(payload: Any, ctx: GuardrailContext | None = None) -> str:
    """All strings of a payload joined with newlines."""
    return "\n".join(iter_payload_strings(ctx, payload))


_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def parse_json_object(text: str | None) -> dict[str, Any] | None:
    """Parse a JSON object out of a model reply (tolerates code fences and surrounding prose)."""
    if not text:
        return None
    candidate = text.strip()
    m = _FENCE.match(candidate)
    if m:
        candidate = m.group(1)
    try:
        value = json.loads(candidate)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(candidate[start : end + 1])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            return None
    return None
