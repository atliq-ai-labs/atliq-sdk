"""Predicates for approval policy rules.

``Tool("delete_*") & Arg("amount").gt(5000)`` evaluates natively and also serializes to a Jinja
expression (:meth:`Predicate.to_template`) so that a policy built in code can be written to a spec.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from atliq.agents.context import Principal
from atliq.agents.models.base import Usage

__all__ = [
    "And",
    "Arg",
    "Compare",
    "Ctx",
    "Not",
    "Or",
    "PolicyContext",
    "Predicate",
    "TemplatePredicate",
    "Tool",
    "principal_dict",
    "resolve_path",
]

_MISSING = object()


def principal_dict(principal: Principal | None) -> dict[str, Any] | None:
    """Principal as a mapping: ``id``, ``roles``, ``claims`` and every claim as a top level key."""
    if principal is None:
        return None
    out: dict[str, Any] = {k: v for k, v in principal.claims.items()}
    out.update({"id": principal.id, "roles": list(principal.roles), "claims": dict(principal.claims)})
    return out


@dataclass
class PolicyContext:
    """Everything a policy rule can look at.

    Tool-level policies set ``tool`` and ``args``. Workflow approval steps set ``payload`` (and
    ``args`` to ``{"payload": ..., "input": ..., "steps": ...}`` so ``Arg("payload.amount")`` works).
    """

    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    payload: dict[str, Any] | None = None
    input: Any = None
    steps: dict[str, Any] = field(default_factory=dict)
    principal: Principal | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    deps: Any = None
    usage: Usage = field(default_factory=Usage)

    def variables(self) -> dict[str, Any]:
        """The variables templates see."""
        out: dict[str, Any] = {
            "tool": self.tool,
            "args": self.args,
            "input": self.input,
            "steps": self.steps,
            "principal": principal_dict(self.principal),
            "metadata": self.metadata,
            "usage": self.usage.model_dump(),
        }
        if self.payload is not None:
            out["payload"] = self.payload
        if self.deps is not None:
            out["deps"] = self.deps
        return out

    def root(self, name: str) -> Any:
        if name == "args":
            return self.args
        if name == "principal":
            return principal_dict(self.principal)
        if name == "metadata":
            return self.metadata
        if name == "deps":
            return self.deps
        if name == "usage":
            return self.usage.model_dump()
        if name == "payload":
            return self.payload
        if name == "input":
            return self.input
        if name == "steps":
            return self.steps
        return _MISSING


def resolve_path(obj: Any, path: str) -> Any:
    """Follow a dotted ``path`` through mappings, objects and list indexes; ``_MISSING`` if absent."""
    cur: Any = obj
    for part in path.split(".") if path else []:
        if cur is _MISSING or cur is None:
            return _MISSING
        if isinstance(cur, Mapping):
            cur = cur.get(part, _MISSING)
        elif isinstance(cur, Sequence) and not isinstance(cur, (str, bytes)) and part.lstrip("-").isdigit():
            idx = int(part)
            cur = cur[idx] if -len(cur) <= idx < len(cur) else _MISSING
        else:
            cur = getattr(cur, part, _MISSING)
    return cur


def _lit(value: Any) -> str:
    """A Jinja literal for a JSON-like Python value."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple, set, frozenset)):
        return "[" + ", ".join(_lit(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_lit(k)}: {_lit(v)}" for k, v in value.items()) + "}"
    return json.dumps(value, ensure_ascii=False)


class Predicate:
    """Base class. Combine with ``&``, ``|`` and ``~``."""

    def evaluate(self, ctx: PolicyContext) -> bool:
        raise NotImplementedError

    def to_template(self) -> str:
        """A Jinja expression (without the ``{{ }}``) equivalent to this predicate."""
        raise NotImplementedError

    def __call__(self, ctx: PolicyContext) -> bool:
        return self.evaluate(ctx)

    def __and__(self, other: Predicate) -> Predicate:
        return And((self, other))

    def __or__(self, other: Predicate) -> Predicate:
        return Or((self, other))

    def __invert__(self) -> Predicate:
        return Not(self)


@dataclass(frozen=True)
class And(Predicate):
    parts: tuple[Predicate, ...]

    def evaluate(self, ctx: PolicyContext) -> bool:
        return all(p.evaluate(ctx) for p in self.parts)

    def to_template(self) -> str:
        return "(" + " and ".join(p.to_template() for p in self.parts) + ")"


@dataclass(frozen=True)
class Or(Predicate):
    parts: tuple[Predicate, ...]

    def evaluate(self, ctx: PolicyContext) -> bool:
        return any(p.evaluate(ctx) for p in self.parts)

    def to_template(self) -> str:
        return "(" + " or ".join(p.to_template() for p in self.parts) + ")"


@dataclass(frozen=True)
class Not(Predicate):
    inner: Predicate

    def evaluate(self, ctx: PolicyContext) -> bool:
        return not self.inner.evaluate(ctx)

    def to_template(self) -> str:
        return f"(not {self.inner.to_template()})"


@dataclass(frozen=True)
class Tool(Predicate):
    """Matches the tool name against a glob (``delete_*``)."""

    glob: str

    def evaluate(self, ctx: PolicyContext) -> bool:
        return ctx.tool is not None and fnmatch.fnmatchcase(ctx.tool, self.glob)

    def to_template(self) -> str:
        return f"(tool | glob({_lit(self.glob)}))"


@dataclass(frozen=True)
class TemplatePredicate(Predicate):
    """A rule written as a template string, for example ``"{{ args.amount > 5000 }}"``."""

    template: str

    def evaluate(self, ctx: PolicyContext) -> bool:
        from atliq.agents.workflow.expressions import evaluate_condition

        return evaluate_condition(self.template, ctx.variables(), lenient=True)

    def to_template(self) -> str:
        text = self.template.strip()
        m = re.fullmatch(r"\{\{(.*)\}\}", text, flags=re.S)
        return f"({m.group(1).strip()})" if m else f"({text})"


_OPS = {
    "eq": "==",
    "ne": "!=",
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}


@dataclass(frozen=True)
class Compare(Predicate):
    root: str
    path: str
    op: str
    value: Any = None

    def _lookup(self, ctx: PolicyContext) -> Any:
        base = ctx.root(self.root)
        return resolve_path(base, self.path) if self.path else base

    def evaluate(self, ctx: PolicyContext) -> bool:
        found = self._lookup(ctx)
        if self.op == "exists":
            return found is not _MISSING and found is not None
        actual = None if found is _MISSING else found
        try:
            if self.op == "eq":
                return bool(actual == self.value)
            if self.op == "ne":
                return bool(actual != self.value)
            if self.op == "in_":
                return actual in self.value
            if self.op == "matches":
                return isinstance(actual, str) and re.search(str(self.value), actual) is not None
            if actual is None:
                return False
            if self.op == "gt":
                return bool(actual > self.value)
            if self.op == "gte":
                return bool(actual >= self.value)
            if self.op == "lt":
                return bool(actual < self.value)
            if self.op == "lte":
                return bool(actual <= self.value)
        except TypeError:
            return False
        raise ValueError(f"unknown operator {self.op!r}")

    def to_template(self) -> str:
        left = self.root + ("." + self.path if self.path else "")
        if self.op == "exists":
            return f"({left} is defined and {left} is not none)"
        if self.op == "in_":
            return f"({left} in {_lit(list(self.value))})"
        if self.op == "matches":
            return f"({left} | regex({_lit(self.value)}))"
        return f"({left} {_OPS[self.op]} {_lit(self.value)})"


class _Path:
    _root = ""

    def __init__(self, path: str) -> None:
        self.path = path

    def _cmp(self, op: str, value: Any = None) -> Compare:
        return Compare(self._root, self.path, op, value)

    def eq(self, value: Any) -> Compare:
        return self._cmp("eq", value)

    def ne(self, value: Any) -> Compare:
        return self._cmp("ne", value)

    def gt(self, value: Any) -> Compare:
        return self._cmp("gt", value)

    def gte(self, value: Any) -> Compare:
        return self._cmp("gte", value)

    def lt(self, value: Any) -> Compare:
        return self._cmp("lt", value)

    def lte(self, value: Any) -> Compare:
        return self._cmp("lte", value)

    def in_(self, values: Sequence[Any]) -> Compare:
        return self._cmp("in_", tuple(values))

    def matches(self, pattern: str) -> Compare:
        return self._cmp("matches", pattern)

    def exists(self) -> Compare:
        return self._cmp("exists")


class Arg(_Path):
    """A path into the tool call's arguments: ``Arg("order.total").gt(5000)``."""

    _root = "args"


class Ctx:
    """A path into the run context: ``Ctx("principal.tenant")``, ``Ctx("metadata.channel")``,
    ``Ctx("deps.region")``, ``Ctx("usage.total_tokens")``. The first segment names the root."""

    def __init__(self, path: str) -> None:
        root, _, rest = path.partition(".")
        self._root = root
        self.path = rest

    def _cmp(self, op: str, value: Any = None) -> Compare:
        return Compare(self._root, self.path, op, value)

    eq = _Path.eq
    ne = _Path.ne
    gt = _Path.gt
    gte = _Path.gte
    lt = _Path.lt
    lte = _Path.lte
    in_ = _Path.in_
    matches = _Path.matches
    exists = _Path.exists
