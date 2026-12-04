"""``ApprovalPolicy``: ordered rules, first match wins."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, Literal, Union

from atliq.agents.approvals.predicates import PolicyContext, Predicate, TemplatePredicate
from atliq.agents.approvals.request import Requirement
from atliq.errors import ConfigurationError, NotSpecCompatible

__all__ = [
    "Allow",
    "ApprovalPolicy",
    "Approvers",
    "Deny",
    "Evaluation",
    "Outcome",
    "Rule",
]


@dataclass(frozen=True)
class Allow:
    """Let the call run without a human."""


@dataclass(frozen=True)
class Deny:
    """Refuse the call."""

    reason: str = "denied by policy"


@dataclass(frozen=True)
class Approvers:
    """Require human approval.

    ``roles`` empty means any approver. ``count`` distinct approvers must approve. With
    ``separation_of_duties`` the run's own principal cannot approve. ``on_reject="fail"`` ends the run
    with ``ApprovalRejected`` instead of returning a ``ToolError`` to the model.
    """

    roles: Sequence[str] = ()
    count: int = 1
    separation_of_duties: bool = False
    expires_in: timedelta | None = None
    on_reject: Literal["error", "fail"] = "error"
    editable: Sequence[str] = ()

    def __post_init__(self) -> None:
        if self.count < 1:
            raise ValueError("count must be at least 1")
        object.__setattr__(self, "roles", tuple(self.roles))
        object.__setattr__(self, "editable", tuple(self.editable))

    def requirement(self, editable: Sequence[str] | None = None) -> Requirement:
        return Requirement(
            roles=list(self.roles),
            count=self.count,
            separation_of_duties=self.separation_of_duties,
            expires_in_s=self.expires_in.total_seconds() if self.expires_in else None,
            on_reject=self.on_reject,
            editable=list(editable if editable is not None else self.editable),
        )


Outcome = Union[Allow, Deny, Approvers]


@dataclass(frozen=True)
class Rule:
    """``when`` is a predicate or a template string; ``then`` the outcome. ``editable`` overrides the
    outcome's editable argument paths."""

    when: Predicate | str
    then: Outcome
    editable: Sequence[str] | None = None

    def matches(self, ctx: PolicyContext) -> bool:
        pred = TemplatePredicate(self.when) if isinstance(self.when, str) else self.when
        return pred.evaluate(ctx)


@dataclass(frozen=True)
class Evaluation:
    outcome: Outcome
    rule_index: int | None = None
    editable: tuple[str, ...] = ()

    @property
    def requirement(self) -> Requirement | None:
        if isinstance(self.outcome, Approvers):
            return self.outcome.requirement(self.editable or None)
        return None


@dataclass
class ApprovalPolicy:
    rules: list[Rule] = field(default_factory=list)
    default: Outcome = field(default_factory=Allow)

    def __post_init__(self) -> None:
        self.rules = list(self.rules)
        for r in self.rules:
            if not isinstance(r, Rule):
                raise ConfigurationError(f"ApprovalPolicy.rules must contain Rule objects, got {r!r}")

    def evaluate(self, ctx: PolicyContext) -> Evaluation:
        """Rules in order, first match wins; no match uses ``default``."""
        for index, rule in enumerate(self.rules):
            if rule.matches(ctx):
                editable = tuple(rule.editable) if rule.editable is not None else ()
                return Evaluation(rule.then, index, editable)
        return Evaluation(self.default, None, ())

    # ------------------------------------------------------------------ spec round trip

    def to_spec(self) -> dict[str, Any]:
        """The policy as a spec document fragment (``{rules: [...], default: ...}``)."""
        rules: list[dict[str, Any]] = []
        for i, rule in enumerate(self.rules):
            if isinstance(rule.when, str):
                when = rule.when if rule.when.strip().startswith("{{") else "{{ " + rule.when + " }}"
            else:
                try:
                    when = "{{ " + rule.when.to_template() + " }}"
                except NotImplementedError:
                    raise NotSpecCompatible(f"policy.rules[{i}].when") from None
            entry: dict[str, Any] = {"when": when}
            entry.update(_outcome_to_spec(rule.then, rule.editable))
            rules.append(entry)
        return {"rules": rules, "default": _default_to_spec(self.default)}

    @classmethod
    def from_spec(cls, doc: dict[str, Any] | None) -> ApprovalPolicy:
        doc = doc or {}
        rules: list[Rule] = []
        for entry in doc.get("rules", []):
            require = entry.get("require")
            rules.append(
                Rule(
                    when=entry["when"],
                    then=_outcome_from_spec(entry),
                    editable=(tuple(require.get("editable") or ()) or None) if require else None,
                )
            )
        return cls(rules=rules, default=_default_from_spec(doc.get("default", "allow")))


def _require_to_spec(a: Approvers, editable: Sequence[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {"roles": list(a.roles), "count": a.count}
    if a.separation_of_duties:
        out["separation_of_duties"] = True
    if a.expires_in is not None:
        out["expires_in_s"] = int(a.expires_in.total_seconds())
    if a.on_reject != "error":
        out["on_reject"] = a.on_reject
    ed = list(editable if editable is not None else a.editable)
    if ed:
        out["editable"] = ed
    return out


def _outcome_to_spec(o: Outcome, editable: Sequence[str] | None) -> dict[str, Any]:
    if isinstance(o, Allow):
        return {"allow": True}
    if isinstance(o, Deny):
        return {"deny": o.reason}
    return {"require": _require_to_spec(o, editable)}


def _default_to_spec(o: Outcome) -> Any:
    if isinstance(o, Allow):
        return "allow"
    if isinstance(o, Deny):
        return {"deny": o.reason}
    return {"require": _require_to_spec(o, None)}


def _approvers_from_spec(req: dict[str, Any]) -> Approvers:
    expires = req.get("expires_in_s")
    return Approvers(
        roles=tuple(req.get("roles") or ()),
        count=int(req.get("count", 1)),
        separation_of_duties=bool(req.get("separation_of_duties", False)),
        expires_in=timedelta(seconds=float(expires)) if expires else None,
        on_reject=req.get("on_reject") or "error",
        editable=tuple(req.get("editable") or ()),
    )


def _outcome_from_spec(entry: dict[str, Any]) -> Outcome:
    if entry.get("require") is not None:
        return _approvers_from_spec(entry["require"])
    if entry.get("deny") is not None:
        deny = entry["deny"]
        return Deny(deny if isinstance(deny, str) else "denied by policy")
    return Allow()


def _default_from_spec(default: Any) -> Outcome:
    if default in (None, "allow"):
        return Allow()
    if isinstance(default, dict):
        if "deny" in default:
            return Deny(str(default["deny"]))
        if "require" in default:
            return _approvers_from_spec(default["require"])
    raise ConfigurationError(f"invalid policy default: {default!r}")
