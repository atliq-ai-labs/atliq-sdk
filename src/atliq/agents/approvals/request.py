"""Approval requests and decisions, and the rules for validating decisions."""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from atliq.agents.context import Principal
from atliq.errors import (
    ApprovalAlreadyDecided,
    ApproverNotAllowed,
    InvalidApprovalEdit,
)

__all__ = [
    "ApprovalDecision",
    "ApprovalRequest",
    "Requirement",
    "apply_decision",
    "approval_id_for",
    "set_path",
]


def approval_id_for(run_id: str, call_id: str) -> str:
    """Deterministic approval id, so the same pause always produces the same id."""
    return "apr_" + hashlib.sha256(f"{run_id}:{call_id}".encode()).hexdigest()[:20]


class ApprovalDecision(BaseModel):
    approval_id: str
    decision: Literal["approve", "reject", "edit"]
    approver: Principal
    comment: str | None = None
    edits: dict[str, Any] | None = None
    decided_at: datetime | None = None


class Requirement(BaseModel):
    """What an ``Approvers(...)`` outcome asks for, resolved to concrete values."""

    roles: list[str] = Field(default_factory=list)
    count: int = 1
    separation_of_duties: bool = False
    expires_in_s: float | None = None
    on_reject: str | None = None
    editable: list[str] = Field(default_factory=list)


class ApprovalRequest(BaseModel):
    approval_id: str
    run_id: str
    kind: Literal["tool", "step", "budget"] = "tool"
    #: The tool call id (``kind="tool"``) or the workflow step id (``kind="step"``).
    call_id: str
    tool: str | None = None
    title: str | None = None
    summary: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    original_arguments: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] | None = None
    required_roles: list[str] = Field(default_factory=list)
    count: int = 1
    separation_of_duties: bool = False
    requested_by: str | None = None
    created_at: datetime
    expires_at: datetime | None = None
    editable: list[str] = Field(default_factory=list)
    on_reject: str | None = None
    status: Literal["pending", "approved", "rejected", "expired"] = "pending"
    decisions: list[ApprovalDecision] = Field(default_factory=list)
    rule_index: int | None = None
    reason: str | None = None

    @property
    def target(self) -> dict[str, Any]:
        """The thing being approved: tool arguments or the step payload."""
        return self.payload if self.kind == "step" and self.payload is not None else self.arguments

    def approvers(self) -> list[str]:
        seen: list[str] = []
        for d in self.decisions:
            if d.decision != "reject" and d.approver.id not in seen:
                seen.append(d.approver.id)
        return seen

    def last_comment(self) -> str | None:
        for d in reversed(self.decisions):
            if d.comment:
                return d.comment
        return None

    def apply_requirement(self, req: Requirement, *, now: datetime, keep_expiry: bool) -> None:
        self.required_roles = list(req.roles)
        self.count = max(int(req.count), 1)
        self.separation_of_duties = req.separation_of_duties
        self.on_reject = req.on_reject
        self.editable = list(req.editable)
        if not keep_expiry:
            self.expires_at = now + timedelta(seconds=req.expires_in_s) if req.expires_in_s else None


def set_path(data: dict[str, Any], path: str, value: Any) -> None:
    """Set a dotted ``path`` in a nested dict (creating intermediate dicts)."""
    parts = path.split(".")
    cur = data
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _path_allowed(path: str, editable: list[str]) -> bool:
    return any(path == e or path.startswith(e + ".") for e in editable)


def _check_approver(
    request: ApprovalRequest, approver: Principal, roles: list[str], sod: bool, run_principal_id: str | None
) -> None:
    if roles and not any(r in approver.roles for r in roles):
        raise ApproverNotAllowed(
            f"approver '{approver.id}' lacks a required role (one of: {', '.join(roles)})"
        )
    if sod and run_principal_id is not None and approver.id == run_principal_id:
        raise ApproverNotAllowed(
            f"separation of duties: '{approver.id}' started the run and cannot approve it"
        )


def apply_decision(
    request: ApprovalRequest,
    decision: ApprovalDecision,
    *,
    now: datetime,
    validate_edit: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    reevaluate: Callable[[dict[str, Any]], tuple[str, Requirement | None, str | None, int | None]] | None = None,
) -> None:
    """Validate ``decision`` and record it on ``request``.

    Raises :class:`ApproverNotAllowed`, :class:`ApprovalAlreadyDecided` or
    :class:`InvalidApprovalEdit` *without changing the request*. A decision after ``expires_at`` is
    ignored: the request becomes ``expired``.

    ``reevaluate(new_target)`` returns ``(outcome, requirement, reason, rule_index)`` where outcome is
    ``"allow"``, ``"deny"`` or ``"approvers"``; it is called for ``edit`` decisions only.
    """
    if request.status != "pending":
        raise ApprovalAlreadyDecided(f"approval {request.approval_id} is already {request.status}")
    if request.expires_at is not None and now >= request.expires_at:
        request.status = "expired"
        return

    stamped = decision.model_copy(update={"decided_at": decision.decided_at or now})

    if decision.decision == "reject":
        _check_approver(request, decision.approver, request.required_roles, False, None)
        request.decisions.append(stamped)
        request.status = "rejected"
        return

    if decision.decision == "approve":
        _check_approver(
            request, decision.approver, request.required_roles, request.separation_of_duties, request.requested_by
        )
        if decision.approver.id in request.approvers():
            return  # the same approver counts once
        request.decisions.append(stamped)
        if len(request.approvers()) >= request.count:
            request.status = "approved"
        return

    # edit ------------------------------------------------------------------------------------
    edits = decision.edits or {}
    if not edits:
        raise InvalidApprovalEdit("an 'edit' decision needs a non-empty 'edits' mapping")
    for path in edits:
        if not _path_allowed(path, request.editable):
            allowed = ", ".join(request.editable) or "none"
            raise InvalidApprovalEdit(f"'{path}' is not editable (editable paths: {allowed})")
    new_target = copy.deepcopy(request.target)
    for path, value in edits.items():
        set_path(new_target, path, value)
    if validate_edit is not None:
        new_target = validate_edit(new_target)

    outcome, requirement, reason, rule_index = ("approvers", None, None, request.rule_index)
    if reevaluate is not None:
        outcome, requirement, reason, rule_index = reevaluate(new_target)

    # Whoever edits is deciding: they must be allowed to decide the request AS IT WAS ASKED, whatever the edit
    # does to it. Without this, an edit that brings the amount under the threshold ("allow") would approve the
    # request on behalf of someone who holds none of the required roles.
    _check_approver(request, decision.approver, request.required_roles, request.separation_of_duties, request.requested_by)
    if outcome == "approvers" and requirement is not None:
        # and, when the edit changes who must approve, the new requirement as well
        _check_approver(
            request, decision.approver, requirement.roles, requirement.separation_of_duties, request.requested_by
        )

    # all checks passed: mutate
    if request.kind == "step":
        request.payload = new_target
    else:
        request.arguments = new_target
    request.rule_index = rule_index
    request.decisions = [stamped]
    if outcome == "deny":
        request.status = "rejected"
        request.reason = reason
        return
    if outcome == "allow":
        request.status = "approved"
        return
    if requirement is not None:
        request.apply_requirement(requirement, now=now, keep_expiry=True)
    if len(request.approvers()) >= request.count:
        request.status = "approved"
