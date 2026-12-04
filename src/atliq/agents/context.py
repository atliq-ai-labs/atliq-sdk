"""``Principal`` and ``RunContext``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from atliq.agents.models.base import Usage

__all__ = ["Principal", "RunContext"]

Deps = TypeVar("Deps")


class Principal(BaseModel):
    """The identity of the caller of a run. How it is established is the application's concern."""

    model_config = ConfigDict(frozen=False)

    id: str
    roles: tuple[str, ...] = ()
    claims: dict[str, Any] = Field(default_factory=dict)

    def __init__(
        self,
        id: str,
        roles: Sequence[str] = (),
        claims: Mapping[str, Any] | None = None,
        **kw: Any,
    ) -> None:
        super().__init__(id=id, roles=tuple(roles), claims=dict(claims or {}), **kw)

    def has_role(self, *roles: str) -> bool:
        return any(r in self.roles for r in roles)


@dataclass
class RunContext(Generic[Deps]):
    """Passed to tools (as a first parameter named ``ctx``), instructions callables and guardrails."""

    deps: Deps
    run_id: str
    step_id: str = ""
    call_id: str = ""
    idempotency_key: str = ""
    session_id: str | None = None
    usage: Usage = field(default_factory=Usage)
    metadata: dict[str, Any] = field(default_factory=dict)
    principal: Principal | None = None
    attempt: int = 1
    agent_name: str = ""
    #: W3C ``traceparent`` of the current span, propagated to HTTP tools.
    traceparent: str | None = None
    #: Signed principal token for tools configured with ``forward_principal=True``.
    principal_token: str | None = None
