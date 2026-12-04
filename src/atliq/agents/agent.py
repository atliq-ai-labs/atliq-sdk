"""``Agent``: the code-first agent."""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import uuid
import warnings
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextvars import ContextVar
from typing import Any, Generic, TypeVar, cast, overload

from pydantic import BaseModel

from atliq.agents.approvals.policy import ApprovalPolicy
from atliq.agents.approvals.request import ApprovalDecision
from atliq.agents.budgets import Budget, BudgetTracker, LedgerBudget, require_prices
from atliq.agents.context import Principal, RunContext
from atliq.agents.events import Event, EventHandler, EventSink, stream_events
from atliq.agents.idempotency import derive_run_id
from atliq.agents.mcp import McpToolkit
from atliq.agents.models.base import Message, Model, ModelRegistry, ModelSettings
from atliq.agents.models.fallback import leaf_model_names
from atliq.agents.models.prices import PriceTable
from atliq.agents.principal import PrincipalSigner
from atliq.agents.protocols import AgentLike
from atliq.agents.result import RunResult
from atliq.agents.retry import RetryPolicy
from atliq.agents.run import DriverOptions, RunDriver
from atliq.agents.sessions.base import SessionStore
from atliq.agents.sessions.compaction import Compaction
from atliq.agents.state import RunState
from atliq.agents.tools import FunctionTool, Tool, coerce_tools, to_jsonable
from atliq.clock import Clock, SystemClock
from atliq.connectors.base import Toolkit, run_sync
from atliq.errors import AgentLocked, ConfigurationError, NotSpecCompatible
from atliq.guardrails.base import Guardrails
from atliq.tracing import NullTracer, Tracer
from atliq.version import __version__

__all__ = ["Agent", "AgentLike"]

Deps = TypeVar("Deps")
OutT = TypeVar("OutT")


_OVERRIDABLE = {
    "model",
    "tools",
    "clock",
    "tracer",
    "checkpointer",
    "session_store",
    "budget",
    "approvals",
    "guardrails",
    "registry",
    "instructions",
    "model_settings",
    "retry",
    "principal_signer",
    # testing aids used by atliq.testing.paths (workflows only)
    "branch_choices",
    "approval_decisions",
}


class Agent(Generic[Deps, OutT]):
    """A model, instructions and tools, run in a loop.

    >>> agent = Agent(model=model, instructions="You are a careful calculator.")
    >>> @agent.tool
    ... def add(a: int, b: int) -> int:
    ...     '''Add two numbers.'''
    ...     return a + b
    >>> result = agent.run_sync("What is 2 + 3?")

    An agent is immutable once its first run starts (adding tools afterwards raises ``AgentLocked``).
    """

    def __init__(
        self,
        model: Model | str,
        instructions: str | Callable[[RunContext[Any]], str] = "",
        name: str = "agent",
        tools: Sequence[Tool | Callable[..., Any]] = (),
        output_type: type[OutT] | type[str] = str,
        deps_type: type | None = None,
        max_iterations: int = 10,
        output_retries: int = 2,
        guardrails: Guardrails | None = None,
        approvals: ApprovalPolicy | None = None,
        budget: Budget | None = None,
        retry: RetryPolicy | None = None,
        session_store: SessionStore | None = None,
        checkpointer: Any | None = None,
        tracer: Tracer | None = None,
        *,
        ledgers: Sequence[LedgerBudget] = (),
        price_table: PriceTable | None = None,
        registry: ModelRegistry | None = None,
        clock: Clock | None = None,
        principal_signer: PrincipalSigner | None = None,
        compaction: Compaction | None = None,
        model_settings: ModelSettings | None = None,
    ) -> None:
        if not (output_type is str or (isinstance(output_type, type) and issubclass(output_type, BaseModel))):
            raise ConfigurationError("output_type must be str or a Pydantic BaseModel subclass", "INVALID_OUTPUT_TYPE")
        self.name = name
        self.model = model
        self.instructions = instructions
        self.output_type: Any = output_type
        self.deps_type = deps_type
        self.max_iterations = max_iterations
        self.output_retries = output_retries
        self.guardrails = guardrails
        self.approvals = approvals
        self.budget = budget
        self.retry = retry
        self.session_store = session_store
        self.checkpointer = checkpointer
        self.tracer = tracer
        self.ledgers = list(ledgers)
        self.price_table = price_table or PriceTable()
        self.registry = registry
        self.clock = clock
        self.principal_signer = principal_signer
        self.compaction = compaction
        self.model_settings = model_settings
        self._tools: dict[str, Tool] = {}
        self._toolkits: list[Toolkit] = []
        self._locked = False
        self._override: ContextVar[dict[str, Any] | None] = ContextVar(f"atliq_override_{id(self)}", default=None)
        for t in coerce_tools(tools):
            self._register(t)
        self.validate()

    # ------------------------------------------------------------------------------ configuration

    def _register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ConfigurationError(f"duplicate tool name '{tool.name}'", "DUPLICATE_TOOL")
        if tool.forward_principal and self.principal_signer is None:
            raise ConfigurationError(
                f"tool '{tool.name}' has forward_principal=True but the agent has no principal_signer",
                "PRINCIPAL_SIGNER_REQUIRED",
            )
        self._tools[tool.name] = tool

    def _check_unlocked(self) -> None:
        if self._locked:
            raise AgentLocked(f"agent '{self.name}' has started running and can no longer be changed")

    def validate(self) -> None:
        """Raise ``ConfigurationError`` or ``PriceUnknown`` for an inconsistent configuration."""
        for t in self._all_tools().values():
            if t.forward_principal and self.principal_signer is None:
                raise ConfigurationError(
                    f"tool '{t.name}' has forward_principal=True but the agent has no principal_signer",
                    "PRINCIPAL_SIGNER_REQUIRED",
                )
        model = self._model_or_none()
        if model is not None:
            names = leaf_model_names(model)
            require_prices(self.budget, self.price_table, names)
            for lb in self.ledgers:
                if lb.max_cost is not None:
                    require_prices(Budget(max_cost=lb.max_cost), self.price_table, names)

    @overload
    def tool(self, fn: Callable[..., Any], /) -> FunctionTool: ...

    @overload
    def tool(self, fn: None = None, /, **options: Any) -> Callable[[Callable[..., Any]], FunctionTool]: ...

    def tool(self, fn: Callable[..., Any] | None = None, /, **options: Any) -> Any:
        """Decorator registering a function as a tool (``@agent.tool`` or ``@agent.tool(side_effects="write")``).
        Options as for :func:`atliq.agents.tools.tool`."""
        self._check_unlocked()

        def wrap(f: Callable[..., Any]) -> FunctionTool:
            t = FunctionTool(f, **options)
            self._register(t)
            return t

        return wrap(fn) if fn is not None else wrap

    def add_tool(self, tool: Tool | Callable[..., Any], **options: Any) -> Tool:
        self._check_unlocked()
        t = tool if isinstance(tool, Tool) else FunctionTool(tool, **options)
        self._register(t)
        return t

    def add_toolkit(self, toolkit: Toolkit) -> Toolkit:
        """Register a toolkit; its tools are loaded (``setup``) before the first run."""
        self._check_unlocked()
        self._toolkits.append(toolkit)
        return toolkit

    def add_mcp(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        tool_prefix: str | None = None,
        *,
        forward_principal: bool = False,
        send_idempotency_key: bool = False,
    ) -> McpToolkit:
        """Use every tool of an MCP server (Streamable HTTP). Tools are discovered at the first run, not here."""
        if forward_principal and self.principal_signer is None:
            raise ConfigurationError(
                "forward_principal=True needs a principal_signer on the agent", "PRINCIPAL_SIGNER_REQUIRED"
            )
        toolkit = McpToolkit(
            url=url,
            headers=headers or {},
            tool_prefix=tool_prefix,
            forward_principal=forward_principal,
            send_idempotency_key=send_idempotency_key,
        )
        self.add_toolkit(toolkit)
        return toolkit

    # ------------------------------------------------------------------------------ overrides

    @contextlib.contextmanager
    def override(self, **overrides: Any) -> Iterator[Agent[Deps, OutT]]:
        """Temporarily replace parts of the agent (used by tests)::

            with agent.override(model=MockModel([...]), tools=[fake_lookup]):
                agent.run_sync("...")

        ``tools`` replaces tools of the same name (and adds new ones). Overrides are scoped to the current
        task and do not count as changing the agent.
        """
        unknown = set(overrides) - _OVERRIDABLE
        if unknown:
            raise TypeError(f"cannot override {sorted(unknown)}; overridable: {sorted(_OVERRIDABLE)}")
        current = dict(self._override.get() or {})
        current.update({k: v for k, v in overrides.items() if v is not None})
        token = self._override.set(current)
        try:
            yield self
        finally:
            self._override.reset(token)

    def effective(self, name: str) -> Any:
        ov = self._override.get()
        if ov is not None and name in ov:
            return ov[name]
        return getattr(self, name)

    def _model_or_none(self) -> Model | None:
        model = self.effective("model")
        if isinstance(model, str):
            reg = self.effective("registry")
            if reg is None or model not in reg:
                return None
            return cast("Model | None", reg.resolve(model))
        return cast("Model | None", model)

    def resolve_model(self) -> Model:
        model = self.effective("model")
        if isinstance(model, str):
            reg = self.effective("registry")
            if reg is None:
                raise ConfigurationError(
                    f"model '{model}' is an alias but the agent has no ModelRegistry: pass registry=ModelRegistry({{...}})",
                    "MODEL_ALIAS_UNRESOLVED",
                )
            try:
                return reg.resolve(model)  # type: ignore[no-any-return]
            except KeyError as exc:
                raise ConfigurationError(str(exc.args[0]), "MODEL_ALIAS_UNRESOLVED") from exc
        return model  # type: ignore[no-any-return]

    def _all_tools(self) -> dict[str, Tool]:
        tools = dict(self._tools)
        for tk in self._toolkits:
            for t in tk.tools():
                if t.name in tools and tools[t.name] is not t:
                    raise ConfigurationError(f"duplicate tool name '{t.name}' (from toolkit {tk.name})", "DUPLICATE_TOOL")
                tools[t.name] = t
        ov = self._override.get()
        if ov and ov.get("tools"):
            for t in coerce_tools(ov["tools"]):
                tools[t.name] = t
        return tools

    def all_tools(self) -> dict[str, Tool]:
        """The tools the agent would offer the model now (toolkit tools appear after ``setup``)."""
        return self._all_tools()

    def spec_hash(self) -> str:
        """A hash of what defines the agent's behaviour (name, instructions, tool schemas, output schema)."""
        ins = self.instructions
        parts: dict[str, Any] = {
            "name": self.name,
            "instructions": ins if isinstance(ins, str) else getattr(ins, "__qualname__", "callable"),
            "tools": {n: t.parameters for n, t in sorted(self._tools.items())},
            "output": self.output_type.model_json_schema() if self.output_type is not str else "str",
        }
        return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]

    # ------------------------------------------------------------------------------ running

    async def _prepare(self) -> None:
        self._locked = True
        for tk in self._toolkits:
            await tk.ensure_setup()
        self._all_tools()  # fails early on duplicate names
        model = self.resolve_model()
        names = leaf_model_names(model)
        require_prices(self.effective("budget"), self.price_table, names)

    @staticmethod
    def _handlers(stream: EventHandler | Sequence[EventHandler] | None) -> list[EventHandler]:
        if stream is None:
            return []
        if callable(stream):
            return [stream]
        return list(stream)

    def _driver(self, state: RunState, deps: Any, handlers: list[EventHandler]) -> RunDriver:
        clock: Clock = self.effective("clock") or SystemClock()
        tracer: Tracer = self.effective("tracer") or NullTracer()
        sink = EventSink(state.run_id, clock.now, handlers, start_seq=state.event_seq)
        run_budget = state.budget.get("run_budget")
        budget = Budget.from_spec(run_budget) if run_budget else self.effective("budget")
        tracker = BudgetTracker(
            budget,
            self.ledgers,
            self.price_table,
            state.budget,
            now=clock.now,
            monotonic=clock.monotonic,
        )
        return RunDriver(
            self,
            state,
            deps=deps,
            sink=sink,
            tracker=tracker,
            tools=self._all_tools(),
            model=self.resolve_model(),
            tracer=tracer,
            clock=clock,
            guardrails=self.effective("guardrails"),
            approvals=self.effective("approvals"),
            options=DriverOptions(),
        )

    @staticmethod
    def _content(input: Any) -> str | list[dict[str, Any]]:
        if isinstance(input, str):
            return input
        if isinstance(input, list) and all(isinstance(p, dict) for p in input):
            return input  # content parts
        if isinstance(input, BaseModel):
            return input.model_dump_json()
        return json.dumps(to_jsonable(input), ensure_ascii=False)

    def coerce_output(self, raw: Any) -> Any:
        if isinstance(self.output_type, type) and issubclass(self.output_type, BaseModel) and isinstance(raw, dict):
            return self.output_type.model_validate(raw)
        return raw

    async def run(
        self,
        input: Any,
        *,
        deps: Deps | None = None,
        session: str | None = None,
        metadata: dict[str, Any] | None = None,
        principal: Principal | None = None,
        run_id: str | None = None,
        idempotency_key: str | None = None,
        budget: Budget | None = None,
        stream: EventHandler | Sequence[EventHandler] | None = None,
    ) -> RunResult[OutT]:
        """Run the agent to completion (or to an approval pause: ``result.status == "awaiting_approval"``).

        ``idempotency_key`` deduplicates identical runs when a checkpointer is configured: the stored result
        of an earlier run with the same key is returned.
        """
        await self._prepare()
        clock: Clock = self.effective("clock") or SystemClock()
        ckpt = self.effective("checkpointer")
        rid = run_id or (derive_run_id(self.name, idempotency_key) if idempotency_key else "run_" + uuid.uuid4().hex[:24])
        handlers = self._handlers(stream)

        if idempotency_key and ckpt is not None:
            existing = await ckpt.load(rid)
            if existing is not None:
                driver = self._driver(existing, deps, handlers)
                if existing.status == "completed":
                    return driver.result()
                if existing.status == "awaiting_approval":
                    return driver.result()
                existing.status = "running"
                return await driver.run()

        history: list[Message] = []
        store = self.effective("session_store")
        if session is not None and store is not None:
            history = await store.load(session)
            if self.compaction is not None:
                compacted = await self.compaction.apply(history, default_model=self.resolve_model())
                if compacted is not history and compacted != history:
                    await store.replace(session, compacted)
                history = compacted
        now = clock.now()
        state = RunState(
            run_id=rid,
            agent_name=self.name,
            spec_hash=self.spec_hash(),
            input=to_jsonable(input) if not isinstance(input, str) else input,
            messages=[*history, Message.user(self._content(input))],
            history_len=len(history),
            metadata=dict(metadata or {}),
            principal=principal,
            session_id=session,
            idempotency_key=idempotency_key,
            started_at=now,
            updated_at=now,
        )
        if budget is not None:
            state.budget["run_budget"] = budget.to_spec()
            require_prices(budget, self.price_table, leaf_model_names(self.resolve_model()))
        return await self._driver(state, deps, handlers).run()

    def run_sync(self, input: Any, **kwargs: Any) -> RunResult[OutT]:
        """Synchronous form of :meth:`run`."""
        return run_sync(self.run(input, **kwargs))

    def run_stream(self, input: Any, **kwargs: Any) -> AsyncIterator[Event]:
        """Async iterator of run events (``RunStarted`` ... ``RunFinished``). Exceptions of the run are raised
        after the events delivered so far."""

        async def start(handler: EventHandler) -> RunResult[OutT]:
            return await self.run(input, stream=handler, **kwargs)

        return stream_events(start)

    async def _load_state(self, state_or_run_id: RunState | str) -> RunState:
        if isinstance(state_or_run_id, RunState):
            return state_or_run_id.model_copy(deep=True)
        ckpt = self.effective("checkpointer")
        if ckpt is None:
            raise ConfigurationError("resume(run_id) needs a checkpointer; pass the RunState instead", "NO_CHECKPOINTER")
        state = await ckpt.load(state_or_run_id)
        if state is None:
            raise ConfigurationError(f"no checkpoint for run '{state_or_run_id}'", "UNKNOWN_RUN")
        return state  # type: ignore[no-any-return]

    async def resume(
        self,
        state_or_run_id: RunState | str,
        decisions: Sequence[ApprovalDecision] = (),
        *,
        deps: Deps | None = None,
        stream: EventHandler | Sequence[EventHandler] | None = None,
    ) -> RunResult[OutT]:
        """Continue a run from its state: apply approval ``decisions`` and carry on.

        Works in another process: the state carries everything. Completed tool results are never re-executed;
        a tool that was in flight when the process died runs again with the same idempotency key.
        """
        await self._prepare()
        state = await self._load_state(state_or_run_id)
        if state.spec_hash and state.spec_hash != self.spec_hash():
            warnings.warn(
                f"run {state.run_id} was started by a different definition of agent '{self.name}' "
                f"(spec hash {state.spec_hash} != {self.spec_hash()})",
                RuntimeWarning,
                stacklevel=2,
            )
        if state.sdk_version.split(".")[0] != __version__.split(".")[0]:
            warnings.warn(f"run state was written by SDK {state.sdk_version}, this is {__version__}", RuntimeWarning, stacklevel=2)
        driver = self._driver(state, deps, self._handlers(stream))
        if state.status == "completed":
            return driver.result()
        if state.status == "failed":
            return driver.result()
        state.status = "running"
        await driver.apply_decisions(decisions)
        return await driver.run()

    def resume_sync(self, state_or_run_id: RunState | str, decisions: Sequence[ApprovalDecision] = (), **kwargs: Any) -> RunResult[OutT]:
        return run_sync(self.resume(state_or_run_id, decisions, **kwargs))

    # ------------------------------------------------------------------------------ spec

    def to_spec(self) -> dict[str, Any]:
        """The agent as a spec document (one ``agent`` step), or ``NotSpecCompatible(path)``."""
        if not isinstance(self.model, str):
            raise NotSpecCompatible("spec.model", "the model must be an alias (a string), not a Model object")
        if not isinstance(self.instructions, str):
            raise NotSpecCompatible("spec.instructions", "callable instructions cannot be written to a spec")
        if self.output_type is not str:
            raise NotSpecCompatible("spec.output", "only text output can be written to a spec")
        if self.session_store is not None or self.checkpointer is not None:
            pass  # runtime concerns, not part of the spec
        slug = re.sub(r"[^a-z0-9-]+", "-", self.name.lower()).strip("-")
        spec: dict[str, Any] = {
            "model": self.model,
            "instructions": self.instructions,
            "input_schema": {"type": "string"},
            "tools": sorted(self._tools) + [t for tk in self._toolkits for t in sorted(x.name for x in tk.tools())],
            "limits": {"max_steps": 25, "timeout_s": 300},
        }
        if self.budget is not None or self.ledgers:
            b: dict[str, Any] = self.budget.to_spec() if self.budget is not None else {"on_exceed": "raise"}
            if self.ledgers:
                b["windows"] = [lb.to_spec() for lb in self.ledgers]
            spec["budget"] = b
        if self.guardrails is not None and not self.guardrails.is_empty():
            spec["guardrails"] = _guardrails_to_spec(self.guardrails)
        if self.approvals is not None:
            spec["approvals"] = {"policy": self.approvals.to_spec()}
        spec["workflow"] = {
            "start": "run",
            "steps": [
                {
                    "id": "run",
                    "type": "agent",
                    "prompt": "{{ input }}",
                    "max_iterations": self.max_iterations,
                    "next": "done",
                },
                {"id": "done", "type": "end", "output": {"text": "{{ steps.run.output.text }}"}},
            ],
        }
        return {
            "apiVersion": "atliq.agentbuilder/v1",
            "kind": "Agent",
            "metadata": {"id": slug or "agent", "name": self.name, "description": ""},
            "spec": spec,
        }

    def __repr__(self) -> str:
        return f"Agent(name={self.name!r}, tools={sorted(self._tools)})"


def _guardrails_to_spec(g: Guardrails) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for placement, items in (("input", g.input), ("output", g.output), ("tool_input", g.tool_input), ("tool_output", g.tool_output)):
        entries: list[dict[str, Any]] = []
        for i, placed in enumerate(items):
            to_spec = getattr(placed.guardrail, "to_spec", None)
            if to_spec is None:
                raise NotSpecCompatible(f"spec.guardrails.{placement}[{i}]", f"guardrail '{placed.name}' is not a catalog guardrail")
            entries.append(to_spec())
        if entries:
            out[placement] = entries
    return out
