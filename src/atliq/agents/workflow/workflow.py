"""``Workflow``: the graph engine that executes spec documents and can also be built in code.

A workflow is an ``AgentLike``. One step runs at a time; after each step the engine emits events and, with a
checkpointer, saves the run state, so a run can pause for approval and resume in another process.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import jsonschema
from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from atliq.agents.agent import Agent
from atliq.agents.approvals.policy import Allow, ApprovalPolicy, Approvers, Deny, Evaluation
from atliq.agents.approvals.predicates import PolicyContext, principal_dict
from atliq.agents.approvals.request import ApprovalDecision, ApprovalRequest, apply_decision, approval_id_for
from atliq.agents.budgets import Budget, BudgetLedger, BudgetTracker, LedgerBudget, require_prices
from atliq.agents.context import Principal
from atliq.agents.events import (
    ApprovalDecided,
    ApprovalRequested,
    Event,
    EventHandler,
    EventSink,
    RunStarted,
    StepFinished,
    StepStarted,
    stream_events,
)
from atliq.agents.idempotency import derive_run_id
from atliq.agents.models.base import (
    Message,
    Model,
    ModelRegistry,
    ModelResponse,
    ModelSettings,
    ToolSpec,
)
from atliq.agents.models.prices import PriceTable
from atliq.agents.principal import PrincipalSigner
from atliq.agents.result import RunResult
from atliq.agents.retry import RetryPolicy
from atliq.agents.run import DriverOptions, RunDriver, _Paused, _Replaced, _StopRun, strip_code_fence
from atliq.agents.sessions.base import SessionStore
from atliq.agents.sessions.compaction import Compaction
from atliq.agents.spec.models import AgentSpec
from atliq.agents.spec.validation import validate_spec
from atliq.agents.state import PendingCall, RunState, ToolResultRecord
from atliq.agents.tools import FunctionTool, Tool, ToolArgumentError, to_jsonable
from atliq.agents.workflow.expressions import ExpressionError, evaluate_condition, render_value
from atliq.agents.workflow.steps import (
    AgentStep,
    ApprovalStep,
    BranchStep,
    EndStep,
    LlmStep,
    OutputFormat,
    Step,
    ToolStep,
    step_from_spec,
)
from atliq.clock import Clock, SystemClock
from atliq.connectors.base import run_sync
from atliq.errors import (
    ApprovalRejected,
    ConfigurationError,
    GuardrailTripped,
    InputValidationError,
    InvalidApprovalEdit,
    InvalidModelOutput,
    MaxStepsExceeded,
    NotSpecCompatible,
    RunTimedOut,
    ToolError,
    UnknownApproval,
)
from atliq.guardrails.base import Guardrails
from atliq.tracing import NullTracer, Tracer
from atliq.tracing import attributes as attr

__all__ = ["Workflow", "approvals_from_spec", "budget_from_spec", "guardrails_from_spec"]

_SHARED_FIELDS = {"usage", "guardrails", "retrieved", "approvals", "budget", "metadata", "principal", "cost", "decisions"}
_SPEC_API = "atliq.agentbuilder/v1"


def _text(value: Any) -> str:
    """Rendered template value as the text a model sees."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


class _DeferredModel:
    """Resolves the workflow's model on first use: a workflow made of tool steps needs none."""

    supports_native_output = True

    def __init__(self, agent: Agent[Any, Any]) -> None:
        self._agent = agent

    @property
    def name(self) -> str:
        m = self._agent.effective("model")
        return m if isinstance(m, str) else str(getattr(m, "name", "model"))

    async def request(self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings) -> ModelResponse:
        return await self._agent.resolve_model().request(messages, tools, settings)

    def stream(self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings) -> AsyncIterator[Any]:
        return self._agent.resolve_model().stream(messages, tools, settings)


class Workflow:
    """A graph of steps (``llm``, ``agent``, ``tool``, ``branch``, ``approval``, ``end``).

    Build it in code with the step methods, or load a spec document with :meth:`from_spec`. Step arguments
    and branch conditions may be template strings (spec compatible) or Python callables taking the run
    variables (code-native; :meth:`to_spec` then raises ``NotSpecCompatible``).
    """

    def __init__(
        self,
        name: str,
        model: Model | str | None = None,
        *,
        input_type: type[BaseModel] | None = None,
        input_schema: dict[str, Any] | None = None,
        output_type: type[BaseModel] | None = None,
        tools: Sequence[Tool | Callable[..., Any]] = (),
        instructions: str = "",
        guardrails: Guardrails | None = None,
        budget: Budget | None = None,
        approvals: ApprovalPolicy | None = None,
        retry: RetryPolicy | None = None,
        session_store: SessionStore | None = None,
        checkpointer: Any | None = None,
        tracer: Tracer | None = None,
        ledgers: Sequence[LedgerBudget] = (),
        price_table: PriceTable | None = None,
        registry: ModelRegistry | None = None,
        clock: Clock | None = None,
        principal_signer: PrincipalSigner | None = None,
        compaction: Compaction | None = None,
        model_settings: ModelSettings | None = None,
        max_steps: int = 25,
        timeout_s: float = 300.0,
        description: str = "",
        version: str = "1",
    ) -> None:
        self.name = name
        self.description = description
        self.version = version
        self.input_type = input_type
        self.input_schema = input_schema
        self.output_type = output_type
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.instructions = instructions
        self.ui: dict[str, Any] | None = None
        self.display_name = name
        self.steps: dict[str, Step] = {}
        self.start_step: str | None = None
        self._agent: Agent[Any, Any] = Agent(
            model if model is not None else "default",
            instructions=instructions,
            name=name,
            tools=tools,
            guardrails=guardrails,
            approvals=approvals,
            budget=budget,
            retry=retry,
            session_store=session_store,
            checkpointer=checkpointer,
            tracer=tracer,
            ledgers=ledgers,
            price_table=price_table,
            registry=registry,
            clock=clock,
            principal_signer=principal_signer,
            compaction=compaction,
            model_settings=model_settings,
        )

    # ------------------------------------------------------------------------------ delegated config

    @property
    def checkpointer(self) -> Any:
        return self._agent.checkpointer

    @checkpointer.setter
    def checkpointer(self, value: Any) -> None:
        self._agent.checkpointer = value

    @property
    def guardrails(self) -> Guardrails | None:
        return self._agent.guardrails

    @property
    def budget(self) -> Budget | None:
        return self._agent.budget

    @property
    def approvals(self) -> ApprovalPolicy | None:
        return self._agent.approvals

    @property
    def tools(self) -> dict[str, Tool]:
        return self._agent.all_tools()

    def override(self, **overrides: Any) -> Any:
        """Temporarily replace the model, tools, clock, tracer, ... (used by tests). See ``Agent.override``."""
        return self._agent.override(**overrides)

    def add_tool(self, tool: Tool | Callable[..., Any], **options: Any) -> Tool:
        return self._agent.add_tool(tool, **options)

    def add_mcp(self, url: str, **kwargs: Any) -> Any:
        return self._agent.add_mcp(url, **kwargs)

    def add_toolkit(self, toolkit: Any) -> Any:
        return self._agent.add_toolkit(toolkit)

    # ------------------------------------------------------------------------------ building

    def _add(self, step: Step) -> Workflow:
        if self._agent._locked:
            from atliq.errors import AgentLocked

            raise AgentLocked(f"workflow '{self.name}' has started running and can no longer be changed")
        if step.id in self.steps:
            raise ConfigurationError(f"duplicate step id '{step.id}'", "DUPLICATE_STEP")
        self.steps[step.id] = step
        if self.start_step is None:
            self.start_step = step.id
        return self

    def start(self, step_id: str) -> Workflow:
        self.start_step = step_id
        return self

    def llm(
        self,
        id: str,
        prompt: Any,
        *,
        system: Any = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        history: bool = False,
        output: OutputFormat | Literal["text", "json"] | None = None,
        schema: dict[str, Any] | None = None,
        next: str | None = None,
    ) -> Workflow:
        fmt = OutputFormat(output, schema) if isinstance(output, str) else (output or (OutputFormat("json", schema) if schema else None))
        return self._add(LlmStep(id, next, prompt, system, model, temperature, max_tokens, history, fmt))

    def agent(
        self,
        id: str,
        prompt: Any,
        *,
        tools: Sequence[str | Tool | Callable[..., Any]] | None = None,
        max_iterations: int = 8,
        system: Any = None,
        model: str | None = None,
        history: bool = False,
        output: OutputFormat | Literal["text", "json"] | None = None,
        schema: dict[str, Any] | None = None,
        next: str | None = None,
    ) -> Workflow:
        names = None if tools is None else [self._tool_name(t) for t in tools]
        fmt = OutputFormat(output, schema) if isinstance(output, str) else (output or (OutputFormat("json", schema) if schema else None))
        return self._add(AgentStep(id, next, prompt, names, max_iterations, system, model, history, fmt))

    def tool(
        self,
        id: str,
        tool: str | Tool | Callable[..., Any],
        args: Any = None,
        *,
        timeout_s: float | None = None,
        retry: RetryPolicy | None = None,
        on_error: Literal["fail", "continue"] = "fail",
        approval: ApprovalPolicy | None = None,
        next: str | None = None,
    ) -> Workflow:
        return self._add(ToolStep(id, next, self._tool_name(tool), args if args is not None else {}, timeout_s, retry, on_error, approval))

    def branch(
        self,
        id: str,
        cases: Sequence[tuple[Any, str]],
        default: str | None = None,
    ) -> Workflow:
        return self._add(BranchStep(id, None, [(w, n) for w, n in cases], default))

    def approval(
        self,
        id: str,
        title: Any,
        summary: Any = "",
        *,
        payload: Any = None,
        editable: Sequence[str] | None = None,
        policy: ApprovalPolicy | None = None,
        timeout_s: float = 86400.0,
        on_reject: str | None = None,
        next: str | None = None,
    ) -> Workflow:
        return self._add(
            ApprovalStep(id, next, title, summary, payload, list(editable) if editable else None, policy, timeout_s, on_reject)
        )

    def end(self, id: str, output: Any = None) -> Workflow:
        return self._add(EndStep(id, None, output))

    def _tool_name(self, tool: str | Tool | Callable[..., Any]) -> str:
        if isinstance(tool, str):
            return tool
        t = tool if isinstance(tool, Tool) else FunctionTool(tool)
        existing = self._agent._tools.get(t.name)
        if existing is None:
            self._agent._register(t)
        elif existing is not t and not (isinstance(tool, FunctionTool) and existing is tool):
            if not isinstance(tool, Tool) and getattr(existing, "fn", None) is tool:
                return t.name
            raise ConfigurationError(f"a different tool named '{t.name}' is already registered", "DUPLICATE_TOOL")
        return t.name

    # ------------------------------------------------------------------------------ introspection

    def _ordered(self) -> list[Step]:
        return list(self.steps.values())

    def next_of(self, step: Step) -> str | None:
        """The step that follows ``step`` (its ``next``, or the following step of the list)."""
        if isinstance(step, (BranchStep, EndStep)):
            return None
        if step.next is not None:
            return step.next
        ids = list(self.steps)
        idx = ids.index(step.id)
        return ids[idx + 1] if idx + 1 < len(ids) else None

    def spec_hash(self) -> str:
        try:
            body: Any = self.to_spec()
        except NotSpecCompatible:
            body = [(s.id, s.type, s.next) for s in self._ordered()]
        return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def validate(self) -> None:
        """Raise ``ConfigurationError`` for a structurally invalid workflow (unknown targets, no end step...)."""
        if not self.steps:
            raise ConfigurationError("the workflow has no steps", "NO_STEPS")
        if self.start_step not in self.steps:
            raise ConfigurationError(f"start step '{self.start_step}' does not exist", "UNKNOWN_STEP")
        if not any(isinstance(s, EndStep) for s in self._ordered()):
            raise ConfigurationError("the workflow needs at least one 'end' step", "NO_END")
        for s in self._ordered():
            targets: list[Any] = []
            if isinstance(s, BranchStep):
                targets = [n for _, n in s.cases] + [s.default]
                if s.default is None:
                    raise ConfigurationError(f"branch '{s.id}' has no default", "NO_DEFAULT")
            elif not isinstance(s, EndStep):
                targets = [self.next_of(s)]
                if targets[0] is None:
                    raise ConfigurationError(f"step '{s.id}' has no next step", "MISSING_NEXT")
                if isinstance(s, ApprovalStep) and s.on_reject:
                    targets.append(s.on_reject)
            for t in targets:
                if t not in self.steps:
                    raise ConfigurationError(f"step '{s.id}' points to unknown step '{t}'", "UNKNOWN_STEP")
            if isinstance(s, (ToolStep,)) and s.tool not in self._agent.all_tools() and not self._agent._toolkits:
                raise ConfigurationError(f"step '{s.id}' uses unknown tool '{s.tool}'", "UNKNOWN_TOOL")

    # ------------------------------------------------------------------------------ spec

    def to_spec(self) -> dict[str, Any]:
        """The workflow as a spec document, or ``NotSpecCompatible(path)`` when it uses code-native parts."""
        agent = self._agent
        if not isinstance(agent.model, str):
            raise NotSpecCompatible("spec.model", "the model must be an alias (a string), not a Model object")
        if agent._toolkits:
            raise NotSpecCompatible("spec.tools", "toolkits added in code are not written to specs")
        spec: dict[str, Any] = {"model": agent.model, "instructions": self.instructions}
        if self.input_type is not None:
            spec["input_schema"] = _clean_titles(self.input_type.model_json_schema())
        elif self.input_schema is not None:
            spec["input_schema"] = self.input_schema
        spec["tools"] = sorted(agent._tools)
        spec["limits"] = {"max_steps": self.max_steps, "timeout_s": self.timeout_s}
        if agent.budget is not None or agent.ledgers:
            b: dict[str, Any] = agent.budget.to_spec() if agent.budget is not None else {"on_exceed": "raise"}
            if agent.ledgers:
                b["windows"] = [lb.to_spec() for lb in agent.ledgers]
            spec["budget"] = b
        if agent.guardrails is not None and not agent.guardrails.is_empty():
            from atliq.agents.agent import _guardrails_to_spec

            spec["guardrails"] = _guardrails_to_spec(agent.guardrails)
        if agent.approvals is not None:
            spec["approvals"] = {"policy": agent.approvals.to_spec()}
        if not self.steps:
            raise NotSpecCompatible("spec.workflow.steps", "the workflow has no steps")
        steps_spec = [s.to_spec(f"spec.workflow.steps[{i}]") for i, s in enumerate(self._ordered())]
        spec["workflow"] = {"start": self.start_step, "steps": steps_spec}
        if self.ui is not None:
            spec["ui"] = self.ui
        slug = re.sub(r"[^a-z0-9-]+", "-", self.name.lower()).strip("-")
        slug = (slug + "-agent")[:48] if len(slug) < 3 else slug[:48]
        return {
            "apiVersion": _SPEC_API,
            "kind": "Agent",
            "metadata": {"id": slug, "name": self.name, "description": self.description},
            "spec": spec,
        }

    @classmethod
    def from_spec(
        cls,
        doc: Mapping[str, Any],
        *,
        tools: Mapping[str, Tool | Callable[..., Any]] | Sequence[Tool | Callable[..., Any]] | None = None,
        registry: ModelRegistry | None = None,
        model: Model | str | None = None,
        ledger: BudgetLedger | None = None,
        env: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> Workflow:
        """Build a workflow from a spec document. ``tools`` binds the tool names the spec refers to to
        implementations (a mapping, or a list of tools/functions named by their own names)."""
        by_name: dict[str, Tool] = {}
        if isinstance(tools, Mapping):
            for tname, impl in tools.items():
                by_name[tname] = impl if isinstance(impl, Tool) else FunctionTool(impl, name=tname)
        elif tools:
            for impl in tools:
                t = impl if isinstance(impl, Tool) else FunctionTool(impl)
                by_name[t.name] = t
        report = validate_spec(doc, known_tools=set(by_name) if tools is not None else None)
        report.raise_if_invalid()
        spec = AgentSpec.model_validate(doc)
        body = spec.spec

        guardrails = guardrails_from_spec(body.guardrails.model_dump()) if body.guardrails is not None else None
        budget_doc = body.budget.model_dump(exclude_none=True) if body.budget is not None else None
        if ledger is None and "ledgers" in kwargs:
            # the caller builds the ledger budgets itself (an exported project does, from the spec's windows and its own
            # ledger): do not insist on a ledger here just to produce windows that ``kwargs`` replaces anyway
            from atliq.agents.budgets import InMemoryBudgetLedger

            budget, ledgers = budget_from_spec(budget_doc, InMemoryBudgetLedger())
        else:
            budget, ledgers = budget_from_spec(budget_doc, ledger)
        approvals = approvals_from_spec(body.approvals.model_dump()) if body.approvals is not None else None
        ctor: dict[str, Any] = {
            "input_schema": body.input_schema,
            "instructions": body.instructions,
            "guardrails": guardrails,
            "budget": budget,
            "approvals": approvals,
            "ledgers": ledgers,
            "registry": registry,
            "max_steps": body.limits.max_steps,
            "timeout_s": body.limits.timeout_s,
            "description": spec.metadata.description,
        }
        ctor.update(kwargs)  # what the caller passes explicitly (a custom policy, guardrails...) wins
        wf = cls(spec.metadata.id, model if model is not None else body.model, **ctor)
        wf.display_name = spec.metadata.name
        wf.ui = body.ui
        for ref in body.tools:
            if isinstance(ref, str) and ref.startswith("mcp://"):
                wf.add_mcp(ref)
            elif isinstance(ref, str):
                if ref not in by_name:
                    raise ConfigurationError(f"tool '{ref}' is not bound: pass tools={{'{ref}': ...}}", "UNKNOWN_TOOL")
                wf._agent._register(by_name[ref])
            else:
                from atliq.connectors import registry as connector_registry

                toolkit = connector_registry.resolve_stage("toolkit", {"toolkit": ref.toolkit, "config": ref.config})
                wf.add_toolkit(toolkit)
        steps = body.workflow.steps
        for i, s in enumerate(steps):
            default_next = steps[i + 1].id if i + 1 < len(steps) else None
            wf._add(step_from_spec(s, default_next))
        wf.start_step = body.workflow.start
        _ = env
        return wf

    # ------------------------------------------------------------------------------ running

    async def _prepare(self) -> None:
        agent = self._agent
        agent._locked = True
        for tk in agent._toolkits:
            await tk.ensure_setup()
        self.validate()
        agent._all_tools()
        model = agent._model_or_none()
        if model is not None:
            from atliq.agents.models.fallback import leaf_model_names

            require_prices(agent.effective("budget"), agent.price_table, leaf_model_names(model))

    def model_for(self, alias: str | None) -> Model:
        """The model a step uses: the step's alias through the registry, else the workflow's model.
        A model passed to ``override(model=...)`` wins for every step (tests)."""
        agent = self._agent
        ov = agent._override.get()
        if (ov and "model" in ov) or alias is None:
            return agent.resolve_model()
        registry = agent.effective("registry")
        if registry is None:
            raise ConfigurationError(
                f"step model '{alias}' is an alias but the workflow has no ModelRegistry", "MODEL_ALIAS_UNRESOLVED"
            )
        return registry.resolve(alias)  # type: ignore[no-any-return]

    def _normalize_input(self, value: Any) -> Any:
        if self.input_type is not None:
            try:
                model = value if isinstance(value, self.input_type) else self.input_type.model_validate(value)
            except PydanticValidationError as exc:
                raise InputValidationError(
                    "input does not match input_type: "
                    + "; ".join((".".join(str(p) for p in e["loc"]) or "<input>") + ": " + e["msg"] for e in exc.errors()),
                    errors=exc.errors(),
                ) from exc
            return model.model_dump(mode="json")
        jsonable = to_jsonable(value)
        if self.input_schema is not None:
            validator = jsonschema.Draft202012Validator(self.input_schema)
            problems = sorted(validator.iter_errors(jsonable), key=lambda e: list(e.path))
            if problems:
                raise InputValidationError(
                    "input does not match input_schema: "
                    + "; ".join((".".join(str(p) for p in e.path) or "<input>") + ": " + e.message for e in problems),
                    errors=[e.message for e in problems],
                )
        return jsonable

    def _coerce(self, result: RunResult[Any]) -> RunResult[Any]:
        if self.output_type is not None and isinstance(result.output, dict):
            result.output = self.output_type.model_validate(result.output)
        return result

    async def run(
        self,
        input: Any,
        *,
        deps: Any = None,
        session: str | None = None,
        metadata: dict[str, Any] | None = None,
        principal: Principal | None = None,
        run_id: str | None = None,
        idempotency_key: str | None = None,
        budget: Budget | None = None,
        stream: EventHandler | Sequence[EventHandler] | None = None,
    ) -> RunResult[Any]:
        """Run the workflow to completion, or until an approval is needed (``status="awaiting_approval"``)."""
        await self._prepare()
        agent = self._agent
        clock: Clock = agent.effective("clock") or SystemClock()
        ckpt = agent.effective("checkpointer")
        import uuid

        rid = run_id or (derive_run_id(self.name, idempotency_key) if idempotency_key else "run_" + uuid.uuid4().hex[:24])
        handlers = agent._handlers(stream)

        if idempotency_key and ckpt is not None:
            existing = await ckpt.load(rid)
            if existing is not None:
                runner = _WorkflowRun(self, existing, deps, handlers)
                if existing.status in ("completed", "awaiting_approval"):
                    return self._coerce(runner.core.result())
                existing.status = "running"
                return self._coerce(await runner.run())

        normalized = self._normalize_input(input)
        history: list[Message] = []
        store = agent.effective("session_store")
        if session is not None and store is not None:
            history = await store.load(session)
            if agent.compaction is not None:
                compacted = await agent.compaction.apply(history, default_model=None)
                if compacted != history:
                    await store.replace(session, compacted)
                history = compacted
        now = clock.now()
        state = RunState(
            run_id=rid,
            agent_name=self.name,
            spec_hash=self.spec_hash(),
            input=normalized,
            messages=[*history, Message.user(_text(normalized))],
            history_len=len(history),
            metadata=dict(metadata or {}),
            principal=principal,
            session_id=session,
            idempotency_key=idempotency_key,
            started_at=now,
            updated_at=now,
            workflow={
                "current_step": self.start_step,
                "outputs": {},
                "steps_run": 0,
                "exec": {},
                "started": None,
                "agent_state": None,
                "agent_step": None,
                "agent_system": "",
            },
        )
        if budget is not None:
            state.budget["run_budget"] = budget.to_spec()
        return self._coerce(await _WorkflowRun(self, state, deps, handlers).run())

    def run_sync(self, input: Any, **kwargs: Any) -> RunResult[Any]:
        return run_sync(self.run(input, **kwargs))

    def run_stream(self, input: Any, **kwargs: Any) -> AsyncIterator[Event]:
        async def start(handler: EventHandler) -> RunResult[Any]:
            return await self.run(input, stream=handler, **kwargs)

        return stream_events(start)

    async def resume(
        self,
        state_or_run_id: RunState | str,
        decisions: Sequence[ApprovalDecision] = (),
        *,
        deps: Any = None,
        stream: EventHandler | Sequence[EventHandler] | None = None,
    ) -> RunResult[Any]:
        """Continue a paused run from its state (also in another process): apply approval ``decisions`` and
        carry on at the current step. Completed tool calls are never repeated; a step interrupted by a crash
        runs again with the same idempotency keys."""
        await self._prepare()
        agent = self._agent
        state = await agent._load_state(state_or_run_id)
        runner = _WorkflowRun(self, state, deps, agent._handlers(stream))
        if state.status in ("completed", "failed"):
            return self._coerce(runner.core.result())
        state.status = "running"
        await runner.apply_decisions(decisions)
        return self._coerce(await runner.run())

    def resume_sync(self, state_or_run_id: RunState | str, decisions: Sequence[ApprovalDecision] = (), **kwargs: Any) -> RunResult[Any]:
        return run_sync(self.resume(state_or_run_id, decisions, **kwargs))

    def __repr__(self) -> str:
        return f"Workflow(name={self.name!r}, steps={list(self.steps)})"


def _clean_titles(schema: Any) -> Any:
    if isinstance(schema, dict):
        return {k: _clean_titles(v) for k, v in schema.items() if not (k == "title" and isinstance(v, str))}
    if isinstance(schema, list):
        return [_clean_titles(v) for v in schema]
    return schema


def guardrails_from_spec(doc: Mapping[str, Any] | None) -> Guardrails | None:
    """The ``spec.guardrails`` section of a spec document as a ``Guardrails`` object (catalog entries by name)."""
    if not doc:
        return None
    from atliq.agents.spec.models import GuardrailsSpec
    from atliq.guardrails.catalog import create

    g = GuardrailsSpec.model_validate(doc)

    def build(refs: Sequence[Any]) -> list[Any]:
        return [create(r.name, r.config) for r in refs]

    return Guardrails(input=build(g.input), output=build(g.output), tool_input=build(g.tool_input), tool_output=build(g.tool_output))


def approvals_from_spec(doc: Mapping[str, Any] | None) -> ApprovalPolicy | None:
    """The ``spec.approvals`` section (``{policy: {...}}``) as an ``ApprovalPolicy``."""
    if not doc:
        return None
    from atliq.agents.spec.models import ApprovalsSpec

    return ApprovalPolicy.from_spec(ApprovalsSpec.model_validate(doc).policy.model_dump())


def budget_from_spec(
    doc: Mapping[str, Any] | None, ledger: BudgetLedger | None = None
) -> tuple[Budget | None, list[LedgerBudget]]:
    """The ``spec.budget`` section as ``(Budget | None, ledger windows)``. Windows need a ``ledger``."""
    if not doc:
        return None, []
    from atliq.agents.spec.models import BudgetSpec

    data = BudgetSpec.model_validate(doc).model_dump(exclude_none=True)
    windows = data.pop("windows", [])
    budget = Budget.from_spec(data) if any(k.startswith("max_") for k in data) else None
    ledgers: list[LedgerBudget] = []
    if windows:
        if ledger is None:
            raise ConfigurationError("the spec has budget windows: pass a ledger", "LEDGER_REQUIRED")
        for w in windows:
            ledgers.append(
                LedgerBudget(
                    ledger,
                    scope=w["scope"],
                    window=w["window"],
                    max_cost=w.get("max_cost"),
                    max_total_tokens=w.get("max_total_tokens"),
                    max_input_tokens=w.get("max_input_tokens"),
                    max_output_tokens=w.get("max_output_tokens"),
                    max_model_calls=w.get("max_model_calls"),
                )
            )
    return budget, ledgers


# ============================================================================================ the engine


class _WorkflowRun:
    """One driven execution of a workflow over a ``RunState``."""

    def __init__(self, wf: Workflow, state: RunState, deps: Any, handlers: list[EventHandler]) -> None:
        self.wf = wf
        agent = wf._agent
        clock: Clock = agent.effective("clock") or SystemClock()
        tracer: Tracer = agent.effective("tracer") or NullTracer()
        sink = EventSink(state.run_id, clock.now, handlers, start_seq=state.event_seq)
        run_budget = state.budget.get("run_budget")
        budget = Budget.from_spec(run_budget) if run_budget else agent.effective("budget")
        tracker = BudgetTracker(
            budget, agent.ledgers, agent.price_table, state.budget, now=clock.now, monotonic=clock.monotonic
        )
        if state.workflow is None:
            state.workflow = {"current_step": wf.start_step, "outputs": {}, "steps_run": 0, "exec": {}, "started": None,
                              "agent_state": None, "agent_step": None, "agent_system": ""}
        self.core = RunDriver(
            agent,
            state,
            deps=deps,
            sink=sink,
            tracker=tracker,
            tools=agent._all_tools(),
            model=_DeferredModel(agent),  # type: ignore[arg-type]
            tracer=tracer,
            clock=clock,
            guardrails=agent.effective("guardrails"),
            approvals=agent.effective("approvals"),
            options=DriverOptions(),
        )
        self.state = state
        self.wfs: dict[str, Any] = state.workflow
        self.clock = clock
        self.tracer = tracer
        self.sink = sink
        self.tracker = tracker
        self._nested: RunDriver | None = None
        forced = agent._override.get() or {}
        self._forced_branch: dict[str, list[str]] = {k: list(v) for k, v in (forced.get("branch_choices") or {}).items()}
        self._forced_approval: dict[str, list[str]] = {k: list(v) for k, v in (forced.get("approval_decisions") or {}).items()}

    # -- variables and templates -----------------------------------------------------------------

    def _history(self) -> list[dict[str, Any]]:
        out = []
        for m in self.state.messages[: self.state.history_len]:
            if m.role in ("user", "assistant") and m.text:
                out.append({"role": m.role, "content": m.text})
        return out

    def _vars(self) -> dict[str, Any]:
        st = self.state
        return {
            "input": st.input,
            "steps": {sid: {"output": out} for sid, out in self.wfs["outputs"].items()},
            "run": {"id": st.run_id, "agent_id": self.wf.name, "version": self.wf.version},
            "conversation": {"history": self._history()},
            "principal": principal_dict(st.principal),
            "metadata": st.metadata,
            "usage": st.usage.model_dump(),
        }

    def _render(self, value: Any, variables: dict[str, Any]) -> Any:
        if callable(value):
            return value(variables)
        try:
            return render_value(value, variables)
        except ExpressionError as exc:
            raise ConfigurationError(f"template error in step '{self.wfs['current_step']}': {exc.message}", "TEMPLATE_ERROR") from exc

    def _count(self, step_id: str) -> int:
        return int(self.wfs["exec"].get(step_id, 0))

    def _call_id(self, step: Step) -> str:
        n = self._count(step.id)
        return f"step:{step.id}" + (f"#{n}" if n else "")

    def _policy_ctx(self, payload: dict[str, Any] | None, tool: str | None, args: dict[str, Any] | None) -> PolicyContext:
        st = self.state
        v = self._vars()
        a = dict(args) if args is not None else {"payload": payload, "input": v["input"], "steps": v["steps"]}
        return PolicyContext(
            tool=tool, args=a, payload=payload, input=v["input"], steps=v["steps"], principal=st.principal,
            metadata=st.metadata, deps=self.core.deps, usage=st.usage,
        )

    # -- main loop ----------------------------------------------------------------------------------

    async def run(self) -> RunResult[Any]:
        st = self.state
        core = self.core
        with self.tracer.span(
            attr.invoke_agent_span(self.wf.name),
            {
                attr.OPERATION: "invoke_agent",
                attr.AGENT_ID: self.wf.name,
                attr.AGENT_NAME: self.wf.display_name,
                attr.AGENT_VERSION: str(self.wf.version),
                attr.RUN_ID: st.run_id,
                **({attr.CONVERSATION_ID: st.session_id} if st.session_id else {}),
            },
            traceparent=st.traceparent,
        ) as span:
            st.trace_id = span.trace_id
            st.traceparent = span.traceparent
            await self.sink.emit(
                RunStarted, agent=self.wf.name, session_id=st.session_id, resumed=bool(self.wfs["outputs"]) or bool(self.wfs.get("started"))
            )
            try:
                return await self._loop()
            except _Paused:
                return await core._paused_result()
            except _StopRun as stop:
                return await core.complete(None, note=stop.note)
            except _Replaced as rep:
                return await core.complete(rep.output)
            except BaseException as exc:
                await core.fail(exc)
                raise

    async def _loop(self) -> RunResult[Any]:
        st = self.state
        core = self.core
        wfs = self.wfs
        if not st.input_guardrails_done:
            await self._input_guardrails()
        while True:
            step_id = wfs["current_step"]
            step = self.wf.steps[step_id]
            if wfs["steps_run"] >= self.wf.max_steps:
                raise MaxStepsExceeded(f"workflow '{self.wf.name}' exceeded {self.wf.max_steps} steps")
            if self.tracker.elapsed_seconds() > self.wf.timeout_s:
                from atliq.errors import RunTimedOut

                raise RunTimedOut(f"workflow '{self.wf.name}' exceeded {self.wf.timeout_s:g}s of active time")
            if wfs.get("started") != step_id:
                await self.sink.emit(StepStarted, step_id=step_id, step_type=step.type)
                wfs["started"] = step_id
            with self.tracer.span(f"atliq.step {step_id}", {"atliq.step.id": step_id, "atliq.step.type": step.type}):
                output, nxt = await self._exec(step)
            wfs["outputs"][step_id] = output
            wfs["exec"][step_id] = self._count(step_id) + 1
            wfs["steps_run"] += 1
            wfs["started"] = None
            await self.sink.emit(StepFinished, step_id=step_id, step_type=step.type, output=to_jsonable(output), next=nxt)
            if isinstance(step, EndStep):
                return await self._finish(output)
            if nxt is None or nxt not in self.wf.steps:
                raise ConfigurationError(f"step '{step_id}' has no valid next step", "MISSING_NEXT")
            wfs["current_step"] = nxt
            await core.checkpoint()

    async def _input_guardrails(self) -> None:
        core = self.core
        st = self.state
        placed = core.guardrails.input
        if placed:
            payload, blocked, record = await core._run_placed(placed, st.input, "input")
            if blocked is not None and record is not None:
                core._on_block_terminal(blocked, record)
            if payload != st.input:
                st.input = payload
                core._set_input_payload(_text(payload))
        st.input_guardrails_done = True

    async def _finish(self, output: Any) -> RunResult[Any]:
        core = self.core
        st = self.state
        payload, blocked, record = await core._run_placed(core.guardrails.output, output, "output")
        if blocked is not None and record is not None:
            core._on_block_terminal(blocked, record)
        output = payload
        st.messages.append(Message.assistant(_text(output)))
        return await core.complete(output)

    async def _exec(self, step: Step) -> tuple[Any, str | None]:
        if isinstance(step, LlmStep):
            return await self._llm(step), self.wf.next_of(step)
        if isinstance(step, AgentStep):
            return await self._agent_step(step), self.wf.next_of(step)
        if isinstance(step, ToolStep):
            return await self._tool_step(step), self.wf.next_of(step)
        if isinstance(step, BranchStep):
            return self._branch(step)
        if isinstance(step, ApprovalStep):
            return await self._approval_step(step)
        if isinstance(step, EndStep):
            return self._render(step.output, self._vars()), None
        raise ConfigurationError(f"unsupported step {step!r}")  # pragma: no cover

    # -- branch -------------------------------------------------------------------------------------

    def _branch(self, step: BranchStep) -> tuple[Any, str | None]:
        forced = self._forced_branch.get(step.id)
        if forced:  # testing aid: follow a recorded path instead of evaluating conditions
            chosen = forced.pop(0)
            return {"chosen": chosen}, chosen
        v = self._vars()
        for when, nxt in step.cases:
            try:
                ok = bool(when(v)) if callable(when) else evaluate_condition(when if isinstance(when, str) else str(when), v)
            except ExpressionError as exc:
                raise ConfigurationError(f"branch '{step.id}': {exc.message}", "TEMPLATE_ERROR") from exc
            if ok:
                return {"chosen": nxt}, nxt
        if step.default is None:
            raise ConfigurationError(f"branch '{step.id}' matched no case and has no default", "NO_DEFAULT")
        return {"chosen": step.default}, step.default

    # -- llm ------------------------------------------------------------------------------------------

    def _system_text(self, step_system: Any, variables: dict[str, Any]) -> str:
        raw = step_system if step_system is not None else self.wf.instructions
        return _text(self._render(raw, variables)) if raw else ""

    async def _llm(self, step: LlmStep) -> Any:
        st = self.state
        v = self._vars()
        prompt = _text(self._render(step.prompt, v))
        system = self._system_text(step.system, v)
        messages: list[Message] = []
        if system:
            messages.append(Message.system(system))
        if step.history:
            messages.extend(m for m in st.messages[: st.history_len] if m.role in ("user", "assistant") and m.text)
        messages.append(Message.user(prompt))
        model = self.wf.model_for(step.model)
        settings = ModelSettings(temperature=step.temperature, max_tokens=step.max_tokens)
        fmt = step.output
        if fmt is not None and fmt.format == "json" and getattr(model, "supports_native_output", True):
            # ask for the schema natively where the model can honour it; the reply is still parsed and validated
            # below (one retry), so a model that ignores the request fails the same way
            settings = settings.model_copy(update={"output_schema": fmt.schema or {"type": "object"}, "output_name": "result"})
        text = await self._call_model(model, messages, settings)
        return await self._shape(step.output, text, messages, model, settings)

    async def _call_model(self, model: Model, messages: list[Message], settings: ModelSettings) -> str:
        core = self.core
        st = self.state
        st.iteration += 1
        response = await core._invoke_model(model, messages, [], settings, label="step", stream=False)
        verdict = self.tracker.check(core._total_usage(), st.iteration, before="after")
        deferred = await core._handle_verdict(verdict, defer=True)
        if deferred is not None:
            kind, payload = deferred
            if kind == "stop":
                raise _StopRun(str(payload))
            await core._request_budget_approval(payload)
            raise _Paused
        return response.text or ""

    async def _shape(self, fmt: OutputFormat | None, text: str, messages: list[Message], model: Model, settings: ModelSettings) -> Any:
        if fmt is None or fmt.format == "text":
            return {"text": text}
        try:
            return self._parse_json(text, fmt)
        except ValueError as exc:
            retry_messages = [
                *messages,
                Message.assistant(text),
                Message.user(f"Your reply was not valid: {exc}. Reply again with valid JSON only."),
            ]
            text2 = await self._call_model(model, retry_messages, settings)
            try:
                return self._parse_json(text2, fmt)
            except ValueError as exc2:
                raise InvalidModelOutput(f"the model did not return valid JSON after one retry: {exc2}") from exc2

    @staticmethod
    def _parse_json(text: str, fmt: OutputFormat) -> Any:
        try:
            value = json.loads(strip_code_fence(text))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON ({exc.msg})") from exc
        if fmt.schema is not None:
            problems = sorted(jsonschema.Draft202012Validator(fmt.schema).iter_errors(value), key=lambda e: list(e.path))
            if problems:
                raise ValueError("; ".join((".".join(str(p) for p in e.path) or "<root>") + ": " + e.message for e in problems))
        return value

    # -- agent step --------------------------------------------------------------------------------------

    def _link(self, sub: RunState) -> None:
        """The nested state shares counters, records and approvals with the workflow state."""
        st = self.state
        sub.usage = st.usage
        sub.guardrails = st.guardrails
        sub.retrieved = st.retrieved
        sub.approvals = st.approvals
        sub.budget = st.budget
        sub.metadata = st.metadata
        sub.principal = st.principal

    def _persist_nested(self, sub: RunState) -> Callable[[], Any]:
        async def persist() -> None:
            self.wfs["agent_state"] = sub.model_dump(mode="json", exclude=_SHARED_FIELDS)
            st = self.state
            st.event_seq = self.sink.seq
            self.tracker.checkpoint_time()
            st.budget = self.tracker.c
            st.updated_at = self.clock.now()
            ckpt = self.wf._agent.effective("checkpointer")
            if ckpt is not None:
                await ckpt.save(st)

        return persist

    def _make_nested(self, step: AgentStep, sub: RunState, system: str) -> RunDriver:
        agent = self.wf._agent
        all_tools = self.core.tools
        if step.tools is None:
            tools = dict(all_tools)
        else:
            missing = [t for t in step.tools if t not in all_tools]
            if missing:
                raise ConfigurationError(f"agent step '{step.id}' uses unknown tools: {', '.join(missing)}", "UNKNOWN_TOOL")
            tools = {t: all_tools[t] for t in step.tools}
        return RunDriver(
            agent,
            sub,
            deps=self.core.deps,
            sink=self.sink,
            tracker=self.tracker,
            tools=tools,
            model=self.wf.model_for(step.model),
            tracer=self.tracer,
            clock=self.clock,
            guardrails=self.core.guardrails,
            approvals=self.core.approvals,
            persist=self._persist_nested(sub),
            options=DriverOptions(
                nested=True,
                name=f"{self.wf.name}.{step.id}",
                instructions=system,
                max_iterations=step.max_iterations,
                step_prefix=f"{step.id}/",
            ),
        )

    def _current_agent_step(self) -> AgentStep | None:
        key = self.wfs.get("agent_step")
        if not key:
            return None
        step = self.wf.steps.get(str(key).split("#")[0])
        return step if isinstance(step, AgentStep) else None

    async def _agent_step(self, step: AgentStep) -> Any:
        st = self.state
        wfs = self.wfs
        key = f"{step.id}#{self._count(step.id)}"
        if wfs.get("agent_state") is not None and wfs.get("agent_step") == key:
            sub = RunState.model_validate({**wfs["agent_state"], "usage": {}, "metadata": {}})
            sub.status = "running"
            system = str(wfs.get("agent_system", ""))
        else:
            v = self._vars()
            prompt = _text(self._render(step.prompt, v))
            system = self._system_text(step.system, v)
            messages: list[Message] = []
            if step.history:
                messages.extend(m for m in st.messages[: st.history_len] if m.role in ("user", "assistant") and m.text)
            messages.append(Message.user(prompt))
            sub = RunState(run_id=st.run_id, agent_name=f"{self.wf.name}.{step.id}", messages=messages)
            wfs["agent_step"] = key
            wfs["agent_system"] = system
        self._link(sub)
        nested = self._make_nested(step, sub, system)
        self._nested = nested
        result = await nested.run()
        if result.status == "awaiting_approval":
            await self._persist_nested(sub)()
            raise _Paused
        text = sub.output if isinstance(sub.output, str) else _text(sub.output)
        calls = self._tool_calls_of(sub)
        wfs["agent_state"] = None
        wfs["agent_step"] = None
        if step.output is None or step.output.format == "text":
            return {"text": text, "tool_calls": calls}
        shaped = await self._shape(step.output, text, sub.messages, self.wf.model_for(step.model), ModelSettings())
        if isinstance(shaped, dict) and "tool_calls" not in shaped:
            return {**shaped, "tool_calls": calls}
        return shaped

    @staticmethod
    def _tool_calls_of(sub: RunState) -> list[dict[str, Any]]:
        results = {m.tool_call_id: m for m in sub.messages if m.role == "tool"}
        out: list[dict[str, Any]] = []
        for m in sub.messages:
            for tc in m.tool_calls:
                r = results.get(tc.id)
                out.append(
                    {"name": tc.name, "arguments": tc.arguments, "result": r.text if r else None, "is_error": bool(r and r.is_error)}
                )
        return out

    # -- tool step ----------------------------------------------------------------------------------------

    def _evaluate_tool_step(self, step: ToolStep, tool: Tool, args: dict[str, Any]) -> Evaluation:
        pctx = self._policy_ctx(None, tool.name, args)
        tool_policy = self.core._policy_for(tool)
        if tool_policy is not None:
            ev = tool_policy.evaluate(pctx)
            if not isinstance(ev.outcome, Allow):
                return ev
        if step.approval is not None:
            return step.approval.evaluate(pctx)
        return Evaluation(Allow())

    async def _tool_step(self, step: ToolStep) -> Any:
        core = self.core
        st = self.state
        wf = self.wf
        tool = core.tools.get(step.tool)
        if tool is None:
            raise ConfigurationError(f"step '{step.id}' uses unknown tool '{step.tool}'", "UNKNOWN_TOOL")
        call_id = self._call_id(step)
        rec = st.tool_results.get(call_id)
        if rec is None:
            v = self._vars()
            args = self._render(step.args, v)
            if not isinstance(args, dict):
                raise ConfigurationError(f"step '{step.id}': args must render to a mapping, got {type(args).__name__}", "TEMPLATE_ERROR")
            run_tool = copy.copy(tool)
            if step.timeout_s is not None:
                run_tool.timeout_s = step.timeout_s
            if step.retry is not None:
                run_tool.retry = step.retry
            try:
                args = run_tool.validate_arguments(args)
            except ToolArgumentError as exc:
                rec = ToolResultRecord(content=f"Error: {exc.message}", is_error=True, validation_error=True)
                st.tool_results[call_id] = rec
            call = PendingCall(call_id=call_id, name=tool.name, arguments=dict(args), step_id=step.id)
            if rec is None:
                await core._tool_input_guardrails(call, run_tool)
                if call.status == "done":
                    rec = st.tool_results[call_id]
            if rec is None:
                rec = await self._tool_gate(step, run_tool, call)
            if rec is None:
                await core._execute(call, run_tool)
                rec = st.tool_results[call_id]
        if rec.is_error:
            if step.on_error == "continue":
                return {"error": rec.content.removeprefix("Error: ")}
            raise ToolError(rec.content.removeprefix("Error: "))
        if rec.structured:
            try:
                return json.loads(rec.content)
            except json.JSONDecodeError:
                return rec.content
        _ = wf
        return rec.content

    async def _tool_gate(self, step: ToolStep, tool: Tool, call: PendingCall) -> ToolResultRecord | None:
        """Approval for a tool step. Returns a result record when the call must not run, ``None`` to run it,
        and raises ``_Paused`` when waiting for approvers."""
        st = self.state
        aid = approval_id_for(st.run_id, call.call_id)
        req = st.approval_for(aid)
        now = self.clock.now()
        if req is None:
            ev = self._evaluate_tool_step(step, tool, call.arguments)
            outcome = ev.outcome
            if isinstance(outcome, Allow):
                return None
            if isinstance(outcome, Deny):
                rec = ToolResultRecord(content=f"Error: denied by policy: {outcome.reason}", is_error=True)
                st.tool_results[call.call_id] = rec
                return rec
            assert isinstance(outcome, Approvers)
            req = ApprovalRequest(
                approval_id=aid, run_id=st.run_id, kind="tool", call_id=call.call_id, tool=tool.name,
                arguments=dict(call.arguments), original_arguments=dict(call.arguments),
                requested_by=st.principal.id if st.principal else None, created_at=now, rule_index=ev.rule_index,
            )
            req.apply_requirement(outcome.requirement(ev.editable or None), now=now, keep_expiry=False)
            st.approvals.append(req)
            with self.tracer.span(attr.approval_span(tool.name), {attr.APPROVAL_ID: aid, attr.APPROVAL_REQUIRED: True}):
                pass
            await self.sink.emit(
                ApprovalRequested, approval_id=aid, tool=tool.name, call_id=call.call_id, arguments=req.arguments,
                required_roles=req.required_roles, count=req.count, expires_at=req.expires_at,
            )
            raise _Paused
        if req.status == "pending" and req.expires_at is not None and now >= req.expires_at:
            req.status = "expired"
            await self.sink.emit(ApprovalDecided, approval_id=aid, status="expired", approvers=req.approvers())
        if req.status == "pending":
            raise _Paused
        if req.status == "approved":
            call.arguments = dict(req.arguments)
            return None
        comment = req.last_comment() or ("approval expired" if req.status == "expired" else req.reason or "no comment given")
        rec = ToolResultRecord(content=f"Error: rejected: {comment}", is_error=True)
        st.tool_results[call.call_id] = rec
        if req.on_reject == "fail":
            raise ApprovalRejected(f"approval for '{tool.name}' was {req.status}: {comment}", approval_id=aid, tool=tool.name)
        return rec

    # -- approval step ---------------------------------------------------------------------------------------

    def _evaluate_step(self, step: ApprovalStep, payload: dict[str, Any]) -> Evaluation:
        if step.policy is None:
            return Evaluation(Approvers(), None, tuple(step.editable or ()))
        ev = step.policy.evaluate(self._policy_ctx(payload, None, None))
        if isinstance(ev.outcome, Approvers) and not ev.editable and step.editable:
            return Evaluation(ev.outcome, ev.rule_index, tuple(step.editable))
        return ev

    async def _approval_step(self, step: ApprovalStep) -> tuple[Any, str | None]:
        st = self.state
        call_id = self._call_id(step)
        aid = approval_id_for(st.run_id, call_id)
        req = st.approval_for(aid)
        now = self.clock.now()
        v = self._vars()
        forced = self._forced_approval.get(step.id)
        if req is None and forced:  # testing aid: decide without a human
            payload_raw = self._render(step.payload, v) if step.payload is not None else {}
            payload = payload_raw if isinstance(payload_raw, dict) else {"value": payload_raw}
            decision = forced.pop(0)
            out = {"decision": decision, "payload": payload, "approvers": ["test"], "comment": None}
            if decision == "approve":
                return out, self.wf.next_of(step)
            if step.on_reject:
                return out, step.on_reject
            raise ApprovalRejected(f"approval step '{step.id}' was rejected (forced)", approval_id=aid)
        if req is None:
            payload_raw = self._render(step.payload, v) if step.payload is not None else {}
            payload = payload_raw if isinstance(payload_raw, dict) else {"value": payload_raw}
            ev = self._evaluate_step(step, payload)
            outcome = ev.outcome
            if isinstance(outcome, Allow):
                return {"decision": "allow", "payload": payload, "approvers": [], "comment": None}, self.wf.next_of(step)
            if isinstance(outcome, Deny):
                out = {"decision": "deny", "payload": payload, "approvers": [], "comment": outcome.reason}
                if step.on_reject:
                    return out, step.on_reject
                raise ApprovalRejected(f"approval step '{step.id}' denied by policy: {outcome.reason}", approval_id=aid)
            assert isinstance(outcome, Approvers)
            title = _text(self._render(step.title, v))
            summary = _text(self._render(step.summary, v)) if step.summary else ""
            req = ApprovalRequest(
                approval_id=aid, run_id=st.run_id, kind="step", call_id=call_id, title=title, summary=summary,
                payload=payload, requested_by=st.principal.id if st.principal else None, created_at=now,
                rule_index=ev.rule_index,
            )
            req.apply_requirement(outcome.requirement(ev.editable or None), now=now, keep_expiry=False)
            if req.expires_at is None and step.timeout_s:
                from datetime import timedelta

                req.expires_at = now + timedelta(seconds=step.timeout_s)
            req.on_reject = step.on_reject if outcome.on_reject == "error" else outcome.on_reject
            st.approvals.append(req)
            with self.tracer.span(attr.approval_span(step.id), {attr.APPROVAL_ID: aid, attr.APPROVAL_REQUIRED: True}):
                pass
            await self.sink.emit(
                ApprovalRequested, approval_id=aid, call_id=call_id, arguments=payload, required_roles=req.required_roles,
                count=req.count, expires_at=req.expires_at, kind="step", title=title,
            )
            raise _Paused
        if req.status == "pending" and req.expires_at is not None and now >= req.expires_at:
            req.status = "expired"
            await self.sink.emit(ApprovalDecided, approval_id=aid, status="expired", approvers=req.approvers())
        if req.status == "pending":
            raise _Paused
        payload = req.payload or {}
        out = {"decision": "approve" if req.status == "approved" else ("expired" if req.status == "expired" else "reject"),
               "payload": payload, "approvers": req.approvers(), "comment": req.last_comment()}
        if req.status == "approved":
            return out, self.wf.next_of(step)
        if step.on_reject:
            return out, step.on_reject
        raise ApprovalRejected(
            f"approval '{step.title if isinstance(step.title, str) else step.id}' was {req.status}", approval_id=aid
        )

    # -- decisions ---------------------------------------------------------------------------------------------

    def _reevaluate_step(self, step: ApprovalStep, payload: dict[str, Any]) -> tuple[str, Any, str | None, int | None]:
        ev = self._evaluate_step(step, payload)
        return _outcome_tuple(ev)

    def _reevaluate_tool(self, step: ToolStep, tool: Tool, args: dict[str, Any]) -> tuple[str, Any, str | None, int | None]:
        return _outcome_tuple(self._evaluate_tool_step(step, tool, args))

    async def apply_decisions(self, decisions: Sequence[ApprovalDecision]) -> None:
        st = self.state
        now = self.clock.now()
        own: list[ApprovalDecision] = []
        budget: list[ApprovalDecision] = []
        nested: list[ApprovalDecision] = []
        for d in decisions:
            req = st.approval_for(d.approval_id)
            if req is None:
                raise UnknownApproval(f"no approval {d.approval_id} in run {st.run_id}")
            if req.kind == "budget":
                budget.append(d)
            elif req.kind == "step" or req.call_id.startswith("step:"):
                own.append(d)
            else:
                nested.append(d)
        if budget:
            await self.core.apply_decisions(budget)
        decided: set[str] = set()
        for d in own:
            req = st.approval_for(d.approval_id)
            assert req is not None
            if req.status != "pending" and req.approval_id in decided:
                continue
            await self._apply_own(req, d, now)
            decided.add(req.approval_id)
        if nested:
            step = self._current_agent_step()
            if step is None or self.wfs.get("agent_state") is None:
                raise UnknownApproval("these approvals do not belong to a step that is waiting")
            sub = RunState.model_validate({**self.wfs["agent_state"], "usage": {}, "metadata": {}})
            self._link(sub)
            nested_driver = self._make_nested(step, sub, str(self.wfs.get("agent_system", "")))
            await nested_driver.apply_decisions(nested)
            await self._persist_nested(sub)()
        for req in st.approvals:
            waiting = req.kind in ("tool", "step") and req.status == "pending" and req.call_id.startswith("step:")
            if waiting and req.expires_at is not None and now >= req.expires_at:
                req.status = "expired"
                await self.sink.emit(ApprovalDecided, approval_id=req.approval_id, status="expired", approvers=req.approvers())

    async def _apply_own(self, req: ApprovalRequest, d: ApprovalDecision, now: Any) -> None:
        step_id = req.call_id.split(":", 1)[1].split("#")[0]
        step = self.wf.steps[step_id]
        validate_edit: Callable[[dict[str, Any]], dict[str, Any]] | None
        reevaluate: Callable[[dict[str, Any]], Any]
        if req.kind == "step" and isinstance(step, ApprovalStep):
            astep = step

            def validate_edit(p: dict[str, Any]) -> dict[str, Any]:
                return p

            def reevaluate(p: dict[str, Any]) -> Any:
                return self._reevaluate_step(astep, p)

        elif isinstance(step, ToolStep):
            tstep = step
            tool = self.core.tools[req.tool or tstep.tool]

            def validate_edit(a: dict[str, Any]) -> dict[str, Any]:
                try:
                    return tool.validate_arguments(a)
                except ToolArgumentError as exc:
                    raise InvalidApprovalEdit(exc.message) from exc

            def reevaluate(a: dict[str, Any]) -> Any:
                return self._reevaluate_tool(tstep, tool, a)

        else:  # pragma: no cover - defensive
            raise UnknownApproval(f"approval {req.approval_id} does not belong to a waiting step")
        before = req.status
        apply_decision(req, d, now=now, validate_edit=validate_edit, reevaluate=reevaluate)
        if req.status != before:
            await self.sink.emit(
                ApprovalDecided, approval_id=req.approval_id, status=req.status, approvers=req.approvers(), comment=req.last_comment()
            )
            with self.tracer.span(
                attr.approval_span(req.tool or step_id),
                {attr.APPROVAL_ID: req.approval_id, attr.APPROVAL_DECISION: d.decision, attr.APPROVAL_REQUIRED: True},
            ):
                pass


def _outcome_tuple(ev: Evaluation) -> tuple[str, Any, str | None, int | None]:
    o = ev.outcome
    if isinstance(o, Allow):
        return ("allow", None, None, ev.rule_index)
    if isinstance(o, Deny):
        return ("deny", None, o.reason, ev.rule_index)
    return ("approvers", ev.requirement, None, ev.rule_index)


_ = (Iterator, contextmanager, GuardrailTripped, RunTimedOut, LlmStep)
