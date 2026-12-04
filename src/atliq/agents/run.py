"""The run loop as a driver over a :class:`RunState`.

``RunDriver`` is used by ``Agent`` and, for ``agent`` steps, by the workflow engine. All progress lives in
the state, so a driver can be rebuilt from a checkpoint in another process and continue.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from atliq.agents.approvals.policy import Allow, ApprovalPolicy, Approvers, Deny, Evaluation
from atliq.agents.approvals.predicates import PolicyContext
from atliq.agents.approvals.request import (
    ApprovalDecision,
    ApprovalRequest,
    apply_decision,
    approval_id_for,
)
from atliq.agents.budgets import BudgetTracker, BudgetVerdict, estimate_prompt_tokens
from atliq.agents.context import RunContext
from atliq.agents.events import (
    ApprovalDecided,
    ApprovalRequested,
    BudgetWarning,
    EventSink,
    GuardrailChecked,
    ModelRequested,
    RunFinished,
    RunStarted,
    TextDelta,
    ToolCalled,
    ToolResult,
)
from atliq.agents.idempotency import derive_idempotency_key
from atliq.agents.models.base import (
    Message,
    Model,
    ModelResponse,
    ModelSettings,
    ToolCall,
    ToolSpec,
    Usage,
)
from atliq.agents.result import RunResult
from atliq.agents.retry import call_with_retry
from atliq.agents.state import PendingCall, RunState, ToolResultRecord
from atliq.agents.tools import Tool, ToolArgumentError, serialize_result, to_jsonable
from atliq.clock import Clock
from atliq.errors import (
    ApprovalRejected,
    AtliqError,
    BudgetExceeded,
    ConnectionFailed,
    GuardrailTripped,
    InvalidApprovalEdit,
    MaxIterationsExceeded,
    ModelError,
    ModelRetry,
    OutputValidationError,
    Timeout,
    ToolError,
    UnknownApproval,
)
from atliq.guardrails.base import GuardrailRecord, Guardrails, _Placed, run_guardrails
from atliq.guardrails.context import GuardrailContext
from atliq.tracing import Tracer
from atliq.tracing import attributes as attr

if TYPE_CHECKING:
    from atliq.agents.agent import Agent

__all__ = ["FINAL_TOOL", "RunDriver", "strip_code_fence"]

FINAL_TOOL = "final_result"


class _StopRun(Exception):
    """Internal: a budget with ``on_exceed="stop"`` ended the run."""

    def __init__(self, note: str) -> None:
        super().__init__(note)
        self.note = note


class _Paused(Exception):
    """Internal: the run must pause for approval."""


class _Replaced(Exception):
    """Internal: a guardrail with ``on_block="replace"`` supplied the output."""

    def __init__(self, output: Any, record: GuardrailRecord) -> None:
        super().__init__("replaced")
        self.output = output
        self.record = record


_FENCE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.S)


def strip_code_fence(text: str) -> str:
    m = _FENCE.match(text)
    return m.group(1) if m else text


@dataclass
class DriverOptions:
    """Per-driver switches (the nested driver of a workflow ``agent`` step differs from a top level one)."""

    nested: bool = False
    step_prefix: str = ""
    #: Overrides used by workflow ``agent`` steps (otherwise the agent's own values apply).
    name: str | None = None
    instructions: str | None = None
    max_iterations: int | None = None
    output_retries: int | None = None


class RunDriver:
    def __init__(
        self,
        agent: Agent[Any, Any],
        state: RunState,
        *,
        deps: Any,
        sink: EventSink,
        tracker: BudgetTracker,
        tools: dict[str, Tool],
        model: Model,
        tracer: Tracer,
        clock: Clock,
        guardrails: Guardrails | None,
        approvals: ApprovalPolicy | None,
        persist: Callable[[], Awaitable[None]] | None = None,
        options: DriverOptions | None = None,
        usage_base: Usage | None = None,
    ) -> None:
        self.agent = agent
        self.state = state
        self.deps = deps
        self.sink = sink
        self.tracker = tracker
        self.tools = tools
        self.model = model
        self.tracer = tracer
        self.clock = clock
        self.guardrails = guardrails or Guardrails()
        self.approvals = approvals
        self._persist = persist
        self.opts = options or DriverOptions()
        self.usage_base = usage_base or Usage()
        self._lock = asyncio.Lock()
        self._native = getattr(model, "supports_native_output", True)
        self.name = self.opts.name or agent.name

    # ------------------------------------------------------------------------------ helpers

    @property
    def output_type(self) -> Any:
        return self.agent.output_type

    @property
    def structured(self) -> bool:
        t = self.output_type
        return isinstance(t, type) and issubclass(t, BaseModel)

    def _total_usage(self) -> Usage:
        return self.usage_base + self.state.usage

    def _base_ctx(self, step_id: str = "", call_id: str = "", attempt: int = 1) -> RunContext[Any]:
        st = self.state
        return RunContext(
            deps=self.deps,
            run_id=st.run_id,
            step_id=step_id,
            call_id=call_id,
            idempotency_key=derive_idempotency_key(st.run_id, step_id, call_id) if call_id else "",
            session_id=st.session_id,
            usage=st.usage,
            metadata=st.metadata,
            principal=st.principal,
            attempt=attempt,
            agent_name=self.name,
            traceparent=self.tracer.current_traceparent() or st.traceparent,
        )

    async def checkpoint(self) -> None:
        st = self.state
        self.tracker.checkpoint_time()
        st.budget = self.tracker.c
        st.cost = self.tracker.cost if self.tracker.priced else None
        st.updated_at = self.clock.now()
        st.event_seq = self.sink.seq
        async with self._lock:
            if self._persist is not None:
                await self._persist()
            elif self.agent.effective("checkpointer") is not None:
                await self.agent.effective("checkpointer").save(st)

    @property
    def max_iterations(self) -> int:
        if self.opts.max_iterations is not None:
            return self.opts.max_iterations
        return int(self.agent.effective("max_iterations"))

    @property
    def output_retries(self) -> int:
        if self.opts.output_retries is not None:
            return self.opts.output_retries
        return int(self.agent.effective("output_retries"))

    def _instructions(self) -> str:
        if self.opts.instructions is not None:
            return self.opts.instructions
        ins = self.agent.effective("instructions")
        text = ins(self._base_ctx()) if callable(ins) else ins
        return str(text or "")

    # ------------------------------------------------------------------------------ guardrails

    def _gctx(self, placement: Any, tool: str | None = None) -> GuardrailContext:
        return GuardrailContext(
            run=self._base_ctx(),
            placement=placement,
            tool=tool,
            messages=self.state.messages,
            retrieved=self.state.retrieved,
            default_model=self.model,
            _caller=self._guardrail_model_call,
        )

    async def _guardrail_model_call(
        self, model: Model, messages: list[Message], settings: ModelSettings | None
    ) -> ModelResponse:
        response = await self._invoke_model(model, messages, [], settings or ModelSettings(), label="guardrail")
        return response

    async def _run_placed(
        self, placed: Sequence[_Placed], payload: Any, placement: Any, tool: str | None = None
    ) -> tuple[Any, _Placed | None, GuardrailRecord | None]:
        """Run guardrails; returns ``(payload, blocking_placed, blocking_record)``."""

        async def on_checked(rec: GuardrailRecord) -> None:
            self.state.guardrails.append(rec)
            await self.sink.emit(
                GuardrailChecked,
                guardrail=rec.guardrail,
                placement=rec.placement,
                action=rec.action,
                tripwire=rec.tripwire,
                reason=rec.reason,
                tool=rec.tool,
            )

        result = await run_guardrails(
            placed,
            payload,
            self._gctx(placement, tool),
            tool=tool,
            on_checked=on_checked,
            span_factory=lambda name, a: self.tracer.span(name, a),
        )
        if result.blocked is not None:
            return result.payload, result.blocked.placed, result.records[-1]
        return result.payload, None, None

    # ------------------------------------------------------------------------------ main entry

    async def run(self) -> RunResult[Any]:
        st = self.state
        parent_tp = st.traceparent
        with self.tracer.span(
            attr.invoke_agent_span(self.name),
            {attr.OPERATION: "invoke_agent", attr.AGENT_ID: self.name, attr.AGENT_NAME: self.name, attr.RUN_ID: st.run_id,
             **({attr.AGENT_VERSION: str(version)} if (version := getattr(self.agent, "version", None)) is not None else {}),
             **({attr.CONVERSATION_ID: st.session_id} if st.session_id else {})},
            traceparent=parent_tp,
        ) as span:
            st.trace_id = span.trace_id
            st.traceparent = span.traceparent
            if not self.opts.nested:
                await self.sink.emit(RunStarted, agent=self.name, session_id=st.session_id, resumed=st.iteration > 0 or bool(st.tool_results))
            try:
                result = await self._loop()
            except _Paused:
                return await self._paused_result()
            except _StopRun as stop:
                return await self.complete(None if self.structured else self._last_text(), note=stop.note)
            except _Replaced as rep:
                return await self.complete(rep.output)
            except BaseException as exc:
                await self.fail(exc)
                raise
            return result

    async def fail(self, exc: BaseException) -> None:
        st = self.state
        st.status = "failed"
        st.error = f"{type(exc).__name__}: {exc}"
        st.error_code = getattr(exc, "code", None) if isinstance(exc, AtliqError) else None
        if isinstance(exc, asyncio.CancelledError):
            return
        with contextlib.suppress(Exception):
            await self.checkpoint()
        if not self.opts.nested:
            with contextlib.suppress(Exception):
                await self.sink.emit(
                    RunFinished, status="failed", usage=st.usage, error=str(exc), error_code=st.error_code
                )

    def _last_text(self) -> str:
        for m in reversed(self.state.messages):
            if m.role == "assistant" and m.text:
                return m.text
        return ""

    # ------------------------------------------------------------------------------ the loop

    async def _loop(self) -> RunResult[Any]:
        st = self.state
        parallel_task: asyncio.Task[Any] | None = None
        if not st.input_guardrails_done:
            parallel_task = await self._start_input_guardrails()
        try:
            while True:
                if st.pending_calls is None:
                    verdict = self.tracker.check(self._total_usage(), st.iteration, before="model")
                    await self._handle_verdict(verdict)
                    if st.iteration >= self.max_iterations:
                        raise MaxIterationsExceeded(
                            f"agent '{self.name}' did not finish within {self.max_iterations} model turns"
                        )
                    st.iteration += 1
                    response = await self._model_turn_with_guard(parallel_task)
                    parallel_task = None
                    after = self.tracker.check(self._total_usage(), st.iteration, before="after")
                    deferred = await self._handle_verdict(after, defer=True)
                    if deferred is not None and deferred[0] == "stop":
                        st.note = str(deferred[1])  # kept if this response turns out to be the final answer
                    done = await self._after_model(response)
                    if done is not None:
                        return done
                    await self.checkpoint()
                    if deferred is not None:
                        kind, payload = deferred
                        if kind == "stop":
                            raise _StopRun(str(payload))
                        await self._request_budget_approval(payload)
                        raise _Paused
                if st.pending_calls is not None:
                    paused = await self._process_calls()
                    if paused:
                        raise _Paused
        finally:
            if parallel_task is not None and not parallel_task.done():
                parallel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await parallel_task

    # -- input guardrails -----------------------------------------------------------------------

    def _input_payload(self) -> Any:
        for m in reversed(self.state.messages):
            if m.role == "user":
                return m.content
        return ""

    def _set_input_payload(self, payload: Any) -> None:
        for m in reversed(self.state.messages):
            if m.role == "user":
                m.content = payload
                return

    async def _start_input_guardrails(self) -> asyncio.Task[Any] | None:
        st = self.state
        blocking = [g for g in self.guardrails.input if g.mode == "blocking"]
        parallel = [g for g in self.guardrails.input if g.mode == "parallel"]
        if blocking:
            payload, blocked, record = await self._run_placed(blocking, self._input_payload(), "input")
            if blocked is not None and record is not None:
                self._on_block_terminal(blocked, record)
            self._set_input_payload(payload)
        st.input_guardrails_done = True
        if not parallel:
            return None
        return asyncio.ensure_future(self._run_parallel_input(parallel))

    async def _run_parallel_input(self, parallel: list[Any]) -> None:
        _, blocked, record = await self._run_placed(parallel, self._input_payload(), "input")
        if blocked is not None and record is not None:
            self._on_block_terminal(blocked, record)

    def _on_block_terminal(self, placed: _Placed, record: GuardrailRecord) -> None:
        """Input and output guardrails: replace the output or raise."""
        if placed.on_block == "replace" and self._replacement_ok():
            raise _Replaced(placed.replacement, record)
        raise GuardrailTripped(placed.name, _result_of(record))

    def _replacement_ok(self) -> bool:
        return not self.structured

    async def _model_turn_with_guard(self, parallel_task: asyncio.Task[Any] | None) -> ModelResponse:
        if parallel_task is None:
            return await self._model_turn()
        model_task = asyncio.ensure_future(self._model_turn())
        try:
            await asyncio.wait({parallel_task, model_task}, return_when=asyncio.FIRST_COMPLETED)
            if parallel_task.done():
                exc = parallel_task.exception()
                if exc is not None:
                    model_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await model_task
                    raise exc
            response = await model_task
            await parallel_task  # a late trip discards the model response
            return response
        finally:
            if not model_task.done():
                model_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await model_task

    # -- model turn -------------------------------------------------------------------------------

    def _tool_specs(self) -> list[ToolSpec]:
        specs = [t.spec() for t in self.tools.values()]
        if self.structured and not self._native:
            schema = _clean_schema(self.output_type.model_json_schema())
            specs.append(
                ToolSpec(
                    name=FINAL_TOOL,
                    description="Call this with the final answer once you are done. The arguments are the answer.",
                    parameters=schema,
                )
            )
        return specs

    def _settings(self) -> ModelSettings:
        base: ModelSettings = self.agent.effective("model_settings") or ModelSettings()
        update: dict[str, Any] = {}
        if self.structured and self._native:
            update["output_schema"] = _clean_schema(self.output_type.model_json_schema())
            update["output_name"] = FINAL_TOOL
        elif self.structured and not self._native:
            update["tool_choice"] = "required" if not self.tools else None
        return base.model_copy(update=update)

    async def _model_turn(self) -> ModelResponse:
        st = self.state
        messages = self._request_messages()
        await self.sink.emit(ModelRequested, model=self.model.name, iteration=st.iteration, message_count=len(messages))
        return await self._invoke_model(
            self.model, messages, self._tool_specs(), self._settings(), label="turn", stream=self.sink.streaming
        )

    def _request_messages(self) -> list[Message]:
        out: list[Message] = []
        instructions = self._instructions()
        if instructions:
            out.append(Message.system(instructions))
        out.extend(self.state.messages)
        return out

    async def _invoke_model(
        self,
        model: Model,
        messages: list[Message],
        tools: list[ToolSpec],
        settings: ModelSettings,
        *,
        label: str,
        stream: bool = False,
    ) -> ModelResponse:
        """One model call with ledger reservation, tracing, usage and cost recording."""
        st = self.state
        ctx = self._base_ctx(step_id=f"{self.opts.step_prefix}turn-{st.iteration}")
        held = await self.tracker.reserve(ctx, model.name, estimate_prompt_tokens(messages), settings.max_tokens)
        with self.tracer.span(
            attr.chat_span(model.name), {attr.OPERATION: "chat", attr.REQUEST_MODEL: model.name, attr.RUN_ID: st.run_id}
        ) as span:
            try:
                if stream:
                    response = await self._stream_model(model, messages, tools, settings)
                else:
                    response = await model.request(messages, tools, settings)
            except BaseException as exc:
                await self.tracker.release(held)
                if isinstance(exc, (Timeout, ConnectionFailed)) or (
                    isinstance(exc, Exception) and not isinstance(exc, AtliqError)
                ):
                    status = getattr(exc, "status", None)
                    transient = (
                        isinstance(exc, (Timeout, ConnectionFailed, TimeoutError, ConnectionError, asyncio.TimeoutError))
                        or "Timeout" in type(exc).__name__
                    )
                    raise ModelError(
                        f"{type(exc).__name__}: {exc}",
                        status=status if isinstance(status, int) else None,
                        retryable=transient,
                    ) from exc
                raise
            span.set_attribute(attr.USAGE_INPUT_TOKENS, response.usage.input_tokens)
            span.set_attribute(attr.USAGE_OUTPUT_TOKENS, response.usage.output_tokens)
            span.set_attribute(attr.RESPONSE_MODEL, response.model or model.name)
            if self.tracer.capture_content:
                span.set_attribute(attr.INPUT_MESSAGES, json.dumps([m.model_dump(mode="json") for m in messages], default=str))
                span.set_attribute(attr.OUTPUT_MESSAGES, response.model_dump_json(include={"text", "tool_calls"}))
        usage = response.usage.model_copy(update={"model_calls": max(response.usage.model_calls, 1)})
        usage.tool_calls = 0
        st.usage.add(usage)
        self.tracker.record_model(response.model or model.name, usage)
        await self.tracker.reconcile(held, response.model or model.name, usage)
        return response

    async def _stream_model(
        self, model: Model, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse:
        text_parts: list[str] = []
        calls: dict[int, dict[str, Any]] = {}
        usage = Usage()
        finish: str | None = None
        async for delta in model.stream(messages, tools, settings):
            if delta.text:
                text_parts.append(delta.text)
                await self.sink.emit(TextDelta, text=delta.text)
            if delta.tool_call_index is not None:
                slot = calls.setdefault(delta.tool_call_index, {"id": None, "name": "", "args": ""})
                if delta.tool_call_id:
                    slot["id"] = delta.tool_call_id
                if delta.tool_call_name:
                    slot["name"] += delta.tool_call_name
                if delta.tool_call_arguments:
                    slot["args"] += delta.tool_call_arguments
            if delta.usage is not None:
                usage = delta.usage
            if delta.finish_reason:
                finish = delta.finish_reason
        tool_calls = []
        for i in sorted(calls):
            slot = calls[i]
            try:
                args = json.loads(slot["args"]) if slot["args"] else {}
            except json.JSONDecodeError:
                args = {"__invalid_json__": slot["args"]}
            tool_calls.append(ToolCall(id=slot["id"] or f"call_s{i}", name=slot["name"], arguments=args if isinstance(args, dict) else {"value": args}))
        if usage.total_tokens == 0:
            usage = Usage(input_tokens=estimate_prompt_tokens(messages), output_tokens=max(1, sum(len(t) for t in text_parts) // 4))
        usage = usage.model_copy(update={"model_calls": 1})
        return ModelResponse(text="".join(text_parts) or None, tool_calls=tool_calls, usage=usage, model=model.name, finish_reason=finish)

    # -- budget verdicts ----------------------------------------------------------------------------

    async def _handle_verdict(
        self, verdict: BudgetVerdict, *, defer: bool = False
    ) -> tuple[str, Any] | None:
        """Emit warnings and act on an exceeded limit.

        ``raise`` raises. ``stop`` and ``approve`` end or pause the run: immediately, or, with ``defer``
        (after a model call), as a returned ``(kind, payload)`` so the caller applies the response first.
        """
        for kind, limit, used in verdict.warnings:
            await self.sink.emit(BudgetWarning, kind=kind, limit=limit, used=used)
            with self.tracer.span(
                "atliq.budget", {"atliq.budget.kind": kind, "atliq.budget.limit": limit, "atliq.budget.used": used}
            ) as sp:
                sp.add_event("atliq.budget", {"kind": kind, "limit": limit, "used": used})
        exc = verdict.exceeded
        if verdict.action == "ok" or exc is None:
            return None
        if verdict.action == "raise":
            raise exc
        if verdict.action == "stop":
            note = f"budget '{exc.kind}' exceeded ({exc.used:g} of {exc.limit:g}); run stopped"
            if defer:
                return ("stop", note)
            raise _StopRun(note)
        if defer:
            return ("approve", exc)
        await self._request_budget_approval(exc)
        raise _Paused

    async def _request_budget_approval(self, exc: BudgetExceeded) -> None:
        st = self.state
        call_id = f"budget:{exc.kind}:{st.iteration}"
        aid = approval_id_for(st.run_id, call_id)
        if st.approval_for(aid) is not None:
            return
        data = {"kind": exc.kind, "limit": exc.limit, "used": exc.used}
        req = ApprovalRequest(
            approval_id=aid,
            run_id=st.run_id,
            kind="budget",
            call_id=call_id,
            tool="__budget__",
            title=f"Budget '{exc.kind}' exceeded",
            summary=f"{exc.kind}: used {exc.used:g} of {exc.limit:g}. Approve to continue the run.",
            arguments=data,
            original_arguments=dict(data),
            requested_by=st.principal.id if st.principal else None,
            created_at=self.clock.now(),
        )
        st.approvals.append(req)
        await self.sink.emit(
            ApprovalRequested, approval_id=aid, tool="__budget__", call_id=call_id, arguments=data, kind="budget", title=req.title
        )

    # -- after the model answered --------------------------------------------------------------------

    def _assign_call_ids(self, calls: list[ToolCall]) -> list[ToolCall]:
        st = self.state
        taken = set(st.tool_results)
        for m in st.messages:
            for tc in m.tool_calls:
                taken.add(tc.id)
        out: list[ToolCall] = []
        for i, tc in enumerate(calls):
            cid = tc.id
            if not cid or cid in taken:
                cid = f"call_{st.iteration}_{i}"
                while cid in taken:
                    cid += "_"
            taken.add(cid)
            out.append(tc.model_copy(update={"id": cid}))
        return out

    async def _after_model(self, response: ModelResponse) -> RunResult[Any] | None:
        st = self.state
        calls = self._assign_call_ids(list(response.tool_calls))
        st.messages.append(Message.assistant(response.text, calls))
        final_call = next((c for c in calls if c.name == FINAL_TOOL and self.structured), None)
        if final_call is not None:
            return await self._handle_final_call(final_call, calls)
        if calls:
            step = f"{self.opts.step_prefix}turn-{st.iteration}"
            st.pending_calls = [PendingCall(call_id=c.id, name=c.name, arguments=c.arguments, step_id=step) for c in calls]
            return None
        return await self._finish_with_text(response.text or "")

    def _count_retry(self, why: str) -> None:
        st = self.state
        st.output_retries_used += 1
        if st.output_retries_used > self.agent.effective("output_retries"):
            raise OutputValidationError(
                f"{why} (gave up after {self.output_retries} retries)"
            )

    async def _handle_final_call(self, final_call: ToolCall, calls: list[ToolCall]) -> RunResult[Any] | None:
        st = self.state
        try:
            output = self.output_type.model_validate(final_call.arguments)
        except PydanticValidationError as exc:
            self._count_retry(f"output did not validate: {exc.error_count()} error(s)")
            for c in calls:
                msg = f"Error: the final result did not match the schema: {_errors_text(exc)}. Call {FINAL_TOOL} again." if c.id == final_call.id else "Not executed: fix the final result first."
                st.messages.append(Message.tool(c.id, c.name, msg, is_error=True))
            await self.checkpoint()
            return None
        for c in calls:
            st.messages.append(Message.tool(c.id, c.name, "Final result accepted." if c.id == final_call.id else "Not executed: the run finished.", is_error=c.id != final_call.id))
        return await self._finalize(output)

    async def _finish_with_text(self, text: str) -> RunResult[Any] | None:
        st = self.state
        if not self.structured:
            return await self._finalize(text)
        try:
            output = self.output_type.model_validate_json(strip_code_fence(text))
        except PydanticValidationError as exc:
            self._count_retry(f"output did not validate: {exc.error_count()} error(s)")
            st.messages.append(
                Message.user(f"Your reply did not match the required JSON schema: {_errors_text(exc)}. Reply again with valid JSON only.")
            )
            await self.checkpoint()
            return None
        return await self._finalize(output)

    async def _finalize(self, output: Any) -> RunResult[Any]:
        payload, blocked, record = await self._run_placed(self.guardrails.output, output, "output")
        if blocked is not None and record is not None:
            self._on_block_terminal(blocked, record)
        output = payload
        if self.structured and isinstance(output, dict):
            output = self.output_type.model_validate(output)
        return await self.complete(output)

    async def complete(self, output: Any, note: str | None = None) -> RunResult[Any]:
        st = self.state
        st.status = "completed"
        st.output = output.model_dump(mode="json") if isinstance(output, BaseModel) else to_jsonable(output)
        st.note = note or st.note
        st.pending_calls = None
        store = self.agent.effective("session_store")
        if st.session_id and store is not None and not self.opts.nested:
            await store.append(st.session_id, [m.model_copy(deep=True) for m in st.messages[st.history_len :]])
            st.history_len = len(st.messages)
        await self.checkpoint()
        if not self.opts.nested:
            await self.sink.emit(RunFinished, status="completed", output=st.output, usage=st.usage)
        return self.result(output)

    def result(self, output: Any = None) -> RunResult[Any]:
        st = self.state
        st.cost = self.tracker.cost if self.tracker.priced else st.cost
        status = "completed" if st.status == "completed" else ("awaiting_approval" if st.status == "awaiting_approval" else "failed")
        if output is None and st.output is not None:
            output = self.agent.coerce_output(st.output)
        return RunResult(
            run_id=st.run_id,
            status=status,  # type: ignore[arg-type]
            output=output,
            messages=list(st.messages),
            usage=st.usage.model_copy(),
            cost=st.cost,
            guardrails=list(st.guardrails),
            approvals=st.pending_approvals() if status == "awaiting_approval" else list(st.approvals),
            state=st,
            trace_id=st.trace_id,
            note=st.note,
            error=st.error,
            events=list(self.sink.events),
        )

    async def _paused_result(self) -> RunResult[Any]:
        st = self.state
        st.status = "awaiting_approval"
        await self.checkpoint()
        if not self.opts.nested:
            await self.sink.emit(RunFinished, status="awaiting_approval", usage=st.usage)
        return self.result()

    # ------------------------------------------------------------------------------ tool calls

    def _policy_for(self, tool: Tool) -> ApprovalPolicy | None:
        ra = tool.requires_approval
        if ra is True:
            return ApprovalPolicy(rules=[], default=Approvers())
        if isinstance(ra, ApprovalPolicy):
            return ra
        return None

    def _policy_ctx(self, tool: Tool, args: dict[str, Any]) -> PolicyContext:
        st = self.state
        return PolicyContext(tool=tool.name, args=args, principal=st.principal, metadata=st.metadata, deps=self.deps, usage=st.usage)

    def evaluate_tool(self, tool: Tool, args: dict[str, Any]) -> Evaluation:
        """Tool-level policy first; an agent-level policy applies when the tool-level outcome is Allow."""
        pctx = self._policy_ctx(tool, args)
        tool_policy = self._policy_for(tool)
        if tool_policy is not None:
            ev = tool_policy.evaluate(pctx)
            if not isinstance(ev.outcome, Allow):
                return ev
        if self.approvals is not None:
            return self.approvals.evaluate(pctx)
        return Evaluation(Allow())

    def _record(self, call: PendingCall, rec: ToolResultRecord) -> None:
        self.state.tool_results[call.call_id] = rec
        call.status = "done"

    async def _process_calls(self) -> bool:
        """Run the pending tool calls of the current turn. Returns True when the run must pause."""
        st = self.state
        assert st.pending_calls is not None
        calls = st.pending_calls

        # stage 1: guardrails and approval for calls that have not been cleared yet
        for call in calls:
            if call.status != "pending":
                continue
            tool = self.tools.get(call.name)
            if tool is None:
                known = ", ".join(sorted(self.tools)) or "(none)"
                self._record(call, ToolResultRecord(content=f"Error: unknown tool '{call.name}'. Available tools: {known}", is_error=True, validation_error=True))
                continue
            if not call.input_checked:
                await self._tool_input_guardrails(call, tool)
                if call.call_id in st.tool_results:  # a guardrail turned the call into an error result
                    continue
            await self._approval_gate(call, tool)

        # stage 2: execute the cleared calls (concurrently unless a tool is sequential)
        runnable = [c for c in calls if c.status == "approved" and c.call_id not in st.tool_results]
        if runnable:
            verdict = self.tracker.check(self._total_usage(), st.iteration, before="tool", pending_tools=len(runnable))
            await self._handle_verdict(verdict)
        batch: list[PendingCall] = []

        async def flush() -> None:
            if batch:
                await asyncio.gather(*(self._execute(c, self.tools[c.name]) for c in batch))
                batch.clear()

        for call in runnable:
            if self.tools[call.name].sequential:
                await flush()
                await self._execute(call, self.tools[call.name])
            else:
                batch.append(call)
        await flush()

        if any(c.status == "awaiting_approval" for c in calls):
            return True

        # all calls resolved: hand the results to the model in call order
        for call in calls:
            rec = st.tool_results[call.call_id]
            if rec.validation_error or rec.retry_requested:
                self._count_retry(f"tool '{call.name}' kept failing validation")
            st.messages.append(Message.tool(call.call_id, call.name, rec.content, is_error=rec.is_error))
        st.pending_calls = None
        await self.checkpoint()
        return False

    async def _tool_input_guardrails(self, call: PendingCall, tool: Tool) -> None:
        placed = list(self.guardrails.tool_input)
        if tool.guardrails is not None:
            placed += tool.guardrails.tool_input
        if not placed:
            call.input_checked = True
            return
        payload, blocked, record = await self._run_placed(placed, {"tool": call.name, "arguments": call.arguments}, "tool_input", tool=call.name)
        if blocked is not None and record is not None:
            if blocked.on_block == "tool_error":
                self._record(call, ToolResultRecord(content=f"Error: blocked by guardrail '{blocked.name}': {record.reason or 'not allowed'}", is_error=True))
                return
            raise GuardrailTripped(blocked.name, _result_of(record))
        if isinstance(payload, dict) and isinstance(payload.get("arguments"), dict):
            call.arguments = payload["arguments"]
        call.input_checked = True

    async def _approval_gate(self, call: PendingCall, tool: Tool) -> None:
        st = self.state
        try:
            args = tool.validate_arguments(call.arguments)
        except ToolArgumentError as exc:
            self._record(call, ToolResultRecord(content=f"Error: {exc.message}", is_error=True, validation_error=True))
            return
        ev = self.evaluate_tool(tool, args)
        outcome = ev.outcome
        if isinstance(outcome, Allow):
            call.status = "approved"
            return
        if isinstance(outcome, Deny):
            self._record(call, ToolResultRecord(content=f"Error: denied by policy: {outcome.reason}", is_error=True))
            return
        assert isinstance(outcome, Approvers)
        now = self.clock.now()
        req = ApprovalRequest(
            approval_id=approval_id_for(st.run_id, call.call_id),
            run_id=st.run_id,
            kind="tool",
            call_id=call.call_id,
            tool=tool.name,
            arguments=dict(args),
            original_arguments=dict(args),
            requested_by=st.principal.id if st.principal else None,
            created_at=now,
            rule_index=ev.rule_index,
        )
        req.apply_requirement(outcome.requirement(ev.editable or None), now=now, keep_expiry=False)
        st.approvals.append(req)
        call.status = "awaiting_approval"
        call.approval_id = req.approval_id
        with self.tracer.span(attr.approval_span(tool.name), {attr.APPROVAL_ID: req.approval_id, attr.APPROVAL_REQUIRED: True}):
            pass
        await self.sink.emit(
            ApprovalRequested,
            approval_id=req.approval_id,
            tool=tool.name,
            call_id=call.call_id,
            arguments=req.arguments,
            required_roles=req.required_roles,
            count=req.count,
            expires_at=req.expires_at,
        )

    def _make_ctx(self, call: PendingCall, tool: Tool, attempt: int) -> RunContext[Any]:
        ctx = self._base_ctx(step_id=call.step_id, call_id=call.call_id, attempt=attempt)
        signer = self.agent.effective("principal_signer")
        if tool.forward_principal and signer is not None and self.state.principal is not None:
            ctx.principal_token = signer.sign(self.state.principal, run_id=self.state.run_id, agent=self.name)
        return ctx

    async def _execute(self, call: PendingCall, tool: Tool) -> None:
        st = self.state
        await self.sink.emit(ToolCalled, call_id=call.call_id, tool=call.name, arguments=call.arguments)
        attempts = 1
        span_attrs = {attr.OPERATION: "execute_tool", attr.TOOL_NAME: tool.name, attr.TOOL_CALL_ID: call.call_id, attr.RUN_ID: st.run_id}
        with self.tracer.span(attr.tool_span(tool.name), span_attrs) as span:
            if self.tracer.capture_content:
                span.set_attribute(attr.TOOL_ARGUMENTS, json.dumps(call.arguments, default=str))

            async def attempt(n: int) -> Any:
                nonlocal attempts
                attempts = n
                return await tool.invoke(self._make_ctx(call, tool, n), call.arguments)

            retrieval_cm: Any = (
                self.tracer.span(attr.retrieval_span(getattr(tool, "pipeline_name", tool.name)), {attr.OPERATION: "retrieval"})
                if tool.kind == "retrieval"
                else contextlib.nullcontext()
            )
            policy = tool.retry or self.agent.effective("retry")
            rec: ToolResultRecord
            raw_result: Any = None
            try:
                with retrieval_cm:
                    raw_result = await call_with_retry(attempt, policy, clock=self.clock)
                rec = ToolResultRecord(
                    content=serialize_result(raw_result), attempts=attempts, structured=not isinstance(raw_result, str)
                )
            except ModelRetry as exc:
                rec = ToolResultRecord(content=f"Retry: {exc.message}", is_error=True, retry_requested=True, attempts=attempts)
            except ToolArgumentError as exc:
                rec = ToolResultRecord(content=f"Error: {exc.message}", is_error=True, validation_error=True, attempts=attempts)
            except ToolError as exc:
                rec = ToolResultRecord(content=f"Error: {exc.message}", is_error=True, attempts=attempts)
                span.record_exception(exc)
            if not rec.is_error and tool.kind == "retrieval":
                self._record_retrieved(raw_result)
            if not rec.is_error:
                rec = await self._tool_output_guardrails(call, tool, rec)
            if self.tracer.capture_content:
                span.set_attribute(attr.TOOL_RESULT, rec.content)
        st.usage.tool_calls += 1
        self._record(call, rec)
        await self.sink.emit(ToolResult, call_id=call.call_id, tool=call.name, content=rec.content, is_error=rec.is_error, attempts=attempts)
        await self.checkpoint()

    def _record_retrieved(self, result: Any) -> None:
        """Remember retrieved excerpts (for the ``grounding`` guardrail): a tool result that is a list of excerpt
        dicts (``KnowledgeTool``: the query ``results`` of the Enterprise RAG API) or ``{"hits": [...]}``."""
        hits = result.get("hits") if isinstance(result, dict) else result if isinstance(result, list) else None
        for i, hit in enumerate(hits or [], start=1):
            if isinstance(hit, dict) and "text" in hit:
                self.state.retrieved.append(
                    {
                        "n": hit.get("n", i),
                        "id": hit.get("id", hit.get("chunk_id")),
                        "document_id": hit.get("document_id"),
                        "source": hit.get("source", hit.get("title")),
                        "page": hit.get("page"),
                        "text": hit.get("text"),
                    }
                )

    async def _tool_output_guardrails(self, call: PendingCall, tool: Tool, rec: ToolResultRecord) -> ToolResultRecord:
        placed = list(self.guardrails.tool_output)
        if tool.guardrails is not None:
            placed += tool.guardrails.tool_output
        if not placed:
            return rec
        payload, blocked, record = await self._run_placed(placed, rec.content, "tool_output", tool=call.name)
        if blocked is not None and record is not None:
            if blocked.on_block == "tool_error":
                return ToolResultRecord(content=f"Error: tool result withheld by guardrail '{blocked.name}': {record.reason or 'not allowed'}", is_error=True, attempts=rec.attempts)
            raise GuardrailTripped(blocked.name, _result_of(record))
        return rec.model_copy(update={"content": payload if isinstance(payload, str) else serialize_result(payload)})

    # ------------------------------------------------------------------------------ decisions

    async def apply_decisions(self, decisions: Sequence[ApprovalDecision]) -> None:
        """Validate and apply decisions, sweep expiries, and resolve the calls they unblock."""
        st = self.state
        now = self.clock.now()
        decided_here: set[str] = set()
        for d in decisions:
            req = st.approval_for(d.approval_id)
            if req is None:
                raise UnknownApproval(f"no approval {d.approval_id} in run {st.run_id}")
            if req.kind not in ("tool", "budget"):
                continue
            if req.status != "pending" and req.approval_id in decided_here:
                continue
            before = req.status
            tool = self.tools.get(req.tool or "") if req.kind == "tool" else None
            validate_edit = None
            reevaluate = None
            if tool is not None:

                def validate_edit(a: dict[str, Any], _t: Tool = tool) -> dict[str, Any]:
                    try:
                        return _t.validate_arguments(a)
                    except ToolArgumentError as exc:
                        raise InvalidApprovalEdit(exc.message) from exc

                def reevaluate(a: dict[str, Any], _t: Tool = tool) -> Any:
                    ev = self.evaluate_tool(_t, a)
                    o = ev.outcome
                    if isinstance(o, Allow):
                        return ("allow", None, None, ev.rule_index)
                    if isinstance(o, Deny):
                        return ("deny", None, o.reason, ev.rule_index)
                    return ("approvers", ev.requirement, None, ev.rule_index)

            apply_decision(req, d, now=now, validate_edit=validate_edit, reevaluate=reevaluate)
            decided_here.add(req.approval_id)
            if req.status != before:
                await self.sink.emit(ApprovalDecided, approval_id=req.approval_id, status=req.status, approvers=req.approvers(), comment=req.last_comment())
                with self.tracer.span(attr.approval_span(req.tool or "approval"), {attr.APPROVAL_ID: req.approval_id, attr.APPROVAL_DECISION: d.decision, attr.APPROVAL_REQUIRED: True}):
                    pass
        for req in st.approvals:
            if req.kind in ("tool", "budget") and req.status == "pending" and req.expires_at is not None and now >= req.expires_at:
                req.status = "expired"
                await self.sink.emit(ApprovalDecided, approval_id=req.approval_id, status="expired", approvers=req.approvers())
        await self._resolve_approvals()

    async def _resolve_approvals(self) -> None:
        st = self.state
        for req in st.approvals:
            if req.status == "pending":
                continue
            if req.kind == "budget":
                kind = str(req.arguments.get("kind"))
                if req.status == "approved":
                    self.tracker.waive(kind)
                elif req.reason != "resolved":
                    req.reason = "resolved"
                    exc = BudgetExceeded(kind, float(req.arguments.get("limit", 0)), float(req.arguments.get("used", 0)))
                    await self.fail(exc)
                    raise exc
                req.reason = "resolved"
                continue
            if st.pending_calls is None:
                continue
            call = next((c for c in st.pending_calls if c.call_id == req.call_id), None)
            if call is None or call.status != "awaiting_approval":
                continue
            if req.status == "approved":
                if req.arguments != call.arguments:
                    call.arguments = dict(req.arguments)
                    call.input_checked = False
                if call.input_checked:
                    call.status = "approved"
                else:
                    # edited arguments go through the guardrails again, then run (the approval stands)
                    call.status = "pending"
                    await self._tool_input_guardrails(call, self.tools[call.name])
                    if call.status == "pending":
                        call.status = "approved"
            else:
                comment = req.last_comment() or ("approval expired" if req.status == "expired" else req.reason or "no comment given")
                self._record(call, ToolResultRecord(content=f"Error: rejected: {comment}", is_error=True))
                if req.on_reject == "fail":
                    exc2 = ApprovalRejected(f"approval for '{req.tool}' was {req.status}: {comment}", approval_id=req.approval_id, tool=req.tool)
                    await self.fail(exc2)
                    raise exc2
        await self.checkpoint()


def _result_of(record: GuardrailRecord) -> Any:
    from atliq.guardrails.base import GuardrailResult

    return GuardrailResult(action=record.action, reason=record.reason, details=record.details, tripwire=record.tripwire)


def _errors_text(exc: PydanticValidationError) -> str:
    return "; ".join((".".join(str(p) for p in e["loc"]) or "<root>") + ": " + e["msg"] for e in exc.errors())


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    def strip(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: strip(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node

    cleaned: dict[str, Any] = strip(schema)
    return cleaned


