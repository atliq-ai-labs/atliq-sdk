# Agents (`atliq.agents`)

Code-first agents with the ergonomics of a minimal library (a decorator for tools, a model you can swap, one call
to run) and the features production needs: typed tools and outputs, sessions, durable runs, approval policies,
budgets, idempotency, guardrails, tracing and tests.

Everything here is `async` first with a synchronous wrapper (`run_sync`, `resume_sync`). Nothing is retried unless a
retry policy says so, nothing talks to the network unless you configured it, and secrets never appear in `repr`.

For what the platforms do not do, see the Known limitations page of Atliq AgentBuilder and Atliq Enterprise RAG.

- [Quick start](#quick-start)
- [The `Agent`](#the-agent)
- [Tools](#tools)
- [Models](#models)
- [Structured output](#structured-output)
- [The run loop, events and streaming](#the-run-loop-events-and-streaming)
- [Sessions](#sessions)
- [Durable runs, checkpoints and approvals](#durable-runs-checkpoints-and-approvals)
- [Budgets](#budgets)
- [Retries and idempotency](#retries-and-idempotency)
- [Principal and tenancy](#principal-and-tenancy)
- [Tracing](#tracing)
- [Workflows and specs](#workflows-and-specs)
- [Errors](#errors)

## Quick start

```python
from atliq.agents import Agent
from atliq.agents.models import OpenAICompatible

agent = Agent(
    model=OpenAICompatible(base_url="http://localhost:4000/v1", api_key="...", model="default"),
    instructions="You are a careful calculator.",
)

@agent.tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@agent.tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

result = agent.run_sync("Calculate (5184 + 3348432) * 29")
print(result.output)
```

`await agent.run(...)` is the async form; `agent.run_stream(...)` is an async iterator of events. Runnable versions
of every snippet live in [`examples/`](../examples) and work offline with a mock model.

## The `Agent`

```python
Agent(
  model,                      # a Model, or an alias resolved by a ModelRegistry
  instructions="",            # str, or a function of RunContext
  name="agent",
  tools=(),                   # Tool objects or plain functions
  output_type=str,            # str or a Pydantic model
  deps_type=None,
  max_iterations=10,          # model turns per run
  output_retries=2,           # re-prompts for invalid output and invalid tool arguments
  guardrails=None, approvals=None, budget=None, retry=None,
  session_store=None, checkpointer=None, tracer=None,
  # extras: ledgers=[...], price_table=..., registry=..., clock=..., principal_signer=...,
  #         compaction=..., model_settings=...
)
```

Methods: `run`, `run_sync`, `run_stream`, `resume`, `resume_sync`, `tool` (decorator), `add_tool`, `add_mcp`,
`add_toolkit`, `override(...)` (a context manager for tests), `to_spec()`.

An `Agent` is immutable once its first run starts: adding tools afterwards raises `AgentLocked`.
`AgentLike` is the shared protocol of `Agent`, `Workflow` and `RemoteAgent` (`run`, `run_sync`, `run_stream`,
`resume`): code that takes an `AgentLike` works against a local agent, a workflow, or an agent deployed on
AgentBuilder.

`run(input, *, deps, session, metadata, principal, run_id, idempotency_key, budget, stream)` returns a
`RunResult(run_id, status, output, messages, usage, cost, guardrails, approvals, state, trace_id)`. `status` is
`"completed"`, `"awaiting_approval"` or (only when a stored failed run is looked up) `"failed"`; failures are raised
as exceptions (see [Errors](#errors)). `cost` is `None` when no price is known for the model.

## Tools

```python
from atliq.agents import tool, RunContext, ToolError, ModelRetry, RetryPolicy

@tool(side_effects="write", idempotent=True, timeout_s=20,
      retry=RetryPolicy(max_attempts=3), requires_approval=False)
async def request_refund(ctx: RunContext[Deps], order_id: str, amount: float) -> dict:
    """Request a refund for an order.

    Args:
        order_id: The order identifier.
        amount: Refund amount in rupees.
    """
    return await ctx.deps.api.refund(order_id, amount, idempotency_key=ctx.idempotency_key)
```

- **Schema** comes from the type hints (Pydantic) and the docstring (Google or NumPy style): the summary is the
  description, `Args` give parameter descriptions. Arguments are validated before the call; extra arguments are
  rejected. A validation failure goes back to the model as a tool error so it can correct itself, and counts against
  `output_retries`.
- A first parameter named `ctx` (annotated `RunContext[...]`) is not part of the schema. `RunContext` carries `deps`,
  `run_id`, `step_id`, `call_id`, `idempotency_key`, `session_id`, `usage`, `metadata`, `principal` and `attempt`.
- Options: `name`, `description`, `timeout_s` (30), `retry`, `side_effects` (`"none"`, `"read"` default, `"write"`),
  `idempotent` (default `True` for none/read, `False` for write; for write tools `True` declares that the callee
  honours the idempotency key), `requires_approval` (a bool, or an `ApprovalPolicy`), `guardrails`, `sequential`.
  Independent calls from one model turn run concurrently unless a tool is `sequential`.
- Return JSON-serializable data or a Pydantic model. Raise `ToolError(message, retryable=False)` to return a failure to
  the model, `ModelRetry(message)` to ask it to try again. Any other exception becomes a `ToolError`, retryable for
  `httpx.TimeoutException` and connection errors. Synchronous tools run in a worker thread.

Other tool sources:

| Source | Use |
|---|---|
| `agent.add_mcp(url, headers=None, tool_prefix=None)` | Every tool of an MCP server (Streamable HTTP) becomes a `Tool`. Tools are discovered at the first run, never at construction. The SDK ships a small built-in client that negotiates revision `2026-07-28` and falls back to `2025-11-25`; the `mcp` extra is not needed for it. |
| `RestTool(name, method, url, params_schema, headers=..., body=..., query=..., response_path=..., secrets=...)` | An HTTP endpoint. `{param}` in the URL is filled from the arguments. `url`, `headers`, `query` and `body` are templates: `{{ args.name }}` is an argument (URL-encoded inside the URL) and `{{ secrets.name }}` a secret from `secrets` (a mapping, or a function returning one), never shown in errors or logs. `query` replaces the "remaining arguments" query string; `response_path` (a JSONPath such as `$.data.items[0]`, with `.key`, `['key']`, `[n]` and `[*]`) selects part of a JSON response. |
| `KnowledgeTool(pipeline, top_k=5, filters=None)` | Search any `PipelineLike` (local or hosted). Arguments `{query, filters?}` (configured filters are ANDed with the call's); the result is the query `results` list (`chunk_id, document_id, title, page, section, text, score, ranks, metadata, citation`, plus `n` to cite as `[n]`). |

Every REST and MCP call carries `X-Atliq-Run-Id`, `X-Atliq-Step-Id`, `X-Atliq-Attempt`, a `traceparent` and, for tools
that can change state (`side_effects="write"`, or `send_idempotency_key=True`), an `Idempotency-Key` (MCP calls also put
the key in `_meta`). Tools created with `forward_principal=True` also receive the signed principal
([below](#principal-and-tenancy)).

## Models

| Class | Behaviour |
|---|---|
| `OpenAICompatible(base_url, api_key, model, ...)` | `/chat/completions` with native tool calling and JSON-schema `response_format` |
| `CallableModel(fn, mode="native" \| "text-react")` | Wraps a plain function. In `text-react` mode the function returns text and the SDK drives a Thought, Action, Observation protocol, for models without tool calling |
| `FallbackModel([m1, m2], on=(...))` | Tries the next model on timeouts, connection errors, 429 and 5xx |
| `RetryingModel(model, policy)` | Retries one model with a `RetryPolicy` |
| `RateLimitedModel(model, requests_per_minute=None, tokens_per_minute=None)` | Client-side limits; waits rather than fails |
| `ModelRegistry({"default": m})` | Resolves string aliases (`Agent(model="default", registry=...)`) |
| `MockModel(script)` | Testing, see [testing.md](testing.md); without a script it is the default responder AgentBuilder's mock mode uses |

A price table maps `model -> (input_per_million, output_per_million, currency)` for cost accounting. There are no
built-in prices (they change): `PriceTable({"my-model": (3.0, 15.0, "USD")})`.

## Structured output

`Agent(output_type=Refund)` makes the model return a `Refund`: native JSON-schema mode where the model supports it
(`supports_native_output`), otherwise a final `final_result` tool. A reply that does not validate re-prompts the model
with the error, up to `output_retries`, then raises `OutputValidationError`.

## The run loop, events and streaming

```text
run(input):
  1. load session history; build messages (instructions, history, input)
  2. input guardrails (blocking ones first; parallel ones start with the model call)
  3. loop, at most max_iterations model turns:
       model request            (budget check before; usage recorded after)
       if tool calls: for each call: tool input guardrails -> approval policy -> execute -> tool output guardrails
       else: final output -> structured validation -> output guardrails -> return
  4. MaxIterationsExceeded if the limit is hit
```

`run_stream` yields `RunStarted`, `ModelRequested`, `TextDelta`, `ToolCalled`, `ToolResult`, `GuardrailChecked`,
`ApprovalRequested`, `BudgetWarning` and `RunFinished` (plus `ApprovalDecided`, `StepStarted` and `StepFinished` for
resumes and workflows). Every event has `run_id`, `seq` and `time`; `seq` continues across a resume. The same events are
written to spans and sent by the platform's SSE endpoint. `run(..., stream=handler)` calls `handler(event)` for each
event without changing the return value.

## Sessions

```python
from atliq.agents.sessions import InMemorySessionStore, SQLiteSessionStore, Compaction

agent = Agent(model, session_store=SQLiteSessionStore("chat.db"),
              compaction=Compaction(max_messages=40, strategy="summarize"))
await agent.run("My name is Asha", session="s1")
await agent.run("What is my name?", session="s1")
```

A run with `session="s1"` loads the history and, when it completes, appends its new messages. `Compaction` is applied
before each run: `strategy="truncate"` drops the oldest messages (never splitting a tool call from its result);
`"summarize"` replaces them with a model-written summary. `PostgresSessionStore(dsn)` needs the `postgres` extra.

## Durable runs, checkpoints and approvals

`RunState` is a Pydantic model that serializes to JSON: run id, agent name and spec hash, SDK version, messages, the
tool calls of the turn in flight, completed tool results keyed by `call_id`, approvals and decisions, usage and budget
counters, guardrail results, metadata, principal. With a `Checkpointer` (`FileCheckpointer(dir)`,
`SQLiteCheckpointer(path)`, `PostgresCheckpointer(dsn)`, `InMemoryCheckpointer()`) it is saved after every model turn
and every completed tool call.

```python
policy = ApprovalPolicy(
    rules=[
        Rule(Tool("delete_*"), Deny("deletes are never automatic")),
        Rule(Tool("request_refund") & Arg("amount").gt(50000),
             Approvers(roles=["finance_lead", "cfo"], count=2, separation_of_duties=True, expires_in=timedelta(hours=24))),
        Rule(Tool("request_refund") & Arg("amount").gt(5000),
             Approvers(roles=["finance_lead"], count=1, separation_of_duties=True)),
    ],
    default=Allow(),
)
agent = Agent(model, tools=[request_refund], approvals=policy, checkpointer=FileCheckpointer("runs/"))

result = await agent.run("Refund O-1042", principal=Principal("u7", roles=["care"]))
if result.status == "awaiting_approval":
    result = await agent.resume(result.run_id, decisions=[
        ApprovalDecision(approval_id=result.approvals[0].approval_id, decision="approve",
                         approver=Principal("f1", roles=["finance_lead"]), comment="ok")])
```

- **Predicates**: `Tool(glob)`, `Arg("path")` and `Ctx("path")` with `eq, ne, gt, gte, lt, lte, in_, matches, exists`,
  combined with `&`, `|` and `~`. `Arg` reads the call's arguments (dotted paths), `Ctx` reads `principal`, `metadata`,
  `deps` and `usage`. A missing value compares like `None` (`gt` with a missing value is false, `ne` is true).
- **Evaluation**: rules in order, first match wins, otherwise `default`. Outcomes: `Allow()`, `Deny(reason)`,
  `Approvers(roles, count, separation_of_duties, expires_in, on_reject)`. A tool-level policy
  (`@tool(requires_approval=policy)`) is checked first; an agent-level policy applies when it allows.
- **Pausing**: a gated call does not run and `run` does not raise: it saves the state and returns
  `status="awaiting_approval"` with the `ApprovalRequest`s. Other calls of the same turn run.
- **Resuming** (`resume(state_or_run_id, decisions)`) works in another process: the state carries everything.
  Completed tool results are never repeated; a tool that was in flight when the process died runs again with the
  **same** idempotency key (at-least-once, safe for tools that honour the key).
- **Decision validation**: the approver must hold at least one required role (an empty list means any approver); with
  `count=N`, N distinct approvers must approve (the same approver counts once); with `separation_of_duties`, the run's
  `principal.id` cannot approve; a decision after `expires_at` is ignored and the approval expires (the call fails as
  rejected); an `edit` decision may change only the paths in `editable` (default none), and the edited arguments are
  re-validated and the policy re-evaluated. A bad decision raises `ApproverNotAllowed`, `InvalidApprovalEdit`,
  `ApprovalAlreadyDecided` or `UnknownApproval` and leaves the state untouched.
- **Rejection** returns `Error: rejected: <comment>` to the model, or raises `ApprovalRejected` when the rule says
  `on_reject="fail"`.

## Budgets

```python
Budget(max_input_tokens=None, max_output_tokens=None, max_total_tokens=None, max_cost=None, currency="USD",
       max_model_calls=None, max_tool_calls=None, max_iterations=None, max_seconds=None,
       warn_at=0.8, on_exceed="raise")      # "raise", "stop" or "approve"
```

Limits apply per run. `on_exceed="raise"` raises `BudgetExceeded(kind, limit, used, scope)`; `"stop"` ends the run as
completed with a budget note (`result.note`); `"approve"` pauses for a human like a gated tool call and continues if
approved. `BudgetWarning` events fire at `warn_at`. `max_cost` needs a price for every model that can be called, else
`PriceUnknown` is raised when the agent is configured. `max_seconds` counts active time (approval waits do not).

Wider limits use a ledger, which is shared across runs and processes (`InMemoryBudgetLedger`, `SQLiteBudgetLedger`,
`PostgresBudgetLedger`):

```python
agent = Agent(..., budget=Budget(max_cost=0.50),
              ledgers=[LedgerBudget(ledger, scope="claim:tenant", window="day", max_cost=25.0, max_total_tokens=2_000_000)])
```

`scope` is `"agent"`, `"principal"`, `"key"`, `"claim:<name>"`, or a function of the run context. An estimate (prompt
tokens plus `max_tokens`, 1024 when unset) is reserved before each model call and reconciled with the real usage
afterwards; a failed call gives its reservation back. Windows are `minute`, `hour`, `day`, `week`, `month` or `total`
(UTC buckets).

## Retries and idempotency

```python
RetryPolicy(max_attempts=3, backoff=Exponential(base=0.5, factor=2.0, max_delay=30.0, jitter=True),
            retry_on=(Timeout, ConnectionFailed, Http5xx, Http429), respect_retry_after=True)
```

The default is **no retries anywhere**. A policy can be set on a tool, on the agent (the default for tools), on a
`RetryingModel`, or on a workflow tool step. Jitter draws each delay from `[delay/2, delay]`, so it stays within known
bounds. `Retry-After` is honoured.

For every tool call the SDK derives `idempotency_key = sha256(run_id + ":" + step_id + ":" + call_id)`, stable across
retries, across `resume` and across a crash and restart. It is `ctx.idempotency_key`, and is sent as `Idempotency-Key`
(REST and MCP) for write tools. Whether the callee honours it is the callee's responsibility; `idempotent=True` on a tool
is only the author's declaration. A run-level `idempotency_key` passed to `run` returns the stored result of an earlier
identical run when a checkpointer is configured.

## Principal and tenancy

`Principal(id, roles=(), claims={})` identifies the caller: pass it as `run(..., principal=...)`. It is
`ctx.principal` and is used by approval policies, ledger scopes and guardrails. How a principal is established is the
application's concern; the SDK only carries it.

By default no principal is sent to tools. A REST or MCP tool with `forward_principal=True` receives it as a compact JWS
(HS256) signed by the agent's `PrincipalSigner(key, ttl_s=300, issuer="atliq")`, in the `X-Atliq-Principal` header (REST)
or `_meta["atliq/principal"]` (MCP). A tool server verifies it with `atliq.agents.verify_principal(token, key)` or any
JWT library; `InvalidPrincipal` is raised on a bad signature, expiry or wrong issuer. A forwarding tool on an agent
without a signer fails validation (`PRINCIPAL_SIGNER_REQUIRED`).

## Tracing

OpenTelemetry spans following the GenAI agent conventions (still in Development status): `invoke_agent {name}`,
`chat {model}`, `execute_tool {tool}`, `retrieval {pipeline}`, plus `atliq.guardrail {name}`
(`atliq.guardrail.action`, `.tripwire`), `atliq.approval {tool}` (`atliq.approval.id`, `.decision`, `.required`) and
`atliq.budget` events. `invoke_agent` carries `gen_ai.agent.id`, `gen_ai.agent.name`, `gen_ai.agent.version` (a workflow's `version`, or an agent's `version` attribute when set) and `gen_ai.conversation.id`. Prompts, arguments and results are attached only with `capture_content=True`.

```python
from atliq.tracing import OtelTracer, ConsoleTracer   # OtelTracer needs only opentelemetry-api; install the `otel`
agent = Agent(model, tracer=OtelTracer())             # extra for the SDK and the OTLP exporter
```

A `traceparent` is propagated to HTTP tools and MCP `_meta`, and a resumed run continues its original trace.

## Workflows and specs

`Workflow` is the graph engine that executes spec documents and can also be built in code; it is an `AgentLike`.

```python
wf = Workflow("refund-helper", model=model, input_type=RefundInput, tools=[lookup_order, issue_refund])
wf.tool("lookup", lookup_order, args={"order_id": "{{ input.order_id }}"}, next="route")
wf.branch("route", cases=[("{{ steps.lookup.output.total > 5000 }}", "approve")], default="refund")
wf.approval("approve", title="Approve refund", summary="Refund {{ steps.lookup.output.total }}",
            policy=ApprovalPolicy(rules=[Rule(Arg("payload.amount").gt(50000), Approvers(roles=["finance_lead", "cfo"], count=2))],
                                  default=Approvers(roles=["finance_lead"], count=1)),
            payload={"amount": "{{ steps.lookup.output.total }}"}, editable=["amount"], next="refund")
wf.tool("refund", issue_refund, args={"order_id": "{{ input.order_id }}", "amount": "{{ steps.approve.output.payload.amount }}"}, next="done")
wf.end("done", output={"refund": "{{ steps.refund.output }}"})
result = await wf.run({"order_id": "O-1042"})
```

| Step | Behaviour and output |
|---|---|
| `llm` | One model call. Output `{text}`, or the parsed object with `output={format: json, schema}` (the schema is requested natively from models that support it, and the reply is always validated); invalid JSON gets one automatic retry with the error, then fails `INVALID_MODEL_OUTPUT` |
| `agent` | The tool-calling loop of the run loop above, with the workflow's guardrails, budget and approval policy. Output as `llm` plus `tool_calls` |
| `tool` | One tool call; `timeout_s`, `retry` (default none), `on_error` (`fail` or `continue`), `approval` (a policy) |
| `branch` | First truthy `when` chooses `next`; output `{chosen}` |
| `approval` | Evaluates the policy over `payload`, `input`, `steps`, `principal`, `metadata`; a step with no policy always needs one approver of any role; output `{decision, payload, approvers, comment}` |
| `end` | Ends the run `completed` with `output` |

Strings in `prompt`, `system`, `args`, `summary`, `payload`, `when` and `output` are Jinja2 templates in a sandbox; a
value that is exactly one `{{ expression }}` keeps its type. Variables: `input`, `steps.<id>.output` (only steps that
already ran), `run`, `conversation.history`, and in policy rules `tool`, `args`, `payload`, `principal`, `metadata`,
`usage`. Templates cannot call functions or reach underscore attributes, and secrets are not available. In policy
conditions a missing value behaves like `None` (so an optional argument does not crash a rule); everywhere else a
missing name is an error.

Step arguments and branch conditions may also be Python callables of the run variables (code-native).
`Workflow.to_spec()` works only for spec-compatible workflows (templates, catalog guardrails, `Budget` and
`ApprovalPolicy` built from predicates, a model alias) and raises `NotSpecCompatible(path)` otherwise;
`Workflow.from_spec(doc, tools={...}, registry=...)` is the inverse.

`limits.max_steps` and `limits.timeout_s` (active time) fail a run with `MAX_STEPS_EXCEEDED` and `RUN_TIMEOUT`. In a
workflow all input guardrails run before the first step (a `parallel` input guardrail is evaluated as blocking,
since steps are not necessarily model calls).

`validate_spec(doc, known_tools=None)` (also `atliq spec validate`) checks the document against `agent.schema.json`,
unique step ids, that every `next`, `on_reject` and branch target exists, an `end` step, tool and guardrail names,
templates (syntax, unknown variables, `steps.<id>` of steps that do not exist), JSON Schemas and bounds. Warnings:
unreachable steps, cycles, and a step reading `steps.<id>` of a step that does not precede it on every path. Errors
carry the `path` of the problem.

## Errors

All SDK exceptions derive from `AtliqError`.

| Exception | When |
|---|---|
| `GuardrailTripped(guardrail, result)` | A blocking guardrail tripped |
| `BudgetExceeded(kind, limit, used, scope)` | A limit was exceeded and `on_exceed` is `raise` |
| `MaxIterationsExceeded`, `OutputValidationError`, `ModelError`, `ApprovalRejected` | Run failures |
| `MaxStepsExceeded`, `RunTimedOut`, `InvalidModelOutput`, `InputValidationError` | Workflow failures (`.code` is `MAX_STEPS_EXCEEDED`, `RUN_TIMEOUT`, `INVALID_MODEL_OUTPUT`, `INVALID_INPUT`) |
| `ToolError(message, retryable)`, `ModelRetry(message)` | Raised by tools |
| `ApproverNotAllowed`, `ApprovalAlreadyDecided`, `InvalidApprovalEdit`, `UnknownApproval` | A bad approval decision (`.code` maps to the platform's HTTP codes) |
| `NotSpecCompatible(path)`, `AgentLocked`, `PriceUnknown`, `ScriptExhausted`, `InvalidPrincipal`, `ConfigurationError(code)` | Configuration and testing errors |
| `ConnectorError(retryable)`, `ConnectorNotFound`, `ConnectorConflict` | Connectors |
| `APIError(status, code, message, details, request_id)` | Any non-2xx response from a product; subclasses `ValidationError` (422), `AuthError` (401), `ForbiddenError` (403, `required_role`), `NotFoundError` (404), `ConflictError` (409), `RateLimitError` (429, `retry_after`), `ServerError` (5xx) |
| `ConnectionFailed`, `Timeout`, `JobFailed`, `RunTimeout` | Transport and waiting |
