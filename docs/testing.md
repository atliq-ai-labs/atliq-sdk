# Testing (`atliq.testing`)

Everything an agent does can be tested offline, deterministically, without a model.

| Tool | Behaviour |
|---|---|
| `MockModel(script)` | Replays a script: `text("...")`, `tool_call("add", a=1, b=2)`, `tool_calls(...)` (parallel calls), `json({...})`, `error(exc)`, or a function of the messages. Records every request in `.requests`. Raises `ScriptExhausted` past the end |
| `ScriptedTool(name, results)` / `override_tools(...)` | Fake tools that return recorded results and record their calls and contexts |
| `agent.override(model=..., tools=[...], clock=..., ...)` | Swaps parts of an agent inside a `with` block |
| `FakeClock` | Controls `now()`/`monotonic()`; `sleep` advances time instead of waiting, so retries, rate limits, budgets and approval expiry run instantly |
| `Dataset` / `Case(input, expected, tags, deps, principal)` | JSONL-loadable cases |
| Evaluators | `Exact`, `Contains`, `JsonSchema`, `ToolTrajectory(expected_calls, order="strict"\|"any")`, `GuardrailOutcome(expected_action)`, `LLMJudge(rubric, model)`, `MaxCost`, `MaxLatency` |
| `EvalRunner(target, dataset, evaluators, concurrency=4)` | Runs cases against any `AgentLike`; returns an `EvalReport` with per-case results, pass rates, cost, latency, `to_json()`, `to_junit()` and `diff(previous)` |
| `atliq.testing.paths` | Enumerates the paths through a spec workflow and runs each offline (used by exported projects) |
| pytest plugin | Fixtures `mock_model`, `run_agent` |
| Retrieval evaluation | `RetrievalCase`, `RetrievalDataset`, metrics `RecallAtK`, `HitRateAtK`, `MRR`, `NDCGAtK`, `ContextPrecision`, `RetrievalEvalRunner` (see [rag.md](rag.md)) |
| Connector conformance | `RetrieverConnectorTests` and friends (see [custom-connectors.md](custom-connectors.md)) |

**The default responder.** `MockModel()` (or `MockModel.default(mock_output=None)`) has no script: it answers every request itself, which is what AgentBuilder's mock mode uses. It never calls a tool; a plain request gets `"[mock] "` plus the first 80 characters of the prompt (the last user message); a request for structured output (a workflow `llm` step with `output: {format: json, schema}`, or `Agent(output_type=...)`) gets JSON generated from the schema (strings `"mock"`, numbers `0`, booleans `true`, arrays `[]`, objects with their required fields; `const` and `enum` use their first value), or `mock_output` when given. Usage is the number of characters sent divided by four, so budgets and cost accounting work offline.

## A mock-model test

```python
from atliq.testing import MockModel, ScriptedTool, text, tool_call

async def test_refund_flow():
    lookup = ScriptedTool("lookup_order", {"total": 100})
    model = MockModel([tool_call("lookup_order", order_id="O1"), text("Your order total is 100.")])
    agent = Agent(model, tools=[lookup])

    result = await agent.run("What is the total of O1?")

    assert result.output == "Your order total is 100."
    assert lookup.calls == [{"order_id": "O1"}]
    assert model.requests[0].messages[0].text == agent.instructions
```

Replace the real model and tools of an agent defined elsewhere with `agent.override`:

```python
with agent.override(model=MockModel([...]), tools=override_tools(lookup_order={"total": 100})):
    result = agent.run_sync("...")
```

## Approvals, time and budgets

```python
clock = FakeClock()
agent = Agent(model, tools=[refund], approvals=policy, checkpointer=InMemoryCheckpointer(), clock=clock)
result = await agent.run("...", principal=Principal("u7"))
assert result.status == "awaiting_approval"
clock.advance(timedelta(hours=25))            # the approval has expired
result = await agent.resume(result.state)
```

To test crash recovery, build a state with an approved call and no recorded result and resume it: the tool runs again
with the same idempotency key (`tool.contexts[i].idempotency_key`).

## Evaluations

```python
from atliq.testing import Dataset, EvalRunner, Exact, ToolTrajectory, MaxCost

report = EvalRunner(agent, Dataset.from_jsonl("cases.jsonl"),
                    [Exact(), ToolTrajectory(order="any"), MaxCost(0.05)], concurrency=4).run_sync()
print(report.pass_rates())          # {'exact': 0.9, 'tool_trajectory': 1.0, 'max_cost': 1.0}
open("report.xml", "w").write(report.to_junit())
changes = report.diff(previous_report)       # regressions, fixes, pass-rate, cost and latency deltas
```

A case is one JSON object per line: `{"id": "c1", "input": "...", "expected": "...", "tags": ["smoke"],
"principal": {"id": "u1", "roles": ["care"]}, "metadata": {"expected_calls": ["lookup_order"]}}`. Evaluators that need
an expectation skip cases without one (skipped results are not counted). A run that raised (a tripped guardrail, a
failed run) is an outcome: the case fails unless an evaluator such as `GuardrailOutcome("block")` expected it.
`atliq eval cases.jsonl --target pkg.module:agent` does the same from the command line and exits 1 on failures.

`LLMJudge` asks a model for `{"score": 0..1, "reason": "..."}`; it is only as good as its rubric and model.

## Path tests for spec workflows

```python
from atliq.testing.paths import enumerate_paths, run_path, executed_steps

for path in enumerate_paths(spec):                       # every cycle-free path from start to an end step
    result = await run_path(workflow, path, spec=spec)   # mock model, scripted tools, forced branches and approvals
    assert executed_steps(result) == path.steps
```

`run_path` answers each `llm`/`agent` step from a script (JSON samples built from the step's output schema), gives
every tool a result containing the fields the templates read, and forces branch choices and approval decisions through
`workflow.override(branch_choices=..., approval_decisions=...)`. It proves that each route through the graph runs; it
does not judge the quality of model answers. Exported projects contain one such test per path.

## pytest plugin

`atliq-sdk` registers `atliq.testing.pytest_plugin` (entry point `pytest11`): the `mock_model` fixture (a factory) and
`run_agent(agent, input, script=[...])`.
