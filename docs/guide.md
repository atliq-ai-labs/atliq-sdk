# Guide

How the pieces of the SDK fit together. Each section links to the page that covers it in depth.

## One engine, two products

Atliq AgentBuilder and Atliq Enterprise RAG are UI-and-hosting wrappers around this SDK. They import the agent,
workflow and RAG engines from `atliq` and never reimplement them, so:

- anything a product can do with a spec, code can do with the SDK (a spec is a document the SDK loads:
  `Workflow.from_spec`, `Pipeline.from_spec`);
- the reverse holds for *spec-compatible* constructs only: a workflow made of template strings, catalog guardrails,
  `Budget` and `ApprovalPolicy` objects and tools referenced by name can be written back as a spec
  (`to_spec()`); one that uses a Python callable raises `NotSpecCompatible(path)`;
- **Export** renders a repository that runs the same code, and a golden test checks that the exported project
  produces the same events as the engine run directly.

```text
              code you write                          products
   Agent / Workflow / Pipeline  ──── spec ────►  AgentBuilder / Enterprise RAG
        atliq.agents  atliq.rag                  (editors + hosting on top of the same engine)
        atliq.guardrails  atliq.testing                  │
              ▲                                          │ Export (atliq.export)
              └────────── project repository ◄───────────┘   deploy (atliq deploy / Client.projects)
```

## The packages

| Package | What it is |
|---|---|
| `atliq.agents` | `Agent`, tools, models, sessions, checkpoints, approvals, budgets, `Workflow`, the AgentBuilder `Client` and `RemoteAgent` ([agents.md](agents.md)) |
| `atliq.rag` | `Pipeline`, the stages, hooks, the Enterprise RAG `Client` and `HostedPipeline` ([rag.md](rag.md)) |
| `atliq.guardrails` | The guardrail model and the catalog ([guardrails.md](guardrails.md)) |
| `atliq.connectors` | Extension interfaces, the registry, conformance suites ([custom-connectors.md](custom-connectors.md)) |
| `atliq.testing` | Mocks, datasets, evaluators, retrieval metrics, path tests ([testing.md](testing.md)) |
| `atliq.tracing` | OpenTelemetry and console tracers |
| `atliq.export` | Project renderers (agent and pipeline) |
| `atliq.runner` | The process the platform starts inside a project ([deploying.md](deploying.md)) |
| `atliq.cli` | The `atliq` command |

## Choosing a shape

| You want | Use |
|---|---|
| A model that calls your functions, in a loop | `Agent` with `@agent.tool` |
| A fixed process with model steps, branches and human approval | `Workflow` (code) or a spec (YAML) |
| To call an agent that runs on AgentBuilder | `Client.agent(id)` → `RemoteAgent` (same `AgentLike` interface) |
| Retrieval over documents | `Pipeline` locally, `HostedPipeline` for a hosted collection; give agents a `KnowledgeTool` |
| Per-user access to hosted documents | Document metadata + a `MandatoryFilters` hook ([access-control.md](access-control.md)) |
| Something the SDK does not have (a source, a retriever, a toolkit) | A connector ([custom-connectors.md](custom-connectors.md)) |

`Agent`, `Workflow` and `RemoteAgent` all satisfy `AgentLike` (`run`, `run_sync`, `run_stream`, `resume`), so evaluation
code, the CLI and your application can treat them alike.

## Principles you can rely on

- **Production-minded defaults.** Retries are opt-in; idempotency keys are always derived and sent for tools that can change
  state; secrets are never logged; no network calls at import or beyond what you configured; deterministic given a model
  and seed.
- **Durable by construction.** A run's state is JSON. A run that needs approval returns instead of blocking, and resumes in
  another process without repeating finished work.
- **Everything is testable offline.** A mock model, scripted tools, a fake clock and path tests need no network.
- **Typed.** `mypy --strict` clean, Pydantic models for every payload that crosses a process boundary.

## Where the SDK stops

The SDK documents what exists. Each platform publishes a Known limitations page for what it does not do (for example,
hosted Enterprise RAG and spec agents run built-in connectors only, and custom hooks run client-side). The pages here do not
repeat those lists; check them before designing around a platform feature.
