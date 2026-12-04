# atliq-sdk

The Python framework and client library of Atliq AI. It does four jobs:

1. **Build agents in code**, with the ergonomics of a minimal library (a decorator for tools, a model you can swap,
   one call to run) and what production needs: typed tools and outputs, sessions, durable runs, approval policies,
   budgets, idempotency, guardrails, tracing and tests.
2. **Talk to agents deployed on Atliq AgentBuilder**, and upload code projects to it.
3. **Build and customise RAG pipelines** programmatically, locally or around pipelines hosted on Atliq Enterprise RAG.
4. **Be the engine of both products.** AgentBuilder and Enterprise RAG are UI-and-hosting wrappers around this SDK; they
   run the same engine, and *Export* renders a complete project repository that runs the same code.

Python 3.10 and later. Fully typed (`py.typed`, `mypy --strict` clean), async first with synchronous wrappers, no
network calls except the ones you configure, retries only when you ask for them.

## Install

```bash
pip install atliq-sdk                 # agents, workflows, guardrails, testing
pip install "atliq-sdk[all]"          # everything below except docling
```

| Extra | Adds |
|---|---|
| `postgres` | `PostgresSessionStore`, `PostgresCheckpointer`, `PostgresBudgetLedger` |
| `rag` | pgvector index, FastEmbed, PDF/Word/HTML/Markdown/Excel parsers |
| `docling` | layout and table aware parsing (not in `all`) |
| `mcp` | the official MCP SDK (the built-in MCP client does not need it) |
| `otel` | OpenTelemetry SDK and OTLP exporter |
| `cli` | the `atliq` command (`typer`, `rich`) |

## A five-minute agent

Everything below runs offline in [`examples/`](examples) (a scripted mock model stands in for the real one). To use a
real model, pass `OpenAICompatible(base_url="http://localhost:4000/v1", api_key="...", model="default")`.

**Tools and a typed answer**

```python
from pydantic import BaseModel
from atliq.agents import Agent
from atliq.agents.models import OpenAICompatible

class Decision(BaseModel):
    refund: bool
    amount: float
    reason: str

agent = Agent(
    model=OpenAICompatible(base_url="http://localhost:4000/v1", api_key="...", model="default"),
    instructions="Decide whether to refund the order.",
    output_type=Decision,
)

@agent.tool
def get_order(order_id: str) -> dict:
    """Look up an order.

    Args:
        order_id: The order identifier.
    """
    return {"id": order_id, "total": 1299.0}

result = agent.run_sync("Order O-1042 arrived damaged.")
print(result.output)          # Decision(refund=True, amount=1299.0, reason='arrived damaged')
```

The schema comes from the type hints and docstring; invalid arguments and invalid output go back to the model
(`output_retries`) instead of crashing the run.

**Pause for approval, resume anywhere**

```python
from atliq.agents import ApprovalDecision, ApprovalPolicy, Approvers, Arg, Principal, Rule, tool
from atliq.agents.approvals import Tool
from atliq.agents.checkpoint import FileCheckpointer

@tool(side_effects="write")
async def request_refund(ctx, order_id: str, amount: float) -> dict:
    """Request a refund."""
    return await payments.refund(order_id, amount, idempotency_key=ctx.idempotency_key)

policy = ApprovalPolicy(rules=[
    Rule(Tool("request_refund") & Arg("amount").gt(5000),
         Approvers(roles=["finance_lead"], count=1, separation_of_duties=True)),
])
agent = Agent(model, tools=[request_refund], approvals=policy, checkpointer=FileCheckpointer("runs/"))

run = await agent.run("Refund O-1042", principal=Principal("u7", roles=["care"]))
assert run.status == "awaiting_approval"                       # nothing was refunded yet
done = await agent.resume(run.run_id, decisions=[              # same process, or a different one
    ApprovalDecision(approval_id=run.approvals[0].approval_id, decision="approve",
                     approver=Principal("f1", roles=["finance_lead"]))])
```

The run state is plain JSON, completed tool calls are never repeated, and a tool interrupted by a crash runs again with
the *same* idempotency key.

**A budget and two guardrails**

```python
from atliq.agents import Budget
from atliq.agents.models import PriceTable
from atliq.guardrails import PII, Guardrails, PromptInjection

agent = Agent(
    model, tools=[get_order],
    budget=Budget(max_cost=0.50, max_total_tokens=50_000),
    price_table=PriceTable({"default": (3.0, 15.0, "USD")}),   # per million tokens; no built-in prices
    guardrails=Guardrails(input=[PromptInjection(), PII()], output=[PII()]),
)
```

`BudgetExceeded`, `GuardrailTripped` and `MaxIterationsExceeded` are ordinary exceptions; ledgers share limits across
runs and processes (a tenant per day, for example). See [docs/agents.md](docs/agents.md) and
[docs/guardrails.md](docs/guardrails.md).

**Workflows.** The same engine runs graphs of `llm`, `agent`, `tool`, `branch`, `approval` and `end` steps, built in code
or loaded from the YAML spec that AgentBuilder edits (`Workflow.from_spec`). See [examples/workflow.py](examples/workflow.py).

## A five-minute RAG pipeline

**Local**

```python
from atliq.rag import (FolderSource, StructureChunker, FastEmbedEmbedder, PgVectorIndex,
                       HybridRetriever, Pipeline)

pipeline = Pipeline(
    name="handbook",
    chunker=StructureChunker(max_tokens=480, overlap=64),
    embedder=FastEmbedEmbedder("BAAI/bge-small-en-v1.5"),
    index=PgVectorIndex(dsn="postgresql://...", collection="handbook"),
    retriever=HybridRetriever(top_k=8),
)
await pipeline.ingest(FolderSource("./docs"))
hits = await pipeline.query("refund window for annual plans", filters={"doc_type": "policy"})
```

**Hosted, with a mandatory per-user filter**

```python
from atliq.agents import Principal
from atliq.rag import Client, MandatoryFilters, PipelineContext

rag = Client(base_url="http://localhost:8701", api_key="...")
pipe = rag.pipeline("handbook")                      # a HostedPipeline; same interface as a local Pipeline
pipe.hooks.pre_query.append(
    MandatoryFilters(lambda ctx: {"allowed_roles": {"any_of": [*ctx.principal.roles, "public"]}}))
ctx = PipelineContext(principal=Principal("u7", roles=["staff"]))
hits = await pipe.query("refund window", ctx=ctx)    # the filter cannot be forgotten or overridden
```

Hooks run client-side, on local and hosted pipelines alike; custom code never runs inside the hosted service. Give an agent
a pipeline with `KnowledgeTool(pipe)`. Offline versions: [examples/rag_local.py](examples/rag_local.py) and
[examples/rag_hosted.py](examples/rag_hosted.py); the guide is [docs/rag.md](docs/rag.md) and the access-control pattern
is in [docs/access-control.md](docs/access-control.md).

## Deploy a project to AgentBuilder

```bash
atliq login --base-url http://localhost:8702 --api-key "$KEY" --service agents
atliq init agent refund-helper          # a project with a working example and tests
cd refund-helper && make test           # offline: a mock model and scripted tools
atliq deploy . --name refund-helper --wait
atliq logs refund-helper --follow
```

`atliq deploy` validates `atliq.toml` and the entrypoint, packages the project (no `.git`, `.venv`, `.env`, `tests/`),
and uploads it; the platform builds an environment from `requirements.lock` and runs the agent with the same
`python -m atliq.runner` protocol you can use yourself. From code: `Client(...).projects.deploy("./refund-helper")`.
Details: [docs/deploying.md](docs/deploying.md).

## Export from the UI

*Export* in AgentBuilder and in Enterprise RAG renders a complete repository from a spec document:
`spec/agent.yaml` (or `spec/pipeline.yaml`), the code that loads it, tests (one per workflow path), a Dockerfile, a
compose file, a Makefile and CI. The same renderer is available as `atliq export agent <id> --out DIR` and
`atliq export pipeline <collection> --out DIR [--include-documents]`, and as a library:
`atliq.export.render_agent_project(spec)`. An exported project runs the same engine, so with a mock model it produces the same
steps, tool calls, approvals and output as the platform (this is tested for every example spec).

## Command line

`atliq login`, `init agent|pipeline|connector`, `run`, `eval`, `spec validate`, `export`, `deploy`, `logs`, `connectors
list|info`, `version` (extra `cli`).

## Testing your agents

`MockModel`, `ScriptedTool`, `FakeClock`, datasets and evaluators, `EvalRunner` (JSON and JUnit reports), retrieval
metrics (`RecallAtK`, `MRR`, `NDCGAtK`...), a pytest plugin and path tests for spec workflows: [docs/testing.md](docs/testing.md).

## Extending the SDK

Sources, parsers, chunkers, embedders, indexes, retrievers, rerankers, models, toolkits and guardrails are *connectors*:
classes discovered by name through the `atliq.connectors` entry-point group, with conformance test suites.
[docs/custom-connectors.md](docs/custom-connectors.md). Custom connectors run in your application, in exported projects and in
AgentBuilder code projects; hosted Enterprise RAG and spec agents on AgentBuilder run built-in connectors only.

## Documentation

| | |
|---|---|
| [docs/guide.md](docs/guide.md) | Concepts and how the pieces fit |
| [docs/agents.md](docs/agents.md) | Agents, tools, models, approvals, budgets, workflows, specs |
| [docs/rag.md](docs/rag.md) | Pipelines, stages, hooks, hosted collections |
| [docs/guardrails.md](docs/guardrails.md) | The catalog, with options and limits |
| [docs/testing.md](docs/testing.md) | Mocks, evaluations, path tests |
| [docs/deploying.md](docs/deploying.md) | Projects, deploy, the runner protocol |
| [docs/custom-connectors.md](docs/custom-connectors.md) | Writing and packaging connectors |
| [docs/access-control.md](docs/access-control.md) | Per-user access for hosted pipelines |
| [docs/reference.md](docs/reference.md) | Signatures (generated from the code) |

These pages describe what exists. What the platforms do not do is listed on each product's Known limitations page.

## Development

```bash
make install     # editable install with all extras and the dev tools
make all         # ruff, mypy --strict, pytest
make cover       # coverage, fails under 85%
make integration # needs Docker and/or live platform containers
```

Integration tests are marked `integration` and read `ATLIQ_RAG_URL`, `ATLIQ_RAG_KEY`, `ATLIQ_AB_URL`, `ATLIQ_AB_KEY` (and
`ATLIQ_TEST_PG_DSN` for a Postgres with the pgvector extension); they skip when those are not set.

Version `1.0.0`, semantic versioning. See [CHANGELOG.md](CHANGELOG.md).

## License

MIT. See [LICENSE](LICENSE).
