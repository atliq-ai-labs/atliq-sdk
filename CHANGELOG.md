# Changelog

Semantic versioning. Public names are listed in each package's `__all__`.

## 1.0.0

First release.

### Agents (`atliq.agents`)
- `Agent` with a typed tool decorator (schema from type hints and Google/NumPy docstrings), swappable models
  (`OpenAICompatible`, `CallableModel` with a text ReAct mode, `FallbackModel`, `RetryingModel`, `RateLimitedModel`,
  `MockModel`), structured output (native JSON schema or a `final_result` tool, with re-prompting), events and
  streaming, sessions with compaction.
- Durable runs: JSON `RunState`, file/SQLite/Postgres checkpointers, approval policies (predicates, roles, counts,
  separation of duties, expiry, edits) with pause and resume across processes.
- Budgets per run and through ledgers (memory/SQLite/Postgres), opt-in retries, derived idempotency keys, run-level
  idempotency, principal forwarding (signed JWS) to REST and MCP tools, OpenTelemetry GenAI spans.
- REST, MCP (built-in Streamable HTTP client) and knowledge tools.
- `Workflow`: the graph engine behind AgentBuilder specs (`llm`, `agent`, `tool`, `branch`, `approval`, `end` steps,
  sandboxed templates), `from_spec`/`to_spec`, `validate_spec`, the shipped `agent.schema.json`.
- `Client`, `RemoteAgent` and `projects.deploy` for AgentBuilder, following its API (runs are created on
  `POST /v1/agents/{id}/runs`, statuses `queued`, `running`, `waiting_approval`, `succeeded`, `failed`,
  `cancelled`; approvals are decided as the calling key; tools are addressed by name).
- `RestTool` templates (`{{ args.x }}`, `{{ secrets.x }}`) in the URL, headers, query and body, `query` and
  `response_path` options; `MockModel()` default responder (the mode AgentBuilder's mock provider uses);
  `ensure_schema()` on the Postgres stores; `gen_ai.agent.id` and `gen_ai.agent.version` span attributes.
- `render_agent_project` takes the platform's tool definitions (`rest`, `mcp`, `knowledge`), secrets as
  environment variables, model defaults and run samples.

### RAG (`atliq.rag`)
- Programmable pipelines: sources, parsers, chunkers, enrichers, embedders, indexes (pgvector, in-memory), retrievers
  (hybrid, vector, keyword, hosted, fusion), query transforms, rerankers, numbered-citation answers.
- One filter DSL evaluated in Python and translated to SQL; hooks and policies (`MandatoryFilters`, `PostFilter`,
  `ResultLimit`, `Dedupe`) that work on local and hosted pipelines.
- Enterprise RAG `Client` and `HostedPipeline`; pipeline spec and `pipeline.schema.json`.

### Guardrails, connectors, testing, export, CLI
- Guardrail model and catalog: `pii`, `prompt_injection`, `topic`, `content_safety`, `grounding`, `schema`, `regex`,
  `max_length`, `secrets`, `tool_allowlist`, `tool_args`, custom guardrails.
- Connectors: ten kinds, entry-point discovery, conformance test suites, scaffolding.
- Testing: mocks, fake clock, datasets, evaluators, `EvalRunner` (JSON and JUnit), retrieval metrics, a pytest plugin,
  path tests for spec workflows.
- Export of complete agent and pipeline project repositories (deterministic), the project runner, and the `atliq`
  command line.
