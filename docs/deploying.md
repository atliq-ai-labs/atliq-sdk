# Deploying to Atliq AgentBuilder

This guide covers three things: **deploying a code project** to AgentBuilder, **calling agents that are deployed there**, and **exporting** an agent back into a repository. It also documents the **runner protocol** the platform uses to execute a deployed project, and the **command line**.

AgentBuilder runs the same engine as this SDK, so an agent behaves the same locally, in an exported project and on the platform. What the platform does not do is listed on AgentBuilder's *Known limitations* page.

Contents: [Projects](#projects) · [Deploy](#deploy) · [Hosted agents](#hosted-agents-client-and-remoteagent) · [Runner protocol](#the-runner-protocol) · [Export](#export) · [Command line](#command-line) · [The platform API](#the-platform-api)

## Projects

A code project is a directory:

```text
refund-helper/
  atliq.toml            manifest
  requirements.lock     fully pinned, hashed (for example `uv pip compile --generate-hashes`)
  pyproject.toml
  src/refund_helper/agent.py     builds the Agent or Workflow and exposes it as `agent`
  spec/  tests/  ...
```

`atliq init agent <dir>` creates one with a working example and tests.

### The manifest `atliq.toml`

```toml
[project]
kind = "agent"                      # agent | pipeline
name = "refund-helper"              # slug: a-z, 0-9 and '-', 3 to 48 characters
entrypoint = "refund_helper.agent:agent"   # module:attribute (attribute may be dotted)
description = "Checks an order and issues a refund, with approval above a limit."

[sdk]
version = "1.0"

[runtime]
python = ">=3.10"
memory_mb = 256
timeout_s = 600                     # wall-clock limit of one run, enforced by the runner
egress = ["tools:8810", "rag:8701"] # host:port pairs the project may call (advisory unless the platform enforces it)
env = ["TOOLS_URL", "RAG_KEY"]      # variable names the platform injects from its secrets store
```

`atliq.agents.projects.load_manifest(dir)` parses and validates it and reports every problem at once (`ConfigurationError`, code `INVALID_MANIFEST`). The entrypoint object must be an `Agent`, a `Workflow` or anything implementing `AgentLike` (a `run` method).

## Deploy

```powershell
atliq deploy ./refund-helper --wait
```

or in code:

```python
from atliq.agents import Client

ab = Client(base_url="http://localhost:8702", api_key="...")
deployment = await ab.projects.deploy("./refund-helper")     # a directory, a .zip path or zip bytes
deployment = await deployment.wait(timeout=600)              # raises JobFailed if the build failed
```

Deploy does three things:

1. **Validates** the project (`atliq.agents.projects.validate_project`): the manifest is valid, `requirements.lock` exists, the entrypoint module exists under `src/`, and the entrypoint **imports**. The dry import runs in a **subprocess** (`python -I`, only the project's `src` on the path, a scrubbed environment, a 60 s timeout, the project's own `.venv` interpreter when there is one) because a project is untrusted code: it never runs inside the process that deploys it. `--skip-import-check` (or `validate=False`) skips only that last step. An invalid project is never uploaded.
2. **Packages** a zip (`package_project`). It excludes `.git`, `.venv`, `__pycache__`, `*.pyc`, `.env`, `tests/` and `.github/` (the last two only at the project root). The archive is **deterministic** (sorted entries, fixed timestamps and permissions: the same files always give the same bytes) and limited to **50 MB** (`ConfigurationError`, code `PROJECT_TOO_LARGE`).
3. **Uploads** it with `POST /v1/projects` (multipart: `archive` and `name`). The platform builds a virtual environment from the lock file and registers the project's agent under `project.name`. The response is a `Deployment` (`id` of the project, `name`, `version`, `status`).

`deployment.wait()` polls the project's versions until the new one (`queued`, `building`, then `ready` or `failed`) is `ready`; `JobFailed` carries the build error and `RunTimeout` means the timeout elapsed first. The build log of a version (default: the live one) is its `build_log`:

```powershell
atliq logs <project-id> --version 3
```

## Hosted agents: `Client` and `RemoteAgent`

`Client` mirrors the AgentBuilder API, one method per endpoint, with **no client-side validation** of request contents: the server's answer is the validation (`ValidationError` for a 422).

| Group | Methods |
|---|---|
| Service | `health()`, `version()` |
| Agents | `agents.create` (a mapping, a model or YAML text), `.list`, `.get`, `.replace(id, definition, note=None)` (the next version is **live at once**), `.delete`, `.versions`, `.get_version`, `.rollback`, `.validate`, `.export(id, dest=None, version=None, include_run_samples=False)` |
| Runs | `runs.create(agent_id, input, conversation_id=None, metadata=None, principal=None, wait=None, idempotency_key=None)`, `.get`, `.list(agent_id, status, created_after)`, `.steps`, `.cancel`, `.resume` (a failed project run), `.logs` (a project run's runner log), `.events` (async iterator), `.wait(id, timeout, poll_interval)` |
| Approvals | `approvals.list`, `.get`, `.decide(id, decision, comment=None, edits=None)`: the approver is the calling key |
| Tools and secrets | `tools.create/list/get/update/delete/test/refresh` (tools are addressed by name), `secrets.put/list/delete` |
| Projects | `projects.deploy`, `.list`, `.get`, `.delete`, `.versions`, `.get_version`, `.rollback(id, version)`, `.logs(id, version=None)` |
| Other | `conversations.create(agent_id)/get`, `models.list`, `budgets.list` |

A run's `status` is `queued`, `running`, `waiting_approval`, `succeeded`, `failed` or `cancelled` (`Run.terminal`, `Run.awaiting_approval`). Lists return `Page` objects (`items`, `next_cursor`); pass `next_cursor` back as `cursor`. Responses are Pydantic models that keep fields this SDK version does not know about. `client.sync()` returns a synchronous view (`client.sync().runs.get("r1")`).

Errors map to these exceptions: `AuthError` (401), `ForbiddenError` (403, with `required_role`), `NotFoundError` (404), `ConflictError` (409, for example `ALREADY_DECIDED`), `ValidationError` (422, `details` is the server's list), `RateLimitError` (429, `retry_after`), `ServerError` (5xx, including `LLM_UNAVAILABLE`), `ConnectionFailed` and `Timeout` (the request did not complete). **Nothing is retried** unless you pass `retry=RetryPolicy(...)`; `Retry-After` is then respected.

`client.agent(id)` returns a `RemoteAgent`, which implements `AgentLike` like a local `Agent` and a `Workflow`:

```python
from atliq.agents import Principal

remote = ab.agent("refund-helper")
run = await remote.run({"order_id": "O-1042"}, principal=Principal("u7", roles=["care"]), wait=20)
run.status, run.output                  # the server waited up to 20 s

handle = await remote.run({"order_id": "O-1043"})   # no wait: poll
finished = await handle.result(timeout=120)         # also returns when the run is waiting_approval

async for event in remote.run_stream({"order_id": "O-1044"}):
    ...                                              # typed events; RawEvent for types this SDK does not know

await remote.resume(run.id, decisions=[ApprovalDecision(approval_id=..., decision="approve",
                                                        approver=Principal("u9", roles=["finance_lead"]))])
# over the wire the approver is the API key of the client, not the decision's `approver`
```

`run` always returns a `RunHandle` (attribute access reads the latest run record; `.result()` polls). `deps`, `budget` and `run_id` cannot cross the wire and raise `TypeError`; `session=` is the conversation id. `resume` submits each decision through `approvals.decide` as the client's own API key (the platform takes the approver's name and roles from the key, so a decision's `approver` is not sent, and a key without the required role gets `ForbiddenError` `APPROVER_NOT_ALLOWED`); the platform keeps the run state, so only the run id is needed.

## The runner protocol

`python -m atliq.runner --manifest atliq.toml [--memory-mb N] [--cpu-seconds N] [--max-open-files N]` is the process the platform starts **inside a project's environment**. It handles **one request per process** (the platform starts a fresh runner per run or per resume) and speaks newline-delimited JSON on stdin and stdout. Every message has `"v": 1` and `"type"`; fields the receiver does not know are ignored.

| Direction | `type` | Fields |
|---|---|---|
| runner to platform | `ready` | `agent`, `sdk_version` |
| platform to runner | `run` | `run_id`, `input`, `principal`, `metadata`, `session_id?`, `state?`, `decisions?` (when resuming) |
| runner to platform | `event` | `event` (a run event) |
| runner to platform | `checkpoint` | `state` (a `RunState`); the platform stores it |
| runner to platform | `paused` | `state`, `approvals` |
| runner to platform | `finished` | `result` (`status`, `output`, `usage`, `cost`, `guardrails`) |
| runner to platform | `error` | `code`, `message`, `retryable` |
| runner to platform | `log` | `level`, `message` |
| platform to runner | `cancel` | none |

Typed models and `encode`/`decode` are in `atliq.runner.protocol`.

**Lifecycle.** The runner loads the manifest, scrubs the environment, applies limits, imports the entrypoint, sends `ready`, then reads **one** `run` line. A `run` without `state` starts a run. A `run` **with `state`** (and the `decisions` collected for its pending approvals) resumes it: completed tool calls are never repeated, and a tool that was in flight when a process died runs again with the same idempotency key. The runner replaces the entrypoint's checkpointer with one that emits a `checkpoint` message after every model turn and every completed tool call. It ends with `paused` (the run needs approvals; `state` goes into the next `run` message), `finished` (completed), or `error`.

**Errors and exit codes.** `error.code` is the exception's code when it has one (`MODEL_ERROR`, `BUDGET_EXCEEDED`, `GUARDRAIL_TRIPPED`, `APPROVAL_REJECTED`...) and otherwise `ENTRYPOINT_FAILED`, `INVALID_MANIFEST`, `PROTOCOL_ERROR`, `NO_REQUEST`, `CANCELLED` or `RUN_TIMEOUT`. Exit code `0` after `paused` or `finished`, `1` after a failed run or entrypoint, `2` for a bad manifest or request.

**Cancel and timeout.** A `cancel` message on stdin (accepted at any time after the `run` message) cancels the run and ends with `error` code `CANCELLED`. The manifest's `runtime.timeout_s` is a wall-clock limit on the request; at the limit the run is cancelled with `RUN_TIMEOUT`. Pausing for an approval ends the process, so approval waits never count.

**stdout is protocol-only.** Anything the project prints becomes a `log` message, and file descriptor 1 is redirected to stderr so even C-level writes cannot corrupt the stream.

**Environment.** The environment is scrubbed to: the variables named in `runtime.env`, variables prefixed `ATLIQ_` (the ones the platform adds), and the system variables the interpreter needs (`PATH`, `SYSTEMROOT`, `TEMP`, `HOME`, locale variables and a few more). The runner logs how many variables it removed, never their values.

**Limits.** `--memory-mb` (`RLIMIT_AS`), `--cpu-seconds` (`RLIMIT_CPU`) and `--max-open-files` (`RLIMIT_NOFILE`) are applied with `resource.setrlimit` where the OS has it; limits above the hard limit are clamped to it. On platforms without the `resource` module (Windows) each requested limit is reported as a `log` message with level `warning` and is **not** applied.

> This is process isolation for the platform's convenience, **not a security boundary**.

## Export

An AgentBuilder agent can be turned into a complete project repository that runs the same engine:

```powershell
atliq export agent refund-helper --out ./refund-helper
```

or `await ab.agents.export("refund-helper", dest="./refund-helper")`, which downloads the project zip and unpacks it (entries that would escape the destination directory are refused). The layout is the one `atliq init agent` creates (manifest, `agent.py`, `tools.py`, `spec/agent.yaml`, tests, Dockerfile, CI). Pipelines export the same way with `atliq export pipeline <collection> --out DIR [--include-documents]`.

`atliq.export.render_agent_project(spec, name, settings)` is the one implementation behind all of these. The platform passes what it knows about the spec in `settings`:

| Key | Meaning |
|---|---|
| `tools` | `{name: definition}` for the registry tools the spec uses. `type` is `rest` (default), `mcp` or `knowledge`; every type takes `side_effects`, `idempotent`, `timeout_s`, `retry` (`{max_attempts, backoff_s, retry_on}`), `approval` (a policy as in a spec) and `forward_principal`. `rest`: `method`, `url` (a template; without it `path` is relative to `TOOLS_URL`), `headers`, `query`, `body`, `response_path`, `input_schema`. `mcp`: `url`, `headers`, `tool` (wrap one MCP tool under the registry name) or `discovered` (the server's tools, exposed as `<name>.<tool>`). `knowledge`: `base_url`, `api_key_secret`, `collection`, `top_k`, `filters`. Without a definition a tool is `POST {TOOLS_URL}/<name>`. |
| `models` | `{alias: {base_url, model, supports_json_schema}}`: defaults for `settings.py`. `ATLIQ_MODEL_BASE_URL`, `ATLIQ_MODEL_API_KEY` and `ATLIQ_MODEL_<ALIAS>` override them. |
| `run_samples` | Inputs of recent successful runs (at most 20, never outputs) added to `tests/evals/dataset.jsonl`; the offline smoke test runs only the `smoke` case. |
| `prices`, `egress`, `memory_mb`, `timeout_s`, `python`, `sdk_version`, `connector_packages` | Budget prices per alias and the manifest's runtime and dependency fields. |

A `{{ secrets.name }}` template in a tool definition becomes the environment variable `NAME` (read in `settings.py`, listed in `.env.example` and in the manifest's `[runtime] env`); **secret values are never written to the project**. A tool with `forward_principal` adds `PRINCIPAL_SIGNING_KEY` (base64) and a signer built from it; the project's tests get a throwaway key from `tests/conftest.py`. The model endpoint variables (`ATLIQ_MODEL_*`) are set by the platform for deployed projects, so they are in `.env.example` but not in the manifest. Invalid tool settings (an unparsable retry or approval policy, an MCP tool with nothing discovered) fail at export time, not at the first run.

## Command line

Install with `pip install 'atliq-sdk[cli]'`.

| Command | Behaviour |
|---|---|
| `atliq login --base-url URL --api-key KEY [--service agents\|rag]` | Stores credentials in `~/.atliq/config.toml` (mode 600 on POSIX; `$ATLIQ_HOME` relocates it). Prompts for missing values; the key is never printed. |
| `atliq init agent\|pipeline <dir>` / `atliq init connector <kind> <dir>` | Scaffolds a project. Refuses a non-empty directory without `--force`. |
| `atliq run <entrypoint> --input JSON` | Runs a project's agent locally (`module:attribute` or a project directory). Exit code `0` completed, `3` paused for approval, `1` failed. |
| `atliq eval <dataset.jsonl> --target <entrypoint> [--out FILE] [--junit FILE]` | Runs an evaluation, prints a table, exit code `1` when a case fails. |
| `atliq spec validate <file>` | Validates an agent or pipeline spec offline (chosen by `kind`); exit code `1` when invalid. |
| `atliq export agent <id> --out DIR` / `atliq export pipeline <collection> --out DIR [--include-documents]` | Downloads and unpacks a project export. |
| `atliq deploy <dir> [--name N] [--wait]` | Validates, packages and uploads a project. |
| `atliq logs <project> [--version N] [--follow]` | Prints a project's build and run logs. |
| `atliq connectors list [--kind K]` / `atliq connectors info <name> [--kind K]` | Lists installed connectors; shows one connector's configuration schema. |
| `atliq version` | Prints the SDK version. |

**Credentials** are resolved per service: environment variables first (`ATLIQ_AB_URL` and `ATLIQ_AB_KEY` for AgentBuilder, `ATLIQ_RAG_URL` and `ATLIQ_RAG_KEY` for Enterprise RAG), then the stored config.

`atliq run` and `atliq eval` import the project in the current process: only run projects you trust. `atliq deploy` never does; it dry-imports in a subprocess.

## The platform API

`Client` follows the AgentBuilder API. Requests: `POST /v1/agents/{id}/runs` takes `{input, principal?, conversation_id?, metadata?, wait?}` and the `Idempotency-Key` header (a repeated key returns the original run); `POST /v1/approvals/{id}/decision` takes `{decision, comment?, edits?}`; `PUT /v1/agents/{id}` takes the document itself (`?note=`); tools are addressed by name and updated with `PUT`; `POST /v1/projects` is multipart with `archive` and `name`. Lists are `{"data": [...], "next_cursor": ...}`. Non-2xx bodies are `{"error": {"code", "message", "request_id", "details"}}`; a 403 carries `details.required_role` for `FORBIDDEN`.

Where the SDK interprets rather than mirrors:

* **Events.** The platform's server-sent events have dotted types (`step.started`, `approval.requested`, `run.status`...). The client maps a type it has a model for to the SDK event of the same name with underscores (`step_started`); everything else, including `run.status`, is a `RawEvent`. The iterator ends after `run_finished`, or after a `run.status` event that says the run finished or is `waiting_approval` (call `events` again after the decision).
* **Build logs.** A project version's log is the `build_log` of `GET /v1/projects/{id}/versions/{n}`; `projects.logs` reads it (default: the live version, else the newest). A run's runner log is `runs.logs`.
* **Deployment.** The `POST /v1/projects` response is read for `id`, `name` and a version (`version`, or the highest of its `versions`); without one, `Deployment.wait` waits for the newest version.
* **Run filter.** `approvals.list(run_id=...)` sends `run_id` and also narrows the returned page to it, because the API documents `status` and `agent_id` filters only.
* **Unknown fields.** Responses are models that keep fields this SDK version does not know about.

**Runner.** The platform starts `python -m atliq.runner` with `--memory-mb` and `--cpu-seconds`, stores the `state` of the last `checkpoint` or `paused` message, and supplies `state` and `decisions` in the `run` message of the next process. Variables it adds to the runner's environment start with `ATLIQ_` (`ATLIQ_RUN_ID`, `ATLIQ_AGENT`, `ATLIQ_MODEL_BASE_URL`, `ATLIQ_MODEL_API_KEY`); an exported agent project reads the model endpoint from the last two.
