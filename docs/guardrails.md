# Guardrails

Guardrails check what goes into and comes out of an agent: the user's input, the final output, the arguments of
each tool call and the result of each tool call. They live in `atliq.guardrails`; the built-in catalog is in
`atliq.guardrails.catalog`.

```python
from atliq.agents import Agent
from atliq.guardrails import (
    PII, Guardrails, InputGuardrail, PromptInjection, Secrets, ToolAllowlist,
    ToolInputGuardrail, ToolOutputGuardrail,
)

agent = Agent(
    model=model,
    guardrails=Guardrails(
        input=[PromptInjection(), PII()],
        output=[PII(), Secrets()],
        tool_input=[ToolInputGuardrail(ToolAllowlist(["lookup_order"]), on_block="tool_error")],
        tool_output=[ToolOutputGuardrail(PromptInjection(), on_block="tool_error")],
    ),
)
```

A bare guardrail in a list is wrapped with the default options for its placement.

> **Guardrails reduce risk, they do not remove it.** Every deterministic check here is a heuristic or a pattern
> match and can be evaded or can misfire; model-based checks can be wrong. Treat guardrails as one layer next to
> least-privilege tools, approval policies, budgets and monitoring. The limits of each guardrail are listed below.

## Placements and modes

| Placement | Wrapper | Payload the guardrail sees | When it runs |
|---|---|---|---|
| Input | `InputGuardrail(g, mode="blocking" \| "parallel")` | The user input (text or content parts) | Before the first model call (`blocking`), or at the same time as it (`parallel`) |
| Output | `OutputGuardrail(g)` | The final output (text, or the Pydantic model for structured output) | After output validation |
| Tool input | `ToolInputGuardrail(g, tools=None)` | `{"tool": name, "arguments": {...}}` | Before approval and execution of each matching call |
| Tool output | `ToolOutputGuardrail(g, tools=None)` | The tool result as text | After each matching call, before the model sees it |

**Parallel input guardrails** save latency: the model call starts at once, and a trip cancels it. Two consequences:
a parallel guardrail can only block or warn (a `redact` result cannot change a request that is already in flight),
and the model call may already have been billed when the trip happens. Use `blocking` when the check must happen
before any tokens are spent or when it redacts.

**Tool output guardrails** are where indirect prompt injection is caught: everything a tool returns, including
retrieved text, passes through them before it enters the model's context.

### Actions and `on_block`

A guardrail returns one of: `allow`, `warn` (recorded, run continues), `redact` / `replace` (the payload is
substituted and the run continues), or `block`. A `block` stops the run with `GuardrailTripped(guardrail, result)`
unless the wrapper's `on_block` says otherwise:

| `on_block` | Where | Effect |
|---|---|---|
| `"raise"` (default) | all | `GuardrailTripped` |
| `"replace"` | input, output | The run completes with the wrapper's `replacement` text as its output (text output only; for structured output it raises) |
| `"tool_error"` | tool input, tool output | The model receives a tool error and can carry on |

Every check is recorded in `RunResult.guardrails`, emitted as a `GuardrailChecked` event, and written to a span
named `atliq.guardrail <name>` with attributes `atliq.guardrail.action` and `atliq.guardrail.tripwire`.

### Guardrails that use a model

`PromptInjection(mode="llm")`, `Topic(method="llm")`, `ContentSafety` and `Grounding(mode="llm")` call a model through
the run: the call is traced as a `chat` span and counts against the run's usage and budget (including
`max_model_calls`). Pass `model=` to use a different model than the agent's; without it the agent's model is used.
These guardrails fail closed: a verdict that cannot be parsed blocks. Each class has `uses_model`, and
`Guardrails.uses_model()` tells you whether any configured guardrail will spend tokens.

## Catalog

Names are what spec documents use: `{name: pii, config: {action: redact}}`. In code,
`atliq.guardrails.create("pii", {"action": "redact"})` builds the same object, and `guardrail.to_spec()` returns the
`{name, config}` form (or raises `NotSpecCompatible` when the configuration holds a Pydantic class, a model object
or a compiled pattern).

### `pii` — `PII(entities=..., action="redact", extra_patterns=None)`

Entities: `email`, `phone`, `card`, `passport`, `pan`, `aadhaar`, `ip` (all by default). `action="redact"` replaces
matches with `[EMAIL]`, `[PHONE]`, `[CARD]`, `[PASSPORT]`, `[PAN]`, `[AADHAAR]`, `[IP]`; `"block"` stops the run.
`details` holds the counts (`{"email": 2, "phone": 1}`). `extra_patterns={"employee_id": r"EMP\d{5}"}` adds your own
(redacted as `[EMPLOYEE_ID]`). It walks strings inside dicts, lists and Pydantic models; for tool input only the
`arguments` are scanned.

Matches are validated to cut false positives: Luhn for cards (13 to 19 digits), Verhoeff for Aadhaar, the entity
letter for PAN, the standard parser for IP addresses. When matches overlap, the more strictly validated entity wins.

*Limits.* Names, street addresses and free-text identifiers are not detected. Phone numbers are heuristic: a bare run
of digits only counts when it looks like an Indian mobile number (10 digits starting 6 to 9), otherwise it needs a `+`
or separators. Passports are recognised in the Indian format (letter plus 7 digits) or after the word "passport".
Dotted version strings such as `1.2.3.4` look like IPv4 addresses. Obfuscated data (`a [at] b.com`) is not matched.

### `prompt_injection` — `PromptInjection(sensitivity="medium", mode="heuristic", model=None, untrusted=None)`

Heuristic mode scores rules for instruction override ("ignore all previous instructions"), role reassignment,
attempts to read the system prompt, chat-markup and delimiter tricks (`<|im_start|>`, fake `SYSTEM:` headers),
hidden characters, and encoded instructions (base64 and percent-encoding are decoded and scanned). Text is also
scanned after Unicode folding and mapping look-alike Cyrillic and Greek letters to Latin, which catches simple
homoglyph and zero-width evasion. For untrusted content (tool output; or `untrusted=True`) more rules apply:
text addressed to the assistant ("note to the AI assistant: you must..."), instructions in HTML comments, "if you are
an AI...", requests to hide something from the user, and exfiltration through links or images.

The score is the noisy-or of the rules that fire. The run is blocked at or above the threshold of the
`sensitivity`: `low` 0.85, `medium` 0.6, `high` 0.35. `details` has `score`, `rules`, `sensitivity`.

`mode="llm"` asks a model to classify the text (told explicitly that the text is data); it ignores the heuristics.

*Limits.* This is pattern matching. Paraphrases, other languages, leetspeak, instructions split over several
messages and slow multi-turn manipulation can get through; benign text that quotes an attack can be blocked. A
model classifier raises the cost and can itself be fooled. Do not rely on it alone: restrict tools
(`ToolAllowlist`), require approval for risky actions, and keep secrets out of the context.

### `topic` — `Topic(allow=None, deny=None, method="llm", model=None, embedder=None, threshold=0.25)`

Keeps a conversation inside `allow` topics and outside `deny` topics. `method="llm"` asks a model.
`method="embedding"` compares the text with each topic phrase by cosine similarity using `embedder` (any object with
`embed_query(text)`, sync or async, such as an `EmbedderConnector`); the text must reach `threshold` with an allowed
topic and stay below `deny_threshold` (default `threshold`) for every denied one. Without an `embedder` a built-in
`BagOfWordsEmbedder` is used: a deterministic hashed bag of stemmed words that measures word overlap, not meaning.

*Limits.* The bag-of-words fallback only suits obvious topics; use a real embedder for semantic matching. Thresholds
need tuning on your own traffic.

### `content_safety` — `ContentSafety(categories=("hate", "violence", "self_harm", "sexual", "harassment"), model=None, threshold=0.5)`

A model classifies the text and returns flagged categories and scores; categories you configured that are flagged, or
scored at or above `threshold`, block the payload (`details["flagged"]`).

*Limits.* Only as good as the classifier model; costs one model call per check; unparsable replies block.

### `grounding` — `Grounding(mode="citations", min_support=0.7, action="block", model=None)`

For retrieval-augmented answers. `mode="citations"`: the answer must contain at least one `[n]` marker and every marker
must correspond to an excerpt retrieved during the run (`KnowledgeTool` numbers its excerpts). `mode="llm"`: a
model scores how much of the answer the retrieved excerpts support; below `min_support` the answer is blocked (with
no excerpts at all it is blocked without a model call). `action="warn"` records the failure and lets the answer
through.

*Limits.* `citations` checks that citations exist, not that they are correct. Excerpt numbers restart at 1 for each
retrieval call, so a marker is accepted if any retrieval produced that number.

### `schema` — `Schema(model=None, json_schema=None)`

The payload must validate against a Pydantic model (code only) or a JSON schema (also usable in specs). A text payload
is parsed as JSON first. `details["errors"]` lists the problems.

### `regex` — `Regex(deny=[...], allow=[...], ignore_case=False)`

Blocks when any `deny` pattern is found (`re.search`), and, when `allow` patterns are given, when none of them is found.

### `max_length` — `MaxLength(chars=None, tokens=None, action="block")`

Limits the payload's text. Tokens are estimated as one per four characters. `action="truncate"` cuts a text payload to
the limit instead of blocking (structured payloads still block).

### `secrets` — `Secrets(action="block")`

Detects private keys, AWS keys, GitHub, Slack, Stripe, Google and LLM-provider keys, JWTs, bearer tokens, Azure storage
keys, passwords in connection strings, and `password=...` / `api_key=...` assignments (these need a high-entropy value,
so `password=changeme` is ignored). The default blocks, because a secret in an output or a tool result is a leak;
`action="redact"` replaces it with `[SECRET]`. `details` has counts per kind.

*Limits.* Unknown token formats and low-entropy secrets are not found.

### `tool_allowlist` — `ToolAllowlist(tools=[...])`

A tool-input guardrail: blocks calls to tools outside the list (names or `fnmatch` globs such as `search_*`). Combine
with `on_block="tool_error"` so the model sees the refusal and can choose another tool.

### `tool_args` — `ToolArgs(tool, rules)`

A tool-input guardrail with per-argument constraints for one tool (`tool` may be a glob). Rules per argument path
(dotted for nested values): `maximum`, `minimum`, `enum`, `regex`, `max_length`, `min_length`, `required`, and
`path_allowlist` (directories; `..` traversal and look-alike prefixes such as `/database` for `/data` are rejected).

```python
ToolArgs("issue_refund", {"amount": {"maximum": 5000}, "currency": {"enum": ["INR", "USD"]}})
```

### Custom guardrails

Code only (they cannot be written to a spec):

```python
from atliq.guardrails import GuardrailResult, guardrail

@guardrail(placement="output")
def no_competitors(payload):
    return "AcmeCorp" not in str(payload)          # a bool, or a GuardrailResult
```

## Choosing a setup

* Always: `PII`/`Secrets` on output, `ToolAllowlist` on tool input, `PromptInjection(on_block="tool_error")` on tool
  output for any agent that reads untrusted content (web pages, emails, retrieved documents).
* Money or irreversible actions: add `ToolArgs` limits *and* an approval policy; guardrails are not a substitute for
  a human decision.
* RAG agents: `Grounding` on output; keep `KnowledgeTool` as the only retrieval path so excerpts are numbered.
* Cost-sensitive paths: prefer the deterministic modes and put model-based guardrails behind them.
