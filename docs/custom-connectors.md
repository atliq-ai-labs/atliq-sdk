# Writing custom connectors

A **connector** is a class that implements one of the SDK's extension interfaces, declares its identity and
configuration, and can be found by name. The SDK's own stages, models, toolkits and guardrails are connectors
registered under built-in names; yours sit next to them and are used the same way.

> The Python samples in this guide are one program: read top to bottom, they form a single module. The SDK's
> tests (`tests/unit/connectors/test_guide_examples.py`) run that module and the conformance suites against
> it, so what you read here runs.

## 1. When to write one

Write a connector when something your application needs is not built in:

* documents live in a system the built-in sources do not read (a source);
* retrieval should go through an external search or graph service (a retriever);
* an API you own should become agent tools without hand-writing each one (a toolkit);
* a policy check, a model endpoint, an index or an embedder of your own.

Do not write one for logic that only your code uses once: pass a callable (`CallableSource`,
`CallableChunker`, `@guardrail`, a plain `@tool` function). A connector earns its keep when it has
configuration, a lifecycle, and is shared between projects or named in specs.

## 2. Choosing a kind

| Kind | Base class | You implement | Typical use |
|---|---|---|---|
| `source` | `SourceConnector` | `items() -> AsyncIterator[Document]` | read documents from a system |
| `parser` | `ParserConnector` | `parse(content, content_type, filename) -> list[Block]` | a file format |
| `chunker` | `ChunkerConnector` | `chunk(blocks, settings) -> list[Chunk]` | a splitting rule |
| `embedder` | `EmbedderConnector` | `embed_passages(texts)`, `embed_query(text)`, `dimensions` | an embedding model |
| `index` | `IndexConnector` | `upsert`, `delete`, `vector_search`, `keyword_search`, `get` | a vector or search store |
| `retriever` | `RetrieverConnector` | `retrieve(queries, filters, top_k, ctx) -> list[Hit]` | external search, graph, hybrid logic |
| `reranker` | `RerankerConnector` | `rerank(query, hits, ctx) -> list[Hit]` | a cross-encoder or service |
| `model` | `ModelConnector` | `request(...)`, `stream(...)` (the `Model` protocol) | a chat model endpoint |
| `toolkit` | `Toolkit` | `tools() -> Sequence[Tool]` | tools generated from an API |
| `guardrail` | `GuardrailConnector` | `check(ctx, payload) -> GuardrailResult` | a policy |

`atliq connectors list [--kind K]` shows what is installed; `atliq connectors info <name>` shows one connector's
configuration schema.

## 3. Anatomy

```python
from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
from pydantic import SecretStr

from atliq.agents.rest import RestTool
from atliq.agents.tools import Tool
from atliq.connectors import (
    ConnectorConfig,
    RetrieverConnector,
    SourceConnector,
    Toolkit,
    run_sync,
)
from atliq.errors import ConnectorError
from atliq.rag.protocols import Document, Hit
```

Every connector declares:

* **Identity**: `name` (the registered name, unique per kind), `version`, `sdk_compat` (the SDK versions it
  works with, `">=1.0,<2"`), and `capabilities` (what it honours, for example `{"filters": {"eq"}}`).
  A connector that is also used as a `Model` carries its model name on the instance: set `connector_name` for the
  registered name and `name` stays free.
* **A nested `Config`** (a `ConnectorConfig`): validated configuration. Unknown keys are rejected. Declare
  secrets as `SecretStr`: they never appear in `repr`, logs or spans.
* **A lifecycle**: `setup()` opens clients and connections, `health()` reports status, `close()` releases them.
  `setup` is idempotent and runs before first use; `close` can be called twice, and a closed connector sets itself
  up again when used. The base class enforces both for `setup` and `close` defined in your class body.
* **The kind's methods.** The base class wraps them for you: a span `atliq.connector {kind}.{name}` with the
  connector's name, version and outcome; `setup` before first use; `httpx` failures translated to
  `ConnectorError(message, retryable)` (timeouts and 5xx are retryable); and a synchronous twin of every async
  method (`retrieve_sync(...)`, `items_sync()` which returns a list).

Rules your code follows (the conformance suite checks them):

1. Async first. No network calls at import, no global state, safe for concurrent use.
2. Timeouts come from configuration. Retries only through a `RetryPolicy` the caller passes; connectors do not
   retry on their own.
3. Failures raise `ConnectorError(message, retryable)`. Nothing is swallowed.
4. Retrievers return `Hit`s ordered by descending score, honour `top_k`, apply the filter conditions they declare
   in `capabilities`, and **raise `ConnectorError` for a filter they cannot honour** instead of ignoring it.
5. Secrets use `SecretStr`.

The samples below talk to made-up services. Here is a fake of them, so everything runs offline. Connectors take an
optional `client` argument so tests can inject a transport; in production you leave it out.

```python
REQUESTS: list[httpx.Request] = []

ARTICLES = [
    {"id": i, "title": f"Article {i}", "body": f"Body of article {i}: how to do thing {i}.", "kind": "faq" if i % 2 else "guide"}
    for i in range(1, 8)
]

ORDERS = {"O-1": {"order_id": "O-1", "status": "shipped"}, "O-2": {"order_id": "O-2", "status": "processing"}}

ORDER_API = {
    "base_url": "https://orders.acme.example",
    "operations": [
        {
            "id": "get_order",
            "method": "GET",
            "path": "/orders/{order_id}",
            "summary": "Get an order by id.",
            "parameters": {"order_id": {"type": "string", "description": "The order id.", "required": True}},
        },
        {
            "id": "list_orders",
            "method": "GET",
            "path": "/orders",
            "summary": "List orders, optionally by status.",
            "parameters": {"status": {"type": "string", "enum": ["shipped", "processing"]}},
        },
        {
            "id": "cancel_order",
            "method": "POST",
            "path": "/orders/{order_id}/cancel",
            "summary": "Cancel an order.",
            "parameters": {"order_id": {"type": "string", "description": "The order id.", "required": True}},
        },
    ],
}


def acme_service(request: httpx.Request) -> httpx.Response:
    """A fake of the Acme knowledge, search and order services."""
    REQUESTS.append(request)
    if request.url.host == "orders.acme.example":
        if request.url.path == "/orders/spec":
            return httpx.Response(200, json=ORDER_API)
        if request.url.path == "/orders":
            status = request.url.params.get("status")
            return httpx.Response(200, json=[o for o in ORDERS.values() if status in (None, o["status"])])
        order_id = request.url.path.split("/")[2]
        if order_id not in ORDERS:
            return httpx.Response(404, json={"error": "no such order"})
        if request.url.path.endswith("/cancel"):
            return httpx.Response(200, json={**ORDERS[order_id], "status": "cancelled"})
        return httpx.Response(200, json=ORDERS[order_id])
    if request.headers.get("authorization") != "Bearer acme-demo-key":
        return httpx.Response(401, json={"error": "bad key"})
    if request.url.path == "/api/articles":
        page = int(request.url.params.get("page", "1"))
        chunk = ARTICLES[(page - 1) * 3 : page * 3]
        return httpx.Response(200, json={"items": chunk, "next_page": page + 1 if page * 3 < len(ARTICLES) else None})
    if request.url.path == "/api/search":
        words = request.url.params.get("q", "").lower().split()
        kind = request.url.params.get("kind")
        limit = int(request.url.params.get("limit", "5"))
        found = []
        for a in ARTICLES:
            score = sum(w in (a["title"] + " " + a["body"]).lower() for w in words)
            if score and kind in (None, a["kind"]):
                found.append({"id": a["id"], "title": a["title"], "snippet": a["body"], "score": score, "kind": a["kind"]})
        found.sort(key=lambda r: (-r["score"], r["id"]))
        return httpx.Response(200, json={"results": found[:limit]})
    return httpx.Response(404, json={"error": "unknown path"})


def fake_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(acme_service))
```

## 4. A source that pages through a REST API

`AcmeArticlesSource` reads every article of a (made-up) knowledge base, a page at a time, and yields one
`Document` per article. It yields as it goes, so memory stays flat however large the knowledge base is.

```python
class AcmeArticlesSource(SourceConnector):
    """Yields every article of an Acme knowledge base."""

    name = "acme-articles"
    version = "0.1.0"
    sdk_compat = ">=1.0,<2"

    class Config(ConnectorConfig):
        base_url: str = "https://kb.acme.example/api"
        api_key: SecretStr
        timeout_s: float = 10.0
        max_pages: int = 100

    config: Config  # typed access to self.config

    def __init__(self, config: Any = None, *, client: httpx.AsyncClient | None = None, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._injected = client
        self._client = client

    async def setup(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.config.timeout_s)

    async def close(self) -> None:
        if self._client is not None and self._client is not self._injected:
            await self._client.aclose()
        self._client = self._injected

    async def items(self) -> AsyncIterator[Document]:
        assert self._client is not None
        headers = {"Authorization": f"Bearer {self.config.api_key.get_secret_value()}"}
        page: int | None = 1
        for _ in range(self.config.max_pages):
            if page is None:
                break
            response = await self._client.get(f"{self.config.base_url}/articles", params={"page": page}, headers=headers)
            response.raise_for_status()  # becomes ConnectorError(retryable=True for 5xx and 429)
            data = response.json()
            for article in data["items"]:
                yield Document(
                    id=f"acme-{article['id']}",
                    external_id=str(article["id"]),
                    title=article["title"],
                    content=article["body"],
                    metadata={"kind": article["kind"]},
                )
            page = data["next_page"]


source = AcmeArticlesSource(api_key="acme-demo-key", client=fake_client())
documents = source.items_sync()
print(len(documents), "documents; first:", documents[0].title)
```

Use it in a pipeline with `await pipeline.ingest(source)`.

## 5. A retriever backed by an external search service

`AcmeSearchRetriever` sends each query to a search service and merges the answers. It declares that it honours
`eq` filters on the service's `kind` field; any other filter raises `ConnectorError`, because silently ignoring a
filter could expose documents the caller meant to hide.

```python
class AcmeSearchRetriever(RetrieverConnector):
    """Retrieves passages from the Acme search service."""

    name = "acme-search"
    version = "0.1.0"
    sdk_compat = ">=1.0,<2"
    capabilities = {"filters": {"eq"}}
    FILTERABLE = ("kind",)

    class Config(ConnectorConfig):
        base_url: str = "https://kb.acme.example/api"
        api_key: SecretStr
        timeout_s: float = 10.0

    config: Config

    def __init__(self, config: Any = None, *, client: httpx.AsyncClient | None = None, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._injected = client
        self._client = client

    async def setup(self) -> None:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.config.timeout_s)

    async def close(self) -> None:
        if self._client is not None and self._client is not self._injected:
            await self._client.aclose()
        self._client = self._injected

    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: Any
    ) -> list[Hit]:
        for field, condition in (filters or {}).items():
            if isinstance(condition, dict):
                raise ConnectorError(f"acme-search supports only 'eq' filters; got {sorted(condition)} on '{field}'")
            if field not in self.FILTERABLE:
                raise ConnectorError(f"acme-search cannot filter on '{field}' (filterable: {', '.join(self.FILTERABLE)})")
        assert self._client is not None
        headers = {"Authorization": f"Bearer {self.config.api_key.get_secret_value()}"}
        best: dict[str, Hit] = {}
        for query in queries:
            response = await self._client.get(
                f"{self.config.base_url}/search",
                params={"q": query, "limit": top_k, **(filters or {})},
                headers=headers,
            )
            response.raise_for_status()
            for r in response.json()["results"]:
                hit = Hit(
                    chunk_id=f"acme-{r['id']}",
                    document_id=f"acme-{r['id']}",
                    text=r["snippet"],
                    score=float(r["score"]),
                    document_title=r["title"],
                    metadata={"kind": r["kind"]},
                )
                if hit.chunk_id not in best or hit.score > best[hit.chunk_id].score:
                    best[hit.chunk_id] = hit
        return sorted(best.values(), key=lambda h: (-h.score, h.chunk_id))[:top_k]


retriever = AcmeSearchRetriever(api_key="acme-demo-key", client=fake_client())
hits = retriever.retrieve_sync(["article thing"], {"kind": "faq"}, 3, None)
print([h.document_title for h in hits])
```

`retriever.retrieve_sync(...)` is the synchronous twin the base class generates; in async code `await
retriever.retrieve(...)`.

## 6. A toolkit that generates tools from a service description

`DescribedServiceToolkit` reads a machine-readable description of an API (here a small dict in the style of an
OpenAPI document) and turns every operation into a tool. Discovery happens in `setup`, not at import or
construction; `tools()` returns what was discovered. Tools are `RestTool`s, so every call carries
`X-Atliq-Run-Id`, `X-Atliq-Step-Id`, `X-Atliq-Attempt` and a `traceparent`, and `POST` operations (`side_effects="write"`)
carry an `Idempotency-Key` that is stable across retries and resume.

```python
class DescribedServiceToolkit(Toolkit):
    """Tools generated from a machine-readable description of an HTTP API."""

    name = "described-service"
    version = "0.1.0"
    sdk_compat = ">=1.0,<2"

    class Config(ConnectorConfig):
        description_url: str | None = None  # where setup downloads the description from ...
        description: dict[str, Any] | None = None  # ... or give it inline
        api_key: SecretStr | None = None
        prefix: str = ""
        timeout_s: float = 10.0

    config: Config

    def __init__(self, config: Any = None, *, client: httpx.AsyncClient | None = None, **kwargs: Any) -> None:
        super().__init__(config, **kwargs)
        self._injected = client
        self._client = client
        self._tools: list[Tool] = []

    async def setup(self) -> None:
        cfg = self.config
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=cfg.timeout_s)
        description = cfg.description
        if description is None:
            if not cfg.description_url:
                raise ConnectorError("give either `description` or `description_url`")
            response = await self._client.get(cfg.description_url)
            response.raise_for_status()
            description = response.json()
        headers = {"Authorization": f"Bearer {cfg.api_key.get_secret_value()}"} if cfg.api_key else {}
        self._tools = [
            self._tool(description["base_url"], op, headers) for op in description["operations"]
        ]

    def _tool(self, base_url: str, op: dict[str, Any], headers: dict[str, str]) -> Tool:
        params = op.get("parameters", {})
        schema = {
            "type": "object",
            "properties": {
                pname: {k: v for k, v in spec.items() if k != "required"} for pname, spec in params.items()
            },
            "required": [pname for pname, spec in params.items() if spec.get("required")],
            "additionalProperties": False,
        }
        return RestTool(
            self.config.prefix + op["id"],
            op["method"],
            base_url + op["path"],
            schema,
            headers,
            description=op["summary"],
            client=self._client,
            # side_effects defaults from the method: GET reads, everything else writes
        )

    async def close(self) -> None:
        if self._client is not None and self._client is not self._injected:
            await self._client.aclose()
        self._client = self._injected
        self._tools = []

    def tools(self) -> Sequence[Tool]:
        return list(self._tools)


toolkit = DescribedServiceToolkit(description=ORDER_API, api_key="acme-demo-key", client=fake_client())
run_sync(toolkit.ensure_setup())
print([(t.name, t.side_effects) for t in toolkit.tools()])
```

Give the toolkit to an agent with `agent.add_toolkit(toolkit)`; the agent runs `setup` before its first run.

## 7. Combining a custom retriever with a hosted pipeline

A hosted collection on Atliq Enterprise RAG can only run built-in stages, so your custom retriever runs in your
application next to it. `HostedRetriever` turns a hosted pipeline into a retriever, and `FusionRetriever` combines
any retrievers (built-in, custom or hosted) with reciprocal rank fusion. Filters are passed to every member, and a
member that cannot honour one refuses it, so the whole fusion does.

```python
from atliq.rag.protocols import QueryResult
from atliq.rag.stages.retrievers import FusionRetriever, HostedRetriever


class StandInHostedPipeline:
    """Stands in for `rag.Client(...).pipeline("handbook")` so this example runs offline."""

    name = "handbook"

    async def query(self, query: str, *, top_k: int | None = None, mode: str | None = None, filters: Any = None, ctx: Any = None) -> QueryResult:
        hit = Hit(chunk_id="handbook:1", document_id="handbook", text="Refunds take five working days.", score=0.9)
        return QueryResult(query=query, hits=[hit][: top_k or 8])


hosted = HostedRetriever(pipeline=StandInHostedPipeline())  # in production: HostedRetriever(base_url=..., api_key=..., pipeline="handbook")
fusion = FusionRetriever(retrievers=[hosted, AcmeSearchRetriever(api_key="acme-demo-key", client=fake_client())], top_k=5)
fused = fusion.retrieve_sync(["article thing"], None, 5, None)
print([h.chunk_id for h in fused])
```

Wrap the fusion in a `Pipeline(retriever=fusion, ...)` or hand it to an agent through `KnowledgeTool`.

## 8. Using connectors in specs

Specs name connectors; they never contain secrets. Write `${NAME}` and the registry replaces it with the
environment variable when the connector is created.

```yaml
# a pipeline spec stage
retriever:
  type: acme-search
  config:
    base_url: https://kb.acme.example/api
    api_key: ${ACME_API_KEY}

# an agent spec: tools may include a toolkit
tools:
  - lookup_order
  - toolkit: described-service
    config:
      description_url: https://orders.acme.example/orders/spec
      api_key: ${ACME_API_KEY}
```

* RAG stages use `{type: <name>, config: {...}}` (settings next to `type` count as configuration too).
* Toolkits use `{toolkit: <name>, config: {...}}`.
* Guardrails use `{name: <name>, config: {...}}`.

In code the registry does the resolving. Installed packages are discovered through the `atliq.connectors` entry-point
group (section 10); here we hand the registry the entry points of the classes above:

```python
import importlib.metadata

from atliq.connectors.registry import ConnectorRegistry

registry = ConnectorRegistry(
    entry_points=lambda: [
        importlib.metadata.EntryPoint(name="acme-search", value=f"{__name__}:AcmeSearchRetriever", group="atliq.connectors"),
        importlib.metadata.EntryPoint(name="described-service", value=f"{__name__}:DescribedServiceToolkit", group="atliq.connectors"),
    ],
    env={"ACME_API_KEY": "acme-demo-key"},
)
from_spec = registry.resolve_stage("retriever", {"type": "acme-search", "config": {"api_key": "${ACME_API_KEY}"}})
print(type(from_spec).__name__, "api_key" in repr(from_spec), "acme-demo-key" in repr(from_spec))

try:
    registry.resolve_stage("retriever", {"type": "acme-search", "config": {"api_key": "x"}}, hosted=True)
except Exception as exc:  # ConfigurationError with code CONNECTOR_NOT_AVAILABLE
    hosted_refusal = exc
print(hosted_refusal.code)
```

Name rules: built-in names are reserved (a package that registers one is ignored with a warning); two installed
packages registering the same kind and name raise `ConnectorConflict` naming both; an unknown name raises
`ConnectorNotFound` listing what is installed. Invalid configuration raises `ConfigurationError`
(`INVALID_CONNECTOR_CONFIG`) naming the fields but never their values.

**Where custom connectors run.** In your application (local pipelines and agents), in exported projects (export
adds the connector's package and version to the project's `pyproject.toml`), and in AgentBuilder code projects
(installed from the project's lock file). Hosted Enterprise RAG and AgentBuilder spec agents run **built-in
connectors only**: a spec that names another connector is rejected with `CONNECTOR_NOT_AVAILABLE`
(`registry.check_hosted_allowed(kind, name)` raises the same error locally, so you can find out before you deploy).
See each product's Known limitations page for the rest.

## 9. Testing with the conformance suite

`atliq.testing` has a pytest base class per kind: `SourceConnectorTests`, `ParserConnectorTests`,
`ChunkerConnectorTests`, `EmbedderConnectorTests`, `IndexConnectorTests`, `RetrieverConnectorTests`,
`RerankerConnectorTests`, `ModelConnectorTests`, `ToolkitTests` and `GuardrailConnectorTests`. Subclass the right
one and provide a `connector_factory` fixture: a callable taking optional config overrides and returning a *fresh*
connector. The suite checks configuration validation and secret redaction (no `SecretStr` value in `repr`, `str` or
the config dump), lifecycle (set up twice, close twice, health), the contract of the kind, cancellation (a cancelled
call leaves the connector usable), spans (name, kind, version, outcome, no secrets) and registration through the
entry point (skipped, with the reason, while the package is not installed).

```python
import pytest

from atliq.testing import RetrieverConnectorTests, SourceConnectorTests, ToolkitTests


class TestAcmeArticlesSource(SourceConnectorTests):
    @pytest.fixture
    def connector_factory(self):
        return lambda overrides=None: AcmeArticlesSource(**{"api_key": "acme-demo-key", **(overrides or {})}, client=fake_client())

    @pytest.fixture
    def invalid_config(self):
        return {"max_pages": "lots"}


class TestAcmeSearchRetriever(RetrieverConnectorTests):
    @pytest.fixture
    def connector_factory(self):
        return lambda overrides=None: AcmeSearchRetriever(**{"api_key": "acme-demo-key", **(overrides or {})}, client=fake_client())

    @pytest.fixture
    def sample_queries(self):
        return ["article"]

    @pytest.fixture
    def filter_case(self):
        return ({"kind": "faq"}, lambda hit: hit.metadata["kind"] == "faq")

    @pytest.fixture
    def invalid_config(self):
        return {"timeout_s": "soon"}


class TestDescribedServiceToolkit(ToolkitTests):
    @pytest.fixture
    def connector_factory(self):
        return lambda overrides=None: DescribedServiceToolkit(**{"description": ORDER_API, **(overrides or {})}, client=fake_client())
```

Each suite documents its fixtures (sample documents, queries, payloads, a `filter_case`, an `unsupported_filter`).
The retriever suite derives an unsupported filter from your declared `capabilities` when you do not give one.
`atliq init connector <kind> <dir>` scaffolds a package with these tests already wired.

## 10. Packaging and versioning

Name the distribution `atliq-<name>`, the import package `atliq_<name>`, depend on `atliq-sdk>=1.0,<2`, ship
`py.typed`, a README with the configuration table and a CHANGELOG, and register the class in the entry-point group:

```toml
[project]
name = "atliq-acme-search"
version = "0.1.0"
dependencies = ["atliq-sdk>=1.0,<2"]

[project.entry-points."atliq.connectors"]
acme-search = "atliq_acme_search:AcmeSearchRetriever"
```

The entry-point name is the connector's `name`. Use semantic versioning for the package, bump the connector's
`version` with it, and keep `sdk_compat` honest: a connector whose `sdk_compat` excludes the installed SDK is listed as
unavailable with the reason, and `registry.get(...)` refuses it.

```bash
atliq init connector retriever acme-search     # scaffold atliq-acme-search with a working stub and its tests
pip install -e ./acme-search
atliq connectors list --kind retriever          # the new connector appears next to the built-ins
atliq connectors info acme-search               # its configuration schema
```

## 11. Deploying

* **Your application.** `pip install atliq-acme-search`; construct the class directly or use
  `registry.create("retriever", "acme-search", {...})`.
* **Exported projects.** Export renders a project whose `pyproject.toml` pins the connector's package and version, so
  the exported repository runs the same connectors.
* **AgentBuilder code projects.** The project's `requirements.lock` lists the connector package; the platform builds
  the environment from it.
* **Hosted Enterprise RAG and spec agents.** Built-in connectors only (`CONNECTOR_NOT_AVAILABLE`).
