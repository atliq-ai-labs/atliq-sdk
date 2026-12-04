# RAG pipelines: `atliq.rag`

`atliq.rag` builds retrieval pipelines in Python and talks to pipelines hosted on Atliq Enterprise RAG. A **pipeline**
is a configured set of stages plus an index. Locally, `Pipeline` runs the stages in your process against an in-memory
or Postgres (pgvector) index. On the hosted service a pipeline is a **collection** (the API resource is
`collections`; the product UI calls them pipelines) and `HostedPipeline` wraps one. Both implement `PipelineLike`
(`ingest`, `query`, `answer`), so application code does not care where a pipeline runs, and the customization hooks
work on both.

For what the hosted service does not do, see the platform's Known limitations page.

## Five minutes, local

```python
from atliq.rag import (Pipeline, FolderSource, StructureChunker, FastEmbedEmbedder, PgVectorIndex,
                       HybridRetriever)

pipeline = Pipeline(
    name="handbook",
    chunker=StructureChunker(max_tokens=480, overlap=64),
    embedder=FastEmbedEmbedder("BAAI/bge-small-en-v1.5"),
    index=PgVectorIndex(dsn="postgresql://...", collection="handbook"),
    retriever=HybridRetriever(top_k=8),
)
await pipeline.ingest(FolderSource("./docs"))
result = await pipeline.query("refund window for annual plans", filters={"doc_type": "policy"})
```

`examples/rag_local.py` runs the same flow offline with `HashEmbedder` and `InMemoryIndex`.

`ingest` takes a source, a `Document`, `bytes` (with `filename=`, `metadata=`, `title=`, `external_id=`) or a path.
Identical content (the SHA-256 of the bytes) is a duplicate whatever it is called: it is a no-op
(`IngestReport.duplicates`). A changed document with the same `external_id` is **replaced in place**: same document id,
old chunks deleted, new chunks created. One failing document does not stop the rest; it is listed in
`IngestReport.failed`. `ingest(source, source_name=..., delete_missing=True)` also deletes the documents of that source
that a sync did not see (`IngestReport.deleted`).

Metadata values in Postgres are strings or lists of strings (numbers and dates are stored in their string form; any
other type is refused), and every chunk carries the document's metadata, the enrichers' metadata and the system keys
`doc_id`, `title`, `source` (the document's `external_id`) and `content_type`.

`query` runs: `pre_query` hooks, query transforms, the retriever, `post_retrieve` hooks, the reranker, and trims to
`top_k`. `mode="hybrid" | "vector" | "keyword"` narrows a `HybridRetriever`. `answer` is `query` followed by the
answerer and the `post_answer` hooks.

## Stages

Every stage is a protocol with built-ins; any object of the right shape can be supplied. Built-in stages are
*connectors* (`atliq.connectors`): they have a `Config`, a lifecycle (`setup`, `health`, `close`) and can be created by
name from a spec.

| Stage | Built-ins (spec name) |
|---|---|
| Source | `FolderSource(path, include, exclude)` (`folder`), `CrawlSource(base_url, max_pages=200, max_depth=3, same_origin=True, include)` (`crawl`; honours `robots.txt`, `external_id` is the URL path), `BytesSource` (`bytes`), `CallableSource(fn)` |
| Parser | `LightParser` (`light`; text, Markdown, HTML, CSV, JSON, PDF, DOCX, XLSX), `DoclingParser` (`docling`, extra `docling`) |
| Chunker | `StructureChunker(max_tokens=480, overlap=64)` (`structure`), `SentenceChunker` (`sentence`), `FixedChunker` (`fixed`), `CallableChunker(fn)` |
| Enricher | `MetadataFromPath(rules)` (`[{path_regex, set: {key: "value or $1"}}]`), `StaticMetadata(dict)`, `CallableEnricher(fn)` |
| Embedder | `FastEmbedEmbedder(model)` (`fastembed`), `OpenAICompatibleEmbedder(base_url, api_key, model)` (`openai_compatible`), `HashEmbedder` (`hash`, offline), `CallableEmbedder(fn, dimensions)` |
| Index | `PgVectorIndex(dsn, collection, table_prefix=None)` (`pgvector`), `InMemoryIndex` (`memory`) |
| Query transform | `Identity`, `Rewrite(model)`, `MultiQuery(model, n)`, `HyDE(model)`, `CallableTransform(fn)` |
| Retriever | `HybridRetriever(top_k, fusion=RRF(k=60))` (`hybrid`), `VectorRetriever` (`vector`), `KeywordRetriever` (`keyword`), `HostedRetriever(hosted_pipeline)` (`hosted`), `FusionRetriever([r1, r2, ...], fusion, weights)` (`fusion`) |
| Reranker | `NoRerank` (`none`), `LLMReranker(model)` (`llm`), `CallableReranker(fn)` |
| Answerer | `NumberedCitationAnswerer(model, instructions)` |

Notes:

* **Chunk sizes are limits.** Tokens are counted with the embedder's own tokenizer once it is loaded (FastEmbed), and
  otherwise approximated (words and punctuation marks). `Pipeline.setup` refuses chunk settings whose `max_tokens + 32`
  exceeds the embedder's input limit (512 for the default model): `ConfigurationError` `INVALID_CHUNK_SETTINGS`.
  `StructureChunker` starts a new chunk at every heading, keeps `heading_path` (stored as `section`, `Section > Subsection`),
  repeats a table's header when it splits a table, makes every `row` block (a spreadsheet row) its own chunk, splits an
  oversized block on sentence boundaries, and carries `overlap` tokens across splits inside a section (not into tables or
  code). A chunk's `page` is the page of its first block (PDF only).
* **Embedding input** is the heading path followed by the chunk text; the text stored and searched is the body, with the
  heading path in `section`. Passages are embedded in batches of 32; for BGE models queries get the prefix
  `Represent this sentence for searching relevant passages: ` (`FastEmbedEmbedder(query_prefix=...)`), and vectors are
  normalised to unit length.
* **`FusionRetriever`** combines any retrievers, including custom connectors, with a hosted pipeline. Rankings from
  different systems have unrelated chunk ids: fuse them with `RRF(key="text")`. Its declared filter capability is what
  every member supports.
* Constructors keep natural positional signatures and also accept `config=` (a `Config` or dict), which is what the
  connector registry uses.

## Filters

One filter language, evaluated in Python by `InMemoryIndex` and translated to SQL by `PgVectorIndex` (the tests run both
against each other, and against a real PostgreSQL). A filter is `{key: condition}`, all keys must match.

| Condition | Meaning |
|---|---|
| `"policy"` or `{"eq": "policy"}` | equals; on list-valued metadata, the list contains the value |
| `["a", "b"]`, `{"any_of": [...]}` or `{"in": [...]}` | equals any value (lists: any overlap); `in` reads better for single-valued fields |
| `{"all_of": [...]}` | contains every value |
| `{"none_of": [...]}`, `{"ne": v}` | the negations (a missing key matches) |
| `{"gt": 3}`, `gte`, `lt`, `lte` | ordering between numbers or between strings (ISO dates compare correctly); another type does not match |
| `{"exists": true}` | present and not null |
| `"$and": [...]`, `"$or": [...]`, `"$not": {...}` | combine whole filters |

Booleans never equal numbers. A retriever raises `ConnectorError` for an operator it does not declare in
`capabilities["filters"]` instead of ignoring it. The Enterprise RAG service evaluates only the first three rows' string
forms (`eq` and `any_of`/`in` of 1 to 100 strings per key, ANDed) over string and list-of-strings metadata: a hosted
pipeline raises `HOSTED_FILTER_UNSUPPORTED` for anything else (use `PostFilter` for those conditions) rather than
approximating it. In Postgres a string condition is `metadata -> key ? value` and `any_of`/`in` is
`metadata -> key ?| values`, so a list-valued field matches when it contains the value.

## Hooks

Plain functions, sync or async, registered with `pipeline.hooks.<name>.append(fn)` or passed as `hooks=`. They run in
your process: custom code never runs inside the hosted service.

| Hook | Signature |
|---|---|
| `pre_ingest` | `(document) -> document \| None` (`None` skips it) |
| `post_parse` | `(document, blocks) -> blocks` |
| `post_chunk` | `(document, chunks) -> chunks` |
| `pre_query` | `(ctx, query, filters) -> (query, filters)` |
| `post_retrieve` | `(ctx, hits) -> hits` |
| `post_answer` | `(ctx, answer) -> answer` |

`ctx` is a `PipelineContext(principal, metadata, today, trace)`. Ready-made policies:

* `MandatoryFilters(fn)`: merges `fn(ctx)` into every query's filters and **refuses** a query whose filters try to
  override a mandatory key (`MandatoryFilterViolation`). If `fn` raises (no principal, no claim) the query fails: it
  never runs unfiltered. `MandatoryFilters.static({...})` takes a fixed filter and can be written to a spec.
* `PostFilter(predicate)`: keeps hits whose metadata satisfies a function of the metadata dict or a filter dict. For
  conditions a hosted service cannot filter on; it runs after retrieval, so it can leave fewer than `top_k` hits.
* `ResultLimit(per_document=2)`, `Dedupe(by="document_id")`.

## Hosted pipelines

```python
from atliq.rag import Client, MandatoryFilters

rag = Client(base_url="http://localhost:8701", api_key="...")      # Authorization: Bearer <key>
pipe = rag.pipeline("handbook")                                      # HostedPipeline, no network call
pipe.hooks.pre_query.append(MandatoryFilters(lambda ctx: {"tenant": ctx.principal.claims["tenant"]}))
hits = await pipe.query("refund window", ctx=PipelineContext(principal=Principal("u7", claims={"tenant": "meridian"})))
```

`Client` mirrors the API, one method per endpoint, with no client-side validation of request contents. The collection segment of a path is the collection **id**: wherever you pass a name (`rag.pipeline("handbook")`, `rag.query("handbook", ...)`) the client resolves it once with `GET /v1/collections` and caches the id (`NotFoundError` if the key has no such pipeline). Lists are `{data, next_cursor}` pages. A query result's hits carry `title`, `section`, `page`, `ranks` (`{"vector": 1, "keyword": 2}`) and `citation` (`<document_id>#<page>`, or `<document_id>`):
`health`, `version`, `me`, `keys.list/reload`, `collections.create/list/get/update/delete/export`,
`documents.upload/list/get/delete/chunks/reindex`, `sources.create/list/delete/sync`, `jobs.get/list/wait`,
`query`, `answer`, `queries.list`, `pipeline(name_or_id)`. `rag.sync()` is a synchronous view of the same client.
`Client.query` and `Client.answer` are the raw API calls (no hooks); `HostedPipeline` applies hooks around them.

* Errors map to `AuthError` (401), `ForbiddenError` (403; `required_role`), `NotFoundError` (404, including a pipeline the
  key is not granted), `ConflictError` (409), `ValidationError` (422; `details`), `RateLimitError` (429;
  `retry_after`), `ServerError` (5xx), `ConnectionFailed`/`Timeout`. Nothing is retried unless `retry=RetryPolicy(...)`.
* `jobs.wait(id, timeout=300.0, poll_interval=1.0)` raises `JobFailed` or `RunTimeout`.
* `collections.export(id, dest=None, include_documents=False, include_queries=False)` returns the project zip and unpacks it into `dest`.
* `documents.list(collection, status=None, source_id=None, filters=None)` sends string filters as `filter.<key>=<value>`.
* `HostedPipeline.ingest` uploads documents (`pre_ingest` hooks apply; `post_parse`/`post_chunk` cannot, because the
  service parses and chunks, and configuring them raises an error).
* **`answer()` with `post_retrieve` hooks.** The service writes answers from the hits *it* retrieved, so a client-side
  hit filter could not change what the answer says. If `post_retrieve` hooks are configured, `HostedPipeline.answer`
  needs `answerer=NumberedCitationAnswerer(model)`: it queries (hooks included) and writes the answer locally from
  the filtered hits. Without such hooks the service answers. Put access rules in `pre_query`, which applies before
  retrieval either way.
* `HostedRetriever(hosted_pipeline)` makes a hosted collection a retriever. It declares the filter operators the
  service accepts (`eq` and `any_of`, which includes `in`) and refuses others.
* `KnowledgeTool` over a hosted pipeline returns the query's `results` list (with `n`, the number to cite as `[n]`) and
  merges the filters it was configured with into the call's.

## Specs and export

A pipeline round-trips through a spec document (`apiVersion: atliq.rag/v1`, `kind: Pipeline`):

```python
from atliq.rag.spec import validate_pipeline_spec

report = validate_pipeline_spec(doc)               # errors have a path and a message; no secrets needed
pipeline = Pipeline.from_spec(doc, models=registry, env=os.environ, overrides={"index": InMemoryIndex()})
doc = pipeline.to_spec()                           # NotSpecCompatible(path) when something is custom code
```

Stage entries are `{type: <name>, ...params}` (parameters may also sit under `config:`); the type may name any
registered connector. Secrets are never written to specs: write `${NAME}` and it resolves from the environment, and
secret fields (such as a DSN) are left out of `to_spec`. Callables (custom stages), non-static hooks and non-built-in
enrichers make a pipeline code-native. The JSON schema ships as `atliq/rag/pipeline.schema.json`; regenerate it with
`python -m atliq.rag.spec`.

`atliq.export.render_pipeline_project(spec, settings)` renders a complete project (manifest, `spec/pipeline.yaml`,
package with `pipeline.py`, `hooks.py`, `settings.py`, `serve.py`, `ingest.py`, offline tests, Dockerfile, compose with
a pgvector Postgres, Makefile, CI). Rendering is deterministic; `ProjectFiles.to_zip_bytes()` is too. The generated
tests run offline against `InMemoryIndex` and `HashEmbedder`.

## Retrieval evaluation

`atliq.testing.retrieval`: `RetrievalCase(query, relevant, filters=None, ctx=None)` where `relevant` entries are strings
matched against a hit's `document_id`, `source` or `external_id` metadata, or mappings matched against its metadata;
`RetrievalDataset` (JSONL); metrics `RecallAtK`, `HitRateAtK`, `MRR`, `NDCGAtK` (binary gain, each relevant entry counts
once) and `ContextPrecision(model)` (an LLM judge); `RetrievalEvalRunner(target, dataset, metrics)` for any
`PipelineLike` or any retriever (local, hosted, custom connector). `report.diff(previous)` shows the effect of a change
in chunking, filters or retrievers.

## Engine

`atliq.rag.engine` is what the Enterprise RAG service imports; it implements the shared index layout, the retrieval rules and the answer rules described below.

**Schema.** `PgVectorIndex(dsn, collection)` uses the shared tables `collections`, `sources`, `documents` and `chunks`
(ids `col_`, `src_`, `doc_`, `chk_` plus a ULID; `UNIQUE (collection_id, content_hash)` and
`UNIQUE (collection_id, external_id)`; `embedding vector(384)` with an HNSW cosine index; a generated `tsv` column,
`to_tsvector('english', coalesce(section,'') || ' ' || text)`, with a GIN index; `jsonb` metadata with a GIN index). The
statements are idempotent and coexist with the service's own migration (`create_schema=False` never runs DDL;
`ingest_jobs` and `query_log` belong to the service). The dimension is fixed at 384: for another embedder pass
`table_prefix=` to get the same layout under prefixed table names, otherwise `ConfigurationError`
`EMBEDDING_DIMENSION_MISMATCH`.

**Query.** `n = max(50, 4 * top_k)` candidates per branch: the vector branch orders by cosine distance
(`score = 1 - distance`), the keyword branch uses `websearch_to_tsquery('english', ...)` ranked by `ts_rank_cd`, and
hybrid fuses both with reciprocal rank fusion, `score = sum(1 / (60 + rank))`, ranks from 1; ties break by vector
rank, then `ord`. `SET LOCAL hnsw.iterative_scan = relaxed_order` is used where the installed pgvector has it. There is
no reranking in the engine. `top_k` defaults to 8; the service caps it at 50 (`resolve_top_k`).

**Spans.** A query emits `retrieval {collection}` (`gen_ai.operation.name`, `gen_ai.data_source.id`,
`gen_ai.retrieval.top_k`) with child spans `embed` and `db.query`; an answer adds `chat {model}`. Query text and
excerpts are attached only with `capture_content`.

**Answers.** The messages are fixed: a system message ("use only the numbered excerpts, cite every claim as
[1]...", plus your `instructions` on a new line) and a user message listing `[n] (Title, p. N) text` excerpts and the
question. After generation only the `[n]` markers that refer to an excerpt that was sent stay in `Answer.citations`
(the text is left unchanged). With no hits the model is not called and the answer is
`I cannot find this in the indexed documents.`. The DSN is a secret: pass `dsn=` or set `ATLIQ_RAG_DSN` (or
`DATABASE_URL`).

## Behaviour worth knowing

* String and `any_of` conditions use `?` and `?|` rather than `metadata @> filters`, the form that matches
  list-valued fields.
* The stored chunk text is the body and `section` holds the heading path. `tsv` is built from `section || text`, and
  the heading path is prefixed to the text when embedding (inside the 32-token headroom).
* `collections.update(name=...)` is accepted by the client, but the service updates `description` and `settings`
  only.
* A crawl source's `include` accepts globs and regular expressions. The pipeline spec has `delete_missing` per source
  but no per-source `metadata_rules`: source rules are flattened into the top-level `metadata_rules`.
* `KnowledgeTool` adds `n` to each result so the answer can cite `[n]` and the
  `grounding` guardrail can check markers.

## Limits

* `DoclingParser` and `FastEmbedEmbedder` import their libraries lazily and are not exercised by the test suite
  (they need large optional downloads).
* `PgVectorIndex` has been run end to end against `pgvector/pgvector:pg16` (pgvector 0.8.7, PostgreSQL 16): the shared
  schema and indexes, ingest, duplicate and replace-in-place handling, hybrid, vector and keyword queries,
  list-valued filters, `hnsw.iterative_scan`, and the connector conformance suite. Those tests are marked
  `integration` and skip when no such database is available: set `ATLIQ_TEST_PGVECTOR_DSN` (or
  `ATLIQ_TEST_PG_DSN`), or have the image locally and the tests start a container. Not exercised: very large
  collections (HNSW recall and latency are the database's business) and other pgvector versions.
* psycopg's async pool belongs to the event loop that opened it. A sync wrapper runs every call in its own
  `asyncio.run`, so `PgVectorIndex` opens a fresh pool when it is used from a different loop than the last one, and
  closing it from another loop just drops the stale pool. On Windows psycopg needs the selector event loop
  (`asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)`).
* Nothing here has been run against the Enterprise RAG service itself.
* Parsing PDF layout and tables beyond plain text needs `DoclingParser`.
