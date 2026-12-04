# Access control for hosted pipelines

Atliq Enterprise RAG scopes each **API key** by role and by the pipelines it is granted. A key identifies a
*service*, not an end user. The service does not know who is asking your application a question, so per-user access
follows a documented pattern: **documents carry metadata, and the trusted application that authenticated the user
passes a filter on every call.** The SDK makes that filter impossible to forget.

## The pattern

1. **Label documents when you ingest them.** Use list-valued metadata, for example the roles allowed to read each
   document:

   ```python
   await pipe.ingest(
       policy_bytes, filename="salary-bands.md", external_id="hr/salary-bands.md",
       metadata={"allowed_roles": ["hr", "finance"], "tenant": "meridian"},
   )
   await pipe.ingest(handbook_bytes, filename="handbook.md", metadata={"allowed_roles": ["public"], "tenant": "meridian"})
   ```

   Documents everyone may read carry a role such as `"public"`.

2. **Filter on every call.** The application authenticates the user (however it does that), then asks with
   `{"allowed_roles": {"any_of": user_roles + ["public"]}}`. The service returns only chunks whose metadata overlaps
   that list.

3. **Enforce it with a hook instead of by convention.** `MandatoryFilters` merges the filter into every query made
   through a `HostedPipeline`, so application code cannot forget it:

   ```python
   from atliq.agents import Principal
   from atliq.rag import Client, MandatoryFilters, PipelineContext

   rag = Client(base_url="https://rag.example.internal", api_key=os.environ["RAG_KEY"])
   pipe = rag.pipeline("handbook")
   pipe.hooks.pre_query.append(
       MandatoryFilters(lambda ctx: {"allowed_roles": {"any_of": [*ctx.principal.roles, "public"]}})
   )

   ctx = PipelineContext(principal=Principal("u7", roles=["staff"]))      # from your authentication layer
   result = await pipe.query("what is the salary band for level 4?", ctx=ctx)
   ```

   Inside an agent, `KnowledgeTool(pipe)` passes the run's principal through, so the same hook scopes what the agent
   can retrieve.

`examples/rag_hosted.py` shows the whole flow against a stub server.

## Keys, roles and pipelines

The service reads its keys from a key file. Each key has a **role** and a list of **pipeline grants**, and a key sees only
the pipelines it is granted: an ungranted pipeline answers `404 COLLECTION_NOT_FOUND`, exactly like a missing one, so its
existence is not disclosed.

| Role | May |
|---|---|
| `viewer` | list and read pipelines, documents and chunks; `query` and `answer` |
| `editor` | all of the above, and upload, delete and reindex documents, manage sources, read jobs |
| `admin` | all of the above, and change, delete and export a pipeline; with the grant `*` also create pipelines, read the query log and manage keys |

A call outside the role's rights is `403 FORBIDDEN` (`ForbiddenError`, with `required_role`). `await rag.me()` returns the
calling key's `name`, `role` and `pipelines`. The key names the *service*; per-user access is the metadata pattern above.

## The filters the service evaluates

Document metadata holds strings and lists of strings (numbers and dates are stored in their string form). A filter has a
condition per metadata key, all of which must hold:

| Condition | Example | Matches a chunk when |
|---|---|---|
| a string | `{"doc_type": "policy"}` | the field equals the string, or is a list containing it |
| `{"any_of": [...]}` | `{"allowed_roles": {"any_of": ["traveller", "public"]}}` | the field equals one of the strings, or is a list containing at least one |
| `{"in": [...]}` | `{"region": {"in": ["south", "west"]}}` | the same as `any_of` (it reads better for single-valued fields) |

Lists hold 1 to 100 strings; matching is exact and case-sensitive. The SDK's filter language accepts `in` as another
spelling of `any_of`, so the same filter means the same thing on a local `Pipeline`. Filters are applied inside the
retrieval query, so excluded chunks never reach ranking or the language model.

`HostedPipeline` checks a filter against this list *before* sending it. A bare list (`{"tags": ["a", "b"]}`), `{"eq": "x"}`
and a `$and` of different keys are rewritten to the equivalent form above; anything the service cannot evaluate raises
`ConfigurationError` (code `HOSTED_FILTER_UNSUPPORTED`) naming the operator: `ne`, `none_of`, `all_of`, comparisons,
`exists`, `$or`, `$not`, non-string values (write `"2025"`, not `2025`), or two conditions on the same key. Nothing is dropped
or approximated. A mandatory filter that the service cannot evaluate raises on every query, so a misconfigured policy
fails closed.

## What `MandatoryFilters` guarantees

* The mandatory condition is merged into the filters sent to the service for every `query` and every `answer`.
* A caller who passes a filter on the same key with a *different* condition gets `MandatoryFilterViolation`; the query
  is refused, not silently narrowed or widened. Passing the identical condition is fine. Filters on other keys pass
  through and combine with the mandatory ones (all must match).
* **It fails closed.** If the function raises, for example because the context has no principal or the principal
  has no `tenant` claim, the query raises. It never runs unfiltered.
* Other hooks cannot weaken it by accident: the mandatory conditions are merged by the hook, and a later `pre_query`
  hook that drops a key is application code in your process (review it like any other access-control code).

## Multi-tenant variant

Replace roles with a tenant claim:

```python
pipe.hooks.pre_query.append(MandatoryFilters(lambda ctx: {"tenant": ctx.principal.claims["tenant"]}))
```

A call whose principal has no `tenant` claim raises `KeyError`; a caller trying `filters={"tenant": "other"}` is
refused. Combine both when you need tenant *and* role scoping: return both keys from the function.

## Answers

The hosted service writes an answer from the chunks *it* retrieved, so the filter that matters is the one sent with
the request: `pre_query`/`MandatoryFilters` applies to `answer()` as well as `query()`. A `post_retrieve` hook (for
instance `PostFilter`) runs after retrieval and cannot change what the service already used to write an answer.
For that reason `HostedPipeline.answer` refuses to run with `post_retrieve` hooks unless you give it a local
`answerer=NumberedCitationAnswerer(model)`, in which case it queries through your hooks and writes the answer locally
from the surviving chunks. Prefer expressing access rules as filters.

## Conditions the service cannot filter on

If a rule needs more than a string, `any_of` or `in` per key (negation, ranges, OR across keys, `exists`), apply it
client-side after retrieval with `PostFilter`. It accepts a predicate or a filter in the SDK's full language:

```python
from atliq.rag import PostFilter

pipe.hooks.post_retrieve.append(PostFilter({"status": {"ne": "archived"}}))
pipe.hooks.post_retrieve.append(PostFilter(lambda md: md.get("classification") != "restricted" or "legal" in roles))
```

It keeps hits whose metadata satisfies the condition, so a query can return fewer than `top_k` hits. Use it for
refinement; keep the primary boundary in a mandatory pre-query filter.

## Local pipelines

The same hooks work on a local `Pipeline`; `InMemoryIndex` and `PgVectorIndex` evaluate the identical filter language
(a superset of what the service accepts), so a policy written with strings, `any_of` and `in` behaves the same locally and
hosted.

## Testing a policy

Write the questions a user must not be able to answer as retrieval cases with a context for that user, and assert they
come back empty (or, with `RetrievalEvalRunner`, that recall for the permitted documents is intact):

```python
from atliq.testing.retrieval import RetrievalCase, RetrievalEvalRunner, RecallAtK

cases = [RetrievalCase(query="salary band level 4", relevant=["hr/salary-bands.md"], ctx=staff_ctx)]
report = await RetrievalEvalRunner(pipe, cases, [RecallAtK(5)]).run()
assert report.means["recall@5"] == 0.0        # staff must not retrieve the HR document
```

## Checklist

* Label every document at ingestion; an unlabeled document has no `allowed_roles` and matches no role filter.
* Build the principal from your own authentication, never from request fields the user controls.
* Keep API keys server-side: they grant a service's access, and the filter is what limits a user's.
* Give each service key only the pipelines it needs, and the lowest role that does the job (`viewer` for an application
  that only asks questions).
* Write role and tenant filters with strings, `any_of` or `in`: that is what the service evaluates.
