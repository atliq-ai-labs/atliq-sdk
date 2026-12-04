from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from atliq.agents.context import Principal
from atliq.agents.models.base import ModelRegistry
from atliq.errors import ConfigurationError
from atliq.rag import (
    Answer,
    Block,
    Chunk,
    Dedupe,
    Document,
    FolderSource,
    HashEmbedder,
    Hit,
    InMemoryIndex,
    MandatoryFilters,
    MandatoryFilterViolation,
    NumberedCitationAnswerer,
    Pipeline,
    PipelineContext,
    PipelineHooks,
    PostFilter,
    ResultLimit,
    SourceEntry,
    StructureChunker,
)
from atliq.testing import MockModel, text


def make(**kw: Any) -> Pipeline:
    return Pipeline("kb", embedder=HashEmbedder(), index=InMemoryIndex(), chunker=StructureChunker(max_tokens=60, overlap=5), **kw)


def ctx_for(tenant: str | None, roles: tuple[str, ...] = ()) -> PipelineContext:
    return PipelineContext(principal=Principal("u1", roles=roles, claims={"tenant": tenant} if tenant else {}))


async def load_tenants(p: Pipeline) -> None:
    for tenant, doc in (("meridian", "m"), ("other", "o")):
        await p.ingest(
            f"# Pricing\n\nThe {tenant} price list says annual plans cost 100 rupees.".encode(),
            filename=f"{doc}.md",
            external_id=doc,
            metadata={"tenant": tenant, "allowed_roles": ["public"] if tenant == "meridian" else ["admin"]},
        )


# --------------------------------------------------------------------------- ingest


async def test_requires_embedder_and_index() -> None:
    with pytest.raises(ConfigurationError):
        Pipeline("x", embedder=None, index=InMemoryIndex())


async def test_ingest_reports_duplicates_replacements_and_failures() -> None:
    p = make()
    first = await p.ingest(b"# A\n\nalpha beta gamma", filename="a.md", external_id="a")
    assert (first.documents, first.chunks, first.duplicates) == (1, 1, 0)
    again = await p.ingest(b"# A\n\nalpha beta gamma", filename="a.md", external_id="a")
    assert (again.documents, again.duplicates, again.document_ids) == (0, 1, first.document_ids)
    changed = await p.ingest(b"# A\n\ndelta epsilon", filename="a.md", external_id="a")
    assert changed.documents == 1 and p.index.count() == 1
    assert (await p.query("alpha")).hits == [] or all("alpha" not in h.text for h in (await p.query("alpha")).hits)
    forced = await p.ingest(b"# A\n\ndelta epsilon", filename="a.md", external_id="a", force=True)
    assert forced.documents == 1
    bad = await p.ingest(Document(content=b"\x89PNG", content_type="image/png", filename="x.png"))
    assert bad.documents == 0 and bad.failed and "cannot parse" in bad.failed[0]["error"]
    empty = await p.ingest(b"   \n\n  ", filename="empty.txt")
    assert empty.skipped == 1


async def test_ingest_folder_path_concurrency_and_source_defaults(tmp_path: Path) -> None:
    for i in range(5):
        (tmp_path / f"d{i}.md").write_text(f"# Doc {i}\n\ncontent number {i} about plans")
    p = make(sources=[SourceEntry("docs", FolderSource(tmp_path), {"team": "hr"})])
    report = await p.ingest(tmp_path, concurrency=3)
    assert report.documents == 5 and report.chunks == 5 and not report.failed
    p2 = make(sources=[SourceEntry("docs", FolderSource(tmp_path), {"team": "hr"})])
    total = await p2.ingest_sources()
    assert total.documents == 5
    hits = (await p2.query("content number 3", filters={"team": "hr"})).hits
    assert hits and hits[0].metadata["team"] == "hr"
    assert (await p2.query("content", filters={"team": "finance"})).hits == []
    one = await make().ingest(tmp_path / "d1.md")
    assert one.documents == 1
    with pytest.raises(ConfigurationError):
        await make().ingest("no/such/path")
    with pytest.raises(TypeError):
        await make().ingest(42)


async def test_ingest_hooks_run_in_order() -> None:
    log: list[str] = []

    def pre1(doc: Document) -> Document | None:
        log.append("pre1")
        return None if doc.filename == "skip.md" else doc.model_copy(update={"metadata": {**doc.metadata, "seen": "yes"}})

    async def pre2(doc: Document) -> Document:
        log.append("pre2")
        return doc

    def post_parse(doc: Document, blocks: list[Block]) -> list[Block]:
        log.append("post_parse")
        return [b for b in blocks if "noise" not in b.text]

    def post_chunk(doc: Document, chunks: list[Chunk]) -> list[Chunk]:
        log.append("post_chunk")
        return [c.model_copy(update={"metadata": {"extra": "1"}}) for c in chunks]

    p = make(hooks=PipelineHooks(pre_ingest=[pre1, pre2], post_parse=[post_parse], post_chunk=[post_chunk]))
    await p.ingest(b"# T\n\nkeep this\n\nnoise here", filename="a.md")
    assert log == ["pre1", "pre2", "post_parse", "post_chunk"]
    skipped = await p.ingest(b"# T\n\nanything", filename="skip.md")
    assert skipped.skipped == 1 and log[-1] == "pre1"
    (hit,) = (await p.query("keep this")).hits
    assert "noise" not in hit.text and (hit.metadata["seen"], hit.metadata["extra"]) == ("yes", "1")
    assert {"doc_id", "title", "content_type"} <= set(hit.metadata)  # the engine adds the system keys


# --------------------------------------------------------------------------- query hooks


async def test_query_hook_order_and_signatures() -> None:
    log: list[str] = []
    p = make()
    await p.ingest(b"# R\n\nrefund window is thirty days", filename="r.md")

    def pre_a(ctx: PipelineContext, q: str, f: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        log.append(f"pre_a:{q}")
        return q + " window", f

    async def pre_b(ctx: PipelineContext, q: str, f: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        log.append(f"pre_b:{q}")
        return q, f

    def post(ctx: PipelineContext, hits: list[Hit]) -> list[Hit]:
        log.append(f"post:{len(hits)}")
        return hits

    p.hooks.pre_query += [pre_a, pre_b]
    p.hooks.post_retrieve.append(post)
    res = await p.query("refund")
    assert log == ["pre_a:refund", "pre_b:refund window", "post:1"] and res.query == "refund" and res.hits


async def test_mandatory_filters_enforce_tenant_and_refuse_overrides() -> None:
    p = make()
    await load_tenants(p)
    p.hooks.pre_query.append(MandatoryFilters(lambda ctx: {"tenant": ctx.principal.claims["tenant"]}))  # type: ignore[union-attr]
    mine = await p.query("annual price list", ctx=ctx_for("meridian"))
    assert {h.metadata["tenant"] for h in mine.hits} == {"meridian"}
    theirs = await p.query("annual price list", ctx=ctx_for("other"))
    assert {h.metadata["tenant"] for h in theirs.hits} == {"other"}
    # caller filters on other keys combine; the same condition is fine
    ok = await p.query("price", filters={"tenant": "meridian", "allowed_roles": {"any_of": ["public"]}}, ctx=ctx_for("meridian"))
    assert ok.hits and ok.hits[0].metadata["tenant"] == "meridian"
    # overriding is refused, not silently ignored
    with pytest.raises(MandatoryFilterViolation, match="tenant"):
        await p.query("price", filters={"tenant": "other"}, ctx=ctx_for("meridian"))
    with pytest.raises(MandatoryFilterViolation):
        await p.query("price", filters={"tenant": {"any_of": ["meridian", "other"]}}, ctx=ctx_for("meridian"))
    # fails closed: no principal means the function raises, the query never runs unfiltered
    with pytest.raises(AttributeError):
        await p.query("price")
    with pytest.raises(KeyError):
        await p.query("price", ctx=ctx_for(None))


async def test_mandatory_filters_roles_pattern_and_static_form() -> None:
    p = make()
    await load_tenants(p)

    async def by_role(ctx: PipelineContext) -> dict[str, Any]:
        roles = list(ctx.principal.roles) if ctx.principal else []
        return {"allowed_roles": {"any_of": [*roles, "public"]}}

    p.hooks.pre_query.append(MandatoryFilters(by_role))
    staff = await p.query("price list", ctx=ctx_for("x", roles=("staff",)))
    assert {h.metadata["tenant"] for h in staff.hits} == {"meridian"}
    admin = await p.query("price list", ctx=ctx_for("x", roles=("admin",)))
    assert {h.metadata["tenant"] for h in admin.hits} == {"meridian", "other"}
    # `in` and `any_of` are one condition: restating a mandatory filter with the other spelling is not an override
    same = MandatoryFilters.static({"allowed_roles": {"any_of": ["public"]}})
    assert (await same(PipelineContext(), "q", {"allowed_roles": {"in": ["public"]}}))[1]["allowed_roles"] == {"any_of": ["public"]}
    static = MandatoryFilters.static({"tenant": "other"})
    assert static.static_filters == {"tenant": "other"} and static.to_spec() == {"tenant": "other"}
    assert (await static(PipelineContext(), "q", {"x": 1}))[1] == {"x": 1, "tenant": "other"}
    with pytest.raises(Exception, match="cannot be written"):
        MandatoryFilters(lambda ctx: {}).to_spec()
    with pytest.raises(Exception):
        MandatoryFilters.static({"a": {"bogus": 1}})


async def test_post_filter_result_limit_and_dedupe() -> None:
    hits = [
        Hit(chunk_id="1", document_id="d1", text="a b", score=3, metadata={"lang": "en", "ver": 1}),
        Hit(chunk_id="2", document_id="d1", text="A  B", score=2, metadata={"lang": "fr", "ver": 1}),
        Hit(chunk_id="3", document_id="d1", text="c", score=1.5, metadata={"lang": "en", "ver": 2}),
        Hit(chunk_id="4", document_id="d2", text="d", score=1, metadata={"lang": "en", "ver": 2}),
    ]
    ctx = PipelineContext()
    assert [h.chunk_id for h in await PostFilter(lambda md: md["lang"] == "en")(ctx, hits)] == ["1", "3", "4"]
    assert [h.chunk_id for h in await PostFilter({"ver": {"gte": 2}})(ctx, hits)] == ["3", "4"]
    assert [h.chunk_id for h in ResultLimit(per_document=2)(ctx, hits)] == ["1", "2", "4"]
    assert [h.chunk_id for h in ResultLimit(per_document=5, total=2)(ctx, hits)] == ["1", "2"]
    assert [h.chunk_id for h in Dedupe()(ctx, hits)] == ["1", "4"]
    assert [h.chunk_id for h in Dedupe(by="text")(ctx, hits)] == ["1", "3", "4"]
    assert [h.chunk_id for h in Dedupe(by="metadata.ver")(ctx, hits)] == ["1", "3"]
    with pytest.raises(ValueError):
        Dedupe(by="nope")
    with pytest.raises(ValueError):
        ResultLimit(per_document=0)


async def test_post_retrieve_hooks_apply_in_the_pipeline() -> None:
    p = make(hooks={"post_retrieve": [ResultLimit(per_document=1)]})
    await p.ingest(b"# A\n\n" + b"refund policy sentence one. " * 30, filename="a.md")
    res = await p.query("refund policy", top_k=8)
    assert len(res.hits) == 1


# --------------------------------------------------------------------------- answer


async def test_answer_with_citations_post_answer_hook_and_model_alias() -> None:
    model = MockModel([text("Refunds take thirty days [1]."), text("Refunds take thirty days [1].")])
    p = make(answerer=NumberedCitationAnswerer("default"), models=ModelRegistry({"default": model}))
    await p.ingest(b"# R\n\nrefund window is thirty days", filename="r.md")

    def redact(ctx: PipelineContext, answer: Answer) -> Answer:
        return answer.model_copy(update={"answer": answer.answer.replace("thirty", "[N]")})

    p.hooks.post_answer.append(redact)
    ans = await p.answer("how long is the refund window?")
    assert ans.answer == "Refunds take [N] days [1]." and ans.citations[0].chunk_id == ans.hits[0].chunk_id
    other = MockModel([text("I cannot find that in the excerpts.")])
    declined = await p.answer("unrelated", model=other)  # the model's own "cannot find it": an answer without citations
    assert declined.answer == "I cannot find that in the excerpts." and declined.citations == [] and other.call_count == 1
    with pytest.raises(ConfigurationError, match="unknown model alias"):
        await p.answer("x", model="nope")


async def test_answer_without_hits_does_not_call_the_model() -> None:
    model = MockModel([])
    p = make(answerer=NumberedCitationAnswerer(model))
    ans = await p.answer("anything")
    assert ans.refused and ans.answer == "I cannot find this in the indexed documents." and model.call_count == 0


async def test_close_and_context_manager() -> None:
    async with make() as p:
        await p.ingest(b"# A\n\ntext", filename="a.md")
    assert not p._ready
