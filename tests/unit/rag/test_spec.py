from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from atliq.agents.models.base import ModelRegistry
from atliq.errors import ConfigurationError, NotSpecCompatible
from atliq.rag import (
    CallableChunker,
    CallableReranker,
    FolderSource,
    HashEmbedder,
    HostedRetriever,
    HyDE,
    InMemoryIndex,
    MandatoryFilters,
    MetadataFromPath,
    MultiQuery,
    NumberedCitationAnswerer,
    Pipeline,
    PostFilter,
    Rewrite,
    SourceEntry,
    StaticMetadata,
)
from atliq.rag.spec import (
    PipelineSpec,
    build_stage,
    load_shipped_schema,
    pipeline_schema,
    validate_pipeline_spec,
)
from atliq.testing import MockModel, text

SPEC_YAML = """
apiVersion: atliq.rag/v1
kind: Pipeline
metadata: {name: handbook, description: Employee handbook}
spec:
  chunker:   {type: structure, max_tokens: 480, overlap: 64}
  embedder:  {type: fastembed, model: BAAI/bge-small-en-v1.5}
  index:     {type: pgvector, collection: handbook}
  retriever: {type: hybrid, mode: hybrid, top_k: 8, fusion: {type: rrf, k: 60}}
  transforms: [{type: rewrite, model: default}]
  rerank:    {type: none}
  answer:    {model: default, instructions: "Be brief.", citations: numbered}
  metadata_rules: [{path_regex: "/policies/([^/]+)/", set: {doc_type: "$1"}}]
  filters:   {mandatory: {tenant: meridian}}
  sources:   [{type: folder, name: docs, config: {path: ./data}, metadata_defaults: {team: hr}}]
"""


def spec() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(SPEC_YAML)
    return loaded


def errors(doc: Any) -> dict[str, str]:
    return {e.path: e.message for e in validate_pipeline_spec(doc).errors}


# --------------------------------------------------------------------------- schema and validation


def test_prd_example_is_valid() -> None:
    report = validate_pipeline_spec(spec())
    assert report.ok, report.errors


def test_shipped_schema_is_up_to_date() -> None:
    assert load_shipped_schema() == json.loads(json.dumps(pipeline_schema())), "run: python -m atliq.rag.spec"
    props = load_shipped_schema()["properties"]
    assert set(props) == {"apiVersion", "kind", "metadata", "spec"}


def test_minimal_document_is_valid_and_defaults_apply() -> None:
    doc = {"apiVersion": "atliq.rag/v1", "kind": "Pipeline", "metadata": {"name": "min"}}
    assert validate_pipeline_spec(doc).ok
    assert PipelineSpec.model_validate(doc).spec.answer.citations == "numbered"


@pytest.mark.parametrize(
    ("mutate", "path"),
    [
        (lambda d: d.update(apiVersion="atliq.rag/v2"), "apiVersion"),
        (lambda d: d["metadata"].update(name="bad name!"), "metadata.name"),
        (lambda d: d["spec"].update(chunker={"type": "nope"}), "spec.chunker.type"),
        (lambda d: d["spec"].update(chunker={"type": "structure", "max_tokens": 10, "overlap": 50}), "spec.chunker"),
        (lambda d: d["spec"].update(chunker={"type": "structure", "bogus": 1}), "spec.chunker"),
        (lambda d: d["spec"]["retriever"].update(top_k=0), "spec.retriever.top_k"),
        (lambda d: d["spec"]["retriever"].update(mode="best"), "spec.retriever.mode"),
        (lambda d: d["spec"].update(transforms=[{"type": "rewrite"}, {"type": "magic"}]), "spec.transforms[1].type"),
        (lambda d: d["spec"].update(metadata_rules=[{"path_regex": "(", "set": {}}]), "spec.metadata_rules[0].path_regex"),
        (lambda d: d["spec"]["filters"].update(mandatory={"a": {"between": [1, 2]}}), "spec.filters.mandatory"),
        (lambda d: d["spec"]["sources"].append({"type": "folder", "name": "docs", "config": {"path": "x"}}), "spec.sources[1].name"),
        (lambda d: d["spec"]["sources"].append({"type": "crawl", "name": "web", "config": {}}), "spec.sources[1].base_url"),
        (lambda d: d["spec"]["answer"].update(citations="footnotes"), "spec.answer.citations"),
        (lambda d: d.update(extra=1), "extra"),
    ],
)
def test_validation_errors_carry_paths(mutate: Any, path: str) -> None:
    doc = spec()
    mutate(doc)
    assert any(p == path or p.startswith(path) for p in errors(doc)), errors(doc)


def test_stage_params_may_sit_under_config() -> None:
    doc = spec()
    doc["spec"]["chunker"] = {"type": "structure", "config": {"max_tokens": 200, "overlap": 20}}
    assert validate_pipeline_spec(doc).ok
    stage = build_stage("chunker", doc["spec"]["chunker"])
    assert (stage.max_tokens, stage.overlap) == (200, 20)


# --------------------------------------------------------------------------- building pipelines


def build(doc: dict[str, Any] | None = None, **kw: Any) -> Pipeline:
    return Pipeline.from_spec(
        doc or spec(),
        models=ModelRegistry({"default": MockModel([text("x")] * 4)}),
        overrides={"index": InMemoryIndex("handbook"), "embedder": HashEmbedder(), **kw.pop("overrides", {})},
        **kw,
    )


async def test_from_spec_builds_every_stage(tmp_path: Path) -> None:
    doc = spec()
    (tmp_path / "policies" / "refunds").mkdir(parents=True)
    (tmp_path / "policies" / "refunds" / "annual.md").write_text("# Annual\n\nannual plans refund within 30 days")
    doc["spec"]["sources"][0]["config"]["path"] = str(tmp_path)
    p = build(doc)
    assert p.name == "handbook" and p.description == "Employee handbook"
    assert (p.chunker.max_tokens, p.chunker.overlap) == (480, 64)  # type: ignore[attr-defined]
    assert p.retriever.top_k == 8 and p.retriever.fusion.k == 60
    assert isinstance(p.transforms[0], Rewrite) and isinstance(p.answerer, NumberedCitationAnswerer)
    assert p.answerer.instructions == "Be brief." and p.answerer.model.alias == "default"
    assert isinstance(p.enrichers[0], MetadataFromPath) and isinstance(p.hooks.pre_query[0], MandatoryFilters)
    assert [s.name for s in p.sources] == ["docs"] and p.sources[0].metadata_defaults == {"team": "hr"}
    report = await p.ingest_sources()
    assert report.documents == 1
    # mandatory filter from the spec applies; metadata rule and source defaults are on the chunks
    assert (await p.query("annual refund", filters={"tenant": "meridian"})).hits == []  # nothing carries tenant=meridian
    chunk = next(iter(p.index._chunks.values())).chunk  # type: ignore[attr-defined]
    assert chunk.metadata["doc_type"] == "refunds" and chunk.metadata["team"] == "hr"


def test_defaults_when_stages_are_not_listed() -> None:
    doc = {"apiVersion": "atliq.rag/v1", "kind": "Pipeline", "metadata": {"name": "bare"}}
    p = Pipeline.from_spec(doc, overrides={"index": InMemoryIndex(), "embedder": HashEmbedder()})
    assert type(p.chunker).__name__ == "StructureChunker" and type(p.retriever).__name__ == "HybridRetriever"
    assert type(p.reranker).__name__ == "NoRerank" and p.hooks.is_empty()
    defaults = Pipeline.from_spec(doc)
    assert type(defaults.embedder).__name__ == "FastEmbedEmbedder"
    assert type(defaults.index).__name__ == "PgVectorIndex" and defaults.index.collection == "bare"  # type: ignore[attr-defined]


def test_env_references_resolve_and_secrets_stay_out_of_specs() -> None:
    doc = spec()
    doc["spec"]["index"] = {"type": "pgvector", "collection": "handbook", "dsn": "${PIPELINE_DSN}"}
    p = Pipeline.from_spec(doc, env={"PIPELINE_DSN": "postgresql://u:pw@db/app"}, overrides={"embedder": HashEmbedder()})
    assert p.index._dsn.get_secret_value() == "postgresql://u:pw@db/app"  # type: ignore[attr-defined]
    assert "pw" not in repr(p.index) and "pw" not in json.dumps(p.to_spec())
    with pytest.raises(ConfigurationError, match="PIPELINE_DSN"):
        Pipeline.from_spec(doc, env={}, overrides={"embedder": HashEmbedder()})
    with pytest.raises(ConfigurationError, match="invalid spec"):
        Pipeline.from_spec({"apiVersion": "x"})


# --------------------------------------------------------------------------- to_spec


def test_spec_round_trip_is_stable() -> None:
    p = build()
    first = p.to_spec()
    assert validate_pipeline_spec(first).ok
    again = build(first).to_spec()
    assert again == first
    body = first["spec"]
    assert body["chunker"] == {"type": "structure", "max_tokens": 480, "overlap": 64}
    assert body["retriever"]["fusion"] == {"type": "rrf", "k": 60}
    assert body["answer"] == {"instructions": "Be brief.", "citations": "numbered", "model": "default"}
    assert body["filters"] == {"mandatory": {"tenant": "meridian"}}
    assert body["metadata_rules"] == [{"path_regex": "/policies/([^/]+)/", "set": {"doc_type": "$1"}}]
    assert body["sources"][0]["type"] == "folder" and body["sources"][0]["config"]["path"] == "./data"
    assert body["transforms"] == [{"type": "rewrite", "model": "default"}]


def test_all_builtin_stage_kinds_round_trip() -> None:
    doc = spec()
    doc["spec"].update(
        parser={"type": "light", "max_pages": 5},
        chunker={"type": "sentence", "max_tokens": 200, "overlap": 20},
        retriever={"type": "vector", "top_k": 4},
        transforms=[{"type": "multi_query", "model": "default", "n": 2}, {"type": "hyde", "model": "default"}],
        rerank={"type": "llm", "model": "default", "top_n": 3},
    )
    p = build(doc)
    assert [type(t) for t in p.transforms] == [MultiQuery, HyDE]
    out = p.to_spec()["spec"]
    assert out["parser"] == {"type": "light", "max_pages": 5} and out["chunker"]["type"] == "sentence"
    assert out["retriever"]["type"] == "vector" and out["rerank"]["type"] == "llm" and out["rerank"]["top_n"] == 3
    assert [t["type"] for t in out["transforms"]] == ["multi_query", "hyde"]
    assert build(p.to_spec()).to_spec() == p.to_spec()


@pytest.mark.parametrize(
    ("make", "path"),
    [
        (lambda: Pipeline("x", embedder=HashEmbedder(), index=InMemoryIndex(), chunker=CallableChunker(lambda b, s: [])), "spec.chunker"),
        (lambda: Pipeline("x", embedder=HashEmbedder(), index=InMemoryIndex(), reranker=CallableReranker(lambda q, h, c: h)), "spec.rerank"),
        (lambda: Pipeline("x", embedder=HashEmbedder(), index=InMemoryIndex(), retriever=HostedRetriever("remote")), "spec.retriever"),
        (lambda: Pipeline("x", embedder=HashEmbedder(), index=InMemoryIndex(), enrichers=[StaticMetadata({"a": "b"})]), "spec.enrichers[0]"),
        (lambda: Pipeline("x", embedder=HashEmbedder(), index=InMemoryIndex(), answerer=object()), "spec.answer"),
        (lambda: Pipeline("x", embedder=HashEmbedder(), index=InMemoryIndex(), transforms=[type("T", (), {"transform": lambda s, q, c: [q]})()]), "spec.transforms[0]"),
        (lambda: Pipeline("x", embedder=HashEmbedder(), index=InMemoryIndex(), hooks={"pre_query": [MandatoryFilters(lambda c: {})]}), "hooks.pre_query[0]"),
        (lambda: Pipeline("x", embedder=HashEmbedder(), index=InMemoryIndex(), hooks={"post_retrieve": [PostFilter({"a": 1})]}), "hooks.post_retrieve[0]"),
        (lambda: Pipeline("x", embedder=HashEmbedder(), index=InMemoryIndex(), sources=[SourceEntry("s", object())]), "spec.sources[0]"),
    ],
)
def test_custom_code_is_not_spec_compatible(make: Any, path: str) -> None:
    with pytest.raises(NotSpecCompatible) as err:
        make().to_spec()
    assert err.value.path == path


def test_compatible_pipeline_built_in_code_exports_a_valid_spec() -> None:
    p = Pipeline(
        "code-built",
        embedder=HashEmbedder(dimensions=64),
        index=InMemoryIndex("c"),
        hooks={"pre_query": [MandatoryFilters.static({"tenant": "a"})]},
        sources=[SourceEntry("docs", FolderSource("./docs"), {"team": "hr"})],
    )
    doc = p.to_spec()
    assert validate_pipeline_spec(doc).ok, validate_pipeline_spec(doc).errors
    assert doc["spec"]["embedder"] == {"type": "hash", "dimensions": 64}
    assert copy.deepcopy(doc)["metadata"]["name"] == "code-built"
