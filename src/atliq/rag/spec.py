"""Pipeline spec documents: models, JSON schema, validation, and ``Pipeline`` round trips.

Stage entries are ``{type: <name>, ...params}`` (or ``{type, config: {...}}``): the stage determines the connector
kind, and any registered connector may be named. Secrets are never written to specs; reference them as ``${NAME}``.
Regenerate the shipped schema with ``python -m atliq.rag.spec``.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic import ValidationError as PydanticValidationError

from atliq.agents.models.base import ModelRegistry
from atliq.agents.spec.report import ValidationReport
from atliq.connectors.config import resolve_env
from atliq.errors import ConnectorNotFound, NotSpecCompatible
from atliq.rag import filters as flt
from atliq.rag.hooks import MandatoryFilters, PipelineHooks
from atliq.rag.stages.enrichers import MetadataFromPath

if TYPE_CHECKING:
    from atliq.rag.pipeline import Pipeline

__all__ = [
    "BUILTIN_STAGES",
    "PipelineSpec",
    "build_stage",
    "load_shipped_schema",
    "pipeline_from_spec",
    "pipeline_schema",
    "pipeline_to_spec",
    "validate_pipeline_spec",
]

SCHEMA_PATH = Path(__file__).with_name("pipeline.schema.json")

# kind -> built-in name -> "module:Class"
BUILTIN_STAGES: dict[str, dict[str, str]] = {
    "source": {
        "folder": "atliq.rag.stages.sources:FolderSource",
        "crawl": "atliq.rag.stages.sources:CrawlSource",
        "bytes": "atliq.rag.stages.sources:BytesSource",
    },
    "parser": {
        "light": "atliq.rag.stages.parsers:LightParser",
        "docling": "atliq.rag.stages.parsers:DoclingParser",
    },
    "chunker": {
        "structure": "atliq.rag.stages.chunkers:StructureChunker",
        "sentence": "atliq.rag.stages.chunkers:SentenceChunker",
        "fixed": "atliq.rag.stages.chunkers:FixedChunker",
    },
    "embedder": {
        "fastembed": "atliq.rag.stages.embedders:FastEmbedEmbedder",
        "openai_compatible": "atliq.rag.stages.embedders:OpenAICompatibleEmbedder",
        "hash": "atliq.rag.stages.embedders:HashEmbedder",
    },
    "index": {
        "pgvector": "atliq.rag.stages.indexes:PgVectorIndex",
        "memory": "atliq.rag.stages.indexes:InMemoryIndex",
    },
    "retriever": {
        "hybrid": "atliq.rag.stages.retrievers:HybridRetriever",
        "vector": "atliq.rag.stages.retrievers:VectorRetriever",
        "keyword": "atliq.rag.stages.retrievers:KeywordRetriever",
        "hosted": "atliq.rag.stages.retrievers:HostedRetriever",
        "fusion": "atliq.rag.stages.retrievers:FusionRetriever",
    },
    "reranker": {
        "none": "atliq.rag.stages.rerankers:NoRerank",
        "llm": "atliq.rag.stages.rerankers:LLMReranker",
    },
}

#: query transforms are not connectors: name -> (module:Class, takes model)
_TRANSFORMS = {
    "identity": "atliq.rag.stages.transforms:Identity",
    "rewrite": "atliq.rag.stages.transforms:Rewrite",
    "multi_query": "atliq.rag.stages.transforms:MultiQuery",
    "hyde": "atliq.rag.stages.transforms:HyDE",
}

_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$"


# --------------------------------------------------------------------------- models


class StageSpec(BaseModel):
    """``{type: <name>, ...params}``. Parameters may sit beside ``type`` or under ``config``."""

    model_config = ConfigDict(extra="allow")

    type: str
    config: dict[str, Any] = Field(default_factory=dict)


class FusionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["rrf"] = "rrf"
    k: int = Field(default=60, ge=1)
    key: Literal["chunk_id", "text"] = "chunk_id"


class RetrieverSpec(StageSpec):
    mode: Literal["hybrid", "vector", "keyword"] | None = None
    top_k: int | None = Field(default=None, ge=1, le=200)
    fusion: FusionSpec | None = None


class AnswerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    instructions: str = ""
    citations: Literal["numbered"] = "numbered"


class MetadataRuleSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path_regex: str
    set: dict[str, str]


class FiltersSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mandatory: dict[str, Any] = Field(default_factory=dict)


class SourceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    name: str = Field(pattern=_NAME_PATTERN)
    config: dict[str, Any] = Field(default_factory=dict)
    metadata_defaults: dict[str, Any] = Field(default_factory=dict)
    #: delete the documents of this source that a sync did not see
    delete_missing: bool = False


class MetadataSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=_NAME_PATTERN)
    description: str = ""


class PipelineBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parser: StageSpec | None = None
    chunker: StageSpec | None = None
    embedder: StageSpec | None = None
    index: StageSpec | None = None
    retriever: RetrieverSpec | None = None
    transforms: list[StageSpec] = Field(default_factory=list)
    rerank: StageSpec | None = None
    answer: AnswerSpec = Field(default_factory=AnswerSpec)
    metadata_rules: list[MetadataRuleSpec] = Field(default_factory=list)
    filters: FiltersSpec = Field(default_factory=FiltersSpec)
    sources: list[SourceSpec] = Field(default_factory=list)


class PipelineSpec(BaseModel):
    """A pipeline spec document (``apiVersion: atliq.rag/v1``, ``kind: Pipeline``)."""

    model_config = ConfigDict(extra="forbid")

    apiVersion: Literal["atliq.rag/v1"]
    kind: Literal["Pipeline"]
    metadata: MetadataSpec
    spec: PipelineBody = Field(default_factory=PipelineBody)


def pipeline_schema() -> dict[str, Any]:
    return PipelineSpec.model_json_schema()


def load_shipped_schema() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return loaded


def write_schema(path: Path = SCHEMA_PATH) -> Path:
    path.write_text(json.dumps(pipeline_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- building stages


def _load(dotted: str) -> Any:
    module, _, cls = dotted.partition(":")
    return getattr(importlib.import_module(module), cls)


def _entry_params(entry: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    params = {k: v for k, v in entry.items() if k not in ("type", "config")}
    params.update(entry.get("config") or {})
    return str(entry["type"]), params


def _lookup(kind: str, name: str) -> Any:
    builtin = BUILTIN_STAGES.get(kind, {})
    if name in builtin:
        return _load(builtin[name])
    try:
        from atliq.connectors import registry

        return registry.get(kind, name)
    except (ImportError, AttributeError, ConnectorNotFound):
        pass
    raise ConnectorNotFound(f"unknown {kind} type '{name}'; built-in: {', '.join(sorted(builtin)) or '(none)'}")


def build_stage(kind: str, entry: Mapping[str, Any], *, env: Mapping[str, str] | None = None, resolve: bool = True) -> Any:
    """Create a stage from a spec entry (``${NAME}`` references resolve from ``env``)."""
    name, params = _entry_params(entry)
    if resolve:
        params = resolve_env(params, env)
    cls = _lookup(kind, name)
    return cls(config=params)


def _build_transform(entry: Mapping[str, Any], env: Mapping[str, str] | None) -> Any:
    name, params = _entry_params(entry)
    params = resolve_env(params, env)
    if name not in _TRANSFORMS:
        raise ConnectorNotFound(f"unknown transform '{name}'; built-in: {', '.join(sorted(_TRANSFORMS))}")
    return _load(_TRANSFORMS[name])(**params)


# --------------------------------------------------------------------------- validation


def _loc_path(loc: tuple[Any, ...]) -> str:
    out = ""
    for part in loc:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out


def validate_pipeline_spec(doc: Any) -> ValidationReport:
    """Validate a pipeline spec document: the schema, stage names and their configuration, metadata rules,
    mandatory filters and source names. Nothing is connected to; no secrets are needed."""
    report = ValidationReport()
    try:
        spec = PipelineSpec.model_validate(doc)
    except PydanticValidationError as exc:
        for err in exc.errors():
            report.error(_loc_path(err["loc"]) or "<document>", err["msg"], err["type"])
        return report
    body = spec.spec

    def check_stage(kind: str, entry: StageSpec | None, path: str) -> None:
        if entry is None:
            return
        raw = entry.model_dump(exclude_none=True)
        raw.pop("config", None)
        raw.update(entry.config)
        name, params = _entry_params(raw)
        try:
            cls = _lookup(kind, name)
        except ConnectorNotFound as exc:
            report.error(f"{path}.type", str(exc), "UNKNOWN_STAGE")
            return
        try:
            cls.Config.model_validate(params)
        except PydanticValidationError as exc:
            for err in exc.errors():
                report.error(f"{path}.{_loc_path(err['loc'])}" if err["loc"] else path, err["msg"], err["type"])

    check_stage("parser", body.parser, "spec.parser")
    check_stage("chunker", body.chunker, "spec.chunker")
    check_stage("embedder", body.embedder, "spec.embedder")
    check_stage("index", body.index, "spec.index")
    check_stage("retriever", body.retriever, "spec.retriever")
    check_stage("reranker", body.rerank, "spec.rerank")
    for i, t in enumerate(body.transforms):
        if t.type not in _TRANSFORMS:
            report.error(f"spec.transforms[{i}].type", f"unknown transform '{t.type}'; built-in: {', '.join(sorted(_TRANSFORMS))}", "UNKNOWN_STAGE")
    for i, rule in enumerate(body.metadata_rules):
        try:
            re.compile(rule.path_regex)
        except re.error as exc:
            report.error(f"spec.metadata_rules[{i}].path_regex", f"invalid regular expression: {exc}")
    try:
        flt.validate_filters(body.filters.mandatory, "spec.filters.mandatory")
    except flt.FilterError as exc:
        report.error("spec.filters.mandatory", str(exc), "INVALID_FILTER")
    seen: set[str] = set()
    for i, src in enumerate(body.sources):
        if src.name in seen:
            report.error(f"spec.sources[{i}].name", f"duplicate source name '{src.name}'")
        seen.add(src.name)
        check_stage("source", StageSpec(type=src.type, config=src.config), f"spec.sources[{i}]")
    return report


# --------------------------------------------------------------------------- Pipeline <-> spec


def _stage_spec(obj: Any, path: str) -> dict[str, Any]:
    to_spec = getattr(obj, "to_spec", None)
    if to_spec is None:
        raise NotSpecCompatible(path, f"{type(obj).__name__} is custom code and cannot be written to a spec")
    try:
        out: dict[str, Any] = to_spec()
    except NotSpecCompatible as exc:
        raise NotSpecCompatible(path, str(exc)) from exc
    return out


def pipeline_to_spec(pipeline: Pipeline) -> dict[str, Any]:
    """The spec document of ``pipeline``; raises ``NotSpecCompatible(path)`` for custom stages and hooks."""
    from atliq.rag.stages.answer import NumberedCitationAnswerer
    from atliq.rag.stages.transforms import Identity

    body: dict[str, Any] = {}
    parser = _stage_spec(pipeline.parser, "spec.parser")
    if parser != {"type": "light"}:
        body["parser"] = parser
    body["chunker"] = _stage_spec(pipeline.chunker, "spec.chunker")
    body["embedder"] = _stage_spec(pipeline.embedder, "spec.embedder")
    body["index"] = _stage_spec(pipeline.index, "spec.index")
    body["retriever"] = _stage_spec(pipeline.retriever, "spec.retriever")
    body["transforms"] = [
        _stage_spec(t, f"spec.transforms[{i}]") for i, t in enumerate(pipeline.transforms) if not isinstance(t, Identity)
    ]
    body["rerank"] = _stage_spec(pipeline.reranker, "spec.rerank")
    if not isinstance(pipeline.answerer, NumberedCitationAnswerer):
        raise NotSpecCompatible("spec.answer", "only NumberedCitationAnswerer can be written to a spec")
    body["answer"] = pipeline.answerer.to_spec()
    rules: list[dict[str, Any]] = []
    for i, enricher in enumerate(pipeline.enrichers):
        if not isinstance(enricher, MetadataFromPath):
            raise NotSpecCompatible(f"spec.enrichers[{i}]", f"{type(enricher).__name__} cannot be written to a spec")
        rules.extend(enricher.to_spec())
    body["metadata_rules"] = rules
    mandatory: dict[str, Any] = {}
    for name in ("pre_ingest", "post_parse", "post_chunk", "pre_query", "post_retrieve", "post_answer"):
        for i, hook in enumerate(getattr(pipeline.hooks, name)):
            if name == "pre_query" and isinstance(hook, MandatoryFilters) and hook.static_filters is not None:
                mandatory = flt.merge_filters(mandatory, hook.static_filters)
                continue
            raise NotSpecCompatible(f"hooks.{name}[{i}]", "hooks are code; only static MandatoryFilters can be written to a spec")
    body["filters"] = {"mandatory": mandatory}
    sources: list[dict[str, Any]] = []
    for i, entry in enumerate(pipeline.sources):
        cfg = _stage_spec(entry.source, f"spec.sources[{i}]")
        stype = cfg.pop("type")
        if entry.metadata_rules:
            raise NotSpecCompatible(
                f"spec.sources[{i}].metadata_rules", "the spec has one pipeline-wide metadata_rules list; per-source rules are code"
            )
        item: dict[str, Any] = {"type": stype, "name": entry.name, "config": cfg, "metadata_defaults": dict(entry.metadata_defaults)}
        if entry.delete_missing:
            item["delete_missing"] = True
        sources.append(item)
    body["sources"] = sources
    return {
        "apiVersion": "atliq.rag/v1",
        "kind": "Pipeline",
        "metadata": {"name": pipeline.name, "description": pipeline.description},
        "spec": body,
    }


def pipeline_from_spec(
    doc: Mapping[str, Any],
    *,
    models: ModelRegistry | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    hooks: PipelineHooks | Mapping[str, Any] | None = None,
) -> Pipeline:
    from atliq.rag.pipeline import Pipeline, SourceEntry
    from atliq.rag.stages.answer import NumberedCitationAnswerer
    from atliq.rag.stages.retrievers import HybridRetriever

    validate_pipeline_spec(doc).raise_if_invalid()
    spec = PipelineSpec.model_validate(doc)
    body = spec.spec
    name = spec.metadata.name
    over = dict(overrides or {})

    def stage(kind: str, key: str, entry: StageSpec | None, default: Any) -> Any:
        if key in over:
            return over[key]
        if entry is None:
            return default() if callable(default) else default
        raw = entry.model_dump(exclude_none=True)
        return build_stage(kind, raw, env=env)

    def flat(model: BaseModel) -> dict[str, Any]:
        return model.model_dump(exclude_none=True, exclude_defaults=False)

    retriever: Any
    if "retriever" in over:
        retriever = over["retriever"]
    elif body.retriever is None:
        retriever = HybridRetriever(top_k=8)
    else:
        raw = flat(body.retriever)
        if body.retriever.fusion is None:
            raw.pop("fusion", None)
        retriever = build_stage("retriever", raw, env=env)

    embedder = stage("embedder", "embedder", body.embedder, lambda: build_stage("embedder", {"type": "fastembed"}, env=env))
    index = stage("index", "index", body.index, lambda: build_stage("index", {"type": "pgvector", "collection": name}, env=env))
    transforms = over["transforms"] if "transforms" in over else [_build_transform(flat(t), env) for t in body.transforms]
    enrichers = list(over["enrichers"]) if "enrichers" in over else (
        [MetadataFromPath([r.model_dump() for r in body.metadata_rules])] if body.metadata_rules else []
    )
    answerer = over.get("answerer") or NumberedCitationAnswerer(body.answer.model, body.answer.instructions)
    sources = [
        SourceEntry(
            s.name,
            build_stage("source", {"type": s.type, "config": s.config}, env=env),
            dict(s.metadata_defaults),
            [],
            s.delete_missing,
        )
        for s in body.sources
    ]
    pipeline_hooks = PipelineHooks.coerce(hooks)
    if body.filters.mandatory:
        pipeline_hooks.pre_query.insert(0, MandatoryFilters.static(body.filters.mandatory))
    return Pipeline(
        name,
        embedder=embedder,
        index=index,
        parser=stage("parser", "parser", body.parser, None),
        chunker=stage("chunker", "chunker", body.chunker, None),
        enrichers=enrichers,
        transforms=transforms,
        retriever=retriever,
        reranker=stage("reranker", "reranker", body.rerank, None),
        answerer=answerer,
        hooks=pipeline_hooks,
        models=models,
        sources=sources,
        description=spec.metadata.description,
    )


def main(argv: list[str] | None = None) -> int:
    """``python -m atliq.rag.spec`` (re)writes the shipped ``pipeline.schema.json``."""
    path = write_schema()
    sys.stdout.write(f"wrote {path}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
