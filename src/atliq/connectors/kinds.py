"""The built-in connectors: the SDK's own stages, models, toolkits and guardrails.

Built-ins are registered under reserved names and resolved *lazily* by dotted path, so importing this module
imports nothing heavy (no ``fastembed``, no ``psycopg``, no network).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from atliq.errors import ConnectorNotFound

if TYPE_CHECKING:
    from atliq.connectors.base import Connector

__all__ = [
    "BUILTINS",
    "KINDS",
    "builtin_names",
    "builtin_target",
    "is_builtin",
    "load_builtin",
]

_STAGES = "atliq.rag.stages"

#: kind -> {registered name -> "module:Class"}. ``guardrail`` is filled lazily from the catalog.
BUILTINS: dict[str, dict[str, str]] = {
    "source": {
        "folder": f"{_STAGES}.sources:FolderSource",
        "crawl": f"{_STAGES}.sources:CrawlSource",
        "bytes": f"{_STAGES}.sources:BytesSource",
    },
    "parser": {
        "light": f"{_STAGES}.parsers:LightParser",
        "docling": f"{_STAGES}.parsers:DoclingParser",
    },
    "chunker": {
        "structure": f"{_STAGES}.chunkers:StructureChunker",
        "sentence": f"{_STAGES}.chunkers:SentenceChunker",
        "fixed": f"{_STAGES}.chunkers:FixedChunker",
    },
    "embedder": {
        "fastembed": f"{_STAGES}.embedders:FastEmbedEmbedder",
        "openai_compatible": f"{_STAGES}.embedders:OpenAICompatibleEmbedder",
        "hash": f"{_STAGES}.embedders:HashEmbedder",
    },
    "index": {
        "pgvector": f"{_STAGES}.indexes:PgVectorIndex",
        "memory": f"{_STAGES}.indexes:InMemoryIndex",
    },
    "retriever": {
        "hybrid": f"{_STAGES}.retrievers:HybridRetriever",
        "vector": f"{_STAGES}.retrievers:VectorRetriever",
        "keyword": f"{_STAGES}.retrievers:KeywordRetriever",
        "hosted": f"{_STAGES}.retrievers:HostedRetriever",
        "fusion": f"{_STAGES}.retrievers:FusionRetriever",
    },
    "reranker": {
        "none": f"{_STAGES}.rerankers:NoRerank",
        "llm": f"{_STAGES}.rerankers:LLMReranker",
    },
    "model": {
        "openai_compatible": "atliq.agents.models.openai_compatible:OpenAICompatible",
    },
    "toolkit": {
        "rest": "atliq.agents.rest:RestToolkit",
        "mcp": "atliq.agents.mcp:McpToolkit",
        "knowledge": "atliq.agents.knowledge:KnowledgeToolkit",
    },
    "guardrail": {},  # the guardrail catalog, see _guardrail_catalog()
}

KINDS: tuple[str, ...] = tuple(BUILTINS)


def _guardrail_catalog() -> dict[str, Any]:
    """``atliq.guardrails.catalog.CATALOG`` (name -> class), or ``{}`` while it cannot be imported."""
    try:
        module = importlib.import_module("atliq.guardrails.catalog")
    except ImportError:
        return {}
    catalog = getattr(module, "CATALOG", None)
    return dict(catalog) if isinstance(catalog, dict) else {}


def builtin_names(kind: str) -> list[str]:
    """Registered names of the built-in connectors of ``kind``."""
    if kind == "guardrail":
        return sorted(_guardrail_catalog())
    return sorted(BUILTINS.get(kind, {}))


def is_builtin(kind: str, name: str) -> bool:
    if kind == "guardrail":
        return name in _guardrail_catalog()
    return name in BUILTINS.get(kind, {})


def builtin_target(kind: str, name: str) -> str:
    """The ``module:Class`` target of a built-in (for guardrails, derived from the loaded class)."""
    if kind == "guardrail":
        cls = _guardrail_catalog().get(name)
        if cls is None:
            raise ConnectorNotFound(f"no built-in guardrail '{name}'")
        return f"{cls.__module__}:{cls.__qualname__}"
    try:
        return BUILTINS[kind][name]
    except KeyError:
        raise ConnectorNotFound(f"no built-in {kind} connector '{name}'") from None


def load_builtin(kind: str, name: str) -> type[Connector]:
    """Import and return the class of a built-in connector."""
    if kind == "guardrail":
        cls = _guardrail_catalog().get(name)
        if cls is None:
            raise ConnectorNotFound(f"no built-in guardrail '{name}'")
        return cls  # type: ignore[no-any-return]
    module_name, _, attr = builtin_target(kind, name).partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConnectorNotFound(f"built-in {kind} connector '{name}' is not available: {exc}") from exc
    try:
        return getattr(module, attr)  # type: ignore[no-any-return]
    except AttributeError:
        raise ConnectorNotFound(f"built-in {kind} connector '{name}': {module_name} has no {attr}") from None
