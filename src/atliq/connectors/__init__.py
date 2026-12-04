"""Connectors: the SDK's extension mechanism.

>>> from atliq.connectors import RetrieverConnector, ConnectorConfig, HealthStatus
>>> from atliq.connectors import registry
>>> registry.create("retriever", "example-search", {"base_url": "https://search.example/api"})
"""

from atliq.connectors import kinds, registry
from atliq.connectors.base import (
    ChunkerConnector,
    Connector,
    EmbedderConnector,
    GuardrailConnector,
    IndexConnector,
    ModelConnector,
    ParserConnector,
    RerankerConnector,
    RetrieverConnector,
    SourceConnector,
    Toolkit,
    run_sync,
)
from atliq.connectors.config import ConnectorConfig, HealthStatus, resolve_env
from atliq.connectors.registry import ConnectorInfo, ConnectorRegistry

__all__ = [
    "ChunkerConnector",
    "Connector",
    "ConnectorConfig",
    "ConnectorInfo",
    "ConnectorRegistry",
    "EmbedderConnector",
    "GuardrailConnector",
    "HealthStatus",
    "IndexConnector",
    "ModelConnector",
    "ParserConnector",
    "RerankerConnector",
    "RetrieverConnector",
    "SourceConnector",
    "Toolkit",
    "kinds",
    "registry",
    "resolve_env",
    "run_sync",
    "scaffold_connector",
]


def __getattr__(name: str) -> object:
    if name == "scaffold_connector":
        from atliq.connectors.scaffold import scaffold_connector

        return scaffold_connector
    raise AttributeError(f"module 'atliq.connectors' has no attribute {name!r}")
