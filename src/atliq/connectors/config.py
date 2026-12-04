"""Connector configuration: ``ConnectorConfig``, ``HealthStatus`` and ``${ENV}`` resolution."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict

from atliq.errors import ConfigurationError

__all__ = ["ConnectorConfig", "HealthStatus", "resolve_env"]


class ConnectorConfig(BaseModel):
    """Base class of every connector's ``Config``. Unknown keys are rejected. Declare secrets as
    ``pydantic.SecretStr`` so they never appear in ``repr``, logs or spans."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)


class HealthStatus(BaseModel):
    ok: bool = True
    detail: str | None = None
    latency_ms: float | None = None


_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def resolve_env(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Replace ``${NAME}`` in every string of ``value`` with the environment variable ``NAME``.

    Secrets are never written in specs; they are referenced this way and resolved when the connector is
    created. An unset variable raises ``ConfigurationError`` (code ``ENV_NOT_SET``).
    """
    source = os.environ if env is None else env
    if isinstance(value, str):

        def sub(m: re.Match[str]) -> str:
            name = m.group(1)
            if name not in source:
                raise ConfigurationError(f"environment variable {name} is not set", "ENV_NOT_SET")
            return source[name]

        return _ENV_RE.sub(sub, value)
    if isinstance(value, dict):
        return {k: resolve_env(v, env) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [resolve_env(v, env) for v in value]
    return value
