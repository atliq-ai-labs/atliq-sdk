"""Shared plumbing of the built-in stages: config construction, spec output and model references."""

from __future__ import annotations

from typing import Any

from pydantic import SecretStr
from pydantic_core import to_jsonable_python

from atliq.agents.models.base import Model, ModelRegistry
from atliq.connectors.config import ConnectorConfig
from atliq.errors import ConfigurationError, NotSpecCompatible

__all__ = ["ModelRef", "StageMixin"]


class StageMixin:
    """Mixed into every built-in stage (before the connector base class).

    * constructors keep their natural positional signatures *and* accept ``config=`` (a ``Config`` or a
      dict), so the registry can build any stage with ``cls(config=...)`` / ``cls.from_config(...)``;
    * :meth:`to_spec` writes the non-secret configuration as a spec stage entry.
    """

    name: str
    config: ConnectorConfig

    @classmethod
    def _make_config(cls, config: ConnectorConfig | dict[str, Any] | None, **kwargs: Any) -> Any:
        config_cls: Any = cls.__dict__.get("Config") or next(
            (c.__dict__["Config"] for c in cls.__mro__ if "Config" in c.__dict__), ConnectorConfig
        )
        if config is None:
            return config_cls(**kwargs)
        if isinstance(config, ConnectorConfig):
            return config
        return config_cls(**config)

    def to_spec(self) -> dict[str, Any]:
        """``{"type": <name>, <non-secret config fields>}``. Secrets are never written to specs: they come
        from the environment (``${NAME}`` references) when a pipeline is loaded."""
        out: dict[str, Any] = {"type": self.name}
        for field_name in type(self.config).model_fields:
            value = getattr(self.config, field_name)
            if value is None or isinstance(value, SecretStr):
                continue
            out[field_name] = to_jsonable_python(value)
        return out


class ModelRef:
    """A model, or an alias resolved later against a ``ModelRegistry`` (specs name models by alias)."""

    def __init__(self, model: Model | str | None) -> None:
        self.ref = model
        self._resolved: Model | None = model if model is not None and not isinstance(model, str) else None

    def bind(self, registry: ModelRegistry | None) -> None:
        if isinstance(self.ref, str) and registry is not None and self.ref in registry:
            self._resolved = registry.resolve(self.ref)

    def get(self, override: Model | None = None) -> Model:
        if override is not None:
            return override
        if self._resolved is not None:
            return self._resolved
        if isinstance(self.ref, str):
            raise ConfigurationError(
                f"model alias '{self.ref}' is not resolved: pass models=ModelRegistry({{...}}) to the pipeline",
                "MODEL_ALIAS_UNRESOLVED",
            )
        raise ConfigurationError("this stage needs a model", "MODEL_REQUIRED")

    @property
    def alias(self) -> str | None:
        return self.ref if isinstance(self.ref, str) else None

    def spec_alias(self, path: str) -> str | None:
        if self.ref is None:
            return None
        if isinstance(self.ref, str):
            return self.ref
        raise NotSpecCompatible(path, "a Model object cannot be written to a spec; use a model alias")
