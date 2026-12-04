"""Base class of the catalog guardrails."""

from __future__ import annotations

from typing import Any

from atliq.agents.models.base import Model
from atliq.connectors.base import GuardrailConnector

__all__ = ["CatalogGuardrail"]


class CatalogGuardrail(GuardrailConnector):
    """A built-in guardrail: a ``GuardrailConnector`` with a spec form (``to_spec``)."""

    version = "1.0.0"
    #: True when ``check`` calls a model (counted against the run's budget and traced).
    uses_model: bool = False

    def _spec_config(self) -> dict[str, Any]:
        return self.config.model_dump(mode="json", exclude_none=True)

    def to_spec(self) -> dict[str, Any]:
        """``{"name": ..., "config": {...}}`` as written in a spec document.

        Raises ``NotSpecCompatible`` when the configuration holds something a document cannot (a Pydantic
        class, a model object, a compiled pattern).
        """
        return {"name": self.name, "config": self._spec_config()}

    def _model(self) -> Model | None:
        """The configured model object, or ``None`` to use the run's model. A string is an alias that
        only the host (AgentBuilder) can resolve; locally it means "the run's model"."""
        m = getattr(self.config, "model", None)
        if m is None or isinstance(m, str):
            return None
        return m  # type: ignore[no-any-return]

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.config!r})"
