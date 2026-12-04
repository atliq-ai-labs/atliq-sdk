"""Price tables for cost accounting."""

from __future__ import annotations

from collections.abc import Mapping

from atliq.agents.models.base import Usage

__all__ = ["PriceTable"]


class PriceTable:
    """Maps ``model -> (input_per_million, output_per_million, currency)``.

    There are no built-in prices: they change, and defaults would be hidden global state. Unknown models
    count tokens only; ``Budget(max_cost=...)`` for an unknown model raises ``PriceUnknown`` when the
    agent is configured.
    """

    def __init__(self, prices: Mapping[str, tuple[float, float, str]] | None = None) -> None:
        self._prices: dict[str, tuple[float, float, str]] = {}
        for model, entry in (prices or {}).items():
            self.set(model, *entry)

    def set(self, model: str, input_per_million: float, output_per_million: float, currency: str = "USD") -> None:
        self._prices[model] = (float(input_per_million), float(output_per_million), currency)

    def known(self, model: str | None) -> bool:
        return model is not None and model in self._prices

    def currency(self, model: str) -> str | None:
        entry = self._prices.get(model)
        return entry[2] if entry else None

    def cost(self, model: str | None, input_tokens: int, output_tokens: int) -> float | None:
        """Cost of a call, or ``None`` when the model has no price."""
        if model is None or model not in self._prices:
            return None
        inp, out, _ = self._prices[model]
        return (input_tokens * inp + output_tokens * out) / 1_000_000

    def cost_of(self, model: str | None, usage: Usage) -> float | None:
        return self.cost(model, usage.input_tokens, usage.output_tokens)

    def models(self) -> list[str]:
        return sorted(self._prices)

    def to_dict(self) -> dict[str, tuple[float, float, str]]:
        return dict(self._prices)
