"""Typed tools and typed output: the model returns a validated Pydantic object.

Validation failures re-prompt the model with the error (up to ``output_retries``), then raise
``OutputValidationError``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from atliq.agents import Agent
from atliq.testing import MockModel, json, tool_call


class Order(BaseModel):
    id: str
    total: float


class Decision(BaseModel):
    refund: bool
    amount: float = Field(ge=0)
    reason: str


model = MockModel(
    [
        tool_call("get_order", order_id="O-1042"),
        json({"refund": True, "amount": "lots", "reason": "damaged"}),  # fails validation: amount is not a number
        json({"refund": True, "amount": 1299.0, "reason": "arrived damaged"}),
    ]
)
agent = Agent(model, instructions="Decide whether to refund the order.", output_type=Decision)


@agent.tool
def get_order(order_id: str) -> Order:
    """Look up an order.

    Args:
        order_id: The order identifier.
    """
    return Order(id=order_id, total=1299.0)


if __name__ == "__main__":
    result = agent.run_sync("Order O-1042 arrived damaged.")
    print(result.output)  # Decision(refund=True, amount=1299.0, reason='arrived damaged')
    print("validation retries:", result.state.output_retries_used)
