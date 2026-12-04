"""A calculator agent: a decorator for tools, a model you can swap, one call to run.

Offline by default (a scripted mock model). To use a real model, point the SDK at any OpenAI compatible
gateway:

    ATLIQ_MODEL_BASE_URL=http://localhost:4000/v1 ATLIQ_MODEL_API_KEY=... python examples/hello.py
"""

from __future__ import annotations

import os

from atliq.agents import Agent
from atliq.agents.models import Model, OpenAICompatible
from atliq.testing import MockModel, text, tool_call


def make_model() -> Model:
    if os.environ.get("ATLIQ_MODEL_BASE_URL"):
        return OpenAICompatible(
            base_url=os.environ["ATLIQ_MODEL_BASE_URL"], api_key=os.environ.get("ATLIQ_MODEL_API_KEY"), model="default"
        )
    return MockModel(
        [
            tool_call("add", a=5184, b=3348432),
            tool_call("multiply", a=3353616, b=29),
            text("(5184 + 3348432) * 29 = 97254864"),
        ]
    )


agent = Agent(model=make_model(), instructions="You are a careful calculator.")


@agent.tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@agent.tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


if __name__ == "__main__":
    result = agent.run_sync("Calculate (5184 + 3348432) * 29")
    print(result.output)
    print(f"{result.usage.model_calls} model calls, {result.usage.tool_calls} tool calls")
