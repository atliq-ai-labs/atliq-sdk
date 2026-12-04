"""``MockModel`` without a script: the default responder AgentBuilder's mock mode uses."""

from __future__ import annotations

import json
from typing import Any

import pytest

from atliq.agents import Agent, tool
from atliq.agents.models import MockModel
from atliq.agents.models.base import Message, ModelSettings
from atliq.agents.models.mock import example_from_schema
from atliq.agents.workflow import Workflow

SPEC: dict[str, Any] = {
    "apiVersion": "atliq.agentbuilder/v1",
    "kind": "Agent",
    "metadata": {"id": "mock-demo", "name": "Mock demo"},
    "spec": {
        "model": "default",
        "workflow": {
            "start": "classify",
            "steps": [
                {
                    "id": "classify",
                    "type": "llm",
                    "prompt": "Is this a refund request? Message: {{ input.message }}",
                    "output": {
                        "format": "json",
                        "schema": {
                            "type": "object",
                            "required": ["wants_refund", "reason", "score", "count", "tags", "detail"],
                            "properties": {
                                "wants_refund": {"type": "boolean"},
                                "reason": {"type": "string"},
                                "score": {"type": "number"},
                                "count": {"type": "integer"},
                                "tags": {"type": "array", "items": {"type": "string"}},
                                "detail": {"type": "object", "required": ["note"], "properties": {"note": {"type": "string"}}},
                                "optional_field": {"type": "string"},
                            },
                        },
                    },
                    "next": "summarize",
                },
                {"id": "summarize", "type": "llm", "prompt": "Summarize: {{ input.message }}", "next": "done"},
                {"id": "done", "type": "end", "output": {"classified": "{{ steps.classify.output }}", "summary": "{{ steps.summarize.output }}"}},
            ],
        },
    },
}


async def test_text_answer_echoes_the_first_80_characters_of_the_prompt() -> None:
    model = MockModel()
    result = await Agent(model).run("hello world")
    assert result.status == "completed" and result.output == "[mock] hello world"
    long_prompt = "x" * 200
    assert (await Agent(MockModel()).run(long_prompt)).output == "[mock] " + "x" * 80


async def test_the_prompt_is_the_last_user_message_not_the_instructions() -> None:
    result = await Agent(MockModel.default(), instructions="You are terse. " * 20).run("the question")
    assert result.output == "[mock] the question"


async def test_usage_is_the_characters_sent_divided_by_four() -> None:
    model = MockModel.default()
    response = await model.request([Message.system("a" * 40), Message.user("b" * 20)], [], ModelSettings())
    assert response.usage.input_tokens == (40 + 20) // 4 and response.usage.model_calls == 1
    assert response.text == "[mock] " + "b" * 20


async def test_no_tool_call_is_ever_made() -> None:
    @tool
    async def lookup(order_id: str) -> str:
        """Look an order up."""
        raise AssertionError("the default responder must not call tools")

    model = MockModel.default()
    result = await Agent(model, tools=[lookup]).run("find order 7")
    assert result.status == "completed" and result.output.startswith("[mock] ") and model.call_count == 1


async def test_workflow_llm_steps_get_text_and_schema_generated_json() -> None:
    wf = Workflow.from_spec(SPEC, model=MockModel.default())
    result = await wf.run({"message": "I want my money back"})
    assert result.status == "completed"
    assert result.output["classified"] == {
        "wants_refund": True, "reason": "mock", "score": 0, "count": 0, "tags": [], "detail": {"note": "mock"},
    }  # required fields only
    assert result.output["summary"] == {"text": "[mock] Summarize: I want my money back"}  # a text step's output is {text}


async def test_mock_output_overrides_the_generated_json() -> None:
    override = {"wants_refund": False, "reason": "none", "score": 1, "count": 2, "tags": ["a"], "detail": {"note": "n"}}
    wf = Workflow.from_spec(SPEC, model=MockModel.default(mock_output=override))
    result = await wf.run({"message": "hi"})
    assert result.output["classified"] == override
    assert result.output["summary"]["text"].startswith("[mock] ")  # text steps are not affected


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        ({"type": "string"}, "mock"),
        ({"type": "number"}, 0),
        ({"type": "integer"}, 0),
        ({"type": "boolean"}, True),
        ({"type": "array", "items": {"type": "string"}}, []),
        ({"type": "object"}, {}),
        ({"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}}, "required": ["a"]}, {"a": "mock"}),
        ({"type": "object", "required": ["x"]}, {"x": None}),  # no schema for a required field
        ({"type": "string", "enum": ["red", "green"]}, "red"),
        ({"const": 7}, 7),
        ({"type": ["null", "string"]}, "mock"),
        ({"anyOf": [{"type": "null"}, {"type": "integer"}]}, 0),
        ({"properties": {"a": {"type": "integer"}}, "required": ["a"]}, {"a": 0}),
        ({"type": "null"}, None),
    ],
)
def test_example_from_schema(schema: dict[str, Any], expected: Any) -> None:
    assert example_from_schema(schema) == expected


def test_example_from_schema_follows_refs_and_all_of() -> None:
    schema = {
        "type": "object",
        "required": ["item", "extra"],
        "properties": {"item": {"$ref": "#/$defs/Item"}, "extra": {"allOf": [{"$ref": "#/$defs/Item"}, {"required": ["n"], "properties": {"n": {"type": "integer"}}}]}},
        "$defs": {"Item": {"type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}},
    }
    assert example_from_schema(schema) == {"item": {"name": "mock"}, "extra": {"name": "mock", "n": 0}}


def test_example_from_schema_stops_on_a_self_referencing_schema() -> None:
    schema = {"$ref": "#/$defs/Node", "$defs": {"Node": {"type": "object", "required": ["next"], "properties": {"next": {"$ref": "#/$defs/Node"}}}}}
    out = example_from_schema(schema)
    assert isinstance(out, dict)
    json.dumps(out)  # finite


async def test_scripted_mocks_are_unchanged() -> None:
    model = MockModel(["first", "second"])
    agent = Agent(model)
    assert (await agent.run("a")).output == "first"
    assert (await agent.run("b")).output == "second"
