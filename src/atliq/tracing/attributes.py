"""Span and attribute names (OpenTelemetry GenAI agent conventions, still in Development status)."""

from __future__ import annotations

__all__ = [
    "AGENT_ID",
    "AGENT_NAME",
    "AGENT_VERSION",
    "APPROVAL_DECISION",
    "APPROVAL_ID",
    "APPROVAL_REQUIRED",
    "CONNECTOR_KIND",
    "CONNECTOR_NAME",
    "CONNECTOR_OUTCOME",
    "CONNECTOR_VERSION",
    "CONVERSATION_ID",
    "GUARDRAIL_ACTION",
    "GUARDRAIL_TRIPWIRE",
    "INPUT_MESSAGES",
    "OPERATION",
    "OUTPUT_MESSAGES",
    "REQUEST_MODEL",
    "RESPONSE_MODEL",
    "RUN_ID",
    "TOOL_ARGUMENTS",
    "TOOL_CALL_ID",
    "TOOL_NAME",
    "TOOL_RESULT",
    "USAGE_INPUT_TOKENS",
    "USAGE_OUTPUT_TOKENS",
    "chat_span",
    "guardrail_span",
    "approval_span",
    "invoke_agent_span",
    "retrieval_span",
    "tool_span",
]

OPERATION = "gen_ai.operation.name"
AGENT_ID = "gen_ai.agent.id"
AGENT_NAME = "gen_ai.agent.name"
AGENT_VERSION = "gen_ai.agent.version"
CONVERSATION_ID = "gen_ai.conversation.id"
REQUEST_MODEL = "gen_ai.request.model"
RESPONSE_MODEL = "gen_ai.response.model"
USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
TOOL_NAME = "gen_ai.tool.name"
TOOL_CALL_ID = "gen_ai.tool.call.id"
TOOL_ARGUMENTS = "gen_ai.tool.call.arguments"  # only with capture_content=True
TOOL_RESULT = "gen_ai.tool.call.result"  # only with capture_content=True
INPUT_MESSAGES = "gen_ai.input.messages"  # only with capture_content=True
OUTPUT_MESSAGES = "gen_ai.output.messages"  # only with capture_content=True

RUN_ID = "atliq.run.id"
GUARDRAIL_ACTION = "atliq.guardrail.action"
GUARDRAIL_TRIPWIRE = "atliq.guardrail.tripwire"
APPROVAL_ID = "atliq.approval.id"
APPROVAL_DECISION = "atliq.approval.decision"
APPROVAL_REQUIRED = "atliq.approval.required"
CONNECTOR_KIND = "atliq.connector.kind"
CONNECTOR_NAME = "atliq.connector.name"
CONNECTOR_VERSION = "atliq.connector.version"
CONNECTOR_OUTCOME = "atliq.connector.outcome"


def invoke_agent_span(name: str) -> str:
    return f"invoke_agent {name}"


def chat_span(model: str) -> str:
    return f"chat {model}"


def tool_span(tool: str) -> str:
    return f"execute_tool {tool}"


def retrieval_span(pipeline: str) -> str:
    return f"retrieval {pipeline}"


def guardrail_span(name: str) -> str:
    return f"atliq.guardrail {name}"


def approval_span(tool: str) -> str:
    return f"atliq.approval {tool}"
