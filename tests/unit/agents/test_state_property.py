"""Property tests: a `RunState` survives JSON exactly, whatever it holds."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from atliq.agents import Principal
from atliq.agents.approvals.request import ApprovalDecision, ApprovalRequest
from atliq.agents.models.base import Message, ToolCall, Usage
from atliq.agents.state import PendingCall, RunState, ToolResultRecord
from atliq.guardrails.base import GuardrailRecord

json_values = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(min_value=-(2**53), max_value=2**53)
    | st.floats(allow_nan=False, allow_infinity=False, width=32)
    | st.text(max_size=20),
    lambda children: st.lists(children, max_size=3) | st.dictionaries(st.text(max_size=6), children, max_size=3),
    max_leaves=10,
)
json_dicts = st.dictionaries(st.text(min_size=1, max_size=6), json_values, max_size=4)
ids = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=12)

tool_calls = st.builds(ToolCall, id=ids, name=ids, arguments=json_dicts)
messages = st.one_of(
    st.builds(Message, role=st.just("user"), content=st.text(max_size=40)),
    st.builds(Message, role=st.just("assistant"), content=st.none() | st.text(max_size=40), tool_calls=st.lists(tool_calls, max_size=3)),
    st.builds(Message, role=st.just("tool"), content=st.text(max_size=40), tool_call_id=ids, name=ids, is_error=st.booleans()),
    st.builds(Message, role=st.just("user"), content=st.lists(st.fixed_dictionaries({"type": st.just("text"), "text": st.text(max_size=10)}), max_size=2)),
)
principals = st.builds(Principal, id=ids, roles=st.lists(ids, max_size=3), claims=json_dicts)
usages = st.builds(Usage, input_tokens=st.integers(0, 10**9), output_tokens=st.integers(0, 10**9), model_calls=st.integers(0, 999), tool_calls=st.integers(0, 999))
results = st.builds(
    ToolResultRecord, content=st.text(max_size=30), is_error=st.booleans(), retry_requested=st.booleans(),
    attempts=st.integers(1, 5), validation_error=st.booleans(), structured=st.booleans(),
)
pendings = st.builds(
    PendingCall, call_id=ids, name=ids, arguments=json_dicts, step_id=ids,
    status=st.sampled_from(["pending", "awaiting_approval", "approved", "done"]), approval_id=st.none() | ids, input_checked=st.booleans(),
)
moments = st.datetimes(min_value=datetime(2000, 1, 1), max_value=datetime(2100, 1, 1), timezones=st.just(timezone.utc))
decisions = st.builds(
    ApprovalDecision, approval_id=ids, decision=st.sampled_from(["approve", "reject", "edit"]), approver=principals,
    comment=st.none() | st.text(max_size=20), edits=st.none() | json_dicts, decided_at=st.none() | moments,
)
approvals = st.builds(
    ApprovalRequest, approval_id=ids, run_id=ids, kind=st.sampled_from(["tool", "step", "budget"]), call_id=ids,
    tool=st.none() | ids, arguments=json_dicts, original_arguments=json_dicts, payload=st.none() | json_dicts,
    required_roles=st.lists(ids, max_size=3), count=st.integers(1, 5), separation_of_duties=st.booleans(),
    created_at=moments, expires_at=st.none() | moments, editable=st.lists(ids, max_size=3),
    status=st.sampled_from(["pending", "approved", "rejected", "expired"]), decisions=st.lists(decisions, max_size=3),
)
guardrail_records = st.builds(
    GuardrailRecord, guardrail=ids, placement=st.sampled_from(["input", "output", "tool_input", "tool_output"]),
    action=st.sampled_from(["allow", "block", "redact", "replace", "warn"]), tripwire=st.booleans(), details=json_dicts,
)

run_states = st.builds(
    RunState,
    run_id=ids,
    agent_name=ids,
    spec_hash=st.none() | ids,
    status=st.sampled_from(["running", "awaiting_approval", "completed", "failed"]),
    input=json_values,
    messages=st.lists(messages, max_size=6),
    iteration=st.integers(0, 50),
    pending_calls=st.none() | st.lists(pendings, max_size=3),
    tool_results=st.dictionaries(ids, results, max_size=3),
    approvals=st.lists(approvals, max_size=2),
    usage=usages,
    cost=st.none() | st.floats(0, 1e6, allow_nan=False),
    budget=json_dicts,
    guardrails=st.lists(guardrail_records, max_size=3),
    retrieved=st.lists(json_dicts, max_size=2),
    metadata=json_dicts,
    principal=st.none() | principals,
    output=json_values,
    workflow=st.none() | json_dicts,
    started_at=moments,
    updated_at=moments,
)


@settings(max_examples=150, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(run_states)
def test_run_state_json_round_trip(state: RunState) -> None:
    raw = state.to_json()
    json.loads(raw)  # valid JSON
    again = RunState.from_json(raw)
    assert again == state
    assert again.to_json() == raw  # and serialization is stable


@settings(max_examples=60, deadline=None)
@given(st.lists(messages, max_size=8))
def test_messages_survive_a_dump_and_load(msgs: list[Message]) -> None:
    dumped = [m.model_dump(mode="json") for m in msgs]
    assert [Message.model_validate(d) for d in json.loads(json.dumps(dumped))] == msgs


@settings(max_examples=60, deadline=None)
@given(st.integers(0, 10**6), st.integers(0, 10**6), st.integers(0, 10**4), st.integers(0, 10**4))
def test_usage_addition_is_componentwise(a: int, b: int, c: int, d: int) -> None:
    x, y = Usage(input_tokens=a, output_tokens=b), Usage(input_tokens=c, output_tokens=d, model_calls=1)
    total = x + y
    assert (total.input_tokens, total.output_tokens, total.model_calls) == (a + c, b + d, 1)
    assert total.total_tokens == a + b + c + d
    _ = timedelta
