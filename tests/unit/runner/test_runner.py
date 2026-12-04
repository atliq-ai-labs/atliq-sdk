"""The runner: protocol conformance and real subprocesses."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from atliq.runner import ProtocolError, RunMessage, decode, encode
from atliq.runner.__main__ import apply_limits, scrub_environment
from atliq.runner.protocol import (
    CancelMessage,
    CheckpointMessage,
    ErrorMessage,
    EventMessage,
    FinishedMessage,
    LogMessage,
    PausedMessage,
    ReadyMessage,
)

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "runner_project"
_SYSTEM = ("PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "HOME", "USERPROFILE", "PATHEXT", "LANG")


def make_project(tmp_path: Path, entrypoint: str = "fixture_agent.agent:agent", timeout_s: int = 120) -> Path:
    root = tmp_path / "proj"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("__pycache__"))
    manifest = (root / "atliq.toml").read_text(encoding="utf-8")
    manifest = re.sub(r'entrypoint = ".*"', f'entrypoint = "{entrypoint}"', manifest)
    manifest = re.sub(r"timeout_s = \d+", f"timeout_s = {timeout_s}", manifest)
    (root / "atliq.toml").write_text(manifest, encoding="utf-8")
    return root


def spawn(project: Path, extra_env: dict[str, str] | None = None, args: tuple[str, ...] = ()) -> subprocess.Popen[str]:
    env = {k: os.environ[k] for k in _SYSTEM if k in os.environ}
    env.update(extra_env or {})
    return subprocess.Popen(
        [sys.executable, "-m", "atliq.runner", "--manifest", str(project / "atliq.toml"), *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        cwd=str(project),
        env=env,
    )


def parse_lines(stdout: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in stdout.splitlines():
        msg = json.loads(line)  # stdout is protocol-only: every line must be JSON
        assert msg["v"] == 1
        assert "type" in msg
        out.append(msg)
    return out


def run_once(project: Path, request: RunMessage, env: dict[str, str] | None = None, args: tuple[str, ...] = ()) -> tuple[list[dict[str, Any]], int, str]:
    proc = spawn(project, env, args)
    stdout, stderr = proc.communicate(encode(request) + "\n", timeout=90)
    return parse_lines(stdout), proc.returncode, stderr


def types(messages: list[dict[str, Any]]) -> list[str]:
    return [m["type"] for m in messages]


# --------------------------------------------------------------------------- protocol


def test_protocol_roundtrip() -> None:
    samples = [
        ReadyMessage(agent="a", sdk_version="1.0.0"),
        RunMessage(run_id="r1", input={"x": 1}, principal={"id": "u1", "roles": ["care"], "claims": {}}, metadata={"k": "v"}),
        EventMessage(event={"type": "run_started"}),
        CheckpointMessage(state={"run_id": "r1"}),
        PausedMessage(state={"run_id": "r1"}, approvals=[{"approval_id": "a"}]),
        FinishedMessage(result={"status": "completed"}),
        ErrorMessage(code="X", message="m", retryable=True),
        LogMessage(level="warning", message="hello"),
        CancelMessage(),
    ]
    for msg in samples:
        line = encode(msg)
        assert "\n" not in line
        again = decode(line)
        assert type(again) is type(msg)
        assert again == msg
        raw = json.loads(line)
        assert raw["v"] == 1 and raw["type"] == msg.type


@pytest.mark.parametrize(
    "line",
    ["", "not json", "[1]", '{"type":"run","run_id":"r"}', '{"v":2,"type":"cancel"}', '{"v":1,"type":"nope"}', '{"v":1,"type":"run"}'],
)
def test_decode_rejects_malformed(line: str) -> None:
    with pytest.raises(ProtocolError):
        decode(line)


def test_decode_ignores_unknown_fields() -> None:
    msg = decode('{"v":1,"type":"cancel","reason":"user"}')
    assert isinstance(msg, CancelMessage)


# --------------------------------------------------------------------------- real processes


def test_pause_and_resume_across_two_processes(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    log = tmp_path / "calls.log"
    env = {"FIXTURE_LOG": str(log)}

    first, code1, _ = run_once(project, RunMessage(run_id="run-1", input="refund O-1", principal={"id": "u7", "roles": ["care"]}), env)
    assert code1 == 0
    assert types(first)[0] == "log" or types(first)[0] == "ready"
    ready = next(m for m in first if m["type"] == "ready")
    assert ready["agent"] == "runner-fixture"
    assert types(first).index("ready") < types(first).index("event")
    assert first[-1]["type"] == "paused"
    assert "checkpoint" in types(first)
    paused = first[-1]
    assert paused["state"]["status"] == "awaiting_approval"
    assert paused["state"]["run_id"] == "run-1"
    assert len(paused["approvals"]) == 1
    approval = paused["approvals"][0]
    assert approval["tool"] == "issue_refund" and approval["status"] == "pending"
    event_types = [m["event"]["type"] for m in first if m["type"] == "event"]
    assert event_types[0] == "run_started" and "approval_requested" in event_types
    assert event_types[-1] == "run_finished"
    assert log.read_text(encoding="utf-8").splitlines() == ["lookup:O-1"]

    decision = {"approval_id": approval["approval_id"], "decision": "approve", "approver": {"id": "boss", "roles": ["finance_lead"]}}
    second, code2, _ = run_once(project, RunMessage(run_id="run-1", state=paused["state"], decisions=[decision]), env)
    assert code2 == 0
    assert second[-1]["type"] == "finished"
    result = second[-1]["result"]
    assert result["status"] == "completed"
    assert result["output"] == "refunded 120.0 on O-1"
    assert set(result) == {"status", "output", "usage", "cost", "guardrails"}
    # the completed lookup was NOT repeated; the approved refund ran exactly once
    assert log.read_text(encoding="utf-8").splitlines() == ["lookup:O-1", "refund:O-1:120.0"]
    resumed = [m["event"] for m in second if m["type"] == "event" and m["event"]["type"] == "run_started"]
    assert resumed and resumed[0]["resumed"] is True
    # checkpoint messages carry a state the platform can store
    last_checkpoint = [m for m in second if m["type"] == "checkpoint"][-1]
    assert last_checkpoint["state"]["status"] == "completed"


def test_rejection_on_resume_returns_error_to_model(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    env = {"FIXTURE_LOG": str(tmp_path / "calls.log")}
    first, _, _ = run_once(project, RunMessage(run_id="run-2", input="refund"), env)
    paused = first[-1]
    decision = {"approval_id": paused["approvals"][0]["approval_id"], "decision": "reject", "approver": {"id": "boss"}, "comment": "no"}
    second, code, _ = run_once(project, RunMessage(run_id="run-2", state=paused["state"], decisions=[decision]), env)
    assert code == 0 and second[-1]["type"] == "finished"
    assert not (tmp_path / "calls.log").read_text(encoding="utf-8").count("refund:")


def test_environment_is_scrubbed(tmp_path: Path) -> None:
    project = make_project(tmp_path, "fixture_agent.env_agent:agent")
    env = {"LEAK_ME": "secret-value", "FIXTURE_LOG": str(tmp_path / "x.log"), "ATLIQ_RUN_TOKEN": "t"}
    messages, code, _ = run_once(project, RunMessage(run_id="r-env", input="go"), env)
    assert code == 0
    visible = json.loads(messages[-1]["result"]["output"])
    assert "LEAK_ME" not in visible
    assert "FIXTURE_LOG" in visible  # named in the manifest
    assert "ATLIQ_RUN_TOKEN" in visible  # added by the platform
    assert any(k.upper() == "PATH" for k in visible)
    assert "secret-value" not in json.dumps(messages)


def test_stray_prints_become_log_messages(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    (project / "src" / "fixture_agent" / "noisy.py").write_text(
        "import os\nfrom fixture_agent.agent import agent\nprint('hello from import')\nos.write(1, b'raw fd write\\n')\n",
        encoding="utf-8",
    )
    manifest = (project / "atliq.toml").read_text(encoding="utf-8").replace("fixture_agent.agent:agent", "fixture_agent.noisy:agent")
    (project / "atliq.toml").write_text(manifest, encoding="utf-8")
    messages, code, stderr = run_once(project, RunMessage(run_id="r-noisy", input="go"), {"FIXTURE_LOG": str(tmp_path / "n.log")})
    assert code == 0
    logs = [m["message"] for m in messages if m["type"] == "log"]
    assert "hello from import" in logs
    assert "raw fd write" in stderr  # C-level writes are diverted to stderr, never into the protocol


def test_model_failure_is_an_error_message(tmp_path: Path) -> None:
    project = make_project(tmp_path, "fixture_agent.failing:agent")
    messages, code, _ = run_once(project, RunMessage(run_id="r-fail", input="go"))
    assert code == 1
    err = messages[-1]
    assert err["type"] == "error" and err["code"] == "MODEL_ERROR"
    assert "the model is down" in err["message"]
    assert err["retryable"] is False


def test_unloadable_entrypoint(tmp_path: Path) -> None:
    project = make_project(tmp_path, "fixture_agent.missing:agent")
    messages, code, _ = run_once(project, RunMessage(run_id="r", input="go"))
    assert code == 1
    assert "ready" not in types(messages)
    assert messages[-1]["type"] == "error" and messages[-1]["code"] == "ENTRYPOINT_FAILED"


def test_invalid_manifest(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    (project / "atliq.toml").write_text("[project]\nkind = 'agent'\n", encoding="utf-8")
    messages, code, _ = run_once(project, RunMessage(run_id="r", input="go"))
    assert code == 2 and messages[-1]["code"] == "INVALID_MANIFEST"


def test_garbage_request_is_a_protocol_error(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    proc = spawn(project)
    stdout, _ = proc.communicate("this is not json\n", timeout=60)
    messages = parse_lines(stdout)
    assert proc.returncode == 2
    assert messages[-1]["type"] == "error" and messages[-1]["code"] == "PROTOCOL_ERROR"


def test_cancel_stops_the_run(tmp_path: Path) -> None:
    project = make_project(tmp_path, "fixture_agent.slow:agent")
    proc = spawn(project)
    watchdog = threading.Timer(60, proc.kill)
    watchdog.start()
    try:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(encode(RunMessage(run_id="r-cancel", input="go")) + "\n")
        proc.stdin.flush()
        seen: list[dict[str, Any]] = []
        for line in proc.stdout:
            msg = json.loads(line)
            seen.append(msg)
            if msg["type"] == "event" and msg["event"]["type"] == "tool_called":
                break
        proc.stdin.write(encode(CancelMessage()) + "\n")
        proc.stdin.flush()
        rest = proc.stdout.read()
        seen.extend(json.loads(line) for line in rest.splitlines())
        proc.wait(timeout=30)
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
    assert seen[-1]["type"] == "error" and seen[-1]["code"] == "CANCELLED"
    assert proc.returncode == 1


def test_wall_clock_timeout_from_the_manifest(tmp_path: Path) -> None:
    project = make_project(tmp_path, "fixture_agent.slow:agent", timeout_s=2)
    messages, code, _ = run_once(project, RunMessage(run_id="r-timeout", input="go"))
    assert code == 1
    assert messages[-1]["type"] == "error" and messages[-1]["code"] == "RUN_TIMEOUT"


@pytest.mark.skipif(os.name == "nt", reason="resource limits need POSIX setrlimit")
def test_limits_are_applied_in_the_process(tmp_path: Path) -> None:  # pragma: no cover - POSIX only
    project = make_project(tmp_path)
    messages, code, _ = run_once(
        project, RunMessage(run_id="r-lim", input="go"), {"FIXTURE_LOG": str(tmp_path / "l.log")}, ("--max-open-files", "256", "--cpu-seconds", "600")
    )
    logs = [m["message"] for m in messages if m["type"] == "log"]
    assert any("limit applied: max_open_files=256" in m for m in logs)
    assert any("limit applied: cpu_seconds=600" in m for m in logs)


@pytest.mark.skipif(os.name != "nt", reason="the Windows runner reports that limits are skipped")
def test_limits_are_reported_as_skipped_on_windows(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    messages, _, _ = run_once(
        project, RunMessage(run_id="r-lim", input="go"), {"FIXTURE_LOG": str(tmp_path / "l.log")}, ("--memory-mb", "512", "--max-open-files", "64")
    )
    warnings = [m["message"] for m in messages if m["type"] == "log" and m["level"] == "warning"]
    assert any("limit not applied: memory_mb" in w for w in warnings)
    assert any("limit not applied: max_open_files" in w for w in warnings)


# --------------------------------------------------------------------------- units


class FakeResource:
    RLIMIT_AS = 1
    RLIMIT_CPU = 2
    RLIMIT_NOFILE = 3
    RLIM_INFINITY = -1

    def __init__(self, hard: dict[int, int] | None = None) -> None:
        self.hard = hard or {}
        self.set_calls: list[tuple[int, tuple[int, int]]] = []

    def getrlimit(self, which: int) -> tuple[int, int]:
        return (0, self.hard.get(which, self.RLIM_INFINITY))

    def setrlimit(self, which: int, limits: tuple[int, int]) -> None:
        self.set_calls.append((which, limits))


def test_apply_limits_calls_setrlimit() -> None:
    res = FakeResource({FakeResource.RLIMIT_NOFILE: 100})
    report = apply_limits(memory_mb=512, cpu_seconds=30, max_open_files=1000, resource_module=res)
    assert (FakeResource.RLIMIT_AS, (512 * 1024 * 1024,) * 2) in res.set_calls
    assert (FakeResource.RLIMIT_CPU, (30, 30)) in res.set_calls
    # a limit above the hard limit is clamped to it
    assert (FakeResource.RLIMIT_NOFILE, (100, 100)) in res.set_calls
    assert report.applied == {"memory_mb": 512 * 1024 * 1024, "cpu_seconds": 30, "max_open_files": 100}
    assert report.skipped == []


def test_apply_limits_skips_what_was_not_requested_and_reports_failures() -> None:
    class Failing(FakeResource):
        def setrlimit(self, which: int, limits: tuple[int, int]) -> None:
            raise ValueError("not permitted")

    report = apply_limits(cpu_seconds=5, resource_module=Failing())
    assert report.applied == {}
    assert len(report.skipped) == 1 and "cpu_seconds" in report.skipped[0]
    assert apply_limits(resource_module=FakeResource()).applied == {}


def test_apply_limits_without_the_resource_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "resource", None)  # makes `import resource` fail
    report = apply_limits(memory_mb=64, max_open_files=8)
    assert report.applied == {}
    assert len(report.skipped) == 2 and all("not available" in s for s in report.skipped)


def test_scrub_environment_keeps_system_manifest_and_platform_variables() -> None:
    env = {"PATH": "/bin", "HOME": "/h", "TOKEN_A": "1", "DB_URL": "x", "ATLIQ_RUN": "r", "AWS_SECRET_ACCESS_KEY": "s", "ANTHROPIC_API_KEY": "k"}
    removed = scrub_environment(["DB_URL"], env)
    assert sorted(env) == ["ATLIQ_RUN", "DB_URL", "HOME", "PATH"]
    assert removed == ["ANTHROPIC_API_KEY", "AWS_SECRET_ACCESS_KEY", "TOKEN_A"]


def test_scrub_environment_keeps_the_egress_proxy_the_platform_sets() -> None:
    env = {"PATH": "/bin", "HTTP_PROXY": "http://proxy:3128", "HTTPS_PROXY": "http://proxy:3128", "no_proxy": "localhost", "TOKEN_A": "1"}
    scrub_environment([], env)
    assert sorted(env) == ["HTTPS_PROXY", "HTTP_PROXY", "PATH", "no_proxy"]
