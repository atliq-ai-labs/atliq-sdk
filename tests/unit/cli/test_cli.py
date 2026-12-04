"""The ``atliq`` command line against a stubbed platform."""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
import types
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from typer.testing import CliRunner

from atliq.cli.login import config_path, load_config, resolve_credentials, save_credentials
from atliq.cli.main import app, main
from atliq.version import __version__

BASE = "http://ab.test"
RAG = "http://rag.test"
FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "runner_project"

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "home"
    monkeypatch.setenv("ATLIQ_HOME", str(home))
    for var in ("ATLIQ_AB_URL", "ATLIQ_AB_KEY", "ATLIQ_RAG_URL", "ATLIQ_RAG_KEY"):
        monkeypatch.delenv(var, raising=False)
    return home


@pytest.fixture
def project(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "proj"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("__pycache__"))
    saved_path = list(sys.path)
    yield root
    sys.path[:] = saved_path
    for name in [m for m in sys.modules if m == "fixture_agent" or m.startswith("fixture_agent.")]:
        del sys.modules[name]


@pytest.fixture
def mock() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False) as router:
        yield router


def login(base_url: str = BASE, service: str = "agents", key: str = "key-123") -> None:
    result = runner.invoke(app, ["login", "--base-url", base_url, "--api-key", key, "--service", service])
    assert result.exit_code == 0, result.output


def zip_bytes(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


# --------------------------------------------------------------------------- basics


def test_version_and_help() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0 and result.output.strip() == __version__
    help_text = runner.invoke(app, ["--help"]).output
    for command in ("login", "init", "run", "eval", "spec", "export", "deploy", "logs", "connectors", "version"):
        assert command in help_text


def test_main_is_a_console_script_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["atliq", "version"])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 0


# --------------------------------------------------------------------------- login


def test_login_stores_credentials_and_keeps_the_other_service(isolated_home: Path) -> None:
    secret = 'k"ey\\with\'odd chars é'
    login(BASE + "/", "agents", secret)
    login(RAG, "rag", "rag-key")
    assert config_path() == isolated_home / "config.toml"
    config = load_config()
    assert config["agents"] == {"base_url": BASE, "api_key": secret}  # trailing slash dropped, odd characters survive
    assert config["rag"] == {"base_url": RAG, "api_key": "rag-key"}
    if os.name != "nt":
        assert (config_path().stat().st_mode & 0o777) == 0o600


def test_login_output_never_shows_the_key() -> None:
    result = runner.invoke(app, ["login", "--base-url", BASE, "--api-key", "super-secret-key"])
    assert result.exit_code == 0 and "super-secret-key" not in result.output


def test_login_rejects_unknown_service() -> None:
    result = runner.invoke(app, ["login", "--base-url", BASE, "--api-key", "k", "--service", "nope"])
    assert result.exit_code == 2


def test_credentials_resolution_prefers_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    save_credentials("agents", "http://stored", "stored-key")
    assert resolve_credentials("agents") == ("http://stored", "stored-key")
    monkeypatch.setenv("ATLIQ_AB_URL", "http://env")
    monkeypatch.setenv("ATLIQ_AB_KEY", "env-key")
    assert resolve_credentials("agents") == ("http://env", "env-key")


def test_commands_without_credentials_explain_how_to_log_in() -> None:
    result = runner.invoke(app, ["logs", "p1"])
    assert result.exit_code == 1 and "atliq login --service agents" in result.output


# --------------------------------------------------------------------------- run


def test_run_completes_and_prints_json(project: Path) -> None:
    result = runner.invoke(app, ["run", "fixture_agent.echo:agent", "--project", str(project), "--input", "hello there"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["status"] == "completed" and payload["output"] == "echo: hello there"


def test_run_accepts_a_project_directory_and_raw_output(project: Path, tmp_path: Path) -> None:
    manifest = (project / "atliq.toml").read_text(encoding="utf-8").replace("fixture_agent.agent", "fixture_agent.echo")
    (project / "atliq.toml").write_text(manifest, encoding="utf-8")
    result = runner.invoke(app, ["run", str(project), "--input", '"json text"', "--raw"])
    assert result.exit_code == 0, result.output
    assert result.output.strip() == "echo: json text"


def test_run_paused_for_approval_exits_3(project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FIXTURE_LOG", str(tmp_path / "calls.log"))
    result = runner.invoke(app, ["run", str(project), "--input", "refund O-1", "--principal", '{"id": "u7", "roles": ["care"]}'])
    assert result.exit_code == 3, result.output
    assert '"status": "awaiting_approval"' in result.output
    assert "paused: 1 approval(s) pending" in result.output


def test_run_failure_is_a_one_line_error(project: Path) -> None:
    result = runner.invoke(app, ["run", "fixture_agent.failing:agent", "--project", str(project), "--input", "go"])
    assert result.exit_code == 1
    assert "ModelError" in result.output and "the model is down" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("args", "code", "needle"),
    [
        (["run", "no_colon", "--input", "x"], 2, "package.module:attribute"),
        (["run", "fixture_agent.absent:agent", "--input", "x"], 1, "cannot load"),
        (["run", "fixture_agent.echo:agent", "--input", "x", "--principal", "not json"], 2, "--principal is not valid JSON"),
        (["run", "fixture_agent.echo:agent", "--input", "x", "--principal", '{"roles": []}'], 2, '"id"'),
    ],
)
def test_run_argument_errors(project: Path, args: list[str], code: int, needle: str) -> None:
    result = runner.invoke(app, [*args, "--project", str(project)])
    assert result.exit_code == code and needle in result.output


# --------------------------------------------------------------------------- eval


def write_dataset(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_eval_passes_and_writes_reports(project: Path, tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path / "ok.jsonl", [{"id": "a", "input": "hi", "expected": "echo: hi"}, {"id": "b", "input": "yo", "expected": "echo: yo"}])
    out, junit = tmp_path / "report.json", tmp_path / "report.xml"
    result = runner.invoke(
        app, ["eval", str(dataset), "--target", "fixture_agent.echo:agent", "--project", str(project), "--out", str(out), "--junit", str(junit)]
    )
    assert result.exit_code == 0, result.output
    assert "2/2 passed" in result.output
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["summary"]["total"] == 2 and report["summary"]["failed"] == 0
    assert junit.read_text(encoding="utf-8").lstrip().startswith("<")


def test_eval_exits_1_when_a_case_fails(project: Path, tmp_path: Path) -> None:
    dataset = write_dataset(tmp_path / "bad.jsonl", [{"id": "hit", "input": "hi", "expected": "echo: hi"}, {"id": "miss", "input": "yo", "expected": "something else"}])
    result = runner.invoke(app, ["eval", str(dataset), "--target", "fixture_agent.echo:agent", "--project", str(project)])
    assert result.exit_code == 1
    assert "1/2 passed" in result.output and "FAIL" in result.output and "miss" in result.output


# --------------------------------------------------------------------------- spec validate


def test_spec_validate_agent(tmp_path: Path) -> None:
    good = tmp_path / "agent.yaml"
    good.write_text(
        "apiVersion: atliq.agentbuilder/v1\nkind: Agent\nmetadata: {id: echo-agent, name: Echo}\n"
        "spec:\n  model: default\n  instructions: hi\n  workflow:\n    start: done\n    steps:\n      - {id: done, type: end, output: {ok: true}}\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["spec", "validate", str(good)])
    assert result.exit_code == 0 and "is valid" in result.output, result.output

    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "apiVersion: atliq.agentbuilder/v1\nkind: Agent\nmetadata: {id: echo-agent, name: Echo}\n"
        "spec:\n  model: default\n  workflow:\n    start: nowhere\n    steps:\n      - {id: done, type: end, output: {}}\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["spec", "validate", str(bad)])
    assert result.exit_code == 1
    assert "error:" in result.output and "start" in result.output


def test_spec_validate_unknown_kind_and_bad_yaml(tmp_path: Path) -> None:
    other = tmp_path / "other.yaml"
    other.write_text("kind: Widget\n", encoding="utf-8")
    result = runner.invoke(app, ["spec", "validate", str(other)])
    assert result.exit_code == 2 and "'Agent' or 'Pipeline'" in result.output
    broken = tmp_path / "broken.yaml"
    broken.write_text("a: [unclosed\n", encoding="utf-8")
    assert runner.invoke(app, ["spec", "validate", str(broken)]).exit_code == 1
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just text\n", encoding="utf-8")
    assert "mapping" in runner.invoke(app, ["spec", "validate", str(scalar)]).output


def test_spec_validate_pipeline_uses_the_rag_validator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from atliq.agents.spec import ValidationReport

    seen: list[dict[str, Any]] = []
    fake = types.ModuleType("atliq.rag.spec")

    def validate_pipeline_spec(doc: dict[str, Any]) -> ValidationReport:
        seen.append(doc)
        report = ValidationReport()
        report.error("spec.chunker.max_tokens", "must be positive")
        return report

    fake.validate_pipeline_spec = validate_pipeline_spec  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "atliq.rag.spec", fake)
    spec = tmp_path / "pipeline.yaml"
    spec.write_text("apiVersion: atliq.rag/v1\nkind: Pipeline\nmetadata: {name: handbook}\nspec: {}\n", encoding="utf-8")
    result = runner.invoke(app, ["spec", "validate", str(spec)])
    assert result.exit_code == 1 and "spec.chunker.max_tokens: must be positive" in result.output
    assert seen and seen[0]["kind"] == "Pipeline"


# --------------------------------------------------------------------------- export


def test_export_agent_unpacks_into_out(mock: respx.MockRouter, tmp_path: Path) -> None:
    login()
    route = mock.post(f"{BASE}/v1/agents/refund-helper/export").respond(
        content=zip_bytes({"atliq.toml": "[project]\n", "src/refund_helper/agent.py": "agent = None\n"})
    )
    out = tmp_path / "out"
    result = runner.invoke(app, ["export", "agent", "refund-helper", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert (out / "src" / "refund_helper" / "agent.py").read_text() == "agent = None\n"
    assert route.calls.last.request.headers["authorization"] == "Bearer key-123"


def test_export_agent_error_is_reported(mock: respx.MockRouter, tmp_path: Path) -> None:
    login()
    mock.post(f"{BASE}/v1/agents/nope/export").respond(404, json={"error": {"code": "NOT_FOUND", "message": "no such agent"}})
    result = runner.invoke(app, ["export", "agent", "nope", "--out", str(tmp_path / "o")])
    assert result.exit_code == 1 and "NotFoundError" in result.output and "no such agent" in result.output


def test_export_pipeline_calls_the_rag_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    login(RAG, "rag", "rag-key")
    calls: list[Any] = []

    class FakeCollections:
        async def export(self, collection: str, dest: Path | None = None, include_documents: bool = False) -> bytes:
            calls.append((collection, dest, include_documents))
            return b"zip"

    class FakeClient:
        def __init__(self, base_url: str, api_key: str) -> None:
            calls.append((base_url, api_key))
            self.collections = FakeCollections()

        async def aclose(self) -> None:
            calls.append("closed")

    fake = types.ModuleType("atliq.rag.client")
    fake.Client = FakeClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "atliq.rag.client", fake)
    out = tmp_path / "pipe"
    result = runner.invoke(app, ["export", "pipeline", "handbook", "--out", str(out), "--include-documents"])
    assert result.exit_code == 0, result.output
    assert calls[0] == (RAG, "rag-key") and calls[1] == ("handbook", out, True) and calls[-1] == "closed"


# --------------------------------------------------------------------------- deploy and logs


def test_deploy_uploads_and_waits(mock: respx.MockRouter, project: Path) -> None:
    login()
    post = mock.post(f"{BASE}/v1/projects").respond(202, json={"id": "p1", "name": "runner-fixture", "version": 4, "status": "building"})
    versions = mock.get(f"{BASE}/v1/projects/p1/versions").mock(
        side_effect=[
            httpx.Response(200, json=[{"version": 4, "status": "building"}]),
            httpx.Response(200, json=[{"version": 4, "status": "ready"}]),
        ]
    )
    result = runner.invoke(app, ["deploy", str(project), "--name", "my-agent", "--wait", "--skip-import-check"])
    assert result.exit_code == 0, result.output
    assert "Uploaded project" in result.output and "Version 4 is ready" in result.output
    assert versions.call_count == 2
    body = post.calls.last.request.content
    assert b'name="name"' in body and b"my-agent" in body and b"PK\x03\x04" in body


def test_deploy_reports_a_failed_build(mock: respx.MockRouter, project: Path) -> None:
    login()
    mock.post(f"{BASE}/v1/projects").respond(202, json={"id": "p1", "version": 1, "status": "building"})
    mock.get(f"{BASE}/v1/projects/p1/versions").respond(json=[{"version": 1, "status": "failed", "error": "pip could not resolve atliq-sdk"}])
    result = runner.invoke(app, ["deploy", str(project), "--wait", "--skip-import-check"])
    assert result.exit_code == 1 and "pip could not resolve" in result.output


def test_deploy_refuses_an_invalid_project_without_uploading(mock: respx.MockRouter, project: Path) -> None:
    login()
    (project / "requirements.lock").unlink()
    route = mock.post(f"{BASE}/v1/projects").respond(202, json={"id": "p1"})
    result = runner.invoke(app, ["deploy", str(project)])
    assert result.exit_code == 1 and "requirements.lock" in result.output
    assert not route.called


def test_logs_once_follow_and_default_version(mock: respx.MockRouter) -> None:
    login()
    mock.get(f"{BASE}/v1/projects/p1/versions/2").respond(json={"version": 2, "status": "ready", "build_log": "step 1\nstep 2\n"})
    once = runner.invoke(app, ["logs", "p1", "--version", "2"])
    assert once.exit_code == 0 and once.output.splitlines() == ["step 1", "step 2"]

    growing = mock.get(f"{BASE}/v1/projects/p1/versions/3").mock(
        side_effect=[
            httpx.Response(200, json={"version": 3, "status": "building", "build_log": "a\nb"}),
            httpx.Response(200, json={"version": 3, "status": "building", "build_log": "a\nb"}),
            httpx.Response(200, json={"version": 3, "status": "ready", "build_log": "a\nb\nc"}),
        ]
    )
    followed = runner.invoke(app, ["logs", "p1", "--version", "3", "--follow", "--interval", "0"])
    assert followed.exit_code == 0 and followed.output.splitlines() == ["a", "b", "c"]  # each line once
    assert growing.call_count == 3

    mock.get(f"{BASE}/v1/projects/p2").respond(json={"id": "p2", "live_version": 5})
    mock.get(f"{BASE}/v1/projects/p2/versions/5").respond(json={"version": 5, "status": "ready", "build_log": "live"})
    default = runner.invoke(app, ["logs", "p2"])
    assert default.exit_code == 0 and default.output.splitlines() == ["live"]


# --------------------------------------------------------------------------- connectors


def test_connectors_list_and_info() -> None:
    listing = runner.invoke(app, ["connectors", "list", "--kind", "toolkit"])
    assert listing.exit_code == 0, listing.output
    assert "rest" in listing.output and "mcp" in listing.output
    info = runner.invoke(app, ["connectors", "info", "rest", "--kind", "toolkit"])
    assert info.exit_code == 0, info.output
    assert "toolkit.rest" in info.output and "config schema" in info.output
    assert '"tools"' in info.output  # the Config JSON schema
    missing = runner.invoke(app, ["connectors", "info", "no-such-connector"])
    assert missing.exit_code == 1 and "no connector named" in missing.output


# --------------------------------------------------------------------------- init


class FakeFiles:
    def __init__(self, label: str) -> None:
        self.label = label

    def write_to(self, directory: Path) -> list[Path]:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        p = directory / "atliq.toml"
        p.write_text(self.label, encoding="utf-8")
        return [p]


def fake_exporters(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    calls: list[Any] = []
    agent_mod = types.ModuleType("atliq.export.agent_project")
    agent_mod.sample_agent_spec = lambda: {"kind": "Agent"}  # type: ignore[attr-defined]

    def render_agent_project(spec: dict[str, Any], name: str | None = None, settings: Any = None) -> FakeFiles:
        calls.append(("agent", spec, name))
        return FakeFiles(f"agent:{name}")

    agent_mod.render_agent_project = render_agent_project  # type: ignore[attr-defined]
    pipe_mod = types.ModuleType("atliq.export.pipeline_project")
    pipe_mod.sample_pipeline_spec = lambda: {"kind": "Pipeline"}  # type: ignore[attr-defined]

    def render_pipeline_project(spec: dict[str, Any], settings: Any = None) -> FakeFiles:
        calls.append(("pipeline", spec))
        return FakeFiles("pipeline")

    pipe_mod.render_pipeline_project = render_pipeline_project  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "atliq.export.agent_project", agent_mod)
    monkeypatch.setitem(sys.modules, "atliq.export.pipeline_project", pipe_mod)
    return calls


def test_init_agent_and_pipeline_call_the_exporters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_exporters(monkeypatch)
    target = tmp_path / "My_Refund Agent"
    result = runner.invoke(app, ["init", "agent", str(target)])
    assert result.exit_code == 0, result.output
    assert calls[0] == ("agent", {"kind": "Agent"}, "my-refund-agent")  # the directory name becomes a manifest-safe slug
    assert (target / "atliq.toml").read_text() == "agent:my-refund-agent"

    pipe = tmp_path / "handbook"
    assert runner.invoke(app, ["init", "pipeline", str(pipe)]).exit_code == 0
    assert calls[1] == ("pipeline", {"kind": "Pipeline"}) and (pipe / "atliq.toml").exists()


def test_init_refuses_a_non_empty_directory_unless_forced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_exporters(monkeypatch)
    target = tmp_path / "taken"
    target.mkdir()
    (target / "keep.txt").write_text("x", encoding="utf-8")
    refused = runner.invoke(app, ["init", "agent", str(target)])
    assert refused.exit_code == 1 and "not empty" in refused.output
    assert (target / "keep.txt").exists() and not (target / "atliq.toml").exists()
    assert runner.invoke(app, ["init", "agent", str(target), "--force"]).exit_code == 0


def test_init_connector_calls_the_scaffolder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Any] = []
    fake = types.ModuleType("atliq.connectors.scaffold")

    def scaffold_connector(kind: str, directory: Path) -> list[Path]:
        calls.append((kind, Path(directory)))
        return [Path(directory) / "pyproject.toml"]

    fake.scaffold_connector = scaffold_connector  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "atliq.connectors.scaffold", fake)
    target = tmp_path / "atliq-example"
    result = runner.invoke(app, ["init", "connector", "retriever", str(target)])
    assert result.exit_code == 0, result.output
    assert calls == [("retriever", target)]


def test_init_agent_with_the_real_exporter(tmp_path: Path) -> None:
    pytest.importorskip("atliq.export.agent_project", reason="atliq.export.agent_project is not written yet")
    target = tmp_path / "refund-helper"
    result = runner.invoke(app, ["init", "agent", str(target)])
    assert result.exit_code == 0, result.output
    assert (target / "atliq.toml").is_file() and (target / "requirements.lock").exists() or (target / "pyproject.toml").is_file()


def test_init_pipeline_with_the_real_exporter(tmp_path: Path) -> None:
    pytest.importorskip("atliq.export.pipeline_project", reason="atliq.export.pipeline_project is not written yet")
    target = tmp_path / "handbook"
    result = runner.invoke(app, ["init", "pipeline", str(target)])
    assert result.exit_code == 0, result.output
    assert (target / "atliq.toml").is_file()


def test_init_connector_with_the_real_scaffolder(tmp_path: Path) -> None:
    pytest.importorskip("atliq.connectors.scaffold", reason="atliq.connectors.scaffold is not written yet")
    target = tmp_path / "atliq-example"
    result = runner.invoke(app, ["init", "connector", "retriever", str(target)])
    assert result.exit_code == 0, result.output
    assert (target / "pyproject.toml").is_file()
