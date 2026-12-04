"""Export inputs the platform supplies: rest, mcp and knowledge tools with their registry
settings, secrets as environment variables, model defaults, a principal signer and run samples."""

from __future__ import annotations

import base64
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from atliq.agents import ApprovalPolicy, Principal, PrincipalSigner, RetryPolicy, verify_principal
from atliq.agents.knowledge import KnowledgeTool
from atliq.agents.mcp import McpTool
from atliq.agents.rest import RestTool
from atliq.errors import ConfigurationError
from atliq.export import ProjectFiles, render_agent_project, sample_agent_spec

SECRET_VALUE = "super-secret-token-value"
PKG = "refund_helper"

SETTINGS: dict[str, Any] = {
    "tools": {
        "lookup_order": {
            "type": "rest",
            "method": "GET",
            "url": "https://orders.example.test/api/orders/{{ args.order_id }}",
            "headers": {"Authorization": "Bearer {{ secrets.orders_token }}"},
            "query": {"expand": "items"},
            "response_path": "$.order",
            "side_effects": "read",
            "timeout_s": 12,
            "retry": {"max_attempts": 3, "backoff_s": 0.25, "retry_on": ["Timeout", "Http5xx"]},
            "input_schema": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
            "description": "Look an order up.",
        },
        "issue_refund": {
            "type": "rest",
            "method": "POST",
            "path": "refunds",
            "body": {"order": "{{ args.order_id }}", "amount": "{{ args.amount }}"},
            "side_effects": "write",
            "idempotent": True,
            "forward_principal": True,
            "approval": {"rules": [{"when": "{{ args.amount > 100 }}", "require": {"roles": ["finance_lead"], "count": 1}}], "default": "allow"},
        },
        "crm": {
            "type": "mcp",
            "url": "https://crm.example.test/mcp",
            "headers": {"X-Api-Key": "{{ secrets.crm_key }}"},
            "discovered": [
                {"name": "search", "description": "Search the CRM.", "inputSchema": {"type": "object", "properties": {"q": {"type": "string"}}}},
                {"name": "get", "description": "Get a record.", "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}}},
            ],
            "timeout_s": 20,
        },
        "kb": {
            "type": "knowledge",
            "base_url": "http://rag.example.test:8701",
            "api_key_secret": "rag-key",
            "collection": "handbook",
            "top_k": 4,
            "filters": {"allowed_roles": {"any_of": ["public"]}},
        },
    },
    "models": {"default": {"base_url": "http://gateway.example.test/v1", "model": "gpt-example", "supports_json_schema": False}},
    "run_samples": [{"order_id": "O-1", "message": "refund"}, {"order_id": "O-2", "message": "refund"}, {"order_id": "O-1", "message": "refund"}],
}


def spec_with_extra_tools() -> dict[str, Any]:
    doc = sample_agent_spec()
    doc["spec"]["tools"] = ["lookup_order", "issue_refund", "crm.search", "crm.get", "kb"]
    return doc


def load_tools(files: ProjectFiles, root: Path, env: dict[str, str] | None = None) -> dict[str, Any]:
    files.write_to(root)
    for mod in [m for m in sys.modules if m == PKG or m.startswith(PKG + ".")]:
        del sys.modules[mod]
    sys.path.insert(0, str(root / "src"))
    try:
        settings = importlib.import_module(f"{PKG}.settings")
        tools = importlib.import_module(f"{PKG}.tools")
        return dict(tools.build_tools(settings.load(env or {})))
    finally:
        sys.path.remove(str(root / "src"))
        for mod in [m for m in sys.modules if m == PKG or m.startswith(PKG + ".")]:
            del sys.modules[mod]


@pytest.fixture(scope="module")
def files() -> ProjectFiles:
    return render_agent_project(spec_with_extra_tools(), settings=SETTINGS)


def test_generated_code_is_valid_python(files: ProjectFiles) -> None:
    for path, data in files.items():
        if path.endswith(".py"):
            compile(data.decode(), path, "exec")


def test_secrets_become_environment_variables_and_values_are_never_written(files: ProjectFiles) -> None:
    if sys.version_info >= (3, 11):
        import tomllib
    else:
        import tomli as tomllib

    manifest = tomllib.loads(files.text("atliq.toml"))
    env = manifest["runtime"]["env"]
    assert {"ORDERS_TOKEN", "CRM_KEY", "RAG_KEY", "PRINCIPAL_SIGNING_KEY"} <= set(env)
    assert "ATLIQ_MODEL_API_KEY" not in env  # the platform sets the model endpoint itself
    example = files.text(".env.example")
    for name in ("ORDERS_TOKEN", "CRM_KEY", "RAG_KEY", "PRINCIPAL_SIGNING_KEY", "ATLIQ_MODEL_BASE_URL", "ATLIQ_MODEL_API_KEY"):
        assert f"{name}=" in example
    assert "{{ secrets.orders_token }}" in files.text(f"src/{PKG}/tools.py")  # the template, not a value
    assert "orders.example.test:443" in manifest["runtime"]["egress"] and "crm.example.test:443" in manifest["runtime"]["egress"]
    assert "rag.example.test:8701" in manifest["runtime"]["egress"]
    assert "rag" in files.text("pyproject.toml")  # the knowledge tool needs the rag extra


def test_rest_tools_carry_their_registry_settings(files: ProjectFiles, tmp_path: Path) -> None:
    tools = load_tools(files, tmp_path, {"ORDERS_TOKEN": SECRET_VALUE, "TOOLS_URL": "http://tools.test"})
    lookup, refund = tools["lookup_order"], tools["issue_refund"]
    assert isinstance(lookup, RestTool) and isinstance(refund, RestTool)
    assert lookup.method == "GET" and lookup.url == "https://orders.example.test/api/orders/{{ args.order_id }}"
    assert lookup.query == {"expand": "items"} and lookup.response_path == "$.order"
    assert lookup.side_effects == "read" and lookup.timeout_s == 12
    assert lookup.retry is not None and lookup.retry.max_attempts == 3 and [k.__name__ for k in lookup.retry.retry_on] == ["Timeout", "Http5xx"]
    assert lookup._secret_values() == {"orders_token": SECRET_VALUE}
    assert refund.url == "http://tools.test/refunds"  # no url: relative to TOOLS_URL
    assert refund.side_effects == "write" and refund.idempotent is True and refund.forward_principal is True
    assert isinstance(refund.requires_approval, ApprovalPolicy)
    assert refund.body == {"order": "{{ args.order_id }}", "amount": "{{ args.amount }}"}


def test_mcp_tools_are_exposed_as_registry_name_dot_tool_name(files: ProjectFiles, tmp_path: Path) -> None:
    tools = load_tools(files, tmp_path, {"CRM_KEY": SECRET_VALUE})
    assert {"crm.search", "crm.get"} <= set(tools)
    search = tools["crm.search"]
    assert isinstance(search, McpTool) and search.remote_name == "search" and search.timeout_s == 20
    assert search._client.headers == {"X-Api-Key": SECRET_VALUE}  # filled from the environment at build time


def test_a_missing_secret_does_not_break_building_the_tools(files: ProjectFiles, tmp_path: Path) -> None:
    tools = load_tools(files, tmp_path, {})
    assert tools["crm.search"]._client.headers == {"X-Api-Key": ""}


def test_knowledge_tool_wraps_a_hosted_pipeline(files: ProjectFiles, tmp_path: Path) -> None:
    tools = load_tools(files, tmp_path, {"RAG_KEY": "rk"})
    kb = tools["kb"]
    assert isinstance(kb, KnowledgeTool) and kb.top_k == 4 and kb.name == "kb"
    assert kb.filters == {"allowed_roles": {"any_of": ["public"]}}
    assert kb.pipeline.name == "handbook"


def test_mcp_tool_wrapping_a_single_tool_is_named_after_the_registry_tool(tmp_path: Path) -> None:
    settings = {"tools": {"crm_lookup": {"type": "mcp", "url": "https://crm.example.test/mcp", "tool": "get", "side_effects": "read"}}}
    doc = sample_agent_spec()
    doc["spec"]["tools"] = ["lookup_order", "issue_refund", "crm_lookup"]
    tools = load_tools(render_agent_project(doc, settings=settings), tmp_path)
    assert isinstance(tools["crm_lookup"], McpTool) and tools["crm_lookup"].remote_name == "get" and tools["crm_lookup"].name == "crm_lookup"


def test_models_default_from_the_platform_and_the_environment_overrides(files: ProjectFiles, tmp_path: Path) -> None:
    files.write_to(tmp_path)
    sys.path.insert(0, str(tmp_path / "src"))
    try:
        settings = importlib.import_module(f"{PKG}.settings")
        default = settings.build_registry(settings.load({})).resolve("default")
        assert default.base_url == "http://gateway.example.test/v1" and default.name == "gpt-example"
        assert default.supports_native_output is False
        env = {"ATLIQ_MODEL_BASE_URL": "http://other/v1", "ATLIQ_MODEL_API_KEY": "k", "ATLIQ_MODEL_DEFAULT": "gpt-override"}
        over = settings.build_registry(settings.load(env)).resolve("default")
        assert over.base_url == "http://other/v1" and over.name == "gpt-override"
    finally:
        sys.path.remove(str(tmp_path / "src"))
        for mod in [m for m in sys.modules if m == PKG or m.startswith(PKG + ".")]:
            del sys.modules[mod]


def test_a_principal_signer_is_built_from_the_signing_key(files: ProjectFiles, tmp_path: Path) -> None:
    files.write_to(tmp_path)
    key = b"k" * 32
    sys.path.insert(0, str(tmp_path / "src"))
    try:
        settings = importlib.import_module(f"{PKG}.settings")
        assert settings.build_principal_signer(settings.load({})) is None
        signer = settings.build_principal_signer(settings.load({"PRINCIPAL_SIGNING_KEY": base64.b64encode(key).decode()}))
        assert isinstance(signer, PrincipalSigner)
        token = signer.sign(Principal("u7", ["care"]), run_id="r", agent="a")
        assert verify_principal(token, key).id == "u7"
    finally:
        sys.path.remove(str(tmp_path / "src"))
        for mod in [m for m in sys.modules if m == PKG or m.startswith(PKG + ".")]:
            del sys.modules[mod]


def test_run_samples_seed_the_dataset_without_duplicates_or_outputs(files: ProjectFiles) -> None:
    rows = [json.loads(line) for line in files.text("tests/evals/dataset.jsonl").splitlines()]
    assert rows[0]["tags"] == ["smoke"]
    samples = [r for r in rows if r["tags"] == ["run-sample"]]
    assert [r["input"]["order_id"] for r in samples] == ["O-1", "O-2"]  # the repeated input is dropped
    assert all(set(r) == {"id", "input", "tags"} for r in rows)  # inputs only, never outputs


def test_run_samples_are_capped_at_twenty() -> None:
    settings = {"run_samples": [{"order_id": f"O-{i}", "message": "x"} for i in range(50)]}
    rows = render_agent_project(sample_agent_spec(), settings=settings).text("tests/evals/dataset.jsonl").splitlines()
    assert len(rows) == 1 + 20


def test_rendering_with_settings_is_deterministic() -> None:
    a = render_agent_project(spec_with_extra_tools(), settings=SETTINGS)
    b = render_agent_project(json.loads(json.dumps(spec_with_extra_tools())), settings=json.loads(json.dumps(SETTINGS)))
    assert dict(a.items()) == dict(b.items())


def test_the_exported_project_passes_its_own_tests(files: ProjectFiles, tmp_path: Path) -> None:
    files.write_to(tmp_path)
    env = {k: v for k, v in os.environ.items() if k != "PRINCIPAL_SIGNING_KEY"}  # tests/conftest.py supplies a test key
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header"],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
        env={**env, "PYTHONPATH": str(tmp_path / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    assert " passed" in proc.stdout


def test_the_spec_in_the_project_is_untouched(files: ProjectFiles) -> None:
    assert yaml.safe_load(files.text("spec/agent.yaml")) == spec_with_extra_tools()


@pytest.mark.parametrize(
    ("tools", "code"),
    [
        ({"crm": {"type": "mcp", "url": "https://crm.example.test/mcp"}}, "MCP_TOOLS_UNKNOWN"),
        ({"lookup_order": {"type": "rest", "retry": {"max_attempts": 0}}}, "INVALID_TOOL_SETTINGS"),
        ({"lookup_order": {"type": "rest", "approval": {"rules": [{"when": "{{ nope"}]}}}, "INVALID_TOOL_SETTINGS"),
        ({"lookup_order": {"type": "grpc"}}, "INVALID_TOOL_SETTINGS"),
        ({"kb": {"type": "knowledge", "base_url": "http://rag"}}, "INVALID_TOOL_SETTINGS"),
    ],
)
def test_bad_tool_settings_fail_at_export_time(tools: dict[str, Any], code: str) -> None:
    doc = sample_agent_spec()
    doc["spec"]["tools"] = ["lookup_order", "issue_refund", *[t for t in tools if t not in ("lookup_order", "issue_refund")]]
    with pytest.raises(ConfigurationError) as exc:
        render_agent_project(doc, settings={"tools": tools})
    assert exc.value.code == code


def test_defaults_are_unchanged_without_settings() -> None:
    out = render_agent_project(sample_agent_spec())
    text = out.text(f"src/{PKG}/tools.py")
    assert "cfg.tool_url('lookup_order')" in text and "RestTool(" in text and "McpClient" not in text
    assert "tests/conftest.py" not in out  # no forwarded principal, no conftest
    assert "TOOLS_URL" in out.text("atliq.toml")


_ = (RetryPolicy,)


def _import_generated(files: ProjectFiles, root: Path, monkeypatch: pytest.MonkeyPatch, env: dict[str, str] | None = None) -> Any:
    files.write_to(root)
    monkeypatch.chdir(root)  # the sample ledger is a SQLite file in the working directory
    for key, value in (env or {}).items():
        monkeypatch.setenv(key, value)
    for mod in [m for m in sys.modules if m == PKG or m.startswith(PKG + ".")]:
        del sys.modules[mod]
    sys.path.insert(0, str(root / "src"))
    try:
        return importlib.import_module(f"{PKG}.agent")
    finally:
        sys.path.remove(str(root / "src"))


def test_an_exported_project_with_budget_windows_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = sample_agent_spec()
    doc["spec"]["budget"]["windows"] = [{"scope": "claim:tenant", "window": "day", "max_cost": 5.0}]
    module = _import_generated(render_agent_project(doc), tmp_path, monkeypatch)
    assert module.agent.to_spec()["spec"]["budget"]["windows"][0]["window"] == "day"
    for mod in [m for m in sys.modules if m == PKG or m.startswith(PKG + ".")]:
        del sys.modules[mod]


def test_exported_prices_follow_the_model_name_the_registry_uses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    doc = sample_agent_spec()
    doc["spec"]["budget"]["max_cost"] = 1.0
    settings = {"prices": {"default": [3.0, 15.0, "USD"]}, "models": {"default": {"model": "gpt-example"}}}
    module = _import_generated(render_agent_project(doc, settings=settings), tmp_path, monkeypatch, {"ATLIQ_MODEL_DEFAULT": "gpt-override"})
    prices = module.agent._agent.price_table
    assert prices.known("default") and prices.known("gpt-override")  # an environment override still has a price
    assert prices.cost("gpt-override", 1_000_000, 0) == 3.0
    for mod in [m for m in sys.modules if m == PKG or m.startswith(PKG + ".")]:
        del sys.modules[mod]
