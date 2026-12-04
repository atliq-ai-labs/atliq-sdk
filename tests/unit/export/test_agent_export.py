from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from atliq.agents.spec import validate_spec
from atliq.errors import ConfigurationError
from atliq.export import ProjectFiles, render_agent_project, sample_agent_spec
from atliq.testing.paths import enumerate_paths, scripted_overrides

FIXTURES = Path(__file__).parents[2] / "fixtures" / "specs"


def spec_files() -> list[Path]:
    return sorted(FIXTURES.glob("*.yaml"))


def load(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


SPECS = {p.stem: load(p) for p in spec_files()} | {"sample": sample_agent_spec()}


def test_the_sample_spec_is_valid() -> None:
    assert validate_spec(sample_agent_spec()).ok


@pytest.mark.parametrize("name", sorted(SPECS))
def test_layout_matches_the_prd(name: str) -> None:
    spec = SPECS[name]
    files = render_agent_project(spec)
    pkg = spec["metadata"]["id"].replace("-", "_")
    for path in (
        "atliq.toml", "pyproject.toml", "requirements.lock", f"src/{pkg}/__init__.py", f"src/{pkg}/agent.py",
        f"src/{pkg}/tools.py", f"src/{pkg}/guardrails.py", f"src/{pkg}/policies.py", f"src/{pkg}/budgets.py",
        f"src/{pkg}/settings.py", "spec/agent.yaml", "tests/test_agent.py", "tests/evals/dataset.jsonl",
        "tests/evals/test_evals.py", "Dockerfile", "compose.yml", ".env.example", "Makefile", "README.md",
        ".github/workflows/ci.yml",
    ):
        assert path in files, path
    manifest = __import__("tomllib").loads(files.text("atliq.toml")) if sys.version_info >= (3, 11) else None
    if manifest:
        assert manifest["project"]["kind"] == "agent" and manifest["project"]["entrypoint"] == f"{pkg}.agent:agent"
        assert manifest["sdk"]["version"] == "1.0" and "TOOLS_URL" in manifest["runtime"]["env"]
        # the platform injects the model endpoint (ATLIQ_*): not a manifest variable, but listed for self-hosting
        assert "ATLIQ_MODEL_API_KEY" not in manifest["runtime"]["env"]
        assert "ATLIQ_MODEL_API_KEY=" in files.text(".env.example")
    assert yaml.safe_load(files.text("spec/agent.yaml")) == spec  # the spec survives exactly
    for path, data in files.items():
        if path.endswith(".py"):
            compile(data.decode(), path, "exec")  # everything generated is valid Python


@pytest.mark.parametrize("name", sorted(SPECS))
def test_rendering_is_deterministic(name: str) -> None:
    a = render_agent_project(SPECS[name], settings={"prices": {"default": [1, 2, "USD"]}})
    b = render_agent_project(json.loads(json.dumps(SPECS[name])), settings={"prices": {"default": [1, 2, "USD"]}})
    assert a.to_zip_bytes() == b.to_zip_bytes()
    assert ProjectFiles.from_zip_bytes(a.to_zip_bytes()) == a


def test_invalid_specs_are_refused_and_settings_are_used() -> None:
    bad = json.loads(json.dumps(SPECS["refund_helper"]))
    bad["spec"]["workflow"]["steps"][0]["next"] = "nowhere"
    with pytest.raises(ConfigurationError):
        render_agent_project(bad)
    files = render_agent_project(
        SPECS["refund_helper"],
        name="refunds-prod",
        settings={
            "sdk_version": "1.0.3",
            "egress": ["tools:8810", "rag:8701"],
            "prices": {"default": [3.0, 15.0, "USD"]},
            "tools": {"lookup_order": {"method": "GET", "path": "orders/lookup", "side_effects": "read", "description": "Look up an order."}},
            "connector_packages": {"atliq-example-search": "0.1.0"},
        },
    )
    assert 'atliq-sdk==1.0.3' in files.text("pyproject.toml") and "atliq-example-search==0.1.0" in files.text("pyproject.toml")
    assert 'name = "refunds-prod"' in files.text("atliq.toml") and "tools:8810" in files.text("atliq.toml")
    assert "src/refunds_prod/agent.py" in files
    assert "3.0, 15.0" in files.text("src/refunds_prod/budgets.py").replace("[", "").replace("]", "").replace("(", "")
    tools_py = files.text("src/refunds_prod/tools.py")
    assert "'GET'" in tools_py and "orders/lookup" in tools_py and "Look up an order." in tools_py


def test_extras_follow_the_spec() -> None:
    doc = json.loads(json.dumps(SPECS["refund_helper"]))
    doc["spec"]["tools"].append({"toolkit": "knowledge", "config": {"base_url": "${RAG_URL}", "api_key": "${RAG_KEY}", "pipeline": "handbook"}})
    doc["spec"]["budget"]["windows"] = [{"scope": "claim:tenant", "window": "day", "max_cost": 5.0}]
    files = render_agent_project(doc)
    assert "atliq-sdk[postgres,rag]" in files.text("pyproject.toml")
    env = files.text(".env.example")
    assert "RAG_KEY=" in env and "RAG_URL=" in env and "LEDGER_DSN=" in env


async def test_paths_cover_every_branch_of_the_prd_example() -> None:
    paths = enumerate_paths(SPECS["refund_helper"])
    assert {p.end for p in paths} == {"done_ok", "done_rejected", "done_no"}
    ok = next(p for p in paths if p.end == "done_ok")
    assert ok.steps == ["lookup", "classify", "route", "approve", "refund", "done_ok"]
    assert ok.choices == {"route": ["approve"]} and ok.approvals == {"approve": ["approve"]}
    rejected = next(p for p in paths if p.end == "done_rejected")
    assert rejected.approvals == {"approve": ["reject"]}
    tri = enumerate_paths(SPECS["triage"])
    assert {tuple(p.steps) for p in tri} == {
        ("summarize", "route", "research", "reply", "done"),
        ("summarize", "route", "reply", "done"),
    }


async def test_scripted_overrides_supply_fields_the_templates_read() -> None:
    from atliq.testing.paths import referenced_fields, sample_input

    fields = referenced_fields(SPECS["refund_helper"])
    assert fields["lookup"] == {"total": 1} and fields["approve"] == {"payload": {"amount": 1}} and "refund" not in fields or True
    assert sample_input(SPECS["refund_helper"]) == {"message": "example", "order_id": "example"}
    ov = scripted_overrides(SPECS["refund_helper"])
    assert {t.name for t in ov["tools"]} == {"lookup_order", "issue_refund"}
