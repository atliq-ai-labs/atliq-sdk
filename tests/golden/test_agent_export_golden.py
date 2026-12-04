"""Golden tests for export: every example spec renders a project that passes its own tests,
and the rendered project produces the same event stream as the engine run directly (the fidelity guarantee)."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from atliq.agents import Principal
from atliq.agents.workflow import Workflow
from atliq.export import ProjectFiles, render_agent_project, sample_agent_spec
from atliq.testing.paths import enumerate_paths, run_path

FIXTURES = Path(__file__).parents[1] / "fixtures" / "specs"
SPECS: dict[str, Any] = {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")) for p in sorted(FIXTURES.glob("*.yaml"))}
SPECS["sample"] = sample_agent_spec()


@pytest.mark.parametrize("name", sorted(SPECS))
def test_the_exported_project_passes_its_own_tests(name: str, tmp_path: Path) -> None:
    files = render_agent_project(SPECS[name])
    files.write_to(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--no-header"],
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
        env={**os.environ, "PYTHONPATH": str(tmp_path / "src"), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    assert " passed" in proc.stdout
    n_paths = len(enumerate_paths(SPECS[name]))
    assert f"{n_paths + 2 + 1} passed" in proc.stdout.replace("\r", "")  # a test per path + validity + round trip + eval smoke


# ------------------------------------------------------------------------------------ fidelity


def _normalize(events: list[Any]) -> list[dict[str, Any]]:
    out = []
    for e in events:
        d = e.model_dump(mode="json", exclude={"time", "run_id", "expires_at", "created_at"})
        d.pop("approval_id", None)
        out.append(d)
    return out


def _load_exported(files: ProjectFiles, root: Path, pkg: str) -> Any:
    files.write_to(root)
    for mod in [m for m in sys.modules if m == pkg or m.startswith(pkg + ".")]:
        del sys.modules[mod]
    sys.path.insert(0, str(root / "src"))
    try:
        return importlib.import_module(f"{pkg}.agent")
    finally:
        sys.path.remove(str(root / "src"))


@pytest.mark.parametrize("name", sorted(SPECS))
async def test_exported_project_runs_like_the_engine(name: str, tmp_path: Path) -> None:
    """The fidelity guarantee: same spec, same inputs, same events, whether run by the engine directly
    or through the rendered project."""
    spec = SPECS[name]
    pkg = spec["metadata"]["id"].replace("-", "_")
    module = _load_exported(render_agent_project(spec), tmp_path, pkg)
    from atliq.agents.models import PriceTable
    from atliq.agents.tools import FunctionTool

    paths = enumerate_paths(spec)
    assert paths
    for path in paths:
        names = [t for t in spec["spec"]["tools"] if isinstance(t, str)]
        direct = Workflow.from_spec(
            spec,
            tools={n: FunctionTool(lambda: None, name=n) for n in names},
            model="default",
            price_table=PriceTable({"default": (0.0, 0.0, "USD")}),
        )
        exported = module.build()
        runs = []
        for wf in (direct, exported):
            events: list[Any] = []
            result = await run_path(wf, path, spec=spec, run_id="golden", principal=Principal("tester"), stream=events.append)
            runs.append((result, _normalize(events)))
        (r1, e1), (r2, e2) = runs
        assert e1 == e2, path.id
        assert r1.output == r2.output and r1.status == r2.status
        assert list(r1.state.workflow["outputs"]) == list(r2.state.workflow["outputs"]) == path.steps
        assert [(a.title, a.required_roles) for a in r1.approvals] == [(a.title, a.required_roles) for a in r2.approvals]


