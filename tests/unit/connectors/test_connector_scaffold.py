"""``atliq init connector``: the scaffold for every kind passes its own generated tests."""

from __future__ import annotations

import os
import subprocess
import sys
import sys as _sys

if _sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib
from pathlib import Path

import pytest

from atliq.connectors import kinds
from atliq.connectors.scaffold import scaffold_connector
from atliq.errors import ConfigurationError, ConnectorNotFound


def test_every_kind_has_a_scaffold() -> None:
    from atliq.connectors.scaffold import _STUBS

    assert set(_STUBS) == set(kinds.KINDS)


def test_layout_names_and_manifest(tmp_path: Path) -> None:
    target = tmp_path / "my-search"
    written = scaffold_connector("retriever", target)
    rel = {p.relative_to(target).as_posix() for p in written}
    assert rel == {
        "pyproject.toml",
        "README.md",
        "CHANGELOG.md",
        ".gitignore",
        "src/atliq_my_search/__init__.py",
        "src/atliq_my_search/connector.py",
        "src/atliq_my_search/py.typed",
        "tests/test_connector.py",
    }
    meta = tomllib.loads((target / "pyproject.toml").read_text(encoding="utf-8"))
    assert meta["project"]["name"] == "atliq-my-search"
    assert "atliq-sdk>=1.0,<2" in meta["project"]["dependencies"]
    assert meta["project"]["entry-points"]["atliq.connectors"] == {"my-search": "atliq_my_search:MySearchRetriever"}
    readme = (target / "README.md").read_text(encoding="utf-8")
    assert "| `base_url` |" in readme and "| `api_key` |" in readme and "${ENV_VAR}" in readme
    assert "atliq.testing.RetrieverConnectorTests" in readme


@pytest.mark.parametrize(("dirname", "pkg", "cls"), [("atliq-graph-db", "atliq_graph_db", "GraphDbSource"), ("Acme_Docs 2", "atliq_acme_docs_2", "AcmeDocs2Source")])
def test_names_are_normalised(tmp_path: Path, dirname: str, pkg: str, cls: str) -> None:
    target = tmp_path / dirname
    scaffold_connector("source", target)
    assert (target / "src" / pkg / "connector.py").exists()
    assert f"class {cls}(" in (target / "src" / pkg / "connector.py").read_text(encoding="utf-8")


def test_explicit_name_wins(tmp_path: Path) -> None:
    scaffold_connector("guardrail", tmp_path / "x", name="no-secrets")
    assert (tmp_path / "x" / "src" / "atliq_no_secrets").is_dir()


def test_refuses_a_non_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "keep.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ConfigurationError) as exc:
        scaffold_connector("source", tmp_path)
    assert exc.value.code == "DIRECTORY_NOT_EMPTY"
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "mine"
    empty = tmp_path / "new"
    empty.mkdir()
    scaffold_connector("source", empty)  # an existing empty directory is fine


def test_unknown_kind(tmp_path: Path) -> None:
    with pytest.raises(ConnectorNotFound, match="unknown connector kind"):
        scaffold_connector("widget", tmp_path / "w")


@pytest.mark.parametrize("kind", kinds.KINDS)
def test_scaffold_passes_its_own_tests(kind: str, tmp_path: Path) -> None:
    target = tmp_path / f"demo-{kind}"
    scaffold_connector(kind, target)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTHONPATH")}
    env["PYTHONPATH"] = str(target / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(target / "tests")],
        cwd=target,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1500:]
    assert " passed" in proc.stdout
    assert "failed" not in proc.stdout


@pytest.mark.parametrize("kind", kinds.KINDS)
def test_scaffolded_connector_is_registered_when_its_package_is_installed(kind: str, tmp_path: Path) -> None:
    """The generated entry point resolves through the registry once the package is discoverable."""
    import importlib
    import importlib.metadata

    from atliq.connectors.registry import ConnectorRegistry

    target = tmp_path / f"reg-{kind}"
    scaffold_connector(kind, target)
    meta = tomllib.loads((target / "pyproject.toml").read_text(encoding="utf-8"))
    (cname, value), = meta["project"]["entry-points"]["atliq.connectors"].items()
    sys.path.insert(0, str(target / "src"))
    try:
        importlib.invalidate_caches()
        ep = importlib.metadata.EntryPoint(name=cname, value=value, group="atliq.connectors")
        reg = ConnectorRegistry(entry_points=lambda: [ep])
        cls = reg.get(kind, cname)
        assert cls.kind == kind and cls.identity() == cname
    finally:
        sys.path.remove(str(target / "src"))
        for mod in [m for m in sys.modules if m.startswith("atliq_reg_") or m.startswith("atliq_demo_")]:
            sys.modules.pop(mod, None)
