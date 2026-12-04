"""Manifest, project validation and packaging."""

from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path

import pytest

from atliq.agents.projects import (
    Manifest,
    load_manifest,
    package_project,
    prepare_project,
    unpack_zip,
    validate_project,
)
from atliq.errors import ConfigurationError

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "runner_project"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    shutil.copytree(FIXTURE, root, ignore=shutil.ignore_patterns("__pycache__"))
    return root


def write_manifest(root: Path, text: str) -> None:
    (root / "atliq.toml").write_text(text, encoding="utf-8")


GOOD = """
[project]
kind = "agent"
name = "refund-helper"
entrypoint = "refund_helper.agent:agent"
description = "Checks an order."

[sdk]
version = "1.0"

[runtime]
python = ">=3.10"
memory_mb = 256
timeout_s = 600
egress = ["tools:8810", "rag:8701"]
env = ["TOOLS_URL", "RAG_KEY"]
"""


def test_manifest_parses_the_prd_example(project: Path) -> None:
    write_manifest(project, GOOD)
    m = load_manifest(project)
    assert isinstance(m, Manifest)
    assert m.project.kind == "agent" and m.project.name == "refund-helper"
    assert m.module == "refund_helper.agent" and m.attribute == "agent"
    assert m.runtime.egress == ["tools:8810", "rag:8701"] and m.runtime.env == ["TOOLS_URL", "RAG_KEY"]
    assert m.runtime.memory_mb == 256 and m.runtime.timeout_s == 600
    # a path to the file works as well as the directory
    assert load_manifest(project / "atliq.toml") == m


def test_manifest_defaults(project: Path) -> None:
    write_manifest(project, '[project]\nkind = "pipeline"\nname = "handbook"\nentrypoint = "handbook.pipeline:pipeline"\n')
    m = load_manifest(project)
    assert m.sdk.version == "1.0" and m.runtime.memory_mb == 256 and m.runtime.egress == []


@pytest.mark.parametrize(
    ("patch", "needle"),
    [
        ('name = "refund-helper"', "name"),
        ('kind = "agent"', "kind"),
    ],
)
def test_manifest_missing_required_fields(project: Path, patch: str, needle: str) -> None:
    write_manifest(project, GOOD.replace(patch, ""))
    with pytest.raises(ConfigurationError) as err:
        load_manifest(project)
    assert err.value.code == "INVALID_MANIFEST" and needle in str(err.value)


@pytest.mark.parametrize(
    ("old", "new", "needle"),
    [
        ('name = "refund-helper"', 'name = "Refund Helper"', "slug"),
        ('name = "refund-helper"', 'name = "ab"', "slug"),
        ('entrypoint = "refund_helper.agent:agent"', 'entrypoint = "refund_helper.agent"', "package.module:attribute"),
        ('egress = ["tools:8810", "rag:8701"]', 'egress = ["tools"]', "host:port"),
        ('env = ["TOOLS_URL", "RAG_KEY"]', 'env = ["BAD NAME"]', "valid variable name"),
        ("memory_mb = 256", "memory_mb = 1", "memory_mb"),
        ('kind = "agent"', 'kind = "service"', "kind"),
    ],
)
def test_manifest_rejects_bad_values(project: Path, old: str, new: str, needle: str) -> None:
    write_manifest(project, GOOD.replace(old, new))
    with pytest.raises(ConfigurationError, match=needle):
        load_manifest(project)


def test_manifest_missing_and_malformed(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        load_manifest(tmp_path)
    (tmp_path / "atliq.toml").write_text("[project\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="not valid TOML"):
        load_manifest(tmp_path)


# --------------------------------------------------------------------------- validate_project


def test_valid_project_with_dry_import(project: Path) -> None:
    report = validate_project(project)
    assert report.ok, report.errors


def test_missing_lock_file(project: Path) -> None:
    (project / "requirements.lock").unlink()
    report = validate_project(project, dry_import=False)
    assert [i.path for i in report.errors] == ["requirements.lock"]
    assert report.errors[0].code == "LOCK_MISSING"


def test_missing_entrypoint_module(project: Path) -> None:
    write_manifest(project, (project / "atliq.toml").read_text(encoding="utf-8").replace("fixture_agent.agent", "fixture_agent.absent"))
    report = validate_project(project, dry_import=False)
    assert report.errors[0].code == "ENTRYPOINT_NOT_FOUND"


def test_dry_import_failure_is_reported_not_raised(project: Path) -> None:
    (project / "src" / "fixture_agent" / "broken.py").write_text("raise RuntimeError('cannot start')\n", encoding="utf-8")
    write_manifest(project, (project / "atliq.toml").read_text(encoding="utf-8").replace("fixture_agent.agent", "fixture_agent.broken"))
    report = validate_project(project)
    assert not report.ok
    assert report.errors[0].code == "ENTRYPOINT_IMPORT_FAILED" and "cannot start" in report.errors[0].message


def test_dry_import_requires_a_run_method(project: Path) -> None:
    (project / "src" / "fixture_agent" / "notagent.py").write_text("agent = object()\n", encoding="utf-8")
    write_manifest(project, (project / "atliq.toml").read_text(encoding="utf-8").replace("fixture_agent.agent", "fixture_agent.notagent"))
    report = validate_project(project)
    assert not report.ok and "run()" in report.errors[0].message


def test_dry_import_does_not_run_project_code_in_this_process(project: Path) -> None:
    marker = project / "ran.txt"
    (project / "src" / "fixture_agent" / "sideeffect.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('child')\nfrom fixture_agent.agent import agent\n", encoding="utf-8"
    )
    write_manifest(project, (project / "atliq.toml").read_text(encoding="utf-8").replace("fixture_agent.agent", "fixture_agent.sideeffect"))
    import sys

    assert validate_project(project).ok
    assert marker.read_text() == "child"  # the child process ran it ...
    assert "fixture_agent.sideeffect" not in sys.modules  # ... this one did not import it


def test_invalid_manifest_is_a_validation_error(project: Path) -> None:
    write_manifest(project, "nonsense = 1\n")
    report = validate_project(project)
    assert report.errors[0].path == "atliq.toml" and report.errors[0].code == "INVALID_MANIFEST"


# --------------------------------------------------------------------------- package_project


def names(data: bytes) -> list[str]:
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        return zf.namelist()


def test_package_excludes_what_the_prd_lists(project: Path) -> None:
    (project / "tests").mkdir()
    (project / "tests" / "test_x.py").write_text("x", encoding="utf-8")
    (project / ".github" / "workflows").mkdir(parents=True)
    (project / ".github" / "workflows" / "ci.yml").write_text("x", encoding="utf-8")
    (project / ".git").mkdir()
    (project / ".git" / "HEAD").write_text("ref", encoding="utf-8")
    (project / ".venv" / "lib").mkdir(parents=True)
    (project / ".venv" / "lib" / "a.py").write_text("x", encoding="utf-8")
    (project / "src" / "fixture_agent" / "__pycache__").mkdir()
    (project / "src" / "fixture_agent" / "__pycache__" / "agent.cpython-313.pyc").write_bytes(b"x")
    (project / "src" / "fixture_agent" / "stray.pyc").write_bytes(b"x")
    (project / ".env").write_text("SECRET=1", encoding="utf-8")
    (project / ".env.example").write_text("SECRET=", encoding="utf-8")
    (project / "src" / "fixture_agent" / "tests").mkdir()
    (project / "src" / "fixture_agent" / "tests" / "keep.py").write_text("nested tests dirs are kept", encoding="utf-8")

    listed = names(package_project(project))
    assert "atliq.toml" in listed and "requirements.lock" in listed
    assert "src/fixture_agent/agent.py" in listed
    assert ".env.example" in listed
    assert "src/fixture_agent/tests/keep.py" in listed
    for forbidden in ("tests/test_x.py", ".github/workflows/ci.yml", ".git/HEAD", ".venv/lib/a.py", ".env", "src/fixture_agent/stray.pyc"):
        assert forbidden not in listed
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in listed)


def test_package_is_deterministic(project: Path) -> None:
    first = package_project(project)
    # touching mtimes must not change the bytes
    for p in project.rglob("*"):
        if p.is_file():
            p.touch()
    assert package_project(project) == first
    with zipfile.ZipFile(io.BytesIO(first)) as zf:
        assert zf.namelist() == sorted(zf.namelist())
        assert all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in zf.infolist())


def test_package_size_limit(project: Path) -> None:
    (project / "blob.bin").write_bytes(__import__("os").urandom(200_000))
    with pytest.raises(ConfigurationError, match="limit") as err:
        package_project(project, max_bytes=100_000)
    assert err.value.code == "PROJECT_TOO_LARGE"


def test_package_needs_manifest_and_lock(project: Path) -> None:
    (project / "requirements.lock").unlink()
    with pytest.raises(ConfigurationError, match="requirements.lock"):
        package_project(project)


def test_prepare_project_validates_then_packages(project: Path) -> None:
    manifest, data = prepare_project(project)
    assert manifest.project.name == "runner-fixture" and names(data)
    (project / "requirements.lock").unlink()
    with pytest.raises(ConfigurationError) as err:
        prepare_project(project, dry_import=False)
    assert err.value.code == "INVALID_PROJECT"


def test_unpack_zip_and_zip_slip(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("a/b.txt", "hello")
        zf.writestr("top.txt", "x")
    written = unpack_zip(buf.getvalue(), tmp_path / "out")
    assert (tmp_path / "out" / "a" / "b.txt").read_text() == "hello" and len(written) == 2

    evil = io.BytesIO()
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(ConfigurationError) as err:
        unpack_zip(evil.getvalue(), tmp_path / "safe")
    assert err.value.code == "UNSAFE_ARCHIVE"
    assert not (tmp_path / "escape.txt").exists()
