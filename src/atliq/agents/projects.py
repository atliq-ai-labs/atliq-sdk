"""Code projects: the ``atliq.toml`` manifest, validation and packaging for deploy.

``atliq deploy`` and ``Client.projects.deploy`` run :func:`prepare_project`: validate the manifest, check that
``requirements.lock`` exists, dry-import the entrypoint (in a subprocess: a project is untrusted code), then
package a deterministic zip of at most 50 MB.
"""

from __future__ import annotations

import io
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from atliq.agents.spec.report import ValidationReport
from atliq.errors import ConfigurationError

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[import-not-found,unused-ignore]

__all__ = [
    "MAX_PROJECT_BYTES",
    "Manifest",
    "ProjectSection",
    "RuntimeSection",
    "SdkSection",
    "load_manifest",
    "package_project",
    "prepare_project",
    "unpack_zip",
    "validate_project",
]

#: Upload limit for a project archive.
MAX_PROJECT_BYTES = 50 * 1024 * 1024

_SLUG = re.compile(r"^[a-z0-9-]{3,48}$")
_ENTRYPOINT = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_][\w.]*$")
_EGRESS = re.compile(r"^[A-Za-z0-9._*-]+:\d{1,5}$")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

#: Directory names that are never packaged, at any depth.
_EXCLUDED_DIRS = {".git", ".venv", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
#: Directories excluded only at the project root.
_EXCLUDED_ROOT_DIRS = {"tests", ".github"}
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


class ProjectSection(BaseModel):
    kind: Literal["agent", "pipeline"]
    name: str
    entrypoint: str
    description: str = ""

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not _SLUG.match(v):
            raise ValueError("must be a slug: 3 to 48 characters of a-z, 0-9 and '-'")
        return v

    @field_validator("entrypoint")
    @classmethod
    def _entrypoint(cls, v: str) -> str:
        if not _ENTRYPOINT.match(v):
            raise ValueError("must look like 'package.module:attribute'")
        return v


class SdkSection(BaseModel):
    version: str = "1.0"


class RuntimeSection(BaseModel):
    python: str = ">=3.10"
    memory_mb: int = Field(default=256, ge=16, le=65536)
    timeout_s: int = Field(default=600, ge=1, le=86400)
    #: ``host:port`` pairs the project may call (advisory unless the platform enforces it).
    egress: list[str] = Field(default_factory=list)
    #: Names of the environment variables the platform injects from its secrets store.
    env: list[str] = Field(default_factory=list)

    @field_validator("egress")
    @classmethod
    def _egress(cls, v: list[str]) -> list[str]:
        for item in v:
            if not _EGRESS.match(item):
                raise ValueError(f"egress entry {item!r} must be host:port")
        return v

    @field_validator("env")
    @classmethod
    def _env(cls, v: list[str]) -> list[str]:
        for item in v:
            if not _ENV_NAME.match(item):
                raise ValueError(f"env entry {item!r} is not a valid variable name")
        return v


class Manifest(BaseModel):
    """The parsed ``atliq.toml``."""

    project: ProjectSection
    sdk: SdkSection = Field(default_factory=SdkSection)
    runtime: RuntimeSection = Field(default_factory=RuntimeSection)

    @property
    def module(self) -> str:
        return self.project.entrypoint.split(":", 1)[0]

    @property
    def attribute(self) -> str:
        return self.project.entrypoint.split(":", 1)[1]


def _manifest_path(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    return p / "atliq.toml" if p.is_dir() else p


def load_manifest(path: str | os.PathLike[str]) -> Manifest:
    """Read and validate ``atliq.toml`` (``path`` is the file or the project directory).

    Raises ``ConfigurationError`` (code ``INVALID_MANIFEST``) with every problem listed.
    """
    mpath = _manifest_path(path)
    try:
        raw = tomllib.loads(mpath.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigurationError(f"manifest not found: {mpath}", "INVALID_MANIFEST") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigurationError(f"{mpath}: not valid TOML: {exc}", "INVALID_MANIFEST") from exc
    try:
        return Manifest.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            ".".join(str(p) for p in e["loc"]) + ": " + e["msg"] for e in exc.errors()
        )
        raise ConfigurationError(f"{mpath}: {problems}", "INVALID_MANIFEST") from exc


# --------------------------------------------------------------------------- validation

_DRY_IMPORT = """
import importlib, sys
src, module, attr = sys.argv[1], sys.argv[2], sys.argv[3]
for p in (src, sys.argv[4]):
    if p not in sys.path:
        sys.path.insert(0, p)
obj = importlib.import_module(module)
for part in attr.split("."):
    obj = getattr(obj, part)
if not callable(getattr(obj, "run", None)):
    sys.stderr.write("entrypoint object has no run() method: expected an Agent, Workflow or AgentLike\\n")
    sys.exit(3)
"""

_KEEP_ENV = {
    "PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE",
    "LANG", "LC_ALL", "PATHEXT",
}


def _project_python(root: Path) -> str:
    for candidate in (root / ".venv" / "Scripts" / "python.exe", root / ".venv" / "bin" / "python"):
        if candidate.exists():
            return str(candidate)
    return sys.executable


def _dry_import(root: Path, manifest: Manifest, timeout_s: float) -> str | None:
    """Import the entrypoint in a subprocess. Returns an error message, or ``None`` on success."""
    src = root / "src"
    env = {k: v for k, v in os.environ.items() if k in _KEEP_ENV or k in manifest.runtime.env}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        proc = subprocess.run(
            [_project_python(root), "-I", "-c", _DRY_IMPORT, str(src), manifest.module, manifest.attribute, str(root)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            cwd=str(root),
        )
    except subprocess.TimeoutExpired:
        return f"importing the entrypoint took longer than {timeout_s:g}s"
    if proc.returncode == 0:
        return None
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-6:]
    return "entrypoint does not import: " + " | ".join(tail)


def validate_project(
    path: str | os.PathLike[str], *, dry_import: bool = True, import_timeout_s: float = 60.0
) -> ValidationReport:
    """Check a project before deploy: manifest, ``requirements.lock``, entrypoint module and a dry import.

    The dry import runs in a subprocess (``python -I``) with only the project's ``src`` on the path and a
    scrubbed environment, so project code never runs in this process.
    """
    report = ValidationReport()
    root = Path(path)
    root = root.parent if root.is_file() else root
    try:
        manifest = load_manifest(root)
    except ConfigurationError as exc:
        report.error("atliq.toml", str(exc), exc.code)
        return report
    if not (root / "requirements.lock").is_file():
        report.error("requirements.lock", "missing: generate it with `uv pip compile --generate-hashes`", "LOCK_MISSING")
    module_file = root / "src" / Path(*manifest.module.split("."))
    if not (module_file.with_suffix(".py").is_file() or (module_file / "__init__.py").is_file()):
        report.error(
            "project.entrypoint", f"module '{manifest.module}' not found under src/", "ENTRYPOINT_NOT_FOUND"
        )
        return report
    if dry_import:
        failure = _dry_import(root, manifest, import_timeout_s)
        if failure:
            report.error("project.entrypoint", failure, "ENTRYPOINT_IMPORT_FAILED")
    return report


# --------------------------------------------------------------------------- packaging


def _included(rel: PurePosixPath) -> bool:
    parts = rel.parts
    if any(p in _EXCLUDED_DIRS for p in parts[:-1]):
        return False
    if len(parts) > 1 and parts[0] in _EXCLUDED_ROOT_DIRS:
        return False
    name = parts[-1]
    if name in _EXCLUDED_DIRS or name == ".env" or name.endswith(".pyc"):
        return False
    return not (len(parts) == 1 and name in _EXCLUDED_ROOT_DIRS)


def package_project(path: str | os.PathLike[str], *, max_bytes: int = MAX_PROJECT_BYTES) -> bytes:
    """A deterministic zip of the project (same files, same bytes) excluding ``.git``, ``.venv``,
    ``__pycache__``, ``*.pyc``, ``.env``, ``tests/`` and ``.github/``. Raises ``ConfigurationError``
    (``PROJECT_TOO_LARGE``) above ``max_bytes`` and when the manifest or lock file is missing."""
    root = Path(path)
    load_manifest(root)
    if not (root / "requirements.lock").is_file():
        raise ConfigurationError("requirements.lock is missing", "LOCK_MISSING")
    files: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = PurePosixPath(Path(dirpath).relative_to(root).as_posix())
        dirnames[:] = sorted(d for d in dirnames if _included(rel_dir / d / "_"))
        for fname in sorted(filenames):
            rel = rel_dir / fname
            if _included(rel):
                files.append((rel.as_posix(), Path(dirpath) / fname))
    files.sort()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for arc, full in files:
            info = zipfile.ZipInfo(arc, date_time=_ZIP_EPOCH)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, full.read_bytes())
    data = buf.getvalue()
    if len(data) > max_bytes:
        raise ConfigurationError(
            f"project archive is {len(data) / 1_048_576:.1f} MB, over the {max_bytes / 1_048_576:.0f} MB limit",
            "PROJECT_TOO_LARGE",
        )
    return data


def prepare_project(
    path: str | os.PathLike[str], *, dry_import: bool = True
) -> tuple[Manifest, bytes]:
    """Validate and package a project directory: ``(manifest, zip_bytes)``. Raises ``ConfigurationError``
    (``INVALID_PROJECT``) listing every validation error."""
    report = validate_project(path, dry_import=dry_import)
    if not report.ok:
        raise ConfigurationError(
            "project is not deployable: " + "; ".join(f"{i.path}: {i.message}" for i in report.errors),
            "INVALID_PROJECT",
        )
    return load_manifest(path), package_project(path)


def unpack_zip(data: bytes, dest: str | os.PathLike[str]) -> list[Path]:
    """Unpack a zip into ``dest``, refusing entries that would escape it (zip slip)."""
    root = Path(dest).resolve()
    root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            if root != target and root not in target.parents:
                raise ConfigurationError(f"unsafe path in archive: {info.filename}", "UNSAFE_ARCHIVE")
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
            written.append(target)
    return written

