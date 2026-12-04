"""``atliq run``: run a project's agent locally."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import typer

from atliq.agents.context import Principal
from atliq.agents.projects import load_manifest
from atliq.cli._common import CliError, err_console, guarded, load_json_option, run_async
from atliq.errors import ConfigurationError

__all__ = ["load_target", "run_command"]


def load_target(entrypoint: str, project: Path | None = None) -> tuple[Any, Path]:
    """Import an entrypoint and return ``(object, project_root)``.

    ``entrypoint`` is ``package.module:attribute`` or a project directory (its ``atliq.toml`` names the
    entrypoint). The project's ``src`` directory and root are put on ``sys.path``. The code runs in this
    process: only run projects you trust.
    """
    candidate = Path(entrypoint)
    if candidate.is_dir() or candidate.name == "atliq.toml":
        root = candidate if candidate.is_dir() else candidate.parent
        try:
            spec = load_manifest(root).project.entrypoint
        except ConfigurationError as exc:
            raise CliError(str(exc)) from exc
    else:
        if ":" not in entrypoint:
            raise CliError(f"entrypoint {entrypoint!r} must look like package.module:attribute, or be a project directory", 2)
        spec = entrypoint
        root = project or Path.cwd()
    for directory in (root / "src", root):
        if directory.is_dir() and str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    module_name, _, attr = spec.partition(":")
    try:
        obj: Any = importlib.import_module(module_name)
        for part in attr.split("."):
            obj = getattr(obj, part)
    except (ImportError, AttributeError) as exc:
        raise CliError(f"cannot load {spec}: {type(exc).__name__}: {exc}") from exc
    if not callable(getattr(obj, "run", None)):
        raise CliError(f"{spec} is not an agent: it has no run() method")
    return obj, root


def _parse_input(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text  # plain text is a valid input for a text agent


def _jsonable(result: Any) -> Any:
    if hasattr(result, "to_dict"):
        return result.to_dict()
    run = getattr(result, "run", None)  # a RemoteAgent handle
    target = run if run is not None else result
    if hasattr(target, "model_dump"):
        return target.model_dump(mode="json")
    return {"result": repr(result)}


@guarded
def run_command(
    entrypoint: str = typer.Argument(..., help="package.module:attribute, or a project directory"),
    input_json: str = typer.Option(..., "--input", help="The run input: JSON, or plain text."),
    session: str | None = typer.Option(None, "--session", help="Session id (conversation memory)."),
    principal: str | None = typer.Option(None, "--principal", help='JSON: {"id": "u7", "roles": ["care"], "claims": {}}'),
    project: Path | None = typer.Option(None, "--project", help="Project directory (default: the current one)."),
    raw: bool = typer.Option(False, "--raw", help="Print only the output."),
) -> None:
    """Run a project's agent locally and print the result as JSON.

    Exit code 0 when the run completed, 3 when it paused for approval, 1 when it failed.
    """
    obj, _ = load_target(entrypoint, project)
    kwargs: dict[str, Any] = {}
    if session:
        kwargs["session"] = session
    if principal:
        p = load_json_option(principal, "--principal")
        if not isinstance(p, dict) or "id" not in p:
            raise CliError('--principal must be a JSON object with an "id"', 2)
        kwargs["principal"] = Principal(p["id"], roles=p.get("roles", ()), claims=p.get("claims", {}))
    result = run_async(obj.run(_parse_input(input_json), **kwargs))
    payload = _jsonable(result)
    if raw:
        out = payload.get("output")
        typer.echo(out if isinstance(out, str) else json.dumps(out, default=str))
    else:
        typer.echo(json.dumps(payload, indent=2, default=str))
    status = payload.get("status")
    if status == "awaiting_approval":
        n = len(payload.get("approvals") or [])
        err_console.print(f"paused: {n} approval(s) pending (run {payload.get('run_id')})", markup=False)
        raise typer.Exit(3)
    if status == "failed":
        raise typer.Exit(1)
