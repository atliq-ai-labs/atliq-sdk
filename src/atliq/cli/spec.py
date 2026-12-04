"""``atliq spec validate``: validate an agent or pipeline spec offline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
import yaml

from atliq.cli._common import CliError, console, fail, guarded

__all__ = ["spec_app"]

spec_app = typer.Typer(help="Work with spec documents.", no_args_is_help=True, add_completion=False)


def _load(path: Path) -> dict[str, Any]:
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))  # YAML reads JSON too
    except OSError as exc:
        raise CliError(f"cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise CliError(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(doc, dict):
        raise CliError(f"{path} must contain a mapping at the top level")
    return doc


@spec_app.command("validate")
@guarded
def spec_validate(file: Path = typer.Argument(..., exists=True, dir_okay=False, help="An agent or pipeline spec (YAML or JSON).")) -> None:
    """Validate a spec against the shipped schemas. Exit code 1 when it is invalid."""
    doc = _load(file)
    kind = doc.get("kind")
    if kind == "Agent":
        from atliq.agents.spec import validate_spec

        report = validate_spec(doc)
    elif kind == "Pipeline":
        try:
            from atliq.rag.spec import validate_pipeline_spec
        except ImportError as exc:
            raise CliError(f"pipeline specs cannot be validated in this installation: {exc}") from exc
        report = validate_pipeline_spec(doc)
    else:
        fail(f"{file}: 'kind' must be 'Agent' or 'Pipeline', not {kind!r}", 2)
    for issue in report.warnings:
        console.print(f"warning: {issue.path}: {issue.message}", markup=False, style="yellow")
    for issue in report.errors:
        console.print(f"error: {issue.path}: {issue.message}", markup=False, style="red")
    if report.errors:
        fail(f"{file} is invalid: {len(report.errors)} error(s), {len(report.warnings)} warning(s)")
    console.print(f"{file} is valid ({kind}, {len(report.warnings)} warning(s)).", markup=False)
