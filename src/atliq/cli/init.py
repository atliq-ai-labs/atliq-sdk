"""``atliq init agent|pipeline|connector``: scaffold a project with a working example and tests."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import typer

from atliq.cli._common import CliError, console, guarded

__all__ = ["init_app", "slugify"]

init_app = typer.Typer(help="Scaffold a project.", no_args_is_help=True, add_completion=False)


def slugify(name: str, suffix: str) -> str:
    """A manifest-safe project name (``[a-z0-9-]{3,48}``) from a directory name."""
    slug = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")[:48].strip("-")
    if len(slug) < 3:
        slug = f"{slug}-{suffix}".strip("-")
    return slug


def _check_target(directory: Path, force: bool) -> None:
    if directory.exists() and not directory.is_dir():
        raise CliError(f"{directory} exists and is not a directory")
    if directory.is_dir() and any(directory.iterdir()) and not force:
        raise CliError(f"{directory} is not empty (use --force to write into it)")


def _write(files: Any, directory: Path, what: str) -> None:
    written = files.write_to(directory)
    article = "an" if what[:1] in "aeiou" else "a"
    console.print(f"Created {article} {what} project in {directory} ({len(written)} files).", markup=False)
    console.print(f"Next: cd {directory} && make test", markup=False)


@init_app.command("agent")
@guarded
def init_agent(
    directory: Path = typer.Argument(..., help="Where to create the project."),
    force: bool = typer.Option(False, "--force", help="Write into a non-empty directory."),
) -> None:
    """Scaffold an agent project (spec, tools, tests, Dockerfile, CI)."""
    _check_target(directory, force)
    try:
        from atliq.export import render_agent_project, sample_agent_spec
    except ImportError as exc:
        raise CliError(f"the project exporter is not available in this installation: {exc}") from exc
    files = render_agent_project(sample_agent_spec(), name=slugify(directory.resolve().name, "agent"))
    _write(files, directory, "agent")


@init_app.command("pipeline")
@guarded
def init_pipeline(
    directory: Path = typer.Argument(..., help="Where to create the project."),
    force: bool = typer.Option(False, "--force", help="Write into a non-empty directory."),
) -> None:
    """Scaffold a RAG pipeline project (spec, hooks, serve.py, compose.yml with pgvector, tests)."""
    _check_target(directory, force)
    try:
        from atliq.export import render_pipeline_project, sample_pipeline_spec
    except ImportError as exc:
        raise CliError(f"the project exporter is not available in this installation: {exc}") from exc
    files = render_pipeline_project(sample_pipeline_spec())
    _write(files, directory, "pipeline")


@init_app.command("connector")
@guarded
def init_connector(
    kind: str = typer.Argument(..., help="source, parser, chunker, embedder, index, retriever, reranker, model, toolkit or guardrail"),
    directory: Path = typer.Argument(..., help="Where to create the connector package."),
    force: bool = typer.Option(False, "--force", help="Write into a non-empty directory."),
) -> None:
    """Scaffold a connector package with a working stub, its entry point and the conformance test."""
    _check_target(directory, force)
    try:
        from atliq.connectors.scaffold import scaffold_connector
    except ImportError as exc:
        raise CliError(f"the connector scaffolder is not available in this installation: {exc}") from exc
    written = scaffold_connector(kind, directory)
    console.print(f"Created the {kind} connector package in {directory} ({len(written)} files).", markup=False)
