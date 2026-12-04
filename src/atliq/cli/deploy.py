"""``atliq deploy`` and ``atliq logs``: upload a code project to AgentBuilder and read its logs."""

from __future__ import annotations

import asyncio
from pathlib import Path

import typer

from atliq.cli._common import agents_client, console, fail, guarded, run_async
from atliq.errors import JobFailed, RunTimeout

__all__ = ["deploy_command", "logs_command"]


@guarded
def deploy_command(
    directory: Path = typer.Argument(..., exists=True, file_okay=True, help="Project directory (or a .zip)."),
    name: str | None = typer.Option(None, "--name", help="Project name (default: project.name from atliq.toml)."),
    wait: bool = typer.Option(False, "--wait", help="Wait until the build is ready."),
    skip_import_check: bool = typer.Option(False, "--skip-import-check", help="Do not dry-import the entrypoint first."),
    timeout: float = typer.Option(600.0, "--timeout", help="Seconds to wait with --wait."),
) -> None:
    """Validate, package and upload a code project (atliq.toml, requirements.lock, src/).

    The platform builds an environment from the lock file and registers the agent under the project name.
    """
    client = agents_client()

    async def go() -> None:
        try:
            deployment = await client.projects.deploy(directory, name=name, validate=not skip_import_check)
            console.print(
                f"Uploaded project '{deployment.name or deployment.id}' (id {deployment.id}, version {deployment.version}): {deployment.status}",
                markup=False,
            )
            if wait:
                try:
                    done = await deployment.wait(timeout=timeout)
                except JobFailed as exc:
                    fail(f"build failed: {exc}")
                except RunTimeout as exc:
                    fail(str(exc))
                console.print(f"Version {done.version} is {done.status}.", markup=False)
        finally:
            await client.aclose()

    run_async(go())


@guarded
def logs_command(
    project: str = typer.Argument(..., help="Project id."),
    version: int | None = typer.Option(None, "--version", help="Version (default: the live one, else the newest)."),
    follow: bool = typer.Option(False, "--follow", "-f", help="Keep reading until the build finishes."),
    interval: float = typer.Option(2.0, "--interval", hidden=True, help="Seconds between polls with --follow."),
) -> None:
    """Print a deployed project's build log."""
    client = agents_client()

    async def go() -> None:
        printed = 0  # the platform returns the whole log of the version each time: print only what is new
        try:
            while True:
                chunk = await client.projects.logs(project, version=version)
                for line in chunk.lines[printed:]:
                    typer.echo(line)
                printed = max(printed, len(chunk.lines))
                if not follow or chunk.status not in ("queued", "building"):
                    return
                await asyncio.sleep(interval)
        finally:
            await client.aclose()

    run_async(go())
