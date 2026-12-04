"""``atliq connectors list|info``: the installed connectors (built-in and from packages)."""

from __future__ import annotations

import json

import typer
from rich.table import Table

from atliq.cli._common import console, guarded

__all__ = ["connectors_app"]

connectors_app = typer.Typer(help="Inspect installed connectors.", no_args_is_help=True, add_completion=False)


@connectors_app.command("list")
@guarded
def connectors_list(kind: str | None = typer.Option(None, "--kind", help="Only this kind (retriever, toolkit, ...).")) -> None:
    """List installed connectors."""
    from atliq.connectors import registry

    infos = registry.list(kind=kind)
    table = Table(title=f"{len(infos)} connector(s)")
    for col in ("kind", "name", "version", "package", "summary"):
        table.add_column(col)
    for info in infos:
        summary = info.summary if info.available else f"(unavailable: {info.error})"
        table.add_row(info.kind, info.name, info.version, info.package, summary)
    console.print(table)


@connectors_app.command("info")
@guarded
def connectors_info(
    name: str = typer.Argument(..., help="Connector name."),
    kind: str | None = typer.Option(None, "--kind", help="Needed when the name exists for several kinds."),
) -> None:
    """Show one connector's identity, capabilities and configuration schema."""
    from atliq.connectors import registry

    info = registry.info(kind, name) if kind else registry.info(name)
    console.print(f"{info.kind}.{info.name} {info.version} ({info.package})", markup=False)
    if info.summary:
        console.print(info.summary, markup=False)
    console.print(f"sdk_compat: {info.sdk_compat}", markup=False)
    console.print(f"capabilities: {json.dumps(info.capabilities, default=str)}", markup=False)
    console.print("config schema:", markup=False)
    typer.echo(json.dumps(info.config_schema, indent=2, default=str))
