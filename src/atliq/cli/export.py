"""``atliq export agent|pipeline``: download a project export from the platform and unpack it."""

from __future__ import annotations

from pathlib import Path

import typer

from atliq.cli._common import agents_client, console, guarded, rag_client, run_async

__all__ = ["export_app"]

export_app = typer.Typer(help="Download a project export from the platform.", no_args_is_help=True, add_completion=False)


@export_app.command("agent")
@guarded
def export_agent(
    agent_id: str = typer.Argument(..., help="The agent to export."),
    out: Path = typer.Option(..., "--out", help="Directory to unpack the project into."),
) -> None:
    """Export an AgentBuilder agent as a complete project repository."""
    client = agents_client()

    async def go() -> int:
        try:
            data = await client.agents.export(agent_id, dest=out)
        finally:
            await client.aclose()
        return len(data)

    size = run_async(go())
    console.print(f"Exported agent '{agent_id}' ({size} bytes) to {out}", markup=False)


@export_app.command("pipeline")
@guarded
def export_pipeline(
    collection: str = typer.Argument(..., help="The collection (pipeline) to export."),
    out: Path = typer.Option(..., "--out", help="Directory to unpack the project into."),
    include_documents: bool = typer.Option(False, "--include-documents", help="Include the original documents under data/."),
) -> None:
    """Export an Enterprise RAG pipeline as a complete project repository."""
    client = rag_client()

    async def go() -> int:
        try:
            data = await client.collections.export(collection, dest=out, include_documents=include_documents)
        finally:
            await client.aclose()
        return len(data) if data is not None else 0

    size = run_async(go())
    console.print(f"Exported pipeline '{collection}' ({size} bytes) to {out}", markup=False)
