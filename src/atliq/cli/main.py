"""The ``atliq`` command. ``main`` is the console script; ``app`` is the Typer application."""

from __future__ import annotations

import typer

from atliq.cli.connectors import connectors_app
from atliq.cli.deploy import deploy_command, logs_command
from atliq.cli.eval import eval_command
from atliq.cli.export import export_app
from atliq.cli.init import init_app
from atliq.cli.login import login
from atliq.cli.run import run_command
from atliq.cli.spec import spec_app
from atliq.version import __version__

__all__ = ["app", "main"]

app = typer.Typer(
    name="atliq",
    help="Atliq SDK: build, test, deploy and export agents and RAG pipelines.",
    no_args_is_help=True,
    add_completion=False,
)

app.command("login")(login)
app.add_typer(init_app, name="init")
app.command("run")(run_command)
app.command("eval")(eval_command)
app.add_typer(spec_app, name="spec")
app.add_typer(export_app, name="export")
app.command("deploy")(deploy_command)
app.command("logs")(logs_command)
app.add_typer(connectors_app, name="connectors")


@app.command("version")
def version() -> None:
    """Print the SDK version."""
    typer.echo(__version__)


def main() -> None:
    app()


if __name__ == "__main__":  # pragma: no cover
    main()
