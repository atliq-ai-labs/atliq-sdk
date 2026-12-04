"""``atliq eval``: run a JSONL dataset against an agent and write a report."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.table import Table

from atliq.cli._common import console, guarded
from atliq.cli.run import load_target

__all__ = ["eval_command"]


@guarded
def eval_command(
    dataset: Path = typer.Argument(..., exists=True, dir_okay=False, help="JSONL file of cases."),
    target: str = typer.Option(..., "--target", help="package.module:attribute, or a project directory"),
    out: Path | None = typer.Option(None, "--out", help="Write the report as JSON."),
    junit: Path | None = typer.Option(None, "--junit", help="Write the report as JUnit XML."),
    concurrency: int = typer.Option(4, "--concurrency", min=1),
    project: Path | None = typer.Option(None, "--project", help="Project directory (default: the current one)."),
) -> None:
    """Run an evaluation. Exit code 1 when any case fails."""
    from atliq.testing.evals import evaluate_dataset_file

    obj, _ = load_target(target, project)
    report = evaluate_dataset_file(obj, dataset, concurrency=concurrency)

    table = Table(title=f"{report.name}: {report.passed}/{report.total} passed")
    for col in ("case", "result", "latency s", "cost", "notes"):
        table.add_column(col)
    for case in report.cases:
        notes = [f"{r.name}: {r.reason}" for r in case.results if not r.skipped and not r.passed]
        if case.error:
            notes.append(f"error: {case.error}")
        table.add_row(
            case.case_id,
            "pass" if case.passed else "FAIL",
            f"{case.latency_s:.2f}",
            "" if case.cost is None else f"{case.cost:.4f}",
            "; ".join(notes),
            style=None if case.passed else "red",
        )
    console.print(table)
    cost = report.total_cost
    console.print(
        f"pass rate {report.pass_rate:.0%}" + (f", total cost {cost:.4f}" if cost is not None else "")
        + f", latency p50 {report.latency_p50:.2f}s p95 {report.latency_p95:.2f}s",
        markup=False,
    )
    if out is not None:
        out.write_text(report.to_json(), encoding="utf-8")
        console.print(f"report written to {out}", markup=False)
    if junit is not None:
        junit.write_text(report.to_junit(), encoding="utf-8")
    if report.failed:
        raise typer.Exit(1)
