"""Shared helpers for the CLI commands."""

from __future__ import annotations

import asyncio
import functools
import importlib
import json
from collections.abc import Awaitable, Callable
from typing import Any, NoReturn, TypeVar

import typer
from rich.console import Console

from atliq.errors import AtliqError

__all__ = [
    "CliError",
    "agents_client",
    "console",
    "err_console",
    "fail",
    "guarded",
    "load_json_option",
    "rag_client",
    "run_async",
]

T = TypeVar("T")

console = Console(highlight=False, soft_wrap=True)
err_console = Console(stderr=True, highlight=False, soft_wrap=True)


class CliError(Exception):
    """A problem to report to the user (no traceback). ``exit_code`` becomes the process exit code."""

    def __init__(self, message: str, exit_code: int = 1) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def fail(message: str, code: int = 1) -> NoReturn:
    err_console.print(f"error: {message}", markup=False, style="red")
    raise typer.Exit(code)


def guarded(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Turn ``CliError`` and the SDK's exceptions into a one-line error and a non-zero exit code."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except typer.Exit:
            raise
        except CliError as exc:
            fail(str(exc), exc.exit_code)
        except AtliqError as exc:
            fail(f"{type(exc).__name__}: {exc}")
        except KeyboardInterrupt:
            err_console.print("interrupted", markup=False)
            raise typer.Exit(130) from None

    return wrapper


def run_async(coro: Awaitable[T]) -> T:
    return asyncio.run(coro)  # type: ignore[arg-type]


def load_json_option(text: str, what: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CliError(f"{what} is not valid JSON: {exc}", 2) from exc


def agents_client() -> Any:
    from atliq.agents.client import Client
    from atliq.cli.login import resolve_credentials

    base_url, api_key = resolve_credentials("agents")
    return Client(base_url, api_key)


def rag_client() -> Any:
    from atliq.cli.login import resolve_credentials

    base_url, api_key = resolve_credentials("rag")
    try:
        module = importlib.import_module("atliq.rag.client")
    except ImportError as exc:
        raise CliError(f"the RAG client is not available in this installation: {exc}") from exc
    return module.Client(base_url=base_url, api_key=api_key)

