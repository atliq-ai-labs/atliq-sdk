"""``atliq login`` and the credential store (``~/.atliq/config.toml``, mode 600)."""

from __future__ import annotations

import json
import os
import sys
from enum import Enum
from pathlib import Path

import typer

from atliq.cli._common import CliError, console, guarded

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib  # type: ignore[import-not-found,unused-ignore]

__all__ = [
    "Service",
    "atliq_home",
    "config_path",
    "load_config",
    "login",
    "resolve_credentials",
    "save_credentials",
]


class Service(str, Enum):
    agents = "agents"
    rag = "rag"


#: Environment variables that override the stored credentials (handy in CI).
ENV_VARS = {"agents": ("ATLIQ_AB_URL", "ATLIQ_AB_KEY"), "rag": ("ATLIQ_RAG_URL", "ATLIQ_RAG_KEY")}


def atliq_home() -> Path:
    """``$ATLIQ_HOME`` or ``~/.atliq``."""
    override = os.environ.get("ATLIQ_HOME")
    return Path(override) if override else Path.home() / ".atliq"


def config_path() -> Path:
    return atliq_home() / "config.toml"


def load_config() -> dict[str, dict[str, str]]:
    path = config_path()
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as exc:
        raise CliError(f"{path} is not valid TOML: {exc}") from exc
    return {k: {kk: str(vv) for kk, vv in v.items()} for k, v in raw.items() if isinstance(v, dict)}


def _dumps(config: dict[str, dict[str, str]]) -> str:
    # json.dumps gives valid TOML basic strings (escapes included)
    lines = ["# Written by `atliq login`. Keep this file private.\n"]
    for section in sorted(config):
        lines.append(f"[{section}]")
        for key in sorted(config[section]):
            lines.append(f"{key} = {json.dumps(config[section][key])}")
        lines.append("")
    return "\n".join(lines)


def save_credentials(service: str, base_url: str, api_key: str) -> Path:
    """Store the credentials of one service, keeping the other service's. The file is created with mode 600
    on POSIX (the key is never readable by other users, not even briefly)."""
    config = load_config()
    config[service] = {"base_url": base_url.rstrip("/"), "api_key": api_key}
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _dumps(config)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    if os.name != "nt":
        os.chmod(path, 0o600)
    return path


def resolve_credentials(service: str) -> tuple[str, str]:
    """``(base_url, api_key)`` for ``service``: environment variables first, then the stored config."""
    url_var, key_var = ENV_VARS[service]
    section = load_config().get(service, {})
    base_url = os.environ.get(url_var) or section.get("base_url")
    api_key = os.environ.get(key_var) or section.get("api_key")
    if not base_url or not api_key:
        raise CliError(
            f"no credentials for the '{service}' service: run `atliq login --service {service} --base-url URL --api-key KEY` "
            f"or set {url_var} and {key_var}"
        )
    return base_url, api_key


@guarded
def login(
    base_url: str = typer.Option(..., "--base-url", prompt=True, help="Base URL of the service, e.g. http://localhost:8702"),
    api_key: str = typer.Option(..., "--api-key", prompt=True, hide_input=True, help="API key"),
    service: Service = typer.Option(Service.agents, "--service", help="Which service the credentials are for."),
) -> None:
    """Store credentials in ~/.atliq/config.toml (mode 600)."""
    path = save_credentials(service.value, base_url, api_key)
    console.print(f"Saved '{service.value}' credentials for {base_url.rstrip('/')} to {path}", markup=False)
