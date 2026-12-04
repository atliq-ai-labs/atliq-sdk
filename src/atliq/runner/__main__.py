"""``python -m atliq.runner --manifest atliq.toml [--memory-mb N] [--cpu-seconds N] [--max-open-files N]``.

The process the platform starts inside a project's environment. It loads the project's entrypoint, handles ONE
request (a ``run`` message; with ``state`` and ``decisions`` it resumes a paused run) and exits. stdout carries
protocol messages only: anything the project prints becomes a ``log`` message.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import io
import os
import sys
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from atliq.agents.approvals.request import ApprovalDecision
from atliq.agents.context import Principal
from atliq.agents.events import Event
from atliq.agents.projects import Manifest, load_manifest
from atliq.agents.state import RunState
from atliq.errors import AtliqError, ConfigurationError
from atliq.runner.protocol import (
    CancelMessage,
    CheckpointMessage,
    ErrorMessage,
    EventMessage,
    FinishedMessage,
    LogMessage,
    PausedMessage,
    ProtocolError,
    ReadyMessage,
    RunMessage,
    decode,
    encode,
)
from atliq.version import __version__

__all__ = [
    "Channel",
    "EmittingCheckpointer",
    "LimitReport",
    "apply_limits",
    "execute",
    "load_entrypoint",
    "main",
    "scrub_environment",
]

#: Variables kept when the environment is scrubbed, besides those the manifest names and ``ATLIQ_*``
#: (the variables the platform adds). They are what the interpreter and its libraries need to run.
SYSTEM_ENV = frozenset(
    {
        "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME",
        "USERPROFILE", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "PYTHONHASHSEED", "PYTHONUTF8", "PYTHONIOENCODING",
        # the egress proxy the platform configures for the run (it enforces the manifest's egress allowlist)
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "no_proxy", "all_proxy",
    }
)
PLATFORM_PREFIX = "ATLIQ_"


def _norm(name: str) -> str:
    return name.upper() if os.name == "nt" else name


def scrub_environment(
    allowed: Iterable[str], environ: dict[str, str] | Any | None = None, *, platform_prefix: str = PLATFORM_PREFIX
) -> list[str]:
    """Remove every variable that is not a system variable, named in ``allowed`` or prefixed
    ``ATLIQ_`` (added by the platform). Returns the removed names (never the values)."""
    env = os.environ if environ is None else environ
    keep = {_norm(n) for n in SYSTEM_ENV} | {_norm(n) for n in allowed}
    removed: list[str] = []
    for name in list(env.keys()):
        if _norm(name) in keep or name.startswith(platform_prefix):
            continue
        del env[name]
        removed.append(name)
    return sorted(removed)


@dataclass
class LimitReport:
    applied: dict[str, int] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


def apply_limits(
    memory_mb: int | None = None,
    cpu_seconds: int | None = None,
    max_open_files: int | None = None,
    *,
    resource_module: Any | None = None,
) -> LimitReport:
    """Apply resource limits with ``resource.setrlimit`` where the OS supports it. On platforms without the
    ``resource`` module (Windows) every requested limit is reported as skipped."""
    report = LimitReport()
    requested = {"memory_mb": memory_mb, "cpu_seconds": cpu_seconds, "max_open_files": max_open_files}
    res: Any = resource_module
    if res is None:
        try:
            import resource as posix_resource  # POSIX only
        except ImportError:
            report.skipped = [f"{k} (resource limits are not available on this platform)" for k, v in requested.items() if v]
            return report
        res = posix_resource
    plan: list[tuple[str, str, int | None, int]] = [
        ("memory_mb", "RLIMIT_AS", memory_mb, 1024 * 1024),
        ("cpu_seconds", "RLIMIT_CPU", cpu_seconds, 1),
        ("max_open_files", "RLIMIT_NOFILE", max_open_files, 1),
    ]
    for label, const, value, factor in plan:
        if not value:
            continue
        if not hasattr(res, const):
            report.skipped.append(f"{label} ({const} not available)")
            continue
        which = getattr(res, const)
        try:
            _, hard = res.getrlimit(which)
            limit = int(value) * factor
            if hard != res.RLIM_INFINITY and hard >= 0:
                limit = min(limit, hard)
            res.setrlimit(which, (limit, limit))
        except (ValueError, OSError) as exc:
            report.skipped.append(f"{label} ({exc})")
            continue
        report.applied[label] = limit
    return report


# --------------------------------------------------------------------------- output channel


class Channel:
    """Thread-safe writer of protocol lines."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._lock = threading.Lock()

    def send(self, message: Any) -> None:
        line = encode(message)
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()

    def log(self, message: str, level: str = "info") -> None:
        self.send(LogMessage(level=level, message=message))  # type: ignore[arg-type,unused-ignore]


class _LogWriter(io.TextIOBase):
    """Replaces ``sys.stdout``: complete lines become ``log`` messages."""

    def __init__(self, channel: Channel) -> None:
        self._channel = channel
        self._buffer = ""

    def writable(self) -> bool:
        return True

    def write(self, s: str) -> int:
        self._buffer += s
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self._channel.log(line)
        return len(s)

    def flush(self) -> None:
        if self._buffer.strip():
            self._channel.log(self._buffer)
        self._buffer = ""


class EmittingCheckpointer:
    """Replaces the entrypoint's checkpointer: every save becomes a ``checkpoint`` message (the platform
    stores the state). ``load`` only knows the state saved by this process."""

    def __init__(self, channel: Channel) -> None:
        self._channel = channel
        self._last: RunState | None = None

    async def save(self, state: RunState) -> None:
        self._last = state
        self._channel.send(CheckpointMessage(state=state.model_dump(mode="json")))

    async def load(self, run_id: str) -> RunState | None:
        if self._last is not None and self._last.run_id == run_id:
            return self._last
        return None


# --------------------------------------------------------------------------- entrypoint and execution


def load_entrypoint(manifest: Manifest, root: Path) -> Any:
    """Import ``module:attribute`` with the project's ``src`` (and root) on ``sys.path``."""
    for p in (root / "src", root):
        sp = str(p)
        if p.is_dir() and sp not in sys.path:
            sys.path.insert(0, sp)
    obj: Any = importlib.import_module(manifest.module)
    for part in manifest.attribute.split("."):
        obj = getattr(obj, part)
    if not callable(getattr(obj, "run", None)):
        raise ConfigurationError(
            f"entrypoint {manifest.project.entrypoint} has no run() method: expected an Agent, Workflow or AgentLike",
            "INVALID_ENTRYPOINT",
        )
    return obj


def _result_payload(result: Any) -> dict[str, Any]:
    full = result.to_dict()
    return {k: full.get(k) for k in ("status", "output", "usage", "cost", "guardrails")}


async def execute(obj: Any, request: RunMessage, channel: Channel) -> None:
    """Run (or resume) the entrypoint for ``request`` and send ``paused`` or ``finished``."""
    obj.checkpointer = EmittingCheckpointer(channel)

    async def handler(event: Event) -> None:
        channel.send(EventMessage(event=event.model_dump(mode="json")))

    if request.state is not None or request.decisions:
        if request.state is None:
            raise ConfigurationError("a run message with decisions needs the run state", "STATE_REQUIRED")
        state = RunState.model_validate(request.state)
        decisions = [ApprovalDecision.model_validate(d) for d in request.decisions or []]
        result = await obj.resume(state, decisions, stream=handler)
    else:
        kwargs: dict[str, Any] = {"run_id": request.run_id, "metadata": request.metadata, "stream": handler}
        if request.principal is not None:
            p = request.principal
            kwargs["principal"] = Principal(p["id"], roles=p.get("roles", ()), claims=p.get("claims", {}))
        if request.session_id is not None:
            kwargs["session"] = request.session_id
        result = await obj.run(request.input, **kwargs)
    if result.status == "awaiting_approval":
        channel.send(
            PausedMessage(
                state=result.state.model_dump(mode="json"),
                approvals=[a.model_dump(mode="json") for a in result.approvals],
            )
        )
    else:
        channel.send(FinishedMessage(result=_result_payload(result)))


def _error_message(exc: BaseException) -> ErrorMessage:
    code = getattr(exc, "code", None) if isinstance(exc, AtliqError) else None
    return ErrorMessage(
        code=str(code or type(exc).__name__),
        message=str(exc) or type(exc).__name__,
        retryable=bool(getattr(exc, "retryable", False)),
    )


async def _supervise(obj: Any, request: RunMessage, channel: Channel, timeout_s: float, cancel: asyncio.Event) -> int:
    task = asyncio.ensure_future(execute(obj, request, channel))
    waiter = asyncio.ensure_future(cancel.wait())
    try:
        await asyncio.wait({task, waiter}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        if task.done():
            task.result()
            return 0
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        if cancel.is_set():
            channel.send(ErrorMessage(code="CANCELLED", message="the run was cancelled by the platform", retryable=False))
        else:
            channel.send(ErrorMessage(code="RUN_TIMEOUT", message=f"the run took longer than {timeout_s:g}s", retryable=False))
        return 1
    except Exception as exc:
        channel.send(_error_message(exc))
        return 1
    finally:
        waiter.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await waiter


def _watch_stdin(stdin: Any, loop: asyncio.AbstractEventLoop, cancel: asyncio.Event) -> None:
    """After the ``run`` message, the only thing the platform may still send is ``cancel``."""
    while True:
        line = stdin.readline()
        if not line:
            return
        try:
            message = decode(line)
        except ProtocolError:
            continue
        if isinstance(message, CancelMessage):
            loop.call_soon_threadsafe(cancel.set)
            return


def main(
    argv: Sequence[str] | None = None, *, stdin: Any | None = None, stdout: TextIO | None = None
) -> int:
    parser = argparse.ArgumentParser(prog="python -m atliq.runner", description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--manifest", default="atliq.toml", help="path to atliq.toml")
    parser.add_argument("--memory-mb", type=int, default=None)
    parser.add_argument("--cpu-seconds", type=int, default=None)
    parser.add_argument("--max-open-files", type=int, default=None)
    args = parser.parse_args(argv)

    real_stdout = stdout is None
    if stdout is None:
        out_fd = os.dup(1)
        os.dup2(2, 1)  # C-level writes to fd 1 can no longer corrupt the protocol
        stdout = os.fdopen(out_fd, "w", encoding="utf-8", newline="\n")
    channel = Channel(stdout)
    if stdin is None:
        stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", newline="\n")
    saved_stdout = sys.stdout
    if real_stdout:
        sys.stdout = _LogWriter(channel)  # type: ignore[assignment,unused-ignore]
    try:
        return _run(args, channel, stdin)
    finally:
        sys.stdout = saved_stdout


def _run(args: argparse.Namespace, channel: Channel, stdin: Any) -> int:
    try:
        manifest = load_manifest(args.manifest)
    except ConfigurationError as exc:
        channel.send(ErrorMessage(code=exc.code, message=str(exc), retryable=False))
        return 2
    root = Path(args.manifest).resolve().parent

    removed = scrub_environment(manifest.runtime.env)
    channel.log(f"environment scrubbed: {len(removed)} variable(s) removed")
    limits = apply_limits(args.memory_mb, args.cpu_seconds, args.max_open_files)
    for label, value in limits.applied.items():
        channel.log(f"limit applied: {label}={value}")
    for note in limits.skipped:
        channel.log(f"limit not applied: {note}", "warning")

    try:
        obj = load_entrypoint(manifest, root)
    except Exception as exc:
        channel.send(
            ErrorMessage(
                code=getattr(exc, "code", "ENTRYPOINT_FAILED") if isinstance(exc, ConfigurationError) else "ENTRYPOINT_FAILED",
                message=f"cannot load {manifest.project.entrypoint}: {type(exc).__name__}: {exc}",
                retryable=False,
            )
        )
        return 1
    channel.send(ReadyMessage(agent=str(getattr(obj, "name", manifest.project.name)), sdk_version=__version__))

    line = stdin.readline()
    if not line:
        channel.send(ErrorMessage(code="NO_REQUEST", message="stdin closed before a run message", retryable=False))
        return 2
    try:
        request = decode(line)
        if not isinstance(request, RunMessage):
            raise ProtocolError(f"expected a 'run' message, got '{request.type}'")
    except ProtocolError as exc:
        channel.send(ErrorMessage(code="PROTOCOL_ERROR", message=str(exc), retryable=False))
        return 2

    async def go() -> int:
        cancel = asyncio.Event()
        loop = asyncio.get_running_loop()
        threading.Thread(target=_watch_stdin, args=(stdin, loop, cancel), daemon=True).start()
        return await _supervise(obj, request, channel, float(manifest.runtime.timeout_s), cancel)

    return asyncio.run(go())



if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    # a daemon thread may still be blocked reading stdin: leave without waiting for interpreter shutdown
    os._exit(code)
