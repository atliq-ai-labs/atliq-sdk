"""``FileCheckpointer``: one JSON file per run."""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
import threading
from pathlib import Path

from atliq.agents.state import RunState

__all__ = ["FileCheckpointer"]

_SAFE = re.compile(r"^[A-Za-z0-9_.-]{1,200}$")


class FileCheckpointer:
    """Stores ``<dir>/<run_id>.json``. Writes are atomic (temporary file, then rename)."""

    def __init__(self, directory: str | os.PathLike[str]) -> None:
        self.dir = Path(directory)
        # os.replace onto a file that another replace is touching fails on Windows: serialise writes
        self._write_lock = threading.Lock()

    def _path(self, run_id: str) -> Path:
        if not _SAFE.match(run_id) or run_id in (".", ".."):
            raise ValueError(f"run id {run_id!r} cannot be used as a file name")
        return self.dir / f"{run_id}.json"

    def _save_sync(self, state: RunState) -> None:
        target = self._path(state.run_id)
        with self._write_lock:
            self._write(state, target)

    def _write(self, state: RunState, target: Path) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=f".{state.run_id}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(state.to_json())
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

    def _load_sync(self, run_id: str) -> RunState | None:
        path = self._path(run_id)
        try:
            return RunState.from_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    async def save(self, state: RunState) -> None:
        await asyncio.to_thread(self._save_sync, state)

    async def load(self, run_id: str) -> RunState | None:
        return await asyncio.to_thread(self._load_sync, run_id)
