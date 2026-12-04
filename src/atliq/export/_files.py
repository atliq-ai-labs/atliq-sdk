"""``ProjectFiles``: an in-memory project tree with deterministic zip output."""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path, PurePosixPath

__all__ = ["ProjectFiles"]

_FIXED_TIME = (1980, 1, 1, 0, 0, 0)
_EXECUTABLE_SUFFIXES = (".sh",)


def _clean(path: str) -> str:
    posix = PurePosixPath(path.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts or not posix.parts or str(posix) == ".":
        raise ValueError(f"invalid project path {path!r}: use a relative path inside the project")
    return str(posix)


class ProjectFiles(dict[str, bytes]):
    """``{relative posix path: bytes}``. Text is stored as UTF-8 with ``\\n`` line endings.

    ``to_zip_bytes`` is deterministic: entries are sorted, timestamps and permissions are fixed, so the same
    files always give the same bytes.
    """

    def add(self, path: str, content: str | bytes) -> None:
        if isinstance(content, str):
            content = content.replace("\r\n", "\n").encode("utf-8")
        self[_clean(path)] = content

    def text(self, path: str) -> str:
        return self[path].decode("utf-8")

    def paths(self) -> list[str]:
        return sorted(self)

    def to_zip_bytes(self) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for name in sorted(self):
                info = zipfile.ZipInfo(name, date_time=_FIXED_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3  # unix, whatever the host OS is
                mode = 0o755 if name.endswith(_EXECUTABLE_SUFFIXES) else 0o644
                info.external_attr = (0o100000 | mode) << 16
                zf.writestr(info, self[name], compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        return buf.getvalue()

    def write_to(self, directory: str | os.PathLike[str]) -> list[Path]:
        """Write the tree under ``directory`` (created if needed); returns the written paths, sorted."""
        root = Path(directory).resolve()
        written: list[Path] = []
        for name in sorted(self):
            target = (root / name).resolve()
            if root not in target.parents:
                raise ValueError(f"refusing to write {name!r} outside {root}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(self[name])
            if name.endswith(_EXECUTABLE_SUFFIXES):
                target.chmod(0o755)
            written.append(target)
        return written

    @classmethod
    def from_zip_bytes(cls, data: bytes) -> ProjectFiles:
        files = cls()
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for info in zf.infolist():
                if not info.is_dir():
                    files.add(info.filename, zf.read(info))
        return files

    @classmethod
    def from_directory(cls, directory: str | os.PathLike[str]) -> ProjectFiles:
        root = Path(directory)
        files = cls()
        for file in sorted(root.rglob("*")):
            if file.is_file():
                files.add(file.relative_to(root).as_posix(), file.read_bytes())
        return files
