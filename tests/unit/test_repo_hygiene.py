"""The repository documents the SDK and nothing else: it never refers to training programmes or to the planning
documents the SDK was specified in."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parents[2]
# built from fragments so that this file does not trip its own check
FORBIDDEN = re.compile(
    "|".join(
        [
            "co" + "hort", "learn" + "er", "instruct" + "or", "boot" + "camp", r"\b" + "cour" + "ses?" + r"\b",
            # the product owners' internal planning vocabulary never ships in the repository
            "gap" + r"[- ]" + "regis" + "ter", r"\b" + "GAP" + r"-\d", r"\b" + "B" + "YT" + r"\b",
        ]
    ),
    re.I,
)
# the abbreviation of the planning documents: case-sensitive, and also caught inside file or constant names
SPEC_DOCS = re.compile(r"(?<![A-Za-z])" + "PR" + "Ds?" + r"(?![A-Za-z])")
TEXT_SUFFIXES = {".py", ".md", ".toml", ".yaml", ".yml", ".json", ".jsonl", ".j2", ".txt", ".cfg", ".lock", ".example"}


def test_no_references_to_training_programmes() -> None:
    offenders: list[str] = []
    for base in ("src", "tests", "docs", "examples", "scripts"):
        for path in (ROOT / base).rglob("*"):
            if path.is_file() and (path.suffix in TEXT_SUFFIXES or path.name in {"Makefile", "Dockerfile"}) and "__pycache__" not in path.parts:
                for n, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if FORBIDDEN.search(line) or SPEC_DOCS.search(line):
                        offenders.append(f"{path.relative_to(ROOT)}:{n}: {line.strip()[:80]}")
    for name in ("README.md", "CHANGELOG.md", "Makefile", "pyproject.toml"):
        for n, line in enumerate((ROOT / name).read_text(encoding="utf-8").splitlines(), 1):
            if FORBIDDEN.search(line) or SPEC_DOCS.search(line):
                offenders.append(f"{name}:{n}: {line.strip()[:80]}")
    assert not offenders, "\n".join(offenders)
