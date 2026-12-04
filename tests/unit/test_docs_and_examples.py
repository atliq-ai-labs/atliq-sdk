"""The documentation describes only what exists: code blocks parse, their `atliq` imports resolve, and the
examples run."""

from __future__ import annotations

import ast
import importlib
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
DOC_FILES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
# the generated reference is checked by name elsewhere; fragments in it are signatures, not code
DOC_FILES = [p for p in DOC_FILES if p.name != "reference.md"]
FENCE = re.compile(r"^```python\n(.*?)^```", re.S | re.M)
EXAMPLES = sorted((ROOT / "examples").glob("*.py"))


def python_blocks(path: Path) -> list[tuple[int, str]]:
    text = path.read_text(encoding="utf-8")
    return [(text.count("\n", 0, m.start()) + 2, m.group(1)) for m in FENCE.finditer(text)]


def parse(code: str) -> ast.AST:
    # documentation snippets use top-level `await` for brevity
    return compile(code, "<doc>", "exec", flags=ast.PyCF_ONLY_AST | ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)  # type: ignore[return-value]


CASES = [(p, line, code) for p in DOC_FILES for line, code in python_blocks(p)]


@pytest.mark.parametrize(("path", "line", "code"), CASES, ids=[f"{p.name}:{n}" for p, n, _ in CASES])
def test_code_blocks_parse_and_their_atliq_imports_resolve(path: Path, line: int, code: str) -> None:
    tree = parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "atliq":
            module = importlib.import_module(node.module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                assert hasattr(module, alias.name), f"{path.name}:{line}: `from {node.module} import {alias.name}` does not exist"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "atliq":
                    importlib.import_module(alias.name)


def test_there_are_code_blocks_to_check() -> None:
    assert len(CASES) > 25


@pytest.mark.parametrize("example", EXAMPLES, ids=[p.name for p in EXAMPLES])
def test_examples_run_offline(example: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("ATLIQ_MODEL_BASE_URL", "ATLIQ_MODEL_API_KEY")}
    proc = subprocess.run(
        [sys.executable, str(example)], capture_output=True, text=True, timeout=120, cwd=ROOT, env={**env, "PYTHONIOENCODING": "utf-8"}
    )
    assert proc.returncode == 0, proc.stdout[-1500:] + proc.stderr[-1500:]
    assert proc.stdout.strip(), "an example should print something"


def test_every_public_name_in_the_reference_exists() -> None:
    text = (ROOT / "docs" / "reference.md").read_text(encoding="utf-8")
    assert "## Agents (`atliq.agents`)" in text and "`Agent(" in text
    assert "Not available here" not in text, "every package in the reference must import"
