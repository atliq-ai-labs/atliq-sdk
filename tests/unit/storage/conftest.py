"""Storage test configuration."""

from __future__ import annotations

import asyncio
import sys
from typing import Any

import pytest


@pytest.fixture(scope="session")
def event_loop_policy() -> Any:
    """psycopg's async mode needs a selector event loop on Windows. Scoped to this directory: asyncio
    subprocess tests elsewhere need the default Proactor loop."""
    if sys.platform == "win32":
        return asyncio.WindowsSelectorEventLoopPolicy()
    return asyncio.DefaultEventLoopPolicy()
