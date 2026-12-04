"""Idempotency keys."""

from __future__ import annotations

import hashlib

__all__ = ["derive_idempotency_key", "derive_run_id"]


def derive_idempotency_key(run_id: str, step_id: str, call_id: str) -> str:
    """``sha256(run_id + ":" + step_id + ":" + call_id)`` as hex.

    The key is stable across retries, across ``resume`` and across a crash and restart, because it
    depends only on identifiers stored in the run state.
    """
    return hashlib.sha256(f"{run_id}:{step_id}:{call_id}".encode()).hexdigest()


def derive_run_id(agent_name: str, idempotency_key: str) -> str:
    """The run id used for a run started with a run-level ``idempotency_key``."""
    digest = hashlib.sha256(f"{agent_name}:{idempotency_key}".encode()).hexdigest()
    return f"run_{digest[:24]}"
