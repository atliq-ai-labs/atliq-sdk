"""The runner: the process the platform starts inside a project's environment.

``python -m atliq.runner --manifest atliq.toml`` speaks the protocol of :mod:`atliq.runner.protocol`. This is
process isolation for the platform's convenience, not a security boundary.
"""

from atliq.runner.protocol import (
    PROTOCOL_VERSION,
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

__all__ = [
    "PROTOCOL_VERSION",
    "CancelMessage",
    "CheckpointMessage",
    "ErrorMessage",
    "EventMessage",
    "FinishedMessage",
    "LogMessage",
    "PausedMessage",
    "ProtocolError",
    "ReadyMessage",
    "RunMessage",
    "decode",
    "encode",
]
