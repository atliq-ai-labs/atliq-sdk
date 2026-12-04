"""Exception hierarchy of the Atliq SDK.

Every SDK exception derives from :class:`AtliqError`.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "APIError",
    "AgentLocked",
    "ApprovalAlreadyDecided",
    "ApprovalError",
    "ApprovalRejected",
    "ApproverNotAllowed",
    "ConfigurationError",
    "InvalidApprovalEdit",
    "UnknownApproval",
    "AtliqError",
    "AuthError",
    "BudgetExceeded",
    "ConflictError",
    "ConnectionFailed",
    "ConnectorConflict",
    "ConnectorError",
    "ConnectorNotFound",
    "ForbiddenError",
    "GuardrailTripped",
    "Http5xx",
    "Http429",
    "InputValidationError",
    "InvalidModelOutput",
    "InvalidPrincipal",
    "JobFailed",
    "MaxIterationsExceeded",
    "MaxStepsExceeded",
    "ModelError",
    "ModelRetry",
    "NotFoundError",
    "NotSpecCompatible",
    "OutputValidationError",
    "PriceUnknown",
    "RateLimitError",
    "RunFailure",
    "RunTimedOut",
    "RunTimeout",
    "ScriptExhausted",
    "ServerError",
    "Timeout",
    "ToolError",
    "ValidationError",
]


class AtliqError(Exception):
    """Base class of every exception raised by the SDK."""


# --------------------------------------------------------------------------- run failures


class RunFailure(AtliqError):
    """A run failed. ``code`` is a stable machine readable identifier."""

    code: str = "RUN_FAILED"

    def __init__(self, message: str = "", *, code: str | None = None) -> None:
        super().__init__(message or self.code)
        self.message = message or self.code
        if code is not None:
            self.code = code


class MaxIterationsExceeded(RunFailure):
    code = "MAX_ITERATIONS_EXCEEDED"


class MaxStepsExceeded(RunFailure):
    code = "MAX_STEPS_EXCEEDED"


class RunTimedOut(RunFailure):
    """The active-time limit of a run was reached (``RUN_TIMEOUT``)."""

    code = "RUN_TIMEOUT"


class InputValidationError(RunFailure):
    """The input passed to a run does not match the workflow's ``input_type`` or ``input_schema``."""

    code = "INVALID_INPUT"

    def __init__(self, message: str = "", *, errors: Any = None) -> None:
        super().__init__(message)
        self.errors = errors


class InvalidModelOutput(RunFailure):
    code = "INVALID_MODEL_OUTPUT"


class OutputValidationError(RunFailure):
    code = "OUTPUT_VALIDATION_FAILED"

    def __init__(self, message: str = "", *, errors: Any = None) -> None:
        super().__init__(message)
        self.errors = errors


class ModelError(RunFailure):
    """A model call failed. ``status`` is the HTTP status when there was one."""

    code = "MODEL_ERROR"

    def __init__(
        self,
        message: str = "",
        *,
        status: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = retryable
        self.retry_after = retry_after


class ApprovalRejected(RunFailure):
    code = "APPROVAL_REJECTED"

    def __init__(self, message: str = "", *, approval_id: str | None = None, tool: str | None = None) -> None:
        super().__init__(message)
        self.approval_id = approval_id
        self.tool = tool


class GuardrailTripped(RunFailure):
    code = "GUARDRAIL_TRIPPED"

    def __init__(self, guardrail: str, result: Any = None, message: str | None = None) -> None:
        reason = getattr(result, "reason", None)
        super().__init__(message or f"guardrail '{guardrail}' tripped" + (f": {reason}" if reason else ""))
        self.guardrail = guardrail
        self.result = result


class BudgetExceeded(RunFailure):
    code = "BUDGET_EXCEEDED"

    def __init__(self, kind: str, limit: float, used: float, scope: str | None = None) -> None:
        where = f" (scope {scope})" if scope else ""
        super().__init__(f"budget '{kind}' exceeded{where}: used {used} of {limit}")
        self.kind = kind
        self.limit = limit
        self.used = used
        self.scope = scope


# --------------------------------------------------------------------------- tools


class ToolError(AtliqError):
    """Raised by a tool to return a failure to the model."""

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


class ModelRetry(AtliqError):
    """Raised by a tool to ask the model to try again with ``message``."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


# --------------------------------------------------------------------------- configuration and testing


class NotSpecCompatible(AtliqError):
    """The object cannot be expressed as a spec document. ``path`` locates the offending part."""

    def __init__(self, path: str, message: str | None = None) -> None:
        super().__init__(message or f"not spec compatible at {path}")
        self.path = path


class ConfigurationError(AtliqError):
    """The agent, workflow or pipeline is configured inconsistently. ``code`` is machine readable
    (for example ``PRINCIPAL_SIGNER_REQUIRED``)."""

    def __init__(self, message: str, code: str = "INVALID_CONFIGURATION") -> None:
        super().__init__(message)
        self.code = code


class ApprovalError(AtliqError):
    """Base of the errors raised while validating approval decisions. ``code`` maps to the platform's
    HTTP error codes."""

    code = "APPROVAL_ERROR"


class ApproverNotAllowed(ApprovalError):
    """The approver lacks a required role, or separation of duties forbids them (``APPROVER_NOT_ALLOWED``)."""

    code = "APPROVER_NOT_ALLOWED"


class ApprovalAlreadyDecided(ApprovalError):
    code = "ALREADY_DECIDED"


class InvalidApprovalEdit(ApprovalError):
    """An ``edit`` decision changed a path that is not editable, or produced invalid arguments."""

    code = "INVALID_EDIT"


class UnknownApproval(ApprovalError):
    code = "UNKNOWN_APPROVAL"


class AgentLocked(AtliqError):
    """An agent cannot be changed once its first run has started."""


class PriceUnknown(AtliqError):
    """``max_cost`` was configured for a model that has no price in the price table."""


class ScriptExhausted(AtliqError):
    """A ``MockModel`` was called past the end of its script."""


class InvalidPrincipal(AtliqError):
    """A forwarded principal token has a bad signature, expired or has the wrong issuer."""


class ConnectorError(AtliqError):
    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


class ConnectorNotFound(AtliqError):
    pass


class ConnectorConflict(AtliqError):
    pass


# --------------------------------------------------------------------------- retry classifiers / transport


class ConnectionFailed(AtliqError):
    """The request did not complete (also a retry classifier, see ``RetryPolicy.retry_on``)."""


class Timeout(ConnectionFailed):
    """The request timed out. A subclass of :class:`ConnectionFailed`."""


class Http5xx(AtliqError):
    """Retry classifier: any 5xx response."""


class Http429(AtliqError):
    """Retry classifier: a 429 response."""


# --------------------------------------------------------------------------- product API errors


class APIError(AtliqError):
    """Base class for any non-2xx response from a product."""

    def __init__(
        self,
        status: int,
        code: str | None = None,
        message: str = "",
        details: Any = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(f"{status} {code or ''}: {message}".strip())
        self.status = status
        self.code = code
        self.message = message
        self.details = details
        self.request_id = request_id


class ValidationError(APIError):
    """422; ``details`` is the server's list."""


class AuthError(APIError):
    """401 (missing or unknown key)."""


class ForbiddenError(APIError):
    """403; ``code`` is ``FORBIDDEN`` (attribute ``required_role``) or ``APPROVER_NOT_ALLOWED``."""

    def __init__(
        self,
        status: int = 403,
        code: str | None = None,
        message: str = "",
        details: Any = None,
        request_id: str | None = None,
        required_role: str | None = None,
    ) -> None:
        super().__init__(status, code, message, details, request_id)
        self.required_role = required_role


class NotFoundError(APIError):
    """404 (including a pipeline the key is not granted)."""


class ConflictError(APIError):
    """409 (for example ``ALREADY_DECIDED``)."""


class RateLimitError(APIError):
    """429; ``retry_after`` is in seconds or ``None``."""

    def __init__(
        self,
        status: int = 429,
        code: str | None = None,
        message: str = "",
        details: Any = None,
        request_id: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(status, code, message, details, request_id)
        self.retry_after = retry_after


class ServerError(APIError):
    """5xx (including 502 ``LLM_UNAVAILABLE``)."""


class JobFailed(AtliqError):
    """Raised by ``jobs.wait`` when the job ended in failure."""

    def __init__(self, message: str = "", job: Any = None) -> None:
        super().__init__(message or "job failed")
        self.job = job


class RunTimeout(AtliqError):
    """Raised by ``jobs.wait`` / ``runs.wait`` when the timeout elapsed first."""
