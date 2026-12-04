"""``ValidationReport``: the result of validating a spec document."""

from __future__ import annotations

from pydantic import BaseModel, Field

__all__ = ["Issue", "ValidationReport"]


class Issue(BaseModel):
    """One problem. ``path`` locates it in the document (``spec.workflow.steps[2].next``)."""

    path: str
    message: str
    code: str | None = None


class ValidationReport(BaseModel):
    """Errors make a spec invalid; warnings (unreachable steps, cycles) do not."""

    errors: list[Issue] = Field(default_factory=list)
    warnings: list[Issue] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def error(self, path: str, message: str, code: str | None = None) -> None:
        self.errors.append(Issue(path=path, message=message, code=code))

    def warn(self, path: str, message: str, code: str | None = None) -> None:
        self.warnings.append(Issue(path=path, message=message, code=code))

    def raise_if_invalid(self) -> None:
        if self.errors:
            from atliq.errors import ConfigurationError

            first = self.errors[0]
            raise ConfigurationError(
                f"invalid spec: {first.path}: {first.message}"
                + (f" (+{len(self.errors) - 1} more)" if len(self.errors) > 1 else ""),
                "INVALID_SPEC",
            )
