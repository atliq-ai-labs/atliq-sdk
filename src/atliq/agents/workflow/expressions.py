"""Templates and expressions.

Strings are Jinja2 templates in a sandbox with native-type rendering: a value that is exactly one
``{{ expression }}`` keeps its type. Templates cannot call functions or reach attributes starting with an
underscore, and they never see secrets.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Iterator
from typing import Any

import jinja2
from jinja2 import nodes
from jinja2.exceptions import SecurityError
from jinja2.sandbox import SandboxedEnvironment

from atliq.errors import AtliqError

__all__ = [
    "ExpressionError",
    "check_template",
    "contains_template",
    "evaluate_condition",
    "render_string",
    "render_value",
    "step_references",
    "walk_templates",
]


class ExpressionError(AtliqError):
    """A template failed to parse or render."""

    def __init__(self, message: str, template: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.template = template


def _finalize(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


class _Sandbox(SandboxedEnvironment):
    """No calls from templates; underscore attributes stay blocked by the default sandbox rules.

    For mappings, ``obj.name`` reads the key ``name`` (data wins over dict methods, so a key called ``items``
    works); a missing key is undefined rather than a method of ``dict``.
    """

    def is_safe_callable(self, obj: Any) -> bool:
        return False

    def getattr(self, obj: Any, attribute: str) -> Any:
        if isinstance(obj, dict):
            if attribute in obj:
                return obj[attribute]
            if attribute.startswith("_"):
                return self.unsafe_undefined(obj, attribute)
            return self.undefined(obj=obj, name=attribute)
        return super().getattr(obj, attribute)


def _regex(value: Any, pattern: str) -> bool:
    return isinstance(value, str) and re.search(pattern, value) is not None


def _glob(value: Any, pattern: str) -> bool:
    return isinstance(value, str) and fnmatch.fnmatchcase(value, pattern)


class _LenientUndefined(jinja2.ChainableUndefined):
    """Something that does not exist behaves like ``None``: comparisons are false, ``!=`` is true.

    Used for approval policy conditions, where an optional argument may be missing.
    """

    def __eq__(self, other: object) -> bool:
        return other is None or isinstance(other, jinja2.Undefined)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    __hash__ = jinja2.Undefined.__hash__

    def _false(self, *args: Any, **kwargs: Any) -> bool:
        return False

    __lt__ = __le__ = __gt__ = __ge__ = __contains__ = _false  # type: ignore[assignment]


def _make_env(undefined: type[jinja2.Undefined] = jinja2.StrictUndefined) -> _Sandbox:
    env = _Sandbox(undefined=undefined, finalize=_finalize, autoescape=False, keep_trailing_newline=False)
    env.filters["glob"] = _glob
    env.filters["regex"] = _regex
    env.filters["tojson"] = lambda v, indent=None: json.dumps(v, ensure_ascii=False, default=str, indent=indent)
    return env


_ENV = _make_env()
_LENIENT_ENV = _make_env(_LenientUndefined)
_SINGLE = re.compile(r"^\s*\{\{(?P<expr>.*?)\}\}\s*$", re.S)


def contains_template(value: str) -> bool:
    return "{{" in value or "{%" in value or "{#" in value


def _single_expression(text: str) -> str | None:
    m = _SINGLE.match(text)
    if not m:
        return None
    expr = m.group("expr")
    if "}}" in expr or "{{" in expr or "{%" in text:
        return None
    return expr.strip()


def render_string(text: str, variables: dict[str, Any], *, lenient: bool = False) -> Any:
    """Render one string. A string that is exactly one ``{{ expression }}`` returns the expression's value
    with its type; anything else returns text. ``lenient`` makes missing names behave like ``None``."""
    if not contains_template(text):
        return text
    env = _LENIENT_ENV if lenient else _ENV
    try:
        expr = _single_expression(text)
        if expr is not None:
            value = env.compile_expression(expr, undefined_to_none=lenient)(**variables)
            if isinstance(value, jinja2.Undefined):
                str(value)  # raises: a missing name or an unsafe attribute is an error, not a value
            return value
        return env.from_string(text).render(**variables)
    except SecurityError as exc:
        raise ExpressionError(f"template not allowed: {exc}", text) from exc
    except jinja2.TemplateSyntaxError as exc:
        raise ExpressionError(f"template syntax error: {exc.message}", text) from exc
    except jinja2.UndefinedError as exc:
        raise ExpressionError(f"template refers to something that does not exist: {exc.message}", text) from exc
    except ExpressionError:
        raise
    except Exception as exc:
        raise ExpressionError(f"template failed: {type(exc).__name__}: {exc}", text) from exc


def render_value(value: Any, variables: dict[str, Any]) -> Any:
    """Render every string inside ``value`` (dicts and lists are walked)."""
    if isinstance(value, str):
        return render_string(value, variables)
    if isinstance(value, dict):
        return {k: render_value(v, variables) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [render_value(v, variables) for v in value]
    return value


def evaluate_condition(template: str, variables: dict[str, Any], *, lenient: bool = False) -> bool:
    """Truthiness of a ``when`` template (``"{{ args.amount > 5 }}"``)."""
    result = render_string(template, variables, lenient=lenient)
    if isinstance(result, str):
        return result.strip().lower() in ("true", "1", "yes")
    return bool(result)


def check_template(text: str) -> None:
    """Raise :class:`ExpressionError` when ``text`` does not parse."""
    try:
        _ENV.parse(text)
    except jinja2.TemplateSyntaxError as exc:
        raise ExpressionError(f"template syntax error: {exc.message}", text) from exc


def step_references(text: str) -> set[str]:
    """Ids of the steps a template reads (``steps.<id>`` or ``steps['<id>']``)."""
    try:
        tree = _ENV.parse(text)
    except jinja2.TemplateSyntaxError:
        return set()
    found: set[str] = set()
    for node in tree.find_all(nodes.Getattr):
        if isinstance(node.node, nodes.Name) and node.node.name == "steps":
            found.add(node.attr)
    for item in tree.find_all(nodes.Getitem):
        is_steps = isinstance(item.node, nodes.Name) and item.node.name == "steps"
        if is_steps and isinstance(item.arg, nodes.Const) and isinstance(item.arg.value, str):
            found.add(item.arg.value)
    return found


def walk_templates(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Yield ``(path, template_string)`` for every string in ``value`` that contains a template."""
    if isinstance(value, str):
        if contains_template(value):
            yield path, value
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from walk_templates(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from walk_templates(v, f"{path}[{i}]")
