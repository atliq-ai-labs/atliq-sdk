"""The metadata filter DSL: one definition, a Python evaluator and (in ``engine/sql.py``) a SQL translator.

A filter is a mapping ``{key: condition}``; all keys must match (AND). A condition is a scalar (equality), a list
(``any_of``) or an operator mapping:

==============  ======================================================================================
``eq``          equals; on list-valued metadata, the list contains the value
``ne``          not ``eq`` (a missing key matches)
``any_of``      equals any of the values (lists: any overlap); a bare list is ``any_of``
``in``          an alias of ``any_of`` (the spelling the hosted service documents for single-valued fields)
``all_of``      contains every value (lists) / equals the single value (scalars)
``none_of``     not ``any_of`` (a missing key matches)
``gt gte lt lte``  ordering between numbers or between strings (ISO dates compare correctly); a missing
                key, or a value of another type, does not match
``exists``      ``true``: the key is present and not null; ``false``: the opposite
==============  ======================================================================================

Logical keys combine whole filters: ``"$and": [f, ...]``, ``"$or": [f, ...]``, ``"$not": f``.

Metadata values are strings, numbers, booleans or lists of those. Booleans never equal numbers.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from atliq.errors import ConfigurationError

__all__ = [
    "ALL_OPS",
    "FLAT_OPS",
    "LOGICAL_OPS",
    "SERVICE_MAX_VALUES",
    "FilterError",
    "matches",
    "merge_filters",
    "normalize",
    "required_ops",
    "to_service_filters",
    "validate_filters",
]

COMPARE_OPS = ("gt", "gte", "lt", "lte")
VALUE_OPS = ("eq", "ne", "any_of", "all_of", "none_of", *COMPARE_OPS, "exists")
LOGICAL_OPS = ("$and", "$or", "$not")
#: operators for one metadata key
FLAT_OPS = frozenset(VALUE_OPS)
ALL_OPS = frozenset((*VALUE_OPS, *LOGICAL_OPS))

_MISSING = object()


class FilterError(ValueError):
    """The filter is malformed (unknown operator, wrong value type)."""


def normalize(condition: Any) -> dict[str, Any]:
    """The operator mapping for a condition: ``"a"`` -> ``{"eq": "a"}``, ``["a"]`` -> ``{"any_of": ["a"]}``,
    ``{"in": [...]}`` -> ``{"any_of": [...]}``."""
    if isinstance(condition, Mapping):
        ops = dict(condition)
        if "in" in ops:
            if "any_of" in ops:
                raise FilterError("use either 'in' or 'any_of', not both ('in' is an alias of 'any_of')")
            ops["any_of"] = ops.pop("in")
        return ops
    if isinstance(condition, (list, tuple, set, frozenset)):
        return {"any_of": list(condition)}
    return {"eq": condition}


def validate_filters(filters: Mapping[str, Any] | None, path: str = "filters") -> None:
    """Raise :class:`FilterError` when ``filters`` is malformed."""
    if not filters:
        return
    if not isinstance(filters, Mapping):
        raise FilterError(f"{path} must be a mapping")
    for key, cond in filters.items():
        here = f"{path}.{key}"
        if key in ("$and", "$or"):
            if not isinstance(cond, (list, tuple)) or not cond:
                raise FilterError(f"{here} must be a non-empty list of filters")
            for i, sub in enumerate(cond):
                validate_filters(sub, f"{here}[{i}]")
            continue
        if key == "$not":
            if not isinstance(cond, Mapping):
                raise FilterError(f"{here} must be a filter mapping")
            validate_filters(cond, here)
            continue
        if isinstance(key, str) and key.startswith("$"):
            raise FilterError(f"unknown logical operator {key!r} in {path}")
        for op, value in normalize(cond).items():
            if op not in FLAT_OPS:
                raise FilterError(f"unknown filter operator {op!r} at {here}")
            if op in ("any_of", "all_of", "none_of") and not isinstance(value, (list, tuple, set, frozenset)):
                raise FilterError(f"{op} at {here} needs a list of values")
            if op == "exists" and not isinstance(value, bool):
                raise FilterError(f"exists at {here} needs true or false")
            if op in COMPARE_OPS and (isinstance(value, bool) or not isinstance(value, (int, float, str))):
                raise FilterError(f"{op} at {here} needs a number or a string")
            if op in ("eq", "ne") and isinstance(value, (Mapping, list, tuple)):
                raise FilterError(f"{op} at {here} needs a scalar (use any_of for several values)")


def required_ops(filters: Mapping[str, Any] | None) -> set[str]:
    """The operators a filter uses (so a retriever can compare them with its declared capabilities)."""
    ops: set[str] = set()
    if not filters:
        return ops
    for key, cond in filters.items():
        if key in ("$and", "$or"):
            ops.add(key)
            for sub in cond:
                ops |= required_ops(sub)
        elif key == "$not":
            ops.add(key)
            ops |= required_ops(cond)
        else:
            ops |= set(normalize(cond))
    return ops


def merge_filters(*filters: Mapping[str, Any] | None) -> dict[str, Any]:
    """AND several filters; the same key with different conditions becomes an ``$and`` of both."""
    out: dict[str, Any] = {}
    extra: list[dict[str, Any]] = []
    for f in filters:
        for key, cond in (f or {}).items():
            if key in out and out[key] != cond:
                extra.append({key: cond})
            else:
                out[key] = cond
    if extra:
        out = {"$and": [out, *extra]} if out else {"$and": extra}
    return out


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _scalar_eq(actual: Any, value: Any) -> bool:
    if isinstance(actual, bool) or isinstance(value, bool):
        return isinstance(actual, bool) and isinstance(value, bool) and actual == value
    if _is_num(actual) and _is_num(value):
        return bool(actual == value)
    return isinstance(actual, str) and isinstance(value, str) and actual == value


def _eq(actual: Any, value: Any) -> bool:
    if actual is _MISSING or actual is None:
        return False
    if isinstance(actual, (list, tuple)):
        return any(_scalar_eq(a, value) for a in actual)
    return _scalar_eq(actual, value)


def _compare(actual: Any, op: str, value: Any) -> bool:
    if actual is _MISSING or actual is None or isinstance(actual, (bool, list, tuple, dict)):
        return False
    if _is_num(value):
        if not _is_num(actual):
            return False
    elif isinstance(value, str):
        if not isinstance(actual, str):
            return False
    else:
        return False
    if op == "gt":
        return bool(actual > value)
    if op == "gte":
        return bool(actual >= value)
    if op == "lt":
        return bool(actual < value)
    return bool(actual <= value)


def _match_condition(actual: Any, condition: Any) -> bool:
    for op, value in normalize(condition).items():
        if op == "eq":
            ok = _eq(actual, value)
        elif op == "ne":
            ok = not _eq(actual, value)
        elif op == "any_of":
            ok = any(_eq(actual, v) for v in value)
        elif op == "none_of":
            ok = not any(_eq(actual, v) for v in value)
        elif op == "all_of":
            ok = all(_eq(actual, v) for v in value)
        elif op in COMPARE_OPS:
            ok = _compare(actual, op, value)
        elif op == "exists":
            present = actual is not _MISSING and actual is not None
            ok = present if value else not present
        else:
            raise FilterError(f"unknown filter operator {op!r}")
        if not ok:
            return False
    return True


def matches(metadata: Mapping[str, Any], filters: Mapping[str, Any] | None) -> bool:
    """Whether ``metadata`` satisfies ``filters`` (an empty or missing filter matches everything)."""
    if not filters:
        return True
    for key, cond in filters.items():
        if key == "$and":
            if not all(matches(metadata, sub) for sub in cond):
                return False
        elif key == "$or":
            if not any(matches(metadata, sub) for sub in cond):
                return False
        elif key == "$not":
            if matches(metadata, cond):
                return False
        else:
            if not _match_condition(metadata.get(key, _MISSING), cond):
                return False
    return True


# --------------------------------------------------------------------------- the hosted service's subset

#: the most strings one ``any_of`` / ``in`` condition may hold on the hosted service
SERVICE_MAX_VALUES = 100


def _not_supported(where: str, what: str) -> ConfigurationError:
    return ConfigurationError(
        f"the hosted service cannot filter on {what} (at '{where}'). It evaluates, for each metadata key, a string, "
        "{'any_of': [...]} or {'in': [...]} of 1 to 100 strings, all ANDed. Express other conditions with a "
        "PostFilter hook, which runs in your process after retrieval.",
        "HOSTED_FILTER_UNSUPPORTED",
    )


def _service_items(filters: Mapping[str, Any], where: str) -> dict[str, Any]:
    items: dict[str, Any] = {}
    for key, cond in filters.items():
        if key == "$and":
            if not isinstance(cond, (list, tuple)):
                raise _not_supported(f"{where}.$and", "a malformed '$and'")
            for i, sub in enumerate(cond):
                if not isinstance(sub, Mapping):
                    raise _not_supported(f"{where}.$and[{i}]", "a malformed '$and'")
                for k, c in _service_items(sub, f"{where}.$and[{i}]").items():
                    if k in items:
                        raise _not_supported(f"{where}.{k}", f"two conditions on the same key '{k}'")
                    items[k] = c
        elif isinstance(key, str) and key.startswith("$"):
            raise _not_supported(f"{where}.{key}", f"the '{key}' combinator")
        elif key in items:
            raise _not_supported(f"{where}.{key}", f"two conditions on the same key '{key}'")
        else:
            items[key] = cond
    return items


def _service_strings(values: Any, op: str, where: str) -> list[str]:
    if not isinstance(values, (list, tuple, set, frozenset)):
        raise _not_supported(where, f"'{op}' with a non-list value")
    out = list(values)
    if not 1 <= len(out) <= SERVICE_MAX_VALUES:
        raise _not_supported(where, f"'{op}' with {len(out)} values (1 to {SERVICE_MAX_VALUES} are allowed)")
    for v in out:
        if not isinstance(v, str):
            raise _not_supported(where, f"non-string value {v!r} (metadata values are strings; use '{v}' as text)")
    return out


def _service_condition(key: str, cond: Any, where: str) -> Any:
    if isinstance(cond, str):
        return cond
    if isinstance(cond, (list, tuple, set, frozenset)):
        return {"any_of": _service_strings(cond, "any_of", where)}
    if isinstance(cond, Mapping):
        for op in cond:
            if op not in ("eq", "any_of", "in"):
                raise _not_supported(where, f"the '{op}' operator")
        if len(cond) != 1:
            raise _not_supported(where, f"several conditions on the key '{key}'")
        ((op, value),) = cond.items()
        if op == "eq":
            if not isinstance(value, str):
                raise _not_supported(where, f"non-string value {value!r} (metadata values are strings; use '{value}' as text)")
            return value
        return {op: _service_strings(value, op, where)}
    raise _not_supported(where, f"non-string value {cond!r} (metadata values are strings; use '{cond}' as text)")


def to_service_filters(filters: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """``filters`` in the form the hosted Enterprise RAG service evaluates, or ``None`` when there are none.

    The service takes, per metadata key, a string, ``{"any_of": [...]}`` or ``{"in": [...]}`` (1 to 100
    strings), all ANDed. This accepts the same filters written in the SDK's wider language when they mean exactly
    that (``{"k": ["a", "b"]}`` becomes ``{"k": {"any_of": [...]}}``, ``{"k": {"eq": "a"}}`` becomes ``"a"``, a
    ``$and`` of different keys is flattened) and raises ``ConfigurationError`` (code ``HOSTED_FILTER_UNSUPPORTED``)
    for everything else: ``ne``, ``none_of``, ``all_of``, comparisons, ``exists``, ``$or``, ``$not``, non-string
    values, or two conditions on one key. Nothing is dropped or approximated; use a ``PostFilter`` hook for such
    conditions.
    """
    if not filters:
        return None
    if not isinstance(filters, Mapping):
        raise _not_supported("filters", "a filter that is not a mapping")
    items = _service_items(filters, "filters")
    return {key: _service_condition(key, cond, f"filters.{key}") for key, cond in items.items()} or None
