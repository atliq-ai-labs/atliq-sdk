from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from atliq.errors import ConfigurationError
from atliq.rag import filters as flt
from atliq.rag.engine import sql

from .filter_cases import FILTERS, ROWS

EXPECTED: list[tuple[dict[str, Any], list[int]]] = [
    ({}, [0, 1, 2, 3, 4]),
    ({"doc_type": "policy"}, [0, 2]),
    ({"doc_type": ["policy", "faq"]}, [0, 1, 2]),
    ({"doc_type": {"ne": "policy"}}, [1, 3, 4]),
    ({"tags": "a"}, [0]),
    ({"tags": {"all_of": ["a", "b"]}}, [0]),
    ({"tags": {"any_of": ["z", "b"]}}, [0, 1]),
    ({"tags": {"none_of": ["a"]}}, [1, 2, 3, 4]),
    ({"tags": {"any_of": []}}, []),
    ({"tags": {"none_of": []}}, [0, 1, 2, 3, 4]),
    ({"year": {"gt": 2023}}, [1, 2]),
    ({"year": {"gte": 2024, "lt": 2025.6}}, [1, 2]),
    ({"year": 2024}, [1]),  # the string "2024" is not the number 2024
    ({"date": {"gte": "2024-01-01"}}, [0, 2]),
    ({"ok": True}, [0]),
    ({"ok": 1}, []),  # booleans never equal numbers
    ({"ok": {"exists": True}}, [0, 1]),
    ({"ok": {"exists": False}}, [2, 3, 4]),
    ({"doc_type": {"exists": True}}, [0, 1, 2]),  # JSON null counts as absent
    ({"allowed_roles": {"any_of": ["public", "admin"]}}, [0, 2]),
    ({"allowed_roles": {"in": ["public", "admin"]}}, [0, 2]),  # `in` is the hosted service's spelling of any_of
    ({"doc_type": {"in": ["policy", "faq"]}}, [0, 1, 2]),
    ({"doc_type": {"in": []}}, []),
    ({"$or": [{"doc_type": "faq"}, {"year": {"gt": 2025}}]}, [1, 2]),
    ({"$and": [{"doc_type": "policy"}, {"$not": {"tags": "a"}}]}, [2]),
    ({"$not": {"doc_type": "policy"}}, [1, 3, 4]),
]


@pytest.mark.parametrize(("filters", "expected"), EXPECTED)
def test_matches_table(filters: dict[str, Any], expected: list[int]) -> None:
    assert [i for i, row in enumerate(ROWS) if flt.matches(row, filters)] == expected


def test_empty_or_missing_filter_matches_everything() -> None:
    assert flt.matches({"a": 1}, None)
    assert flt.matches({}, {})


@pytest.mark.parametrize(
    "bad",
    [
        {"a": {"between": [1, 2]}},
        {"a": {"any_of": "x"}},
        {"a": {"exists": "yes"}},
        {"a": {"gt": [1]}},
        {"a": {"eq": ["x"]}},
        {"$xor": []},
        {"$and": []},
        {"$not": ["a"]},
    ],
)
def test_validate_rejects_malformed(bad: dict[str, Any]) -> None:
    with pytest.raises(flt.FilterError):
        flt.validate_filters(bad)


def test_in_is_an_alias_of_any_of_everywhere() -> None:
    assert flt.normalize({"in": ["a", "b"]}) == {"any_of": ["a", "b"]}
    assert flt.required_ops({"region": {"in": ["south"]}}) == {"any_of"}
    flt.validate_filters({"region": {"in": ["south", "west"]}})
    for row in ROWS:
        assert flt.matches(row, {"doc_type": {"in": ["policy", "faq"]}}) == flt.matches(row, {"doc_type": {"any_of": ["policy", "faq"]}})
    a = sql.filter_sql({"allowed_roles": {"in": ["public", "admin"]}}, "metadata")
    b = sql.filter_sql({"allowed_roles": {"any_of": ["public", "admin"]}}, "metadata")
    assert (a.sql, a.params) == (b.sql, b.params)
    with pytest.raises(flt.FilterError, match="either 'in' or 'any_of'"):
        flt.validate_filters({"region": {"in": ["a"], "any_of": ["b"]}})
    with pytest.raises(flt.FilterError, match="needs a list"):
        flt.validate_filters({"region": {"in": "south"}})
    # the same condition written either way is "the same condition" for MandatoryFilters
    assert flt.normalize({"in": ["a"]}) == flt.normalize({"any_of": ["a"]})


def test_required_ops_and_merge() -> None:
    f = {"a": 1, "b": ["x"], "$or": [{"c": {"gt": 1}}, {"$not": {"d": {"exists": True}}}]}
    assert flt.required_ops(f) == {"eq", "any_of", "$or", "gt", "$not", "exists"}
    merged = flt.merge_filters({"a": 1, "b": 2}, {"a": 1, "c": 3}, None)
    assert merged == {"a": 1, "b": 2, "c": 3}
    conflicting = flt.merge_filters({"a": 1}, {"a": 2})
    assert conflicting == {"$and": [{"a": 1}, {"a": 2}]}
    assert not flt.matches({"a": 1}, conflicting)


# --------------------------------------------------------------------------- SQL translation


def _count_placeholders(query: sql.Query) -> int:
    return query.sql.count("%s")


@pytest.mark.parametrize("filters", FILTERS)
def test_sql_placeholders_match_params(filters: dict[str, Any]) -> None:
    q = sql.filter_sql(filters, "metadata")
    assert _count_placeholders(q) == len(q.params)
    assert "%" not in q.sql.replace("%s", "")


def test_sql_never_interpolates_values() -> None:
    q = sql.filter_sql({"x'; DROP TABLE t; --": {"any_of": ["a'b", 1]}}, "c.metadata")
    assert "DROP" not in q.sql and "a'b" not in q.sql
    assert "x'; DROP TABLE t; --" in q.params


def test_sql_empty_is_true() -> None:
    assert sql.filter_sql(None).sql == "TRUE"
    assert sql.filter_sql({"tags": {"any_of": []}}).sql == "FALSE"


_scalars = st.one_of(st.integers(-5, 5), st.sampled_from(["a", "b", "c"]), st.booleans())
_conds = st.one_of(
    _scalars,
    st.lists(_scalars, max_size=3),
    st.fixed_dictionaries({}, optional={
        "eq": _scalars,
        "ne": _scalars,
        "any_of": st.lists(_scalars, max_size=3),
        "all_of": st.lists(_scalars, max_size=3),
        "none_of": st.lists(_scalars, max_size=3),
        "gt": st.integers(-5, 5),
        "lte": st.sampled_from(["a", "b"]),
        "exists": st.booleans(),
    }),
)
_filters = st.dictionaries(st.sampled_from(["k1", "k2", "k3"]), _conds, max_size=3)


@given(_filters)
def test_sql_params_always_line_up(filters: dict[str, Any]) -> None:
    q = sql.filter_sql(filters, "metadata")
    assert _count_placeholders(q) == len(q.params)


@given(_filters, st.dictionaries(st.sampled_from(["k1", "k2", "k3"]), st.one_of(_scalars, st.lists(st.sampled_from(["a", "b"]), max_size=2)), max_size=3))
def test_evaluator_never_raises_on_valid_input(filters: dict[str, Any], metadata: dict[str, Any]) -> None:
    assert isinstance(flt.matches(metadata, filters), bool)


def test_search_statements_param_order() -> None:
    from atliq.rag.engine import schema

    t = schema.table_names()
    q = sql.vector_search_sql(t, "col_1", [0.5, 0.25], 7, {"a": "x"})
    assert _count_placeholders(q) == len(q.params)
    assert q.params[0] == "[0.5,0.25]" and q.params[1] == "col_1" and q.params[-2] == "[0.5,0.25]" and q.params[-1] == 7
    k = sql.keyword_search_sql(t, "col_1", "refund window", 5, {"a": "x"}, "english")
    assert _count_placeholders(k) == len(k.params)
    assert k.params[:3] == ["english", "refund window", "col_1"] and k.params[-1] == 5


# --------------------------------------------------------------------------- the hosted service's subset

SERVICE_ACCEPTS: list[tuple[dict[str, Any], dict[str, Any] | None]] = [
    ({}, None),
    ({"doc_type": "policy"}, {"doc_type": "policy"}),
    ({"doc_type": {"eq": "policy"}}, {"doc_type": "policy"}),
    ({"allowed_roles": {"any_of": ["traveller", "public"]}}, {"allowed_roles": {"any_of": ["traveller", "public"]}}),
    ({"region": {"in": ["south", "west"]}}, {"region": {"in": ["south", "west"]}}),
    ({"tags": ["a", "b"]}, {"tags": {"any_of": ["a", "b"]}}),
    ({"a": "1", "b": {"any_of": ["2"]}}, {"a": "1", "b": {"any_of": ["2"]}}),
    ({"$and": [{"a": "1"}, {"$and": [{"b": "2"}]}]}, {"a": "1", "b": "2"}),
    ({"any_of_100": {"any_of": [str(i) for i in range(100)]}}, {"any_of_100": {"any_of": [str(i) for i in range(100)]}}),
]

SERVICE_REFUSES: list[tuple[dict[str, Any], str]] = [
    ({"a": {"ne": "x"}}, "'ne'"),
    ({"a": {"none_of": ["x"]}}, "'none_of'"),
    ({"a": {"all_of": ["x"]}}, "'all_of'"),
    ({"a": {"gt": "1"}}, "'gt'"),
    ({"a": {"gte": "1"}}, "'gte'"),
    ({"a": {"lt": "1"}}, "'lt'"),
    ({"a": {"lte": "1"}}, "'lte'"),
    ({"a": {"exists": True}}, "'exists'"),
    ({"a": {"between": ["1", "2"]}}, "'between'"),
    ({"$or": [{"a": "1"}]}, "'$or'"),
    ({"$not": {"a": "1"}}, "'$not'"),
    ({"$and": "nope"}, "malformed"),
    ({"$and": ["nope"]}, "malformed"),
    ({"a": 1}, "non-string value 1"),
    ({"a": True}, "non-string value True"),
    ({"a": None}, "non-string value None"),
    ({"a": {"eq": 3}}, "non-string value 3"),
    ({"a": ["x", 2]}, "non-string value 2"),
    ({"a": {"any_of": "x"}}, "non-list"),
    ({"a": {"any_of": []}}, "0 values"),
    ({"a": {"in": [str(i) for i in range(101)]}}, "101 values"),
    ({"a": {"eq": "x", "in": ["y"]}}, "several conditions"),
    ({"a": {"in": ["x"], "any_of": ["y"]}}, "several conditions"),
    ({"a": "1", "$and": [{"a": "1"}]}, "two conditions on the same key"),
]


@pytest.mark.parametrize(("filters", "expected"), SERVICE_ACCEPTS)
def test_to_service_filters_accepts_what_the_service_evaluates(filters: dict[str, Any], expected: dict[str, Any] | None) -> None:
    assert flt.to_service_filters(filters) == expected


def test_to_service_filters_of_nothing_is_none() -> None:
    assert flt.to_service_filters(None) is None
    assert flt.to_service_filters({}) is None


@pytest.mark.parametrize(("filters", "named"), SERVICE_REFUSES)
def test_to_service_filters_refuses_the_rest_by_name_and_points_to_post_filter(filters: dict[str, Any], named: str) -> None:
    with pytest.raises(ConfigurationError) as err:
        flt.to_service_filters(filters)
    assert named in str(err.value) and "PostFilter" in str(err.value) and err.value.code == "HOSTED_FILTER_UNSUPPORTED"


def test_a_filter_the_service_accepts_means_the_same_locally() -> None:
    """What `to_service_filters` lets through has the same meaning in the evaluator: sending it hosted or
    evaluating it against the same metadata locally cannot disagree."""
    cases = [{"tags": ["a", "z"]}, {"doc_type": {"eq": "policy"}}, {"doc_type": {"in": ["faq", "policy"]}}, {"$and": [{"doc_type": "policy"}, {"tags": "a"}]}]
    for filters in cases:
        wire = flt.to_service_filters(filters)
        assert wire is not None
        for row in ROWS:
            assert flt.matches(row, wire) == flt.matches(row, filters)
