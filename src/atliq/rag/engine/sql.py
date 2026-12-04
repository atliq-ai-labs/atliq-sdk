"""SQL generation for the pgvector index: the filter translator and the search statements.

``filter_sql`` produces a boolean SQL expression over a ``jsonb`` metadata column that agrees with
``atliq.rag.filters.matches`` (tests run both against each other, and against a real PostgreSQL when Docker is
available). Keys and values are always bound parameters, never interpolated; ``%s`` placeholders are psycopg's.

String conditions use these operators: ``metadata -> key ? value`` for a string and
``metadata -> key ?| values`` for ``any_of`` / ``in`` (they match a scalar string and a list holding the string,
which is what list-valued metadata such as ``allowed_roles`` needs). The ``@> :filters::jsonb`` shown in the
7.2 listing cannot match a list-valued field against a plain string, so the 7.1 forms are the ones used.
Numbers and booleans, and the wider operators of the SDK's filter language, keep their ``@>`` and comparison forms.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from atliq.rag.engine.schema import TableNames
from atliq.rag.filters import COMPARE_OPS, normalize, validate_filters

__all__ = ["Query", "filter_sql", "get_hit_sql", "keyword_search_sql", "vector_literal", "vector_search_sql"]


@dataclass
class Query:
    """SQL text with its ordered parameters."""

    sql: str
    params: list[Any] = field(default_factory=list)


def vector_literal(vec: list[float]) -> str:
    """pgvector text input format; used with a ``%s::vector`` cast so no client adapter is needed."""
    return "[" + ",".join(repr(float(x)) for x in vec) + "]"


def _eq(col: str, key: str, value: Any) -> Query:
    if isinstance(value, str):
        # `jsonb ? text` is true for an equal string and for an array that holds the string
        return Query(f"COALESCE(({col} -> %s::text) ? %s, FALSE)", [key, value])
    # `jsonb @> scalar` is true for an equal scalar and, as a documented special case, for an array that
    # contains the scalar: the same semantics as filters.matches for `eq`.
    return Query(f"COALESCE(({col} -> %s::text) @> %s::jsonb, FALSE)", [key, json.dumps(value)])


def _any_of(col: str, key: str, values: list[Any]) -> Query:
    if values and all(isinstance(v, str) for v in values):
        return Query(f"COALESCE(({col} -> %s::text) ?| %s::text[], FALSE)", [key, list(values)])
    return _join([_eq(col, key, v) for v in values], "OR", "FALSE")


def _join(parts: list[Query], op: str, empty: str) -> Query:
    if not parts:
        return Query(empty)
    if len(parts) == 1:
        return parts[0]
    return Query("(" + f" {op} ".join(p.sql for p in parts) + ")", [x for p in parts for x in p.params])


def _compare(col: str, key: str, op: str, value: Any) -> Query:
    symbol = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<="}[op]
    if isinstance(value, str):
        return Query(
            f"COALESCE(CASE WHEN jsonb_typeof({col} -> %s::text) = 'string' "
            f'THEN ({col} ->> %s::text) COLLATE "C" {symbol} %s::text COLLATE "C" END, FALSE)',
            [key, key, value],
        )
    return Query(
        f"COALESCE(CASE WHEN jsonb_typeof({col} -> %s::text) = 'number' "
        f"THEN ({col} ->> %s::text)::numeric {symbol} %s::numeric END, FALSE)",
        [key, key, value],
    )


def _condition(col: str, key: str, condition: Any) -> Query:
    parts: list[Query] = []
    for op, value in normalize(condition).items():
        if op == "eq":
            parts.append(_eq(col, key, value))
        elif op == "ne":
            inner = _eq(col, key, value)
            parts.append(Query(f"NOT {inner.sql}", inner.params))
        elif op == "any_of":
            parts.append(_any_of(col, key, list(value)))
        elif op == "none_of":
            inner = _any_of(col, key, list(value))
            parts.append(Query(f"NOT {inner.sql}" if inner.sql != "FALSE" else "TRUE", inner.params))
        elif op == "all_of":
            parts.append(_join([_eq(col, key, v) for v in value], "AND", "TRUE"))
        elif op in COMPARE_OPS:
            parts.append(_compare(col, key, op, value))
        elif op == "exists":
            present = f"COALESCE(jsonb_typeof({col} -> %s::text), 'null') <> 'null'"
            parts.append(Query(present if value else f"NOT ({present})", [key]))
    return _join(parts, "AND", "TRUE")


def filter_sql(filters: Mapping[str, Any] | None, column: str = "metadata") -> Query:
    """Translate a filter (see ``atliq.rag.filters``) to a boolean SQL expression over ``column``."""
    validate_filters(filters)
    if not filters:
        return Query("TRUE")
    parts: list[Query] = []
    for key, cond in filters.items():
        if key == "$and":
            parts.append(_join([filter_sql(sub, column) for sub in cond], "AND", "TRUE"))
        elif key == "$or":
            parts.append(_join([filter_sql(sub, column) for sub in cond], "OR", "FALSE"))
        elif key == "$not":
            inner = filter_sql(cond, column)
            parts.append(Query(f"NOT ({inner.sql})", inner.params))
        else:
            parts.append(_condition(column, key, cond))
    return _join(parts, "AND", "TRUE")


_HIT_COLUMNS = (
    "c.id AS chunk_id, c.document_id, c.text, c.ord, c.page, c.section, c.metadata, "
    "d.title AS document_title, d.external_id AS source, d.content_type"
)


def _outer(t: TableNames, inner: str, order: str = "h.score DESC, c.ord, c.id") -> str:
    """Load chunk and document fields for the rows of a branch query."""
    return (
        f"SELECT {_HIT_COLUMNS}, h.score FROM ({inner}) h "
        f"JOIN {t.chunks} c ON c.id = h.id JOIN {t.documents} d ON d.id = c.document_id ORDER BY {order}"
    )


def vector_search_sql(
    t: TableNames, collection_id: str, embedding: list[float], n: int, filters: Mapping[str, Any] | None
) -> Query:
    """The vector branch: the ``n`` nearest chunks by cosine distance (``score = 1 - distance``),
    inside the collection and the filter, ordered exactly as the HNSW index scan orders them."""
    flt = filter_sql(filters, "c.metadata")
    vec = vector_literal(embedding)
    inner = (
        f"SELECT c.id, 1 - (c.embedding <=> %s::vector) AS score FROM {t.chunks} c "
        f"WHERE c.collection_id = %s AND {flt.sql} ORDER BY c.embedding <=> %s::vector LIMIT %s"
    )
    return Query(_outer(t, inner), [vec, collection_id, *flt.params, vec, int(n)])


def keyword_search_sql(
    t: TableNames, collection_id: str, query: str, n: int, filters: Mapping[str, Any] | None, config: str = "english"
) -> Query:
    """The keyword branch: ``websearch_to_tsquery`` over the generated ``tsv`` column, ranked by
    ``ts_rank_cd``; equal ranks fall back to ``ord`` and id so that the order is reproducible."""
    flt = filter_sql(filters, "c.metadata")
    inner = (
        f"SELECT c.id, ts_rank_cd(c.tsv, q.query) AS score FROM {t.chunks} c, "
        f"websearch_to_tsquery(%s::regconfig, %s) AS q(query) "
        f"WHERE c.collection_id = %s AND {flt.sql} AND c.tsv @@ q.query ORDER BY score DESC, c.ord, c.id LIMIT %s"
    )
    return Query(_outer(t, inner), [config, query, collection_id, *flt.params, int(n)])


def get_hit_sql(t: TableNames, collection_id: str, chunk_id: str) -> Query:
    return Query(
        f"SELECT {_HIT_COLUMNS}, 0.0 AS score FROM {t.chunks} c JOIN {t.documents} d ON d.id = c.document_id "
        f"WHERE c.collection_id = %s AND c.id = %s",
        [collection_id, chunk_id],
    )
