"""Metadata rows and filters shared by the evaluator tests and the real-PostgreSQL agreement test."""

from __future__ import annotations

from typing import Any

ROWS: list[dict[str, Any]] = [
    {"doc_type": "policy", "tags": ["a", "b"], "year": 2023, "ok": True, "date": "2024-01-15", "allowed_roles": ["public", "staff"]},
    {"doc_type": "faq", "tags": ["b"], "year": 2024, "ok": False, "date": "2023-06-01", "allowed_roles": ["staff"]},
    {"doc_type": "policy", "year": 2025.5, "date": "2025-12-31", "allowed_roles": ["admin"]},
    {"doc_type": None, "tags": [], "year": "2024"},
    {},
]

FILTERS: list[dict[str, Any]] = [
    {},
    {"doc_type": "policy"},
    {"doc_type": ["policy", "faq"]},
    {"doc_type": {"ne": "policy"}},
    {"doc_type": {"eq": "policy"}},
    {"tags": "a"},
    {"tags": {"all_of": ["a", "b"]}},
    {"tags": {"any_of": ["z", "b"]}},
    {"tags": {"none_of": ["a"]}},
    {"tags": {"any_of": []}},
    {"tags": {"none_of": []}},
    {"tags": {"all_of": []}},
    {"year": {"gt": 2023}},
    {"year": {"gte": 2024, "lt": 2025.6}},
    {"year": 2024},
    {"year": {"eq": 2024, "ne": 2025.5}},
    {"date": {"gte": "2024-01-01"}},
    {"date": {"lt": "2024-01-01"}},
    {"ok": True},
    {"ok": 1},
    {"ok": {"exists": True}},
    {"ok": {"exists": False}},
    {"doc_type": {"exists": True}},
    {"allowed_roles": {"any_of": ["public", "admin"]}},
    {"allowed_roles": {"in": ["public", "admin"]}},
    {"doc_type": {"in": ["policy", "faq"]}},
    {"doc_type": {"in": []}},
    {"allowed_roles": {"all_of": ["public", "staff"]}},
    {"$or": [{"doc_type": "faq"}, {"year": {"gt": 2025}}]},
    {"$and": [{"doc_type": "policy"}, {"$not": {"tags": "a"}}]},
    {"doc_type": "policy", "allowed_roles": {"any_of": ["staff"]}},
    {"$not": {"doc_type": "policy"}},
]
