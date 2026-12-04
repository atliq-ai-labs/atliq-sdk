"""A tiny connector package used by the SDK's own tests (registered as ``retriever`` / ``example-search``)."""

from __future__ import annotations

from typing import Any

from pydantic import SecretStr

from atliq.connectors import ConnectorConfig, RetrieverConnector
from atliq.errors import ConnectorError
from atliq.rag.protocols import Hit, PipelineContext

__all__ = ["ExampleSearchRetriever", "OtherSearchRetriever"]

CORPUS = [
    ("c1", "d1", "Refund policy: annual plans can be refunded within thirty days of purchase.", {"doc_type": "policy"}),
    ("c2", "d1", "Refund policy: monthly plans are not refundable after the first week.", {"doc_type": "policy"}),
    ("c3", "d2", "Invoices are emailed on the first day of every month.", {"doc_type": "billing"}),
    ("c4", "d3", "The office is closed on public holidays.", {"doc_type": "hr"}),
]


class ExampleSearchRetriever(RetrieverConnector):
    """Retrieves passages from a small in-memory corpus (stands in for an external search service)."""

    name = "example-search"
    version = "0.1.0"
    sdk_compat = ">=1.0,<2"
    capabilities = {"filters": {"eq"}}

    class Config(ConnectorConfig):
        base_url: str = "https://search.example/api"
        api_key: SecretStr = SecretStr("example-api-key-12345")
        timeout_s: float = 10.0

    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: PipelineContext | None
    ) -> list[Hit]:
        for key, cond in (filters or {}).items():
            if isinstance(cond, dict):
                raise ConnectorError(
                    f"filter on '{key}' uses {sorted(cond)}, which example-search cannot honour (it supports: eq)"
                )
        words = {w.lower().strip(".,") for q in queries for w in q.split()}
        hits: list[Hit] = []
        for chunk_id, doc_id, text, meta in CORPUS:
            if any(meta.get(k) != v for k, v in (filters or {}).items()):
                continue
            overlap = len(words & {w.lower().strip(".,") for w in text.split()})
            if overlap:
                hits.append(Hit(chunk_id=chunk_id, document_id=doc_id, text=text, score=float(overlap), metadata=dict(meta)))
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]


class OtherSearchRetriever(ExampleSearchRetriever):
    """A second class registered under the same name by another package (for conflict tests)."""

    version = "0.2.0"
