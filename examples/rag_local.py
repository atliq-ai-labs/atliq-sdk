"""A local RAG pipeline, end to end, with no network: ingest, query with filters, tenant isolation, answer.

Run:  python examples/rag_local.py

It uses the offline ``HashEmbedder`` and ``InMemoryIndex``. In production swap them for
``FastEmbedEmbedder`` and ``PgVectorIndex(dsn=..., collection=...)``; nothing else changes. (The index tables
are 384-dimensional like the default FastEmbed model; another embedder, such as ``OpenAICompatibleEmbedder``, needs
``PgVectorIndex(..., table_prefix="...")``.) The scripted ``MockModel`` stands in for a real model for the answer.
"""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path

from atliq.agents import Principal
from atliq.rag import (
    FolderSource,
    HashEmbedder,
    HybridRetriever,
    InMemoryIndex,
    MandatoryFilters,
    MetadataFromPath,
    NumberedCitationAnswerer,
    Pipeline,
    PipelineContext,
    ResultLimit,
    StructureChunker,
)
from atliq.testing import MockModel, text

HANDBOOK = {
    "policies/refunds.md": (
        "# Refunds\n\nAnnual plans can be refunded within 30 days of purchase. Monthly plans are not refundable.\n\n"
        "## How to ask\n\nEmail support with your order number. Refunds are paid back in five business days.\n"
    ),
    "policies/shipping.md": "# Shipping\n\nOrders ship within two business days. Express delivery costs extra.\n",
    "faq/accounts.md": "# Accounts\n\nReset your password from the login page. Contact support for locked accounts.\n",
}


async def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for path, content in HANDBOOK.items():
            file = Path(tmp, path)
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(content, encoding="utf-8")

        pipeline = Pipeline(
            name="handbook",
            chunker=StructureChunker(max_tokens=120, overlap=16),
            embedder=HashEmbedder(),
            index=InMemoryIndex(collection="handbook"),
            retriever=HybridRetriever(top_k=4),
            # "/policies/refunds.md" -> doc_type=policies ; "/faq/accounts.md" -> doc_type=faq
            enrichers=[MetadataFromPath([{"path_regex": "^/([^/]+)/", "set": {"doc_type": "$1"}}])],
            answerer=NumberedCitationAnswerer(
                MockModel([text("Annual plans can be refunded within 30 days [1].")]),
                instructions="Answer in one sentence.",
            ),
        )

        report = await pipeline.ingest(FolderSource(tmp, include=["*.md"]), metadata_defaults={"team": "hr"})
        print(f"ingested {report.documents} documents, {report.chunks} chunks")

        result = await pipeline.query("refund window for annual plans", filters={"doc_type": "policies"})
        for hit in result.hits:
            print(f"  {hit.score:.4f}  {' > '.join(hit.heading_path):<20} {hit.text[:60]}")

        # The same question as a grounded answer with numbered citations.
        answer = await pipeline.answer("How long do customers have to ask for a refund?")
        print("answer:", answer.answer)
        for c in answer.citations:
            print(f"  [{c.marker}] {c.document_title}: {c.snippet}")

        # Access control: documents carry a tenant; a hook makes the filter mandatory for every query.
        for tenant, content in (("meridian", "Meridian uses net-30 invoices."), ("northwind", "Northwind pays upfront.")):
            await pipeline.ingest(content.encode(), filename=f"{tenant}.md", external_id=tenant, metadata={"tenant": tenant})
        pipeline.hooks.pre_query.append(MandatoryFilters(lambda ctx: {"tenant": ctx.principal.claims["tenant"]}))
        pipeline.hooks.post_retrieve.append(ResultLimit(per_document=1))
        ctx = PipelineContext(principal=Principal("u7", claims={"tenant": "meridian"}))
        scoped = await pipeline.query("invoices or upfront payment", ctx=ctx)
        print("meridian sees:", [h.text for h in scoped.hits])


if __name__ == "__main__":
    asyncio.run(main())
