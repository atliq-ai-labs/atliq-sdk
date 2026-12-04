"""Using a collection hosted on Atliq Enterprise RAG, with a mandatory per-user filter enforced client-side.

Run:  python examples/rag_hosted.py

The example talks to a stub server built on ``httpx.MockTransport`` so it runs offline. Against a real service
drop the ``client=`` argument::

    rag = Client(base_url="http://localhost:8701", api_key=os.environ["ATLIQ_RAG_KEY"])

Keys identify *services*, not end users, so per-user access works by metadata: documents carry
``allowed_roles`` and the trusted application passes a filter on every call. ``MandatoryFilters`` makes that
filter impossible to forget or override (see docs/access-control.md). The service filters with a string,
``{"any_of": [...]}`` or ``{"in": [...]}`` per metadata key; anything else is a ``PostFilter`` in your process.
"""

from __future__ import annotations

import asyncio
import json

import httpx

from atliq.agents import Principal
from atliq.errors import ConfigurationError, NotFoundError
from atliq.rag import Client, MandatoryFilters, MandatoryFilterViolation, PipelineContext, PostFilter

received: list[dict[str, object]] = []

DOCS = [
    {
        "chunk_id": "chk_1", "document_id": "doc_1", "title": "Refunds", "page": 1, "section": "Refunds > Timing",
        "text": "Refunds are paid within five business days.", "score": 0.0327, "ranks": {"vector": 1, "keyword": 1},
        "metadata": {"allowed_roles": ["public"], "status": "current"}, "citation": "doc_1#1",
    },
    {
        "chunk_id": "chk_2", "document_id": "doc_2", "title": "Compensation", "page": None, "section": "Salary bands",
        "text": "Salary bands are reviewed each April.", "score": 0.0161, "ranks": {"vector": 2},
        "metadata": {"allowed_roles": ["hr"], "status": "archived"}, "citation": "doc_2",
    },
]


def stub_server(request: httpx.Request) -> httpx.Response:
    """Pretends to be the service: lists collections and applies the ``any_of`` role filter it is sent."""
    if request.url.path == "/v1/collections":
        return httpx.Response(200, json={"data": [{"id": "col_01HHANDBOOK", "name": "handbook"}], "next_cursor": None})
    if request.url.path == "/v1/collections/col_01HHANDBOOK/query":
        body = json.loads(request.content)
        received.append(body)
        allowed = set((body.get("filters") or {}).get("allowed_roles", {}).get("any_of", []))
        results = [d for d in DOCS if not allowed or allowed & set(d["metadata"]["allowed_roles"])]  # type: ignore[index, arg-type]
        return httpx.Response(200, json={"query": body["query"], "mode": "hybrid", "results": results, "took_ms": 4})
    return httpx.Response(404, json={"error": {"code": "COLLECTION_NOT_FOUND", "message": "no such collection", "request_id": "req_1"}})


async def main() -> None:
    transport = httpx.MockTransport(stub_server)
    async with Client("http://rag.local", api_key="demo-key", client=httpx.AsyncClient(transport=transport)) as rag:
        pipe = rag.pipeline("handbook")  # a name or an ID; a name is looked up once
        pipe.hooks.pre_query.append(
            MandatoryFilters(lambda ctx: {"allowed_roles": {"any_of": [*ctx.principal.roles, "public"]}})  # type: ignore[union-attr]
        )

        staff = PipelineContext(principal=Principal("u7", roles=["staff"]))
        hr = PipelineContext(principal=Principal("u9", roles=["hr"]))
        print("staff sees:", [h.document_title for h in (await pipe.query("pay", ctx=staff)).hits])
        print("hr sees:   ", [h.document_title for h in (await pipe.query("pay", ctx=hr)).hits])
        print("sent to the service:", received[-1]["filters"])
        first = (await pipe.query("refund timing", ctx=staff)).hits[0]
        print("a hit:", first.section, first.citation, first.ranks)

        try:  # a caller cannot widen the mandatory filter
            await pipe.query("pay", filters={"allowed_roles": {"any_of": ["hr"]}}, ctx=staff)
        except MandatoryFilterViolation as exc:
            print("refused:", exc)

        try:  # the service has no negation: say so, instead of sending something it would ignore
            await pipe.query("pay", filters={"status": {"ne": "archived"}}, ctx=hr)
        except ConfigurationError as exc:
            print("not filterable by the service:", exc.code)
        pipe.hooks.post_retrieve.append(PostFilter({"status": {"ne": "archived"}}))  # runs in your process instead
        print("hr, without archived:", [h.document_title for h in (await pipe.query("pay", ctx=hr)).hits])

        try:
            await rag.pipeline("missing").query("x")
        except NotFoundError as exc:
            print("error mapping:", type(exc).__name__, exc.status, exc.code)


if __name__ == "__main__":
    asyncio.run(main())
