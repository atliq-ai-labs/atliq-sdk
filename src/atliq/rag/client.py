"""``Client``: one method per endpoint of the Atliq Enterprise RAG API.

The client mirrors the API and does no client-side validation of request contents: the server decides. Errors
map to the SDK exceptions (``AuthError``, ``ForbiddenError`` with ``required_role``, ``NotFoundError``,
``RateLimitError`` with ``retry_after``...) from the service's ``{"error": {code, message, request_id, details}}``
body. ``Client.query`` and ``Client.answer`` are the raw API calls (no hooks); wrap a collection with
``client.pipeline(name)`` to get a ``HostedPipeline`` that applies hooks.

Collections are addressed by ID in the URL (``col_...``). Wherever a method takes a collection, a *name* works
too: it is resolved once through ``GET /v1/collections`` and remembered.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import quote

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from atliq._transport import Page, SyncProxy, Transport
from atliq.agents.models.base import Usage
from atliq.agents.retry import RetryPolicy
from atliq.errors import JobFailed, NotFoundError, RunTimeout
from atliq.rag.protocols import Answer, Citation, Hit, QueryResult

__all__ = [
    "CANNOT_FIND",
    "ChunkInfo",
    "Client",
    "Collection",
    "DocumentInfo",
    "Job",
    "KeyDefinition",
    "KeyInfo",
    "Page",
    "QueryLogEntry",
    "SourceInfo",
    "UploadResult",
    "Version",
]

#: What the service answers, without calling a model, when retrieval finds nothing.
CANNOT_FIND = "I cannot find this in the indexed documents."


class _Resource(BaseModel):
    """Response models keep unknown fields, so a newer server never breaks an older client."""

    model_config = ConfigDict(extra="allow")


class Version(_Resource):
    """``GET /v1/version``."""

    version: str | None = None
    embedding_model: str | None = None
    parser: str | None = None


class KeyInfo(_Resource):
    """The calling key's scope (``GET /v1/me``)."""

    name: str | None = None
    role: str | None = None
    pipelines: list[str] = Field(default_factory=list)


class KeyDefinition(_Resource):
    """A key definition without its secret (``GET /v1/keys``)."""

    name: str
    role: str | None = None
    pipelines: list[str] = Field(default_factory=list)


class Collection(_Resource):
    """A collection (the product UI calls it a pipeline). ``documents`` and ``chunks`` are counts, present when
    the collection is fetched by ID."""

    id: str
    name: str | None = None
    description: str | None = None
    embedding_model: str | None = None
    embedding_dim: int | None = None
    chunk_max_tokens: int | None = None
    chunk_overlap_tokens: int | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    documents: int | None = None
    chunks: int | None = None
    created_at: str | None = None


class DocumentInfo(_Resource):
    """A document. ``status`` is ``processing``, ``ready`` or ``failed`` (then ``error`` says why)."""

    id: str
    collection_id: str | None = None
    source_id: str | None = None
    external_id: str | None = None
    title: str | None = None
    content_type: str | None = None
    content_hash: str | None = None
    bytes: int | None = None
    page_count: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    status: str | None = None
    error: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class ChunkInfo(_Resource):
    id: str
    collection_id: str | None = None
    document_id: str | None = None
    ord: int | None = None
    text: str = ""
    token_count: int | None = None
    page: int | None = None
    section: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Job(_Resource):
    """An ingestion job. ``status`` is ``queued``, ``running``, ``succeeded`` or ``failed``."""

    id: str
    status: str
    collection_id: str | None = None
    kind: str | None = None
    source_id: str | None = None
    document_id: str | None = None
    created_by: str | None = None
    total: int | None = None
    processed: int | None = None
    failed: int | None = None
    error: str | None = None
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None


class UploadResult(_Resource):
    """``document`` and, unless it was a duplicate, the ingestion ``job``."""

    document: DocumentInfo
    job: Job | None = None
    duplicate: bool = False


class SourceInfo(_Resource):
    id: str
    collection_id: str | None = None
    type: str | None = None
    name: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    metadata_rules: list[dict[str, Any]] = Field(default_factory=list)
    metadata_defaults: dict[str, Any] = Field(default_factory=dict)
    delete_missing: bool | None = None
    last_sync_at: str | None = None
    created_at: str | None = None


class QueryLogEntry(_Resource):
    """A row of the query log (``GET /v1/queries``, admin keys)."""

    id: int | str | None = None
    ts: str | None = None
    key_name: str | None = None
    role: str | None = None
    collection_id: str | None = None
    kind: str | None = None
    query: str | None = None
    mode: str | None = None
    filters: dict[str, Any] | None = None
    top_k: int | None = None
    result_count: int | None = None
    latency_ms: int | None = None
    error: str | None = None


_SUCCESS = frozenset({"succeeded"})
_FAILURE = frozenset({"failed"})


def _seg(value: Any) -> str:
    return quote(str(value), safe="")


def _body(**fields: Any) -> dict[str, Any]:
    return {k: v for k, v in fields.items() if v is not None}


def _items(data: Any) -> list[Any]:
    """The rows of a listing: ``{"data": [...]}`` (a bare list is accepted too)."""
    if isinstance(data, list):
        return data
    rows = data.get("data")
    return list(rows) if rows is not None else []


def _page(data: Any, model: type[BaseModel]) -> Page[Any]:
    cursor = data.get("next_cursor") if isinstance(data, Mapping) else None
    return Page(items=[model.model_validate(x) for x in _items(data)], next_cursor=cursor)


# --------------------------------------------------------------------------- wire shapes


def _hit(d: Mapping[str, Any]) -> Hit:
    section = d.get("section")
    metadata = dict(d.get("metadata") or {})
    return Hit(
        chunk_id=str(d.get("chunk_id") or ""),
        document_id=str(d.get("document_id") or ""),
        text=d.get("text") or "",
        score=float(d.get("score") or 0.0),
        document_title=d.get("title"),
        source=metadata.get("source"),
        page=d.get("page"),
        heading_path=[part for part in str(section).split(" > ") if part] if section else [],
        metadata=metadata,
        ranks={str(k): int(v) for k, v in (d.get("ranks") or {}).items()},
        citation=d.get("citation"),
    )


def _usage(d: Mapping[str, Any] | None) -> Usage:
    d = d or {}
    return Usage(
        input_tokens=int(d.get("prompt_tokens", 0) or 0),
        output_tokens=int(d.get("completion_tokens", 0) or 0),
        model_calls=1 if d else 0,
    )


def _marker(value: Any) -> int:
    """``"[1]"`` (the service) or ``1`` -> ``1``."""
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else 0


def parse_query_result(data: Mapping[str, Any], query: str) -> QueryResult:
    """``{query, mode, results: [...], took_ms}`` -> ``QueryResult`` (``results`` become ``hits``)."""
    return QueryResult(
        query=data.get("query", query),
        hits=[_hit(h) for h in data.get("results") or []],
        mode=data.get("mode"),
        took_ms=data.get("took_ms"),
    )


def parse_answer(data: Mapping[str, Any], question: str) -> Answer:
    """``{answer, citations: [{marker: "[1]", ...}], retrieved, model, usage, took_ms}`` -> ``Answer``."""
    citations = [
        Citation(
            marker=_marker(c.get("marker")),
            chunk_id=str(c.get("chunk_id") or ""),
            document_id=str(c.get("document_id") or ""),
            document_title=c.get("title"),
            page=c.get("page"),
            citation=c.get("citation"),
        )
        for c in data.get("citations") or []
    ]
    text = data.get("answer", "")
    return Answer(
        question=question,
        answer=text,
        citations=citations,
        hits=[_hit(h) for h in data.get("retrieved") or []],
        model=data.get("model"),
        usage=_usage(data.get("usage")),
        refused=not citations and text.strip() == CANNOT_FIND,
    )


def _unpack_zip(data: bytes, dest: str | Path) -> None:
    root = Path(dest).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.infolist():
            target = (root / member.filename).resolve()
            if root != target and root not in target.parents:
                raise ValueError(f"refusing to unpack '{member.filename}' outside {root}")
        zf.extractall(root)


# --------------------------------------------------------------------------- collection ids


class _CollectionIds:
    """Turns a collection name into its ID (``col_...``); IDs pass through. Looked up once, then remembered."""

    def __init__(self, transport: Transport) -> None:
        self._t = transport
        self._ids: dict[str, str] = {}

    def remember(self, collection: Collection) -> None:
        if collection.name:
            self._ids[collection.name] = collection.id

    def forget(self, name_or_id: str) -> None:
        self._ids = {n: i for n, i in self._ids.items() if n != name_or_id and i != name_or_id}

    async def resolve(self, name_or_id: str) -> str:
        if name_or_id.startswith("col_"):
            return name_or_id
        if name_or_id in self._ids:
            return self._ids[name_or_id]
        cursor: str | None = None
        while True:
            data = await self._t.json("GET", "/v1/collections", params={"limit": 200, "cursor": cursor})
            page = _page(data, Collection)
            for collection in page.items:
                self.remember(collection)
            if name_or_id in self._ids:
                return self._ids[name_or_id]
            if not page.next_cursor:
                break
            cursor = page.next_cursor
        raise NotFoundError(404, "COLLECTION_NOT_FOUND", f"No collection '{name_or_id}'")


class _Api:
    def __init__(self, transport: Transport, ids: _CollectionIds) -> None:
        self._t = transport
        self._ids = ids

    async def _c(self, collection: str) -> str:
        return _seg(await self._ids.resolve(collection))


class CollectionsAPI(_Api):
    async def create(
        self,
        name: str,
        description: str | None = None,
        chunk_max_tokens: int | None = None,
        chunk_overlap_tokens: int | None = None,
        settings: dict[str, Any] | None = None,
    ) -> Collection:
        data = await self._t.json(
            "POST",
            "/v1/collections",
            json=_body(
                name=name,
                description=description,
                chunk_max_tokens=chunk_max_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                settings=settings,
            ),
        )
        collection = Collection.model_validate(data)
        self._ids.remember(collection)
        return collection

    async def list(self, limit: int = 50, cursor: str | None = None) -> Page[Collection]:
        page: Page[Collection] = _page(
            await self._t.json("GET", "/v1/collections", params={"limit": limit, "cursor": cursor}), Collection
        )
        for collection in page.items:
            self._ids.remember(collection)
        return page

    async def get(self, id: str) -> Collection:
        return Collection.model_validate(await self._t.json("GET", f"/v1/collections/{await self._c(id)}"))

    async def update(
        self,
        id: str,
        name: str | None = None,
        description: str | None = None,
        settings: dict[str, Any] | None = None,
    ) -> Collection:
        """``PATCH``. The service updates ``description`` and ``settings`` (retrieval and answer defaults); the
        chunking settings and the embedding model are fixed at creation (409 ``REINDEX_REQUIRED``)."""
        data = await self._t.json(
            "PATCH",
            f"/v1/collections/{await self._c(id)}",
            json=_body(name=name, description=description, settings=settings),
        )
        return Collection.model_validate(data)

    async def delete(self, id: str) -> None:
        await self._t.json("DELETE", f"/v1/collections/{await self._c(id)}")
        self._ids.forget(id)

    async def export(
        self,
        id: str,
        dest: str | Path | None = None,
        include_documents: bool = False,
        include_queries: bool = False,
    ) -> bytes:
        """The project export (a zip). ``include_documents`` adds the stored originals (413 ``EXPORT_TOO_LARGE``
        over the service's limit); ``include_queries`` adds recent query texts. With ``dest`` the project is
        also unpacked there."""
        response = await self._t.request(
            "POST",
            f"/v1/collections/{await self._c(id)}/export",
            params={
                "include_documents": True if include_documents else None,
                "include_queries": True if include_queries else None,
            },
            headers={"Accept": "application/zip, application/octet-stream"},
        )
        if dest is not None:
            _unpack_zip(response.content, dest)
        return response.content


class DocumentsAPI(_Api):
    async def upload(
        self,
        collection_id: str,
        file: bytes | str | Path | BinaryIO,
        filename: str | None = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        external_id: str | None = None,
    ) -> UploadResult:
        """Upload a file (bytes, a path or a file object). ``metadata`` is sent as a JSON object string; the
        service stores strings and lists of strings (numbers become their string form, anything else is a 422).
        An identical file returns the existing document with ``duplicate=True``; a new version under the same
        ``external_id`` replaces the document in place."""
        if isinstance(file, (str, Path)):
            path = Path(file)
            content = path.read_bytes()
            filename = filename or path.name
        elif isinstance(file, (bytes, bytearray)):
            content = bytes(file)
        else:
            content = file.read()
            filename = filename or (getattr(file, "name", None) and Path(str(file.name)).name)
        from atliq.rag.stages.sources import guess_content_type

        name = filename or "document"
        fields: dict[str, str] = {}
        if title is not None:
            fields["title"] = title
        if metadata is not None:
            fields["metadata"] = json.dumps(metadata)
        if external_id is not None:
            fields["external_id"] = external_id
        data = await self._t.json(
            "POST",
            f"/v1/collections/{await self._c(collection_id)}/documents",
            files={"file": (name, content, guess_content_type(name))},
            data=fields or None,
        )
        return UploadResult.model_validate(data)

    async def list(
        self,
        collection_id: str,
        status: str | None = None,
        source_id: str | None = None,
        filters: Mapping[str, str] | None = None,
        limit: int = 50,
        cursor: str | None = None,
    ) -> Page[DocumentInfo]:
        """``filters`` are equality pairs on document metadata, sent as ``filter.<key>=<value>``."""
        params: dict[str, Any] = {"status": status, "source_id": source_id, "limit": limit, "cursor": cursor}
        for key, value in (filters or {}).items():
            if isinstance(value, (Mapping, list, tuple, set)):
                raise TypeError(f"document list filters are equality pairs (filter.{key}=<value>), got {value!r}")
            params[f"filter.{key}"] = value if isinstance(value, str) else json.dumps(value)
        data = await self._t.json("GET", f"/v1/collections/{await self._c(collection_id)}/documents", params=params)
        return _page(data, DocumentInfo)

    async def get(self, collection_id: str, document_id: str) -> DocumentInfo:
        data = await self._t.json(
            "GET", f"/v1/collections/{await self._c(collection_id)}/documents/{_seg(document_id)}"
        )
        return DocumentInfo.model_validate(data)

    async def delete(self, collection_id: str, document_id: str) -> None:
        await self._t.json("DELETE", f"/v1/collections/{await self._c(collection_id)}/documents/{_seg(document_id)}")

    async def chunks(
        self, collection_id: str, document_id: str, limit: int = 50, cursor: str | None = None
    ) -> Page[ChunkInfo]:
        """The document's chunks in order."""
        data = await self._t.json(
            "GET",
            f"/v1/collections/{await self._c(collection_id)}/documents/{_seg(document_id)}/chunks",
            params={"limit": limit, "cursor": cursor},
        )
        return _page(data, ChunkInfo)

    async def reindex(self, collection_id: str, document_id: str) -> Job:
        """Re-chunk and re-embed the stored file; returns the job."""
        data = await self._t.json(
            "POST", f"/v1/collections/{await self._c(collection_id)}/documents/{_seg(document_id)}/reindex"
        )
        return Job.model_validate(data)


class SourcesAPI(_Api):
    async def create(
        self,
        collection_id: str,
        type: str,
        name: str,
        config: dict[str, Any],
        metadata_rules: list[dict[str, Any]] | None = None,
        metadata_defaults: dict[str, Any] | None = None,
        delete_missing: bool | None = None,
    ) -> SourceInfo:
        """A recurring source: ``folder`` (``{path, include[], exclude[]}``) or ``crawl`` (``{base_url, max_pages,
        max_depth, same_origin, include[]}``). ``metadata_rules`` is a list of ``{"path_regex", "set"}``."""
        data = await self._t.json(
            "POST",
            f"/v1/collections/{await self._c(collection_id)}/sources",
            json=_body(
                type=type,
                name=name,
                config=config,
                metadata_rules=metadata_rules,
                metadata_defaults=metadata_defaults,
                delete_missing=delete_missing,
            ),
        )
        return SourceInfo.model_validate(data)

    async def list(self, collection_id: str, limit: int = 50, cursor: str | None = None) -> Page[SourceInfo]:
        data = await self._t.json(
            "GET",
            f"/v1/collections/{await self._c(collection_id)}/sources",
            params={"limit": limit, "cursor": cursor},
        )
        return _page(data, SourceInfo)

    async def delete(self, collection_id: str, source_id: str) -> None:
        await self._t.json("DELETE", f"/v1/collections/{await self._c(collection_id)}/sources/{_seg(source_id)}")

    async def sync(self, collection_id: str, source_id: str) -> Job:
        """Enqueue a sync; returns the job."""
        data = await self._t.json(
            "POST", f"/v1/collections/{await self._c(collection_id)}/sources/{_seg(source_id)}/sync"
        )
        return Job.model_validate(data)


class JobsAPI(_Api):
    async def get(self, id: str) -> Job:
        return Job.model_validate(await self._t.json("GET", f"/v1/jobs/{_seg(id)}"))

    async def list(
        self, collection_id: str | None = None, status: str | None = None, limit: int = 50, cursor: str | None = None
    ) -> Page[Job]:
        cid = await self._ids.resolve(collection_id) if collection_id else None
        data = await self._t.json(
            "GET", "/v1/jobs", params={"collection_id": cid, "status": status, "limit": limit, "cursor": cursor}
        )
        return _page(data, Job)

    async def wait(self, id: str, timeout: float = 300.0, poll_interval: float = 1.0) -> Job:
        """Poll until the job is ``succeeded``. Raises ``JobFailed`` if it ``failed`` and ``RunTimeout`` if
        ``timeout`` seconds pass first."""
        clock = self._t.clock
        deadline = clock.monotonic() + timeout
        while True:
            job = await self.get(id)
            status = job.status.lower()
            if status in _SUCCESS:
                return job
            if status in _FAILURE:
                raise JobFailed(job.error or f"job {id} failed", job)
            remaining = deadline - clock.monotonic()
            if remaining <= 0:
                raise RunTimeout(f"job {id} still {job.status} after {timeout:g}s")
            await clock.sleep(min(poll_interval, remaining))


class QueriesAPI(_Api):
    async def list(self, limit: int = 50, cursor: str | None = None) -> Page[QueryLogEntry]:
        return _page(await self._t.json("GET", "/v1/queries", params={"limit": limit, "cursor": cursor}), QueryLogEntry)


class KeysAPI(_Api):
    async def list(self) -> list[KeyDefinition]:
        return [KeyDefinition.model_validate(x) for x in _items(await self._t.json("GET", "/v1/keys"))]

    async def reload(self) -> None:
        """Re-read the key file. An invalid file is a 422 and the current keys stay in place."""
        await self._t.json("POST", "/v1/keys/reload")


class Client:
    """Client for an Atliq Enterprise RAG service.

    >>> rag = Client(base_url="http://localhost:8701", api_key="...")
    >>> collection = await rag.collections.create("handbook")
    >>> result = await rag.query("handbook", "refund window")

    The key is sent as ``Authorization: Bearer <key>``. Nothing is retried unless ``retry`` is given. Use
    ``rag.sync()`` for a synchronous view of the same client.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str | SecretStr | None = None,
        *,
        timeout_s: float = 30.0,
        retry: RetryPolicy | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._t = Transport(base_url, api_key, timeout_s=timeout_s, client=client, retry=retry)
        self._ids = _CollectionIds(self._t)
        self.collections = CollectionsAPI(self._t, self._ids)
        self.documents = DocumentsAPI(self._t, self._ids)
        self.sources = SourcesAPI(self._t, self._ids)
        self.jobs = JobsAPI(self._t, self._ids)
        self.queries = QueriesAPI(self._t, self._ids)
        self.keys = KeysAPI(self._t, self._ids)

    def __repr__(self) -> str:
        return f"Client(base_url={self._t.base_url!r})"

    async def health(self) -> dict[str, Any]:
        data = await self._t.json("GET", "/health")
        return dict(data or {})

    async def version(self) -> Version:
        return Version.model_validate(await self._t.json("GET", "/v1/version"))

    async def me(self) -> KeyInfo:
        return KeyInfo.model_validate(await self._t.json("GET", "/v1/me"))

    async def query(
        self,
        collection_id: str,
        query: str,
        top_k: int | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
        include_text: bool | None = None,
        *,
        traceparent: str | None = None,
    ) -> QueryResult:
        """``POST .../query``. The service's ``results`` come back as ``QueryResult.hits``."""
        data = await self._t.json(
            "POST",
            f"/v1/collections/{_seg(await self._ids.resolve(collection_id))}/query",
            json=_body(query=query, top_k=top_k, mode=mode, filters=filters, include_text=include_text),
            headers={"traceparent": traceparent} if traceparent else None,
        )
        return parse_query_result(data, query)

    async def answer(
        self,
        collection_id: str,
        question: str,
        top_k: int | None = None,
        mode: str | None = None,
        filters: dict[str, Any] | None = None,
        model: str | None = None,
        instructions: str | None = None,
        *,
        traceparent: str | None = None,
    ) -> Answer:
        """``POST .../answer``: retrieval plus a language model call with numbered citations."""
        data = await self._t.json(
            "POST",
            f"/v1/collections/{_seg(await self._ids.resolve(collection_id))}/answer",
            json=_body(question=question, top_k=top_k, mode=mode, filters=filters, model=model, instructions=instructions),
            headers={"traceparent": traceparent} if traceparent else None,
        )
        return parse_answer(data, question)

    def pipeline(self, name_or_id: str, **kwargs: Any) -> Any:
        """A ``HostedPipeline`` for a collection (no network call). Keyword arguments (``hooks``, ``answerer``,
        ``models``) are passed on."""
        from atliq.rag.hosted import HostedPipeline

        return HostedPipeline(self, name_or_id, **kwargs)

    def sync(self) -> Any:
        """A synchronous view: ``rag.sync().collections.list()``."""
        return SyncProxy(self)

    async def aclose(self) -> None:
        await self._t.aclose()

    async def __aenter__(self) -> Client:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()
