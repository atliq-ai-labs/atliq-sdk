"""Sources: where documents come from."""

from __future__ import annotations

import fnmatch
import inspect
import mimetypes
import re
from collections.abc import AsyncIterator, Callable, Iterable
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from pydantic import Field

from atliq.connectors.base import SourceConnector
from atliq.connectors.config import ConnectorConfig, HealthStatus
from atliq.errors import ConnectorError, NotSpecCompatible
from atliq.rag.protocols import Document
from atliq.rag.stages._base import StageMixin

__all__ = ["CRAWL_USER_AGENT", "BytesSource", "CallableSource", "CrawlSource", "FolderSource", "guess_content_type"]

#: the user agent every crawl request carries (and the one ``robots.txt`` is checked for)
CRAWL_USER_AGENT = "AtliqRAG-Crawler/1.0"
_PAGE_SUFFIXES = ("", ".html", ".htm", ".xhtml")

_EXTRA_TYPES = {
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
    ".log": "text/plain",
    ".csv": "text/csv",
    ".json": "application/json",
    ".html": "text/html",
    ".htm": "text/html",
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def guess_content_type(filename: str, default: str = "application/octet-stream") -> str:
    ext = Path(filename).suffix.lower()
    if ext in _EXTRA_TYPES:
        return _EXTRA_TYPES[ext]
    return mimetypes.guess_type(filename)[0] or default


def _matches_any(rel: str, patterns: Iterable[str]) -> bool:
    name = rel.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(rel, p) or fnmatch.fnmatch(name, p) for p in patterns)


class FolderSource(StageMixin, SourceConnector):
    """Documents from a folder. ``include`` / ``exclude`` are glob patterns matched against the relative path
    (``*`` also crosses ``/``) or the file name. ``source`` and ``external_id`` of each document are the
    relative path, so re-ingesting an edited file replaces the old version."""

    name = "folder"
    version = "1.0.0"
    capabilities = {"documents": "files"}

    class Config(ConnectorConfig):
        path: str
        include: list[str] = Field(default_factory=lambda: ["*"])
        exclude: list[str] = Field(default_factory=list)
        recursive: bool = True

    def __init__(
        self,
        path: str | Path | None = None,
        include: list[str] | None = None,
        exclude: list[str] | None = None,
        recursive: bool = True,
        *,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        cfg = self._make_config(
            config,
            path=str(path) if path is not None else "",
            include=list(include) if include else ["*"],
            exclude=list(exclude or []),
            recursive=recursive,
        )
        super().__init__(cfg)
        self.path = Path(cfg.path)
        self.include: list[str] = cfg.include
        self.exclude: list[str] = cfg.exclude
        self.recursive: bool = cfg.recursive

    async def health(self) -> HealthStatus:
        ok = self.path.is_dir()
        return HealthStatus(ok=ok, detail=None if ok else f"{self.path} is not a directory")

    def _files(self) -> list[tuple[str, Path]]:
        if not self.path.is_dir():
            raise ConnectorError(f"folder source: {self.path} is not a directory")
        walker = self.path.rglob("*") if self.recursive else self.path.glob("*")
        out: list[tuple[str, Path]] = []
        for file in sorted(walker):
            if not file.is_file():
                continue
            rel = file.relative_to(self.path).as_posix()
            if _matches_any(rel, self.exclude) or not _matches_any(rel, self.include):
                continue
            out.append((rel, file))
        return out

    async def items(self) -> AsyncIterator[Document]:
        for rel, file in self._files():
            yield Document(
                content=file.read_bytes(),
                content_type=guess_content_type(rel),
                filename=file.name,
                source=rel,
                external_id=rel,
            )


def _compile_include(pattern: str) -> re.Pattern[str] | None:
    """``include`` entries are globs; one that is also a valid regular expression is matched as one too."""
    try:
        return re.compile(pattern)
    except re.error:
        return None


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            for key, value in attrs:
                if key == "href" and value:
                    self.links.append(value)


class CrawlSource(StageMixin, SourceConnector):
    """Crawl pages starting at ``base_url``: breadth first, at most ``max_pages`` pages and ``max_depth`` link
    hops, same origin only unless ``same_origin=False``. It follows every link it may (including the file lists
    that web-server directory indexes produce) and keeps the files whose names match ``include`` (globs such as
    ``*.pdf``, or regular expressions, matched against the URL path; no ``include`` keeps everything).
    ``external_id`` is the URL path and ``source`` the URL. Requests carry a fixed user agent and ``robots.txt``
    is honoured. Network calls happen only while iterating."""

    name = "crawl"
    version = "1.0.0"
    capabilities = {"documents": "web"}

    class Config(ConnectorConfig):
        base_url: str
        max_pages: int = 200
        max_depth: int = 3
        same_origin: bool = True
        include: list[str] = Field(default_factory=list)
        timeout_s: float = 15.0

    def __init__(
        self,
        base_url: str = "",
        max_pages: int = 200,
        max_depth: int = 3,
        same_origin: bool = True,
        include: list[str] | None = None,
        *,
        timeout_s: float = 15.0,
        client: httpx.AsyncClient | None = None,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        cfg = self._make_config(
            config,
            base_url=base_url,
            max_pages=max_pages,
            max_depth=max_depth,
            same_origin=same_origin,
            include=list(include or []),
            timeout_s=timeout_s,
        )
        super().__init__(cfg)
        self.base_url: str = cfg.base_url
        self.max_pages: int = cfg.max_pages
        self.max_depth: int = cfg.max_depth
        self.same_origin: bool = cfg.same_origin
        self.include: list[str] = cfg.include
        self._include = [_compile_include(p) for p in cfg.include]
        self.timeout_s: float = cfg.timeout_s
        self._client = client

    def _reachable(self, url: str, root: str) -> bool:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        return not self.same_origin or parsed.netloc == urlparse(root).netloc

    def _kept(self, path: str) -> bool:
        """Whether a file at this URL path is one of the documents (``include``)."""
        if not self._include:
            return True
        name = path.rsplit("/", 1)[-1]
        return any(
            (regex is not None and regex.search(path)) or fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(name, pattern)
            for pattern, regex in zip(self.include, self._include, strict=True)
        )

    async def _robots(self, client: httpx.AsyncClient, root: str) -> RobotFileParser | None:
        parsed = urlparse(root)
        try:
            response = await client.get(
                f"{parsed.scheme}://{parsed.netloc}/robots.txt", timeout=self.timeout_s, headers={"User-Agent": CRAWL_USER_AGENT}
            )
        except httpx.HTTPError:
            return None
        if response.status_code != 200:
            return None
        parser = RobotFileParser()
        parser.parse(response.text.splitlines())
        return parser

    async def items(self) -> AsyncIterator[Document]:
        root = self.base_url
        seen: set[str] = set()
        queue: list[tuple[str, int]] = [(root, 0)]
        owns = self._client is None
        client = self._client or httpx.AsyncClient(follow_redirects=True)
        headers = {"User-Agent": CRAWL_USER_AGENT}
        pages = 0
        try:
            robots = await self._robots(client, root)
            while queue and pages < self.max_pages:
                url, depth = queue.pop(0)
                url = urldefrag(url)[0]
                if url in seen:
                    continue
                seen.add(url)
                path = urlparse(url).path or "/"
                suffix = Path(path).suffix.lower()
                if robots is not None and not robots.can_fetch(CRAWL_USER_AGENT, url):
                    continue
                if url != root and not self._kept(path) and suffix not in _PAGE_SUFFIXES and not path.endswith("/"):
                    continue  # a file that is not wanted: do not even fetch it
                response = await client.get(url, timeout=self.timeout_s, headers=headers)
                if response.status_code >= 400:
                    continue
                ctype = response.headers.get("content-type", "text/html").split(";")[0].strip().lower()
                pages += 1
                filename = path.rsplit("/", 1)[-1] or "index.html"
                if url == root or self._kept(path):
                    yield Document(
                        content=response.content,
                        content_type=guess_content_type(filename, ctype) if ctype in ("", "application/octet-stream") else ctype,
                        filename=filename,
                        source=url,
                        external_id=path,
                    )
                if "html" in ctype and depth < self.max_depth:
                    parser = _LinkParser()
                    parser.feed(response.text)
                    for href in parser.links:
                        nxt = urldefrag(urljoin(url, href))[0]
                        if nxt not in seen and self._reachable(nxt, root):
                            queue.append((nxt, depth + 1))
        finally:
            if owns:
                await client.aclose()


class BytesSource(StageMixin, SourceConnector):
    """In-memory content: ``BytesSource(b"...", filename="a.md")``, a ``Document``, or a list of them."""

    name = "bytes"
    version = "1.0.0"
    capabilities = {"documents": "memory"}

    class Config(ConnectorConfig):
        content: bytes | str | list[Any] = b""
        filename: str = "document.txt"
        content_type: str | None = None
        title: str | None = None
        external_id: str | None = None
        metadata: dict[str, Any] = Field(default_factory=dict)

    def __init__(
        self,
        content: bytes | str | Document | list[Any] = b"",
        filename: str = "document.txt",
        content_type: str | None = None,
        *,
        title: str | None = None,
        external_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        cfg = self._make_config(
            config,
            content=content if not isinstance(content, Document) else [content],
            filename=filename,
            content_type=content_type,
            title=title,
            external_id=external_id,
            metadata=dict(metadata or {}),
        )
        super().__init__(cfg)
        self._cfg = cfg

    def to_spec(self) -> dict[str, Any]:
        raise NotSpecCompatible("sources", "an in-memory source cannot be written to a spec")

    async def items(self) -> AsyncIterator[Document]:
        cfg = self._cfg
        content = cfg.content
        entries = content if isinstance(content, list) else [content]
        for entry in entries:
            if isinstance(entry, Document):
                yield entry
            else:
                yield Document(
                    content=entry,
                    content_type=cfg.content_type or guess_content_type(cfg.filename, "text/plain"),
                    filename=cfg.filename,
                    title=cfg.title,
                    external_id=cfg.external_id,
                    metadata=dict(cfg.metadata),
                )


class CallableSource(SourceConnector):
    """A source from a function returning documents (a list, an iterator or an async iterator)."""

    name = "callable"
    version = "1.0.0"

    def __init__(self, fn: Callable[[], Any]) -> None:
        super().__init__()
        self.fn = fn

    def to_spec(self) -> dict[str, Any]:
        raise NotSpecCompatible("sources", "a callable source cannot be written to a spec")

    async def items(self) -> AsyncIterator[Document]:
        result = self.fn()
        if inspect.isawaitable(result):
            result = await result
        if hasattr(result, "__aiter__"):
            async for doc in result:
                yield doc
        else:
            for doc in result:
                yield doc
