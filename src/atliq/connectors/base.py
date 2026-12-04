"""Connector base classes.

A connector is a class that implements one of the SDK's extension interfaces (a *kind*), declares its
identity and configuration, and has a lifecycle. The base class provides the behaviour contract of 10.4:

* every kind-method call is wrapped in a span ``atliq.connector {kind}.{name}`` (name, version, outcome);
* ``setup`` runs (idempotently) before first use;
* transport failures become ``ConnectorError(message, retryable)``; other errors are never swallowed;
* each async method has a synchronous wrapper: ``retrieve_sync(...)`` for ``retrieve(...)``.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import threading
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Coroutine, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar

import httpx
from opentelemetry import trace

from atliq.connectors.config import ConnectorConfig, HealthStatus
from atliq.errors import ConfigurationError, ConnectorError
from atliq.tracing.attributes import CONNECTOR_KIND, CONNECTOR_NAME, CONNECTOR_OUTCOME, CONNECTOR_VERSION
from atliq.version import __version__

if TYPE_CHECKING:
    from atliq.agents.models.base import Message, ModelDelta, ModelResponse, ModelSettings, ToolSpec
    from atliq.agents.tools import Tool
    from atliq.guardrails.base import GuardrailResult
    from atliq.guardrails.context import GuardrailContext
    from atliq.rag.protocols import Block, Chunk, Document, Hit, PipelineContext

__all__ = [
    "ChunkerConnector",
    "Connector",
    "ConnectorConfig",
    "EmbedderConnector",
    "GuardrailConnector",
    "HealthStatus",
    "IndexConnector",
    "ModelConnector",
    "ParserConnector",
    "RerankerConnector",
    "RetrieverConnector",
    "SourceConnector",
    "Toolkit",
    "run_sync",
]

T = TypeVar("T")
C = TypeVar("C", bound="Connector")


def run_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine to completion from synchronous code (also when a loop is already running)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    box: dict[str, Any] = {}

    def runner() -> None:
        try:
            box["value"] = asyncio.run(coro)
        except BaseException as exc:  # pragma: no cover - re-raised below
            box["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]  # type: ignore[no-any-return]


def _translate(exc: BaseException) -> BaseException:
    """Transport failures become ``ConnectorError``; everything else is passed through untouched."""
    if isinstance(exc, (ConnectorError, asyncio.CancelledError)):
        return exc
    if isinstance(exc, httpx.TimeoutException):
        return ConnectorError(f"timeout: {exc}", retryable=True)
    if isinstance(exc, httpx.TransportError):
        return ConnectorError(f"connection failed: {exc}", retryable=True)
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return ConnectorError(f"HTTP {status}: {exc}", retryable=status == 429 or status >= 500)
    return exc


class Connector:
    """Base of all connectors. Subclasses set ``name``, ``version``, ``sdk_compat``, ``capabilities`` and a
    nested ``Config`` (a :class:`ConnectorConfig`)."""

    kind: ClassVar[str] = ""
    #: Identity of the connector. A plain attribute (not a ClassVar) so that a connector that also is a
    #: ``Model`` can hold the model name on the instance; ``connector_name`` then carries the identity.
    name: str = ""
    #: Registered name when ``name`` is used for something else on instances (see ``OpenAICompatible``).
    connector_name: ClassVar[str] = ""
    version: ClassVar[str] = "0.0.0"
    sdk_compat: ClassVar[str] = ">=1.0,<2"
    capabilities: ClassVar[dict[str, Any]] = {}

    class Config(ConnectorConfig):
        pass

    #: Methods wrapped with tracing, setup-before-use and error translation (set by each kind).
    _traced: ClassVar[tuple[str, ...]] = ()
    #: Whether a traced *synchronous* method first runs ``setup`` (through ``run_sync``) when it has not run.
    _auto_setup_sync: ClassVar[bool] = True

    @classmethod
    def identity(cls) -> str:
        """The name this connector is registered under (``connector_name`` or ``name``)."""
        return cls.connector_name or cls.name

    @classmethod
    def from_config(cls: type[C], config: ConnectorConfig) -> C:
        """Build an instance from a validated ``Config``. Used by ``registry.create``.

        Classes that keep the inherited ``__init__`` receive the config; classes with their own signature
        receive the config fields as keyword arguments (or ``config=`` when they take a ``config``
        parameter). Override for anything more special.
        """
        init = cls.__init__
        if init is Connector.__init__:
            return cls(config)
        params = inspect.signature(init).parameters
        if "config" in params:
            return cls(config=config)
        accepts_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        fields = {f: getattr(config, f) for f in type(config).model_fields}
        kwargs = fields if accepts_any else {k: v for k, v in fields.items() if k in params}
        dropped = [k for k in config.model_fields_set if k not in kwargs]
        if dropped:
            raise ConfigurationError(
                f"{cls.__name__} does not accept the configuration field(s) {', '.join(sorted(dropped))}",
                "INVALID_CONNECTOR_CONFIG",
            )
        return cls(**kwargs)

    def __init__(self, config: ConnectorConfig | dict[str, Any] | None = None, **kwargs: Any) -> None:
        if isinstance(config, ConnectorConfig):
            self.config = config
        else:
            data = {**(config or {}), **kwargs}
            self.config = self.Config(**data)
        self._setup_done = False
        self._setup_lock: asyncio.Lock | None = None

    # -- lifecycle -------------------------------------------------------------------------------

    async def setup(self) -> None:
        """Open clients and connections. Must be idempotent; called before first use."""

    async def health(self) -> HealthStatus:
        return HealthStatus(ok=True)

    async def close(self) -> None:
        """Release resources. Safe to call more than once."""

    async def _ensure_setup(self) -> None:
        if self._setup_done:
            return
        if self._setup_lock is None:
            self._setup_lock = asyncio.Lock()
        async with self._setup_lock:
            if not self._setup_done:
                await self.setup()
                self._setup_done = True

    async def ensure_setup(self) -> None:
        """Run ``setup`` once (idempotent); called automatically before the first use."""
        await self._ensure_setup()

    async def __aenter__(self) -> Any:
        await self._ensure_setup()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()
        self._setup_done = False

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.config!r})"

    # -- synchronous wrappers ----------------------------------------------------------------------

    def __getattr__(self, attr: str) -> Any:
        if attr.endswith("_sync"):
            base = attr[: -len("_sync")]
            target = getattr(type(self), base, None)
            if target is not None and callable(target) and not attr.startswith("_"):
                bound = getattr(self, base)
                if inspect.isasyncgenfunction(target):

                    def run_gen(*a: Any, **kw: Any) -> list[Any]:
                        async def collect() -> list[Any]:
                            return [x async for x in bound(*a, **kw)]

                        return run_sync(collect())

                    return run_gen
                if asyncio.iscoroutinefunction(target):
                    return lambda *a, **kw: run_sync(bound(*a, **kw))
                return bound
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {attr!r}")

    # -- tracing wrapper -------------------------------------------------------------------------

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for method in cls._traced:
            fn = cls.__dict__.get(method)
            if fn is None or getattr(fn, "__atliq_wrapped__", False) or getattr(fn, "__isabstractmethod__", False):
                continue
            setattr(cls, method, _wrap(fn))
        # ``setup`` is idempotent and ``close`` resets it, whatever the subclass does
        setup_fn = cls.__dict__.get("setup")
        if setup_fn is not None and asyncio.iscoroutinefunction(setup_fn) and not getattr(setup_fn, "__atliq_wrapped__", False):
            setattr(cls, "setup", _wrap_setup(setup_fn))  # noqa: B010
        close_fn = cls.__dict__.get("close")
        if close_fn is not None and asyncio.iscoroutinefunction(close_fn) and not getattr(close_fn, "__atliq_wrapped__", False):
            setattr(cls, "close", _wrap_close(close_fn))  # noqa: B010

    def _span_attributes(self) -> dict[str, Any]:
        return {
            CONNECTOR_KIND: self.kind,
            CONNECTOR_NAME: type(self).identity(),
            CONNECTOR_VERSION: self.version,
        }


def _tracer() -> trace.Tracer:
    return trace.get_tracer("atliq.connectors", __version__)


def _wrap_setup(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    async def setup_wrapper(self: Connector) -> None:
        if getattr(self, "_setup_done", False):
            return
        await fn(self)
        self._setup_done = True

    setup_wrapper.__atliq_wrapped__ = True  # type: ignore[attr-defined]
    return setup_wrapper


def _wrap_close(fn: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(fn)
    async def close_wrapper(self: Connector) -> None:
        try:
            await fn(self)
        finally:
            self._setup_done = False

    close_wrapper.__atliq_wrapped__ = True  # type: ignore[attr-defined]
    return close_wrapper


def _wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
    if inspect.isasyncgenfunction(fn):

        @functools.wraps(fn)
        async def gen_wrapper(self: Connector, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            await self._ensure_setup()
            with _tracer().start_as_current_span(
                f"atliq.connector {self.kind}.{type(self).identity()}", attributes=self._span_attributes()
            ) as span:
                try:
                    async for item in fn(self, *args, **kwargs):
                        yield item
                    span.set_attribute(CONNECTOR_OUTCOME, "ok")
                except BaseException as exc:
                    span.set_attribute(CONNECTOR_OUTCOME, "error")
                    translated = _translate(exc)
                    if translated is exc:
                        raise
                    raise translated from exc

        gen_wrapper.__atliq_wrapped__ = True  # type: ignore[attr-defined]
        return gen_wrapper

    if asyncio.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def wrapper(self: Connector, *args: Any, **kwargs: Any) -> Any:
            await self._ensure_setup()
            with _tracer().start_as_current_span(
                f"atliq.connector {self.kind}.{type(self).identity()}", attributes=self._span_attributes()
            ) as span:
                try:
                    result = await fn(self, *args, **kwargs)
                    span.set_attribute(CONNECTOR_OUTCOME, "ok")
                    return result
                except BaseException as exc:
                    span.set_attribute(CONNECTOR_OUTCOME, "error")
                    translated = _translate(exc)
                    if translated is exc:
                        raise
                    raise translated from exc

        wrapper.__atliq_wrapped__ = True  # type: ignore[attr-defined]
        return wrapper

    @functools.wraps(fn)
    def sync_wrapper(self: Connector, *args: Any, **kwargs: Any) -> Any:
        # CPU-bound kinds (parser, chunker) are synchronous; setup is awaited through run_sync
        if not self._setup_done and self._auto_setup_sync:
            run_sync(self._ensure_setup())
        with _tracer().start_as_current_span(
            f"atliq.connector {self.kind}.{type(self).identity()}", attributes=self._span_attributes()
        ) as span:
            try:
                result = fn(self, *args, **kwargs)
                span.set_attribute(CONNECTOR_OUTCOME, "ok")
                return result
            except BaseException as exc:
                span.set_attribute(CONNECTOR_OUTCOME, "error")
                translated = _translate(exc)
                if translated is exc:
                    raise
                raise translated from exc

    sync_wrapper.__atliq_wrapped__ = True  # type: ignore[attr-defined]
    return sync_wrapper


# --------------------------------------------------------------------------- kinds


class SourceConnector(Connector, ABC):
    """Yields documents to ingest."""

    kind = "source"
    _traced = ("items",)

    @abstractmethod
    def items(self) -> AsyncIterator[Document]: ...


class ParserConnector(Connector, ABC):
    kind = "parser"
    _traced = ("parse",)

    @abstractmethod
    def parse(self, content: bytes, content_type: str, filename: str) -> list[Block]: ...


class ChunkerConnector(Connector, ABC):
    kind = "chunker"
    _traced = ("chunk",)

    @abstractmethod
    def chunk(self, blocks: list[Block], settings: dict[str, Any] | None = None) -> list[Chunk]: ...


class EmbedderConnector(Connector, ABC):
    kind = "embedder"
    _traced = ("embed_passages", "embed_query")
    dimensions: int

    @abstractmethod
    async def embed_passages(self, texts: list[str]) -> list[list[float]]: ...

    @abstractmethod
    async def embed_query(self, text: str) -> list[float]: ...


class IndexConnector(Connector, ABC):
    kind = "index"
    _traced = ("upsert", "delete", "vector_search", "keyword_search", "get")

    @abstractmethod
    async def upsert(self, document: Document, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    @abstractmethod
    async def delete(self, document_id: str) -> None: ...

    @abstractmethod
    async def vector_search(
        self, embedding: list[float], top_k: int, filters: dict[str, Any] | None = None
    ) -> list[Hit]: ...

    @abstractmethod
    async def keyword_search(
        self, query: str, top_k: int, filters: dict[str, Any] | None = None
    ) -> list[Hit]: ...

    @abstractmethod
    async def get(self, chunk_id: str) -> Hit | None: ...


class RetrieverConnector(Connector, ABC):
    """Retrievers return ``Hit``s ordered by descending score, honour ``top_k``, and apply the filter
    conditions they declare in ``capabilities["filters"]``; a filter they cannot honour raises
    ``ConnectorError`` instead of being ignored."""

    kind = "retriever"
    _traced = ("retrieve",)

    @abstractmethod
    async def retrieve(
        self, queries: list[str], filters: dict[str, Any] | None, top_k: int, ctx: PipelineContext | None
    ) -> list[Hit]: ...


class RerankerConnector(Connector, ABC):
    kind = "reranker"
    _traced = ("rerank",)

    @abstractmethod
    async def rerank(self, query: str, hits: list[Hit], ctx: PipelineContext | None) -> list[Hit]: ...


class ModelConnector(Connector, ABC):
    """The ``Model`` protocol as a connector."""

    kind = "model"
    _traced = ("request", "stream")

    @abstractmethod
    async def request(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> ModelResponse: ...

    @abstractmethod
    def stream(
        self, messages: list[Message], tools: list[ToolSpec], settings: ModelSettings
    ) -> AsyncIterator[ModelDelta]: ...


class Toolkit(Connector, ABC):
    """Provides tools. ``setup`` may discover them (MCP); ``tools()`` returns what was discovered."""

    kind = "toolkit"
    _traced = ("tools",)
    # tools() must not start a temporary event loop to discover tools: call ``await toolkit.ensure_setup()``
    _auto_setup_sync = False

    @abstractmethod
    def tools(self) -> Sequence[Tool]: ...


class GuardrailConnector(Connector, ABC):
    kind = "guardrail"
    _traced = ("check",)

    @abstractmethod
    async def check(self, ctx: GuardrailContext, payload: Any) -> GuardrailResult: ...

