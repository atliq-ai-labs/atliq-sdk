"""Embedders: text to vectors."""

from __future__ import annotations

import asyncio
import hashlib
import itertools
import math
import struct
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import Field, SecretStr

from atliq.connectors.base import EmbedderConnector
from atliq.connectors.config import ConnectorConfig, HealthStatus
from atliq.errors import ConnectorError, NotSpecCompatible
from atliq.rag.engine.query import QUERY_PREFIX
from atliq.rag.stages._base import StageMixin
from atliq.rag.util import call_maybe_async, count_tokens, tokenize

__all__ = [
    "CallableEmbedder",
    "FastEmbedEmbedder",
    "HashEmbedder",
    "OpenAICompatibleEmbedder",
    "cosine",
    "normalize_vector",
]

KNOWN_DIMENSIONS = {
    "BAAI/bge-small-en-v1.5": 384,
    "BAAI/bge-base-en-v1.5": 768,
    "BAAI/bge-large-en-v1.5": 1024,
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "nomic-ai/nomic-embed-text-v1.5": 768,
    "intfloat/multilingual-e5-large": 1024,
}

#: input limit in tokens per model (anything unlisted counts as 512)
KNOWN_MAX_TOKENS = {
    "sentence-transformers/all-MiniLM-L6-v2": 256,
    "nomic-ai/nomic-embed-text-v1.5": 8192,
}
DEFAULT_MAX_TOKENS = 512


def normalize_vector(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else list(vec)


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity (0 when either vector is all zeros)."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


class HashEmbedder(StageMixin, EmbedderConnector):
    """Deterministic signed feature hashing of word unigrams and bigrams: no model, no network.

    Texts that share words get similar vectors, which is enough for offline demos, tests and CI. It is not a
    substitute for a real embedding model.
    """

    name = "hash"
    version = "1.0.0"
    capabilities = {"offline": True}

    class Config(ConnectorConfig):
        dimensions: int = Field(default=256, ge=8, le=4096)

    def __init__(self, dimensions: int = 256, *, config: ConnectorConfig | dict[str, Any] | None = None) -> None:
        cfg = self._make_config(config, dimensions=dimensions)
        super().__init__(cfg)
        self.dimensions = cfg.dimensions

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = tokenize(text)
        grams = tokens + [f"{a}_{b}" for a, b in itertools.pairwise(tokens)]
        for gram in grams:
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            (value,) = struct.unpack("<Q", digest)
            vec[value % self.dimensions] += 1.0 if (value >> 63) & 1 else -1.0
            if "_" not in gram:
                vec[(value >> 20) % self.dimensions] += 0.5
        return normalize_vector(vec)

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FastEmbedEmbedder(StageMixin, EmbedderConnector):
    """Local ONNX embeddings with ``fastembed`` (extra ``rag``). The model downloads on first use.

    Passages are embedded without a prefix, in batches of 32; queries get ``query_prefix`` (for the BGE models
    ``"Represent this sentence for searching relevant passages: "``, none for other models unless given); the
    vectors are L2-normalized. ``count_tokens`` uses the model's own tokenizer, so chunk sizes are measured the
    way the model sees them, and ``max_input_tokens`` is the model's input limit.
    """

    name = "fastembed"
    version = "1.0.0"
    capabilities = {"offline": "after first download"}

    class Config(ConnectorConfig):
        model: str = "BAAI/bge-small-en-v1.5"
        batch_size: int = 32
        query_prefix: str | None = None

    def __init__(
        self,
        model: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        query_prefix: str | None = None,
        *,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        cfg = self._make_config(config, model=model, batch_size=batch_size, query_prefix=query_prefix)
        super().__init__(cfg)
        self.model_name: str = cfg.model
        self.batch_size: int = cfg.batch_size
        self.dimensions = KNOWN_DIMENSIONS.get(cfg.model, 0)
        self.max_input_tokens: int = KNOWN_MAX_TOKENS.get(cfg.model, DEFAULT_MAX_TOKENS)
        if cfg.query_prefix is not None:
            self.query_prefix: str = cfg.query_prefix
        else:
            self.query_prefix = QUERY_PREFIX if "bge" in cfg.model.lower() else ""
        self._engine: Any = None
        self._tokenizer: Any = None

    async def setup(self) -> None:
        if self._engine is not None:
            return
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ConnectorError("FastEmbedEmbedder needs fastembed: pip install 'atliq-sdk[rag]'") from exc
        engine = await asyncio.to_thread(TextEmbedding, self.model_name)
        self._engine = engine
        self._tokenizer = getattr(getattr(engine, "model", None), "tokenizer", None)
        if not self.dimensions:
            probe = await asyncio.to_thread(lambda: next(iter(engine.embed(["dimension probe"]))))
            self.dimensions = len(probe)

    async def health(self) -> HealthStatus:
        return HealthStatus(ok=self._engine is not None, detail=None if self._engine else "model not loaded")

    def count_tokens(self, text: str) -> int:
        """Tokens of ``text`` for this model (without the special tokens); the fallback counter until the
        model is loaded or when its tokenizer cannot be reached."""
        tokenizer = self._tokenizer
        if tokenizer is not None:
            try:
                return len(tokenizer.encode(text, add_special_tokens=False).ids)
            except Exception:
                pass
        return count_tokens(text)

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        engine = self._engine

        def run() -> list[list[float]]:
            return [normalize_vector([float(x) for x in v]) for v in engine.passage_embed(texts, batch_size=self.batch_size)]

        return await asyncio.to_thread(run)

    async def embed_query(self, text: str) -> list[float]:
        engine = self._engine
        prefixed = self.query_prefix + text

        def run() -> list[float]:
            return normalize_vector([float(x) for x in next(iter(engine.query_embed(prefixed)))])

        return await asyncio.to_thread(run)


class OpenAICompatibleEmbedder(StageMixin, EmbedderConnector):
    """``POST {base_url}/embeddings`` against any OpenAI-compatible server."""

    name = "openai_compatible"
    version = "1.0.0"
    capabilities = {"network": True}

    class Config(ConnectorConfig):
        base_url: str
        api_key: SecretStr | None = None
        model: str = "default"
        dimensions: int | None = None
        batch_size: int = 64
        timeout_s: float = 60.0

    def __init__(
        self,
        base_url: str = "",
        api_key: str | SecretStr | None = None,
        model: str = "default",
        dimensions: int | None = None,
        batch_size: int = 64,
        timeout_s: float = 60.0,
        *,
        client: httpx.AsyncClient | None = None,
        config: ConnectorConfig | dict[str, Any] | None = None,
    ) -> None:
        cfg = self._make_config(
            config,
            base_url=base_url,
            api_key=api_key,
            model=model,
            dimensions=dimensions,
            batch_size=batch_size,
            timeout_s=timeout_s,
        )
        super().__init__(cfg)
        self.base_url: str = cfg.base_url.rstrip("/")
        self._key: SecretStr | None = cfg.api_key
        self.model_name: str = cfg.model
        self.dimensions = cfg.dimensions or 0
        self.batch_size: int = cfg.batch_size
        self.timeout_s: float = cfg.timeout_s
        self._client = client

    async def _post(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self._key is not None:
            headers["Authorization"] = f"Bearer {self._key.get_secret_value()}"
        owns = self._client is None
        client = self._client or httpx.AsyncClient()
        try:
            response = await client.post(
                f"{self.base_url}/embeddings",
                json={"model": self.model_name, "input": texts},
                headers=headers,
                timeout=self.timeout_s,
            )
        finally:
            if owns:
                await client.aclose()
        if response.status_code >= 400:
            raise ConnectorError(
                f"embeddings endpoint returned {response.status_code}: {response.text[:200]}",
                retryable=response.status_code == 429 or response.status_code >= 500,
            )
        try:
            data = sorted(response.json()["data"], key=lambda d: d.get("index", 0))
            vectors = [[float(x) for x in d["embedding"]] for d in data]
        except (KeyError, TypeError, ValueError) as exc:
            raise ConnectorError(f"unexpected embeddings response: {response.text[:200]}") from exc
        if len(vectors) != len(texts):
            raise ConnectorError(f"embeddings endpoint returned {len(vectors)} vectors for {len(texts)} inputs")
        if vectors and not self.dimensions:
            self.dimensions = len(vectors[0])
        return vectors

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(await self._post(texts[i : i + self.batch_size]))
        return out

    async def embed_query(self, text: str) -> list[float]:
        return (await self._post([text]))[0]


class CallableEmbedder(EmbedderConnector):
    """An embedder from functions: ``fn(texts) -> list[list[float]]`` (sync or async) and optionally
    ``query_fn(text) -> list[float]`` (defaults to ``fn([text])[0]``)."""

    name = "callable"
    version = "1.0.0"

    def __init__(
        self,
        fn: Callable[[list[str]], Any],
        dimensions: int,
        query_fn: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__()
        self.fn = fn
        self.query_fn = query_fn
        self.dimensions = dimensions

    def to_spec(self) -> dict[str, Any]:
        raise NotSpecCompatible("embedder", "a callable embedder cannot be written to a spec")

    async def embed_passages(self, texts: list[str]) -> list[list[float]]:
        result = await call_maybe_async(self.fn, texts)
        return [[float(x) for x in v] for v in result]

    async def embed_query(self, text: str) -> list[float]:
        if self.query_fn is not None:
            return [float(x) for x in await call_maybe_async(self.query_fn, text)]
        return (await self.embed_passages([text]))[0]
