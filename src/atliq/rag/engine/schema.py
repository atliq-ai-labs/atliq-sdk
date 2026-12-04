"""PostgreSQL + pgvector schema of the index.

The engine and the Enterprise RAG service share one layout::

    collections(id col_<ulid> PK, name UNIQUE, description, embedding_model, embedding_dim, chunk_max_tokens,
                chunk_overlap_tokens, settings jsonb, created_at)
    sources(id src_<ulid> PK, collection_id FK, type, name, config jsonb, metadata_rules, metadata_defaults,
            delete_missing, last_sync_at, created_at, UNIQUE (collection_id, name))
    documents(id doc_<ulid> PK, collection_id FK, source_id FK, external_id, title, content_type, content_hash,
              bytes, page_count, metadata jsonb, status, error, created_at, updated_at,
              UNIQUE (collection_id, content_hash), UNIQUE (collection_id, external_id))
    chunks(id chk_<ulid> PK, collection_id FK, document_id FK, ord, text, token_count, page, section,
           metadata jsonb, embedding vector(384), tsv tsvector GENERATED ALWAYS AS
           (to_tsvector('english', coalesce(section,'') || ' ' || text)) STORED)

``sources`` is here because ``documents.source_id`` references it. ``ingest_jobs`` and ``query_log`` belong to the
service and are not created by the engine. Every statement is idempotent (``IF NOT EXISTS``), so the engine can
run on a database the service already migrated and the other way round. The dimension 384 is fixed in the shared
tables; an embedder with another dimension needs its own tables (``table_prefix``), which have exactly the same
layout under prefixed names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from atliq.errors import ConfigurationError

__all__ = [
    "DEFAULT_DIMENSIONS",
    "SCHEMA_LOCK_KEY",
    "TableNames",
    "ddl",
    "migrations",
    "table_names",
    "validate_collection_name",
    "validate_prefix",
]

#: the fixed embedding dimension of the shared tables (bge-small-en-v1.5)
DEFAULT_DIMENSIONS = 384
#: ``pg_advisory_xact_lock`` key that serializes concurrent schema creation
SCHEMA_LOCK_KEY = 7_345_001_001

_PREFIX_RE = re.compile(r"^[a-z][a-z0-9_]{0,30}$")
_CONFIG_RE = re.compile(r"^[a-z_]{2,40}$")
MAX_NAME = 200


def validate_collection_name(name: str) -> str:
    """Collection names are free text (the service uses them in key grants); they are always bound as
    parameters, never interpolated into SQL."""
    if not isinstance(name, str) or not name.strip() or len(name) > MAX_NAME or "\x00" in name:
        raise ConfigurationError(
            f"invalid collection name {name!r}: use 1-{MAX_NAME} characters", "INVALID_COLLECTION_NAME"
        )
    return name


def validate_prefix(prefix: str | None) -> str:
    """``table_prefix`` such as ``"d1536_"``: lowercase letters, digits and ``_``, starting with a letter."""
    if not prefix:
        return ""
    if not _PREFIX_RE.match(prefix):
        raise ConfigurationError(
            f"invalid table_prefix {prefix!r}: lowercase letters, digits and '_', starting with a letter", "INVALID_TABLE_PREFIX"
        )
    return prefix


@dataclass(frozen=True)
class TableNames:
    """SQL identifiers of the four tables (plain names, validated: safe to interpolate)."""

    collections: str
    sources: str
    documents: str
    chunks: str
    prefix: str = ""

    def index(self, name: str) -> str:
        return f"{self.prefix}{name}"


def table_names(prefix: str | None = None) -> TableNames:
    p = validate_prefix(prefix)
    return TableNames(f"{p}collections", f"{p}sources", f"{p}documents", f"{p}chunks", p)


def ddl(
    prefix: str | None = None, dimensions: int = DEFAULT_DIMENSIONS, text_search_config: str = "english", hnsw: bool = True
) -> list[str]:
    """The statements that create the extension, the tables and the indexes (idempotent). With the default
    arguments they are the DDL of the shared layout."""
    limit = 2000 if hnsw else 16000  # pgvector's HNSW index handles up to 2000 dimensions
    if not isinstance(dimensions, int) or not 1 <= dimensions <= limit:
        raise ConfigurationError(f"embedding dimensions must be between 1 and {limit}, got {dimensions!r}")
    if not _CONFIG_RE.match(text_search_config):
        raise ConfigurationError(f"invalid text search configuration {text_search_config!r}")
    t = table_names(prefix)
    stmts = [
        "CREATE EXTENSION IF NOT EXISTS vector",
        f"""CREATE TABLE IF NOT EXISTS {t.collections} (
  id                   text PRIMARY KEY,
  name                 text NOT NULL UNIQUE,
  description          text,
  embedding_model      text NOT NULL,
  embedding_dim        int  NOT NULL,
  chunk_max_tokens     int  NOT NULL DEFAULT 480,
  chunk_overlap_tokens int  NOT NULL DEFAULT 64,
  settings             jsonb NOT NULL DEFAULT '{{}}',
  created_at           timestamptz NOT NULL DEFAULT now()
)""",
        f"""CREATE TABLE IF NOT EXISTS {t.sources} (
  id                text PRIMARY KEY,
  collection_id     text NOT NULL REFERENCES {t.collections} ON DELETE CASCADE,
  type              text NOT NULL,
  name              text NOT NULL,
  config            jsonb NOT NULL,
  metadata_rules    jsonb NOT NULL DEFAULT '[]',
  metadata_defaults jsonb NOT NULL DEFAULT '{{}}',
  delete_missing    boolean NOT NULL DEFAULT false,
  last_sync_at      timestamptz,
  created_at        timestamptz NOT NULL DEFAULT now(),
  UNIQUE (collection_id, name)
)""",
        f"""CREATE TABLE IF NOT EXISTS {t.documents} (
  id            text PRIMARY KEY,
  collection_id text NOT NULL REFERENCES {t.collections} ON DELETE CASCADE,
  source_id     text REFERENCES {t.sources} ON DELETE SET NULL,
  external_id   text,
  title         text NOT NULL,
  content_type  text NOT NULL,
  content_hash  text NOT NULL,
  bytes         bigint NOT NULL,
  page_count    int,
  metadata      jsonb NOT NULL DEFAULT '{{}}',
  status        text NOT NULL,
  error         text,
  created_at    timestamptz NOT NULL DEFAULT now(),
  updated_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (collection_id, content_hash),
  UNIQUE (collection_id, external_id)
)""",
        f"""CREATE TABLE IF NOT EXISTS {t.chunks} (
  id            text PRIMARY KEY,
  collection_id text NOT NULL REFERENCES {t.collections} ON DELETE CASCADE,
  document_id   text NOT NULL REFERENCES {t.documents} ON DELETE CASCADE,
  ord           int  NOT NULL,
  text          text NOT NULL,
  token_count   int  NOT NULL,
  page          int,
  section       text,
  metadata      jsonb NOT NULL DEFAULT '{{}}',
  embedding     vector({dimensions}) NOT NULL,
  tsv           tsvector GENERATED ALWAYS AS (to_tsvector('{text_search_config}', coalesce(section,'') || ' ' || text)) STORED
)""",
        f"CREATE INDEX IF NOT EXISTS {t.index('ix_chunks_collection')} ON {t.chunks} (collection_id)",
    ]
    if hnsw:
        stmts.append(
            f"CREATE INDEX IF NOT EXISTS {t.index('ix_chunks_embedding')} ON {t.chunks} USING hnsw (embedding vector_cosine_ops)"
        )
    stmts += [
        f"CREATE INDEX IF NOT EXISTS {t.index('ix_chunks_tsv')} ON {t.chunks} USING gin (tsv)",
        # jsonb_ops (the default operator class): supports ? and ?|
        f"CREATE INDEX IF NOT EXISTS {t.index('ix_chunks_metadata')} ON {t.chunks} USING gin (metadata)",
    ]
    return stmts


def migrations(
    prefix: str | None = None, dimensions: int = DEFAULT_DIMENSIONS, text_search_config: str = "english", hnsw: bool = True
) -> list[tuple[int, list[str]]]:
    """``(version, statements)`` pairs, applied in order; version 1 is the initial layout. The layout is not
    versioned in the database (the service's Alembic revision ``0001_initial`` is the same schema); later
    versions append here and must stay idempotent."""
    return [(1, ddl(prefix, dimensions, text_search_config, hnsw))]
