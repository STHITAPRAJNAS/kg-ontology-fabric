from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import logging
import math
import os
import re
import time
from abc import ABC, abstractmethod
from array import array
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Iterable, NamedTuple, Sequence

from ..kb_profiles import KBProfile, keyword_scores
from .opensearch_source import OpenSearchSource
from .outage import store_is_gone, table_is_unusable
from ..models import (
    OUTSIDE_SOURCES,
    SHARED_TENANT_ID,
    CommunitySummaryRecord,
    DLQFailedChunkRecord,
    EnterpriseCompiledTBox,
    GraphBuildSagaRecord,
    HeldFactRecord,
    ImportedPageMetadataRecord,
    KBSourceType,
    KBWatermarkState,
    KGEntityNode,
    OntologyAuditEntry,
    QueryMissRecord,
    RetrievedChunkContext,
    SyncJobRecord,
    SyncJobStatus,
    VectorChunkRecord,
    VectorKBRegistration,
    domain_matches_filter,
    normalize_domain_path,
    utc_now_iso,
)
from ..vector_clustering import (
    EmbeddingProvider,
    FederatedEmbeddingModelRouter,
    cosine_similarity,
    run_blocking,
)


_VALID_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
_FORBIDDEN_LEGACY_SCHEMAS = {"pg_catalog", "information_schema", "pg_toast"}
_FORBIDDEN_LEGACY_TABLES = {
    "unified_rag_chunks",
    "kb_federation_registry",
    "kb_ingestion_watermarks",
    "canonical_entity_embeddings",
    "enterprise_tbox_registry",
    "kg_sync_jobs",
    "kg_dlq_chunks",
    "kg_community_summaries",
    "kg_kb_profiles",
    "kg_warehouse_connectors",
    "kg_content_sources",
    "kg_source_items",
    "kg_lexeme_stats",
    "kg_search_stats",
    "kg_ontology_proposals",
    "kg_build_sagas",
    "kg_held_facts",
    "kg_page_metadata",
    "kg_page_selection",
    "kg_query_misses",
    "kg_concept_audit",
    "kg_concepts",
    "kg_concept_conflicts",
}


logger = logging.getLogger(__name__)


class PassageHead(NamedTuple):
    """A passage without its text and vector."""

    chunk_id: str
    doc_id: str
    metadata: dict[str, Any]


class PageState(NamedTuple):
    """What the last build noted about a page, without the score and its reasons."""

    status: str
    page_version: str
    content_sha256: str
    notes: dict[str, Any]  # "resolved" and "concept_open" of `PageSelection.score_json`, if they are there


PAGE_NOTES = ("resolved", "concept_open")


@dataclass(frozen=True)
class _LexicalPlan:
    terms: list[tuple[str, float]]  # the word as a tsquery, and its weight
    candidates: str  # tsquery that finds the chunks to score
    avg_len: float


_PAIRED_WORDS = 8
_TOGETHER = 5.0  # words of one question meet in a passage more often than chance; a cautious guess


def _plan_lexemes(words: Sequence[tuple[str, float]], chunks: float, avg_len: float, max_candidates: int) -> _LexicalPlan:
    """
    BM25 weights, and a cheap way to find candidates. Scoring every chunk that holds a common word would
    read most of a large table. So rare words are looked up alone, and the next ones in pairs, until
    about `max_candidates` chunks are expected. On 188,000 passages this finds as much as scoring all of
    them, at a sixth of the time; single words alone missed four points of the right documents.
    """
    def lit(word: str) -> str:
        return "'" + word.replace("\\", "\\\\").replace("'", "''") + "'"

    ranked = sorted(((w, min(max(df, 1.0), chunks)) for w, df in words), key=lambda x: (x[1], x[0]))[:64]
    terms = [(lit(w), math.log(1.0 + (chunks - df + 0.5) / (df + 0.5))) for w, df in ranked]
    if sum(df for _, df in ranked) <= max_candidates:
        return _LexicalPlan(terms, " | ".join(q for q, _ in terms), max(1.0, avg_len))
    picked: list[str] = []
    total = 0.0
    for w, df in ranked:
        if total + df > max_candidates / 2:
            break
        picked.append(lit(w))
        total += df
    rest = ranked[len(picked) :][:_PAIRED_WORDS]
    pairs = sorted(
        (min(d1, d2, d1 * d2 / chunks * _TOGETHER), f"({lit(a)} & {lit(b)})") for i, (a, d1) in enumerate(rest) for b, d2 in rest[i + 1 :]
    )
    for expected, pair in pairs:
        if picked and total + expected > max_candidates:
            break
        picked.append(pair)
        total += expected
    if not picked and ranked:  # a single common word
        picked = [lit(ranked[0][0])]
    return _LexicalPlan(terms, " | ".join(picked), max(1.0, avg_len))


def _max_candidates(chunks: float) -> int:
    """
    How many passages the keyword search may score. 12,000 is enough for 188,000 passages. For 1.9 million
    it lost four to six points of the right documents; 60,000 found them again, and 120,000 no more.
    """
    fixed = os.getenv("KG_FABRIC_KEYWORD_CANDIDATES", "").strip()
    return max(1000, int(fixed)) if fixed else int(min(60_000, max(12_000, chunks * 0.032)))


# The keyword half of the hybrid search: with the BM25 index, or worked out from the stored words without it
_KEYWORDS_FROM_INDEX = """
                best AS (
                    -- The index filters while it reads, so it goes on until $4 permitted rows are found
                    SELECT chunk_id, -distance AS score
                    FROM (
                        SELECT c.chunk_id, c.text <@> to_bm25query($3::text, 'idx_unified_chunks_bm25') AS distance
                        FROM unified_rag_chunks c
                        WHERE c.tenant_id = ANY($1::text[])
                          AND ($5::text[] IS NULL OR c.kb_id = ANY($5::text[]))
                          AND (
                                $6::text[] IS NULL
                                OR lower(c.domain_tag) = ANY($6::text[])
                                OR lower(c.domain_tag) LIKE ANY($9::text[])
                          )
                          AND ($8::text[] IS NULL OR c.acl_groups ? 'public' OR c.acl_groups ?| $8::text[])
                        ORDER BY c.text <@> to_bm25query($3::text, 'idx_unified_chunks_bm25')
                        LIMIT $4
                    ) nearest
                    WHERE distance < 0
                ),
"""
_KEYWORDS_WORKED_OUT = """
                -- Candidates hold at least one of the rarer words. All words count in the score.
                cand AS MATERIALIZED (
                    -- `||` unpacks the stored words once. Otherwise every word of the question unpacks them again
                    SELECT c.chunk_id, c.tsv || ''::tsvector AS tsv
                    FROM unified_rag_chunks c
                    WHERE $3::text <> ''
                      AND c.text <> ''
                      AND c.tsv @@ $3::text::tsquery
                      AND c.tenant_id = ANY($1::text[])
                      AND ($5::text[] IS NULL OR c.kb_id = ANY($5::text[]))
                      AND (
                            $6::text[] IS NULL
                            OR lower(c.domain_tag) = ANY($6::text[])
                            OR lower(c.domain_tag) LIKE ANY($9::text[])
                      )
                      AND ($8::text[] IS NULL OR c.acl_groups ? 'public' OR c.acl_groups ?| $8::text[])
                ),
                best AS (
                    -- With equal weights, ts_rank_cd of a single word is the number of times it occurs
                    SELECT cand.chunk_id,
                           sum(t.idf * x.tf * 2.2 / (x.tf + 1.2 * (0.25 + 0.75 * length(cand.tsv) / $12::float8))) AS score
                    FROM cand
                    CROSS JOIN terms t
                    CROSS JOIN LATERAL (SELECT ts_rank_cd('{1,1,1,1}', cand.tsv, t.q)::float8 AS tf) x
                    WHERE x.tf > 0
                    GROUP BY cand.chunk_id
                    ORDER BY score DESC, cand.chunk_id
                    LIMIT $4
                ),
"""
_KEYWORD_TERMS = """terms AS MATERIALIZED (
                    SELECT q::tsquery AS q, idf FROM unnest($10::text[], $11::float8[]) AS t(q, idf)
                ),
                """


def _rank_weights() -> tuple[float, float]:
    """
    How much the vector and the keyword ranking count when they are merged. Keywords count six times
    as much: on EnterpriseRAG-Bench with a small embedding model, equal weights found fewer of the
    right documents than keywords alone. Try a lower KG_FABRIC_KEYWORD_WEIGHT with a strong model.
    """
    w = min(20.0, max(0.05, float(os.getenv("KG_FABRIC_KEYWORD_WEIGHT", "6"))))
    return 2.2 / (1.0 + w), 2.2 * w / (1.0 + w)


# Each further passage of one document counts this much of the one before it. Without it, half of the
# first results repeat the same document.
_SAME_DOCUMENT = 0.7


def _spread_documents(hits: list[RetrievedChunkContext], top_k: int) -> list[RetrievedChunkContext]:
    seen: dict[tuple[str, str], int] = {}
    for h in sorted(hits, key=lambda x: (-x.rrf_score, x.chunk_id)):
        doc = (h.kb_id, str(h.metadata.get("page_id") or h.doc_id or h.chunk_id))
        h.rrf_score = round(h.rrf_score * _SAME_DOCUMENT ** seen.get(doc, 0), 5)
        seen[doc] = seen.get(doc, 0) + 1
    return sorted(hits, key=lambda x: (-x.rrf_score, x.chunk_id))[:top_k]


def _in_reading_order(rows: Iterable[tuple[str, Any]], chunk_id: str, limit: int) -> list[str]:
    """(chunk id, place) pairs of one document -> ids by place; of a long document, those around `chunk_id`."""
    def place(row: tuple[str, Any]) -> tuple[int, int, str]:
        text = str(row[1] if row[1] is not None else "")
        return (0, int(text), row[0]) if text.isdigit() else (1, 0, row[0])

    ids = [cid for cid, _ in sorted(rows, key=place)]
    if len(ids) <= limit or chunk_id not in ids:
        return ids[:limit]
    start = min(max(0, ids.index(chunk_id) - limit // 2), len(ids) - limit)
    return ids[start : start + limit]


def _citation_fields(metadata: Any) -> dict[str, Any]:
    """The part of a chunk's metadata that a search result needs to be cited."""
    if not isinstance(metadata, dict):
        return {}
    return {k: metadata[k] for k in ("page_id", "title", "url") if metadata.get(k)}


def _extract_legacy_doc_and_page_id(
    row: Any,
    meta_dict: dict[str, Any] | None,
    cm: Any,
    page_mapping: Any | None = None,
) -> tuple[str, str]:
    doc_val = ""
    if cm.doc_id_column:
        try:
            raw_d = row[cm.doc_id_column] if isinstance(row, dict) else row[cm.doc_id_column]
            if raw_d is not None and str(raw_d).strip():
                doc_val = str(raw_d).strip()
        except (KeyError, IndexError, TypeError):
            pass
    if not doc_val and isinstance(meta_dict, dict):
        for k in ("ref_doc_id", "document_id", "doc_id"):
            v = meta_dict.get(k)
            if v is not None and str(v).strip():
                doc_val = str(v).strip()
                break
    if not doc_val:
        raw_id = row[cm.id_column]
        doc_val = str(raw_id).strip()

    page_val = ""
    explicit_page_key = getattr(page_mapping, "page_id", None) if page_mapping is not None else None
    if isinstance(meta_dict, dict):
        probe_keys = (
            (explicit_page_key,)
            if explicit_page_key
            else ("page_id", "confluence_page_id", "file_id", "ref_doc_id", "document_id", "doc_id")
        )
        for pk in probe_keys:
            if pk and meta_dict.get(pk) is not None and str(meta_dict[pk]).strip():
                page_val = str(meta_dict[pk]).strip()
                break
    return doc_val, (page_val or doc_val)


def _overlay_imported_page_metadata(
    meta_dict: dict[str, Any] | None,
    imported: ImportedPageMetadataRecord | None,
) -> dict[str, Any]:
    merged: dict[str, Any] = dict(meta_dict) if isinstance(meta_dict, dict) else {}
    if imported is None:
        return merged
    merged.setdefault("page_id", imported.page_id)
    for field_name in (
        "version",
        "updated_at",
        "space",
        "labels",
        "author",
        "owner",
        "view_count",
        "inbound_links",
    ):
        val = getattr(imported, field_name)
        if val is not None:
            merged[field_name] = list(val) if isinstance(val, list) else val
    if imported.acl_groups is not None:
        merged["acl_groups"] = list(imported.acl_groups)
    return merged


def _read_tenant_ids(tenant_id: str, include_shared: bool = True) -> list[str]:
    if include_shared and tenant_id and tenant_id not in ("*", SHARED_TENANT_ID):
        return [tenant_id, SHARED_TENANT_ID]
    return [tenant_id]


def _sql_domain_filters(domain_filter: Sequence[str] | None) -> tuple[list[str] | None, list[str] | None]:
    if not domain_filter:
        return None, None
    exact = [normalize_domain_path(d) for d in domain_filter if d and normalize_domain_path(d)]
    if not exact:
        return None, None
    prefixes = [
        d.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "/%"
        for d in exact
    ]
    return exact, prefixes


def is_job_heartbeat_stale(job: SyncJobRecord, stale_timeout_sec: float = 45.0) -> bool:
    """Returns True only when a QUEUED/RUNNING job's last heartbeat (or created_at) exceeds `stale_timeout_sec`."""
    ref_iso = job.heartbeat_at or job.created_at
    if not ref_iso:
        return False
    try:
        dt = datetime.fromisoformat(ref_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - dt).total_seconds()
        return age > stale_timeout_sec
    except Exception:
        return False


MAX_JOB_ATTEMPTS = 3  # in a row, without a finished batch in between


def same_job(a: SyncJobRecord, b: SyncJobRecord) -> bool:
    """Same work on the same authority, and due no later."""
    return (a.kind, a.params, a.run_as, a.chunk_retries) == (b.kind, b.params, b.run_as, b.chunk_retries) and (
        a.run_after or ""
    ) <= (b.run_after or "")


def start_attempt(job: SyncJobRecord, worker_id: str) -> None:
    job.status = SyncJobStatus.RUNNING
    job.attempts += 1
    job.worker_id = worker_id
    job.heartbeat_at = utc_now_iso()


def is_job_lost(job: SyncJobRecord, stale_timeout_sec: float) -> bool:
    """A running job without heartbeats. A waiting job is only lost if no other process could run it."""
    if job.status == SyncJobStatus.QUEUED and job.resumable:
        return False
    return job.status in (SyncJobStatus.QUEUED, SyncJobStatus.RUNNING) and is_job_heartbeat_stale(job, stale_timeout_sec)


def settle_lost_job(job: SyncJobRecord) -> None:
    job.error = "Worker heartbeat expired / interrupted by process restart"
    if job.resumable and job.tries < MAX_JOB_ATTEMPTS:
        job.status, job.run_after = SyncJobStatus.QUEUED, utc_now_iso()
    else:
        job.status, job.completed_at = SyncJobStatus.FAILED, utc_now_iso()


def validate_legacy_table_access(
    schema_name: str,
    table_name: str,
    column_names: Sequence[str],
    allowed_patterns: Sequence[str] | None = None,
    enforce_allowlist: bool = True,
) -> None:
    """
    Fail-closed guard preventing arbitrary SQL table exfiltration via legacy KB registration:
      1. Rejects invalid SQL identifiers (prevents quoting/injection).
      2. Unconditionally blocks PostgreSQL system catalogs & all internal KG Fabric tables.
      3. When `enforce_allowlist=True`, requires `schema.table` (or `table`) to match an explicit
         operator-configured allowlist (`KG_FABRIC_ALLOWED_LEGACY_TABLES` / `allowed_legacy_tables`).
    """
    for ident in [schema_name, table_name, *column_names]:
        if not _VALID_SQL_IDENT_RE.match(str(ident)):
            raise PermissionError(f"Invalid SQL identifier in legacy KB mapping: '{ident}'")

    s_low = schema_name.lower()
    t_low = table_name.lower()
    if s_low in _FORBIDDEN_LEGACY_SCHEMAS or s_low.startswith("pg_temp"):
        raise PermissionError(
            f"Access to PostgreSQL system schema '{schema_name}' is forbidden for legacy KB hydration."
        )
    if t_low in _FORBIDDEN_LEGACY_TABLES:
        raise PermissionError(
            f"Access to internal KG Fabric table '{table_name}' is forbidden for legacy KB hydration."
        )

    if enforce_allowlist:
        patterns = [p.strip().lower() for p in (allowed_patterns or []) if p.strip()]
        if not patterns:
            raise PermissionError(
                "Legacy PostgreSQL table hydration is disabled by default. Configure "
                "KG_FABRIC_ALLOWED_LEGACY_TABLES (or PostgresPgVectorStoreAdapter(allowed_legacy_tables=...)) "
                f"to explicitly allow '{schema_name}.{table_name}'."
            )
        qualified = f"{s_low}.{t_low}"
        if not any(
            fnmatch.fnmatch(qualified, pat) or fnmatch.fnmatch(t_low, pat)
            for pat in patterns
        ):
            raise PermissionError(
                f"Legacy table '{schema_name}.{table_name}' is not in KG_FABRIC_ALLOWED_LEGACY_TABLES."
            )


BM25_INDEX = "idx_unified_chunks_bm25"
# pg_textsearch, an open-source BM25 index. Statements run only where the server has the extension loaded.
BM25_INDEX_SQL = f"""
CREATE EXTENSION IF NOT EXISTS pg_textsearch;
CREATE INDEX IF NOT EXISTS {BM25_INDEX}
    ON unified_rag_chunks USING bm25 (text) WITH (text_config = 'english');
"""

VECTOR_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_unified_chunks_hnsw
    ON unified_rag_chunks USING hnsw (canonical_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""


def get_production_pgvector_ddl(canonical_dim: int = 256) -> str:
    """
    Production PostgreSQL 16+ & pgvector 0.7+ DDL for Multi-KB Federation,
    Incremental SHA-256 CDC Watermarks, Hybrid HNSW + GIN BM25 Search, and Row-Level Security (RLS).
    """
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS kb_federation_registry (
    kb_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    domain_tag TEXT NOT NULL,
    source_type TEXT NOT NULL,
    postgres_dsn_alias TEXT NOT NULL,
    schema_name TEXT NOT NULL,
    table_name TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding_model_id TEXT NOT NULL,
    column_mapping JSONB NOT NULL,
    page_mapping JSONB,
    acl_metadata_keys JSONB,
    default_acl_groups JSONB,
    acknowledge_no_page_restrictions BOOLEAN NOT NULL DEFAULT FALSE,
    owner_team TEXT NOT NULL,
    security_classification TEXT NOT NULL,
    registered_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE kb_federation_registry
    ADD COLUMN IF NOT EXISTS default_acl_groups JSONB;
ALTER TABLE kb_federation_registry
    ADD COLUMN IF NOT EXISTS page_mapping JSONB;
ALTER TABLE kb_federation_registry
    ADD COLUMN IF NOT EXISTS acl_metadata_keys JSONB;
ALTER TABLE kb_federation_registry
    ADD COLUMN IF NOT EXISTS acknowledge_no_page_restrictions BOOLEAN NOT NULL DEFAULT FALSE;

CREATE TABLE IF NOT EXISTS kb_ingestion_watermarks (
    kb_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    tbox_version TEXT NOT NULL,
    extraction_version TEXT NOT NULL DEFAULT 'ext-v1',
    last_indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (kb_id, chunk_id)
);

ALTER TABLE kb_ingestion_watermarks
    ADD COLUMN IF NOT EXISTS extraction_version TEXT NOT NULL DEFAULT 'ext-v1';

CREATE TABLE IF NOT EXISTS unified_rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    domain_tag TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    text TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    canonical_embedding vector({canonical_dim}) NOT NULL,
    section_path TEXT NOT NULL DEFAULT '',
    acl_groups JSONB NOT NULL DEFAULT '["public"]'::jsonb,
    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE unified_rag_chunks
    ADD COLUMN IF NOT EXISTS acl_groups JSONB NOT NULL DEFAULT '["public"]'::jsonb;

ALTER TABLE unified_rag_chunks ALTER COLUMN canonical_embedding DROP NOT NULL;

CREATE INDEX IF NOT EXISTS idx_unified_chunks_hnsw
    ON unified_rag_chunks USING hnsw (canonical_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_unified_chunks_tsv
    ON unified_rag_chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_unified_chunks_tenant_kb
    ON unified_rag_chunks (tenant_id, kb_id, domain_tag);

-- All passages of one document
CREATE INDEX IF NOT EXISTS idx_unified_chunks_document
    ON unified_rag_chunks (tenant_id, kb_id, doc_id);

-- The pages that an OKF concept points to
CREATE INDEX IF NOT EXISTS idx_unified_chunks_page_key
    ON unified_rag_chunks (tenant_id, kb_id, (COALESCE(metadata->>'page_id', metadata->>'confluence_page_id', metadata->>'file_id', metadata->>'ref_doc_id', metadata->>'document_id', doc_id)));

-- For filters that few passages pass. Rows that only point at another table hold no vector
CREATE INDEX IF NOT EXISTS idx_unified_chunks_with_vector
    ON unified_rag_chunks (tenant_id, kb_id) WHERE canonical_embedding IS NOT NULL;
-- With row-level security PostgreSQL does not use the index on `tsv` (`@@` is not marked as leakproof), so the
-- keyword search reads all rows of the tenant. This leaves out those that only point at another table
CREATE INDEX IF NOT EXISTS idx_unified_chunks_with_text
    ON unified_rag_chunks (tenant_id, kb_id) WHERE text <> '';

CREATE INDEX IF NOT EXISTS idx_unified_chunks_acl_gin
    ON unified_rag_chunks USING gin (acl_groups);

CREATE TABLE IF NOT EXISTS canonical_entity_embeddings (
    entity_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    ontology_class TEXT NOT NULL,
    upper_category TEXT NOT NULL,
    source_kb_ids JSONB NOT NULL,
    embedding vector({canonical_dim}) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, entity_id)
);

-- Idempotently upgrade legacy single-column PK (entity_id) -> composite PK (tenant_id, entity_id)
DO $$
DECLARE
    pk_cols INTEGER;
BEGIN
    SELECT array_length(conkey, 1) INTO pk_cols
    FROM pg_constraint
    WHERE conrelid = 'canonical_entity_embeddings'::regclass AND contype = 'p';
    IF pk_cols = 1 THEN
        ALTER TABLE canonical_entity_embeddings DROP CONSTRAINT canonical_entity_embeddings_pkey;
        ALTER TABLE canonical_entity_embeddings ADD PRIMARY KEY (tenant_id, entity_id);
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS idx_canonical_entities_hnsw
    ON canonical_entity_embeddings USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS enterprise_tbox_registry (
    tenant_id TEXT PRIMARY KEY,
    tbox_version TEXT NOT NULL,
    tbox_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS kg_sync_jobs (
    job_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    status TEXT NOT NULL,
    job_json JSONB NOT NULL,
    heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE kg_sync_jobs
    ADD COLUMN IF NOT EXISTS heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

CREATE INDEX IF NOT EXISTS idx_kg_sync_jobs_tenant
    ON kg_sync_jobs (tenant_id, updated_at DESC);

ALTER TABLE kg_sync_jobs
    ADD COLUMN IF NOT EXISTS kind TEXT NOT NULL DEFAULT 'build',
    ADD COLUMN IF NOT EXISTS priority INT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS attempts INT NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS run_after TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ADD COLUMN IF NOT EXISTS queued_at TIMESTAMPTZ NOT NULL DEFAULT NOW();

-- Several jobs of a tenant may wait, one may run
DROP INDEX IF EXISTS uq_kg_sync_jobs_active_tenant;
CREATE UNIQUE INDEX IF NOT EXISTS uq_kg_sync_jobs_running_tenant
    ON kg_sync_jobs (tenant_id)
    WHERE status = 'RUNNING';
CREATE INDEX IF NOT EXISTS idx_kg_sync_jobs_queue
    ON kg_sync_jobs (priority DESC, queued_at)
    WHERE status = 'QUEUED';

CREATE TABLE IF NOT EXISTS kg_dlq_chunks (
    dlq_id SERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    kb_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    record_json JSONB NOT NULL,
    failed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_kg_dlq_chunks_tenant
    ON kg_dlq_chunks (tenant_id, failed_at DESC);

-- Connector definitions hold env-var *names* only, never credentials.
CREATE TABLE IF NOT EXISTS kg_warehouse_connectors (
    tenant_id TEXT NOT NULL,
    connector_id TEXT NOT NULL,
    config_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, connector_id)
);

-- Confluence and SharePoint sources, and every page or file that came from them
CREATE TABLE IF NOT EXISTS kg_content_sources (
    tenant_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    config_json JSONB NOT NULL,
    state_json JSONB NOT NULL DEFAULT '{{}}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, source_id)
);

CREATE TABLE IF NOT EXISTS kg_source_items (
    tenant_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    item_json JSONB NOT NULL,
    PRIMARY KEY (tenant_id, source_id, item_id)
);

-- How common each word is, for BM25. Estimated from a sample, so words seen once are left out
CREATE TABLE IF NOT EXISTS kg_lexeme_stats (
    tenant_id TEXT NOT NULL,
    lexeme TEXT NOT NULL,
    df REAL NOT NULL,
    PRIMARY KEY (tenant_id, lexeme)
);

CREATE TABLE IF NOT EXISTS kg_search_stats (
    tenant_id TEXT PRIMARY KEY,
    chunks BIGINT NOT NULL,
    avg_len REAL NOT NULL,
    rare_df REAL NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS kg_community_summaries (
    tenant_id TEXT NOT NULL,
    community_id TEXT NOT NULL,
    summary_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, community_id)
);

CREATE TABLE IF NOT EXISTS kg_kb_profiles (
    tenant_id TEXT NOT NULL,
    kb_id TEXT NOT NULL,
    readers TEXT NOT NULL,
    acl_groups JSONB NOT NULL,
    passages BIGINT NOT NULL,
    words BIGINT NOT NULL,
    keys BYTEA NOT NULL,
    counts BYTEA NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, kb_id, readers)
);

CREATE TABLE IF NOT EXISTS kg_ontology_proposals (
    tenant_id TEXT NOT NULL,
    proposal_id TEXT NOT NULL,
    status TEXT NOT NULL,
    proposal_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, proposal_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_ontology_proposals_tenant
    ON kg_ontology_proposals (tenant_id, status, updated_at DESC);

CREATE TABLE IF NOT EXISTS kg_build_sagas (
    tenant_id TEXT NOT NULL,
    saga_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    stage TEXT NOT NULL,
    saga_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, saga_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_build_sagas_tenant_stage
    ON kg_build_sagas (tenant_id, stage, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_kg_build_sagas_idempotency
    ON kg_build_sagas (tenant_id, idempotency_key, updated_at DESC);

CREATE TABLE IF NOT EXISTS kg_held_facts (
    tenant_id TEXT NOT NULL,
    held_id TEXT NOT NULL,
    kb_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'HELD',
    hold_reason TEXT NOT NULL,
    acl_groups JSONB NOT NULL DEFAULT '["public"]'::jsonb,
    held_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, held_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_held_facts_tenant_status
    ON kg_held_facts (tenant_id, status, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_kg_held_facts_chunk
    ON kg_held_facts (tenant_id, kb_id, chunk_id);

CREATE TABLE IF NOT EXISTS kg_page_metadata (
    tenant_id TEXT NOT NULL,
    kb_id TEXT NOT NULL,
    page_id TEXT NOT NULL,
    acl_groups JSONB,
    metadata_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, kb_id, page_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_page_metadata_kb
    ON kg_page_metadata (tenant_id, kb_id);

CREATE TABLE IF NOT EXISTS kg_page_selection (
    tenant_id TEXT NOT NULL,
    kb_id TEXT NOT NULL,
    page_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    score_json JSONB NOT NULL,
    status TEXT NOT NULL,
    reasons JSONB NOT NULL DEFAULT '[]'::jsonb,
    page_version TEXT NOT NULL DEFAULT '',
    content_sha256 TEXT NOT NULL DEFAULT '',
    acl_groups JSONB NOT NULL DEFAULT '["public"]'::jsonb,
    selection_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, kb_id, page_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_page_selection_status
    ON kg_page_selection (tenant_id, kb_id, status);

-- Reviews of OKF concepts and conflicts. Kept apart from the ontology's own audit trail, which is stored inside
-- the ontology document, so that a review never rewrites the ontology.
CREATE TABLE IF NOT EXISTS kg_concept_audit (
    tenant_id TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    entry_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, entry_id)
);

CREATE TABLE IF NOT EXISTS kg_query_misses (
    tenant_id TEXT NOT NULL,
    miss_id TEXT NOT NULL,
    caller_hash TEXT NOT NULL,
    chunk_keys JSONB NOT NULL DEFAULT '[]'::jsonb,
    miss_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, miss_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_query_misses_created
    ON kg_query_misses (tenant_id, created_at);

CREATE TABLE IF NOT EXISTS kg_concepts (
    tenant_id TEXT NOT NULL,
    concept_id TEXT NOT NULL,
    domain_path TEXT NOT NULL DEFAULT 'general',
    kind TEXT NOT NULL DEFAULT 'DEFINITION',
    title TEXT NOT NULL,
    aliases JSONB NOT NULL DEFAULT '[]'::jsonb,
    description TEXT NOT NULL DEFAULT '',
    search_text TEXT NOT NULL DEFAULT '',
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', search_text)) STORED,
    canonical_embedding vector({canonical_dim}),
    status TEXT NOT NULL DEFAULT 'draft',
    acl_groups JSONB NOT NULL DEFAULT '["public"]'::jsonb,
    source_kbs JSONB NOT NULL DEFAULT '[]'::jsonb,
    source_keys JSONB NOT NULL DEFAULT '[]'::jsonb,
    concept_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, concept_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_concepts_hnsw
    ON kg_concepts USING hnsw (canonical_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_kg_concepts_tsv
    ON kg_concepts USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_kg_concepts_acl_gin
    ON kg_concepts USING gin (acl_groups);

CREATE INDEX IF NOT EXISTS idx_kg_concepts_domain_status
    ON kg_concepts (tenant_id, domain_path, status);

CREATE TABLE IF NOT EXISTS kg_concept_conflicts (
    tenant_id TEXT NOT NULL,
    conflict_id TEXT NOT NULL,
    concept_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    status TEXT NOT NULL DEFAULT 'open',
    conflict_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, conflict_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_concept_conflicts_members
    ON kg_concept_conflicts USING gin (concept_ids);

CREATE INDEX IF NOT EXISTS idx_kg_concept_conflicts_status
    ON kg_concept_conflicts (tenant_id, status);

-- Fail-Closed Row-Level Security (RLS) across all multi-tenant tables
-- Enforced automatically for non-superuser app roles (`NOBYPASSRLS`) via `SET LOCAL app.current_tenant_id`
ALTER TABLE kb_federation_registry ENABLE ROW LEVEL SECURITY;
ALTER TABLE unified_rag_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE canonical_entity_embeddings ENABLE ROW LEVEL SECURITY;
ALTER TABLE enterprise_tbox_registry ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_sync_jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_dlq_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_community_summaries ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_kb_profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_kb_profiles FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_warehouse_connectors ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_lexeme_stats ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_lexeme_stats FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_search_stats ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_search_stats FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_content_sources ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_content_sources FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_source_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_source_items FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_ontology_proposals ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_build_sagas ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_held_facts ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_page_metadata ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_page_metadata FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_page_selection ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_page_selection FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_concept_audit ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_concept_audit FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_query_misses ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_query_misses FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_concepts ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_concepts FORCE ROW LEVEL SECURITY;
ALTER TABLE kg_concept_conflicts ENABLE ROW LEVEL SECURITY;
ALTER TABLE kg_concept_conflicts FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS rls_kb_federation_tenant ON kb_federation_registry;
CREATE POLICY rls_kb_federation_tenant ON kb_federation_registry
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_kb_federation_shared_read ON kb_federation_registry;
CREATE POLICY rls_kb_federation_shared_read ON kb_federation_registry
    FOR SELECT
    USING (
        NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
        AND tenant_id = '__shared__'
    );

DROP POLICY IF EXISTS rls_unified_chunks_tenant ON unified_rag_chunks;
CREATE POLICY rls_unified_chunks_tenant ON unified_rag_chunks
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_unified_chunks_shared_read ON unified_rag_chunks;
CREATE POLICY rls_unified_chunks_shared_read ON unified_rag_chunks
    FOR SELECT
    USING (
        NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
        AND tenant_id = '__shared__'
    );

DROP POLICY IF EXISTS rls_canonical_entities_tenant ON canonical_entity_embeddings;
CREATE POLICY rls_canonical_entities_tenant ON canonical_entity_embeddings
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_canonical_entities_shared_read ON canonical_entity_embeddings;
CREATE POLICY rls_canonical_entities_shared_read ON canonical_entity_embeddings
    FOR SELECT
    USING (
        NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
        AND tenant_id = '__shared__'
    );

DROP POLICY IF EXISTS rls_tbox_registry_tenant ON enterprise_tbox_registry;
CREATE POLICY rls_tbox_registry_tenant ON enterprise_tbox_registry
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_sync_jobs_tenant ON kg_sync_jobs;
CREATE POLICY rls_sync_jobs_tenant ON kg_sync_jobs
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_dlq_chunks_tenant ON kg_dlq_chunks;
CREATE POLICY rls_dlq_chunks_tenant ON kg_dlq_chunks
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_community_summaries_tenant ON kg_community_summaries;
CREATE POLICY rls_community_summaries_tenant ON kg_community_summaries
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_community_summaries_shared_read ON kg_community_summaries;
CREATE POLICY rls_community_summaries_shared_read ON kg_community_summaries
    FOR SELECT
    USING (
        NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
        AND tenant_id = '__shared__'
    );

DROP POLICY IF EXISTS rls_kb_profiles_tenant ON kg_kb_profiles;
CREATE POLICY rls_kb_profiles_tenant ON kg_kb_profiles
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_kb_profiles_shared_read ON kg_kb_profiles;
CREATE POLICY rls_kb_profiles_shared_read ON kg_kb_profiles
    FOR SELECT
    USING (
        NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
        AND tenant_id = '__shared__'
    );

DROP POLICY IF EXISTS rls_warehouse_connectors_tenant ON kg_warehouse_connectors;
CREATE POLICY rls_warehouse_connectors_tenant ON kg_warehouse_connectors
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_content_sources_tenant ON kg_content_sources;
CREATE POLICY rls_content_sources_tenant ON kg_content_sources
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_lexeme_stats_tenant ON kg_lexeme_stats;
CREATE POLICY rls_lexeme_stats_tenant ON kg_lexeme_stats
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_search_stats_tenant ON kg_search_stats;
CREATE POLICY rls_search_stats_tenant ON kg_search_stats
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_source_items_tenant ON kg_source_items;
CREATE POLICY rls_source_items_tenant ON kg_source_items
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_ontology_proposals_tenant ON kg_ontology_proposals;
CREATE POLICY rls_ontology_proposals_tenant ON kg_ontology_proposals
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_build_sagas_tenant ON kg_build_sagas;
CREATE POLICY rls_build_sagas_tenant ON kg_build_sagas
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_held_facts_tenant ON kg_held_facts;
CREATE POLICY rls_held_facts_tenant ON kg_held_facts
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_page_metadata_tenant ON kg_page_metadata;
CREATE POLICY rls_page_metadata_tenant ON kg_page_metadata
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_page_metadata_shared_read ON kg_page_metadata;
CREATE POLICY rls_page_metadata_shared_read ON kg_page_metadata
    FOR SELECT
    USING (
        NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
        AND tenant_id = '__shared__'
    );

-- No shared-read policy: reviews belong to one tenant
DROP POLICY IF EXISTS rls_concept_audit_tenant ON kg_concept_audit;
CREATE POLICY rls_concept_audit_tenant ON kg_concept_audit
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

-- No shared-read policy: questions are never visible to another tenant
DROP POLICY IF EXISTS rls_query_misses_tenant ON kg_query_misses;
CREATE POLICY rls_query_misses_tenant ON kg_query_misses
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_page_selection_tenant ON kg_page_selection;
CREATE POLICY rls_page_selection_tenant ON kg_page_selection
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_page_selection_shared_read ON kg_page_selection;
CREATE POLICY rls_page_selection_shared_read ON kg_page_selection
    FOR SELECT
    USING (
        NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
        AND tenant_id = '__shared__'
    );

DROP POLICY IF EXISTS rls_concepts_tenant ON kg_concepts;
CREATE POLICY rls_concepts_tenant ON kg_concepts
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_concepts_shared_read ON kg_concepts;
CREATE POLICY rls_concepts_shared_read ON kg_concepts
    FOR SELECT
    USING (
        NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
        AND tenant_id = '__shared__'
    );

DROP POLICY IF EXISTS rls_concept_conflicts_tenant ON kg_concept_conflicts;
CREATE POLICY rls_concept_conflicts_tenant ON kg_concept_conflicts
    USING (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    )
    WITH CHECK (
        current_setting('app.current_tenant_id', true) = '*'
        OR tenant_id = NULLIF(current_setting('app.current_tenant_id', true), '')
    );

DROP POLICY IF EXISTS rls_concept_conflicts_shared_read ON kg_concept_conflicts;
CREATE POLICY rls_concept_conflicts_shared_read ON kg_concept_conflicts
    FOR SELECT
    USING (
        NULLIF(current_setting('app.current_tenant_id', true), '') IS NOT NULL
        AND tenant_id = '__shared__'
    );
""".strip()


def get_rls_app_role_ddl(role_name: str = "kg_app_user", password: str = "") -> str:
    """
    Idempotently provisions a least-privilege PostgreSQL runtime role (`NOBYPASSRLS`)
    so PostgreSQL Row-Level Security policies are strictly enforced in production.
    """
    if not re.match(r"^[a-z_][a-z0-9_]{0,62}$", role_name):
        raise ValueError(f"Invalid PostgreSQL role name: {role_name}")
    escaped_pw = password.replace("'", "''")
    pw_clause = f"PASSWORD '{escaped_pw}'" if escaped_pw else ""
    return f"""
DO $$
BEGIN
    IF NOT EXISTS (SELECT FROM pg_catalog.pg_roles WHERE rolname = '{role_name}') THEN
        CREATE ROLE {role_name} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS {pw_clause};
    ELSE
        ALTER ROLE {role_name} WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS {pw_clause};
    END IF;
END
$$;
GRANT USAGE ON SCHEMA public TO {role_name};
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO {role_name};
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {role_name};
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {role_name};
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO {role_name};
""".strip()


class PgVectorStorePort(ABC):
    """Port interface for multi-KB PostgreSQL + pgvector operations."""

    async def save_tbox(self, tbox: EnterpriseCompiledTBox) -> None:
        return None

    async def load_tbox(self, tenant_id: str) -> EnterpriseCompiledTBox | None:
        return None

    async def save_sync_job(self, job: SyncJobRecord) -> None:
        return None

    async def enqueue_sync_job(self, job: SyncJobRecord, refuse_if_busy: bool) -> SyncJobRecord | None:
        """Stores a waiting job, or returns the waiting job that would do the same. `None` means busy."""
        await self.save_sync_job(job)
        return job

    async def claim_sync_job(
        self, worker_id: str, kinds: Sequence[str], job_id: str | None = None
    ) -> SyncJobRecord | None:
        """Marks the next due job of a tenant without a running job as RUNNING and returns it."""
        return None

    async def beat_sync_job(self, job: SyncJobRecord) -> bool:
        """Saves heartbeat and progress. False if the job no longer belongs to this worker."""
        return True

    async def finish_sync_job(self, job: SyncJobRecord, attempts: int) -> bool:
        """Saves the outcome, unless the job was cancelled or taken over since try `attempts`."""
        await self.save_sync_job(job)
        return True

    async def recover_lost_sync_jobs(
        self, stale_timeout_sec: float, job_id: str | None = None
    ) -> list[SyncJobRecord]:
        """Puts jobs whose heartbeats stopped back in the queue, or fails them after too many tries."""
        return []

    async def get_sync_job(self, job_id: str) -> SyncJobRecord | None:
        return None

    async def append_dlq_record(self, record: DLQFailedChunkRecord) -> None:
        return None

    async def list_dlq_records(self, tenant_id: str | None = None) -> list[DLQFailedChunkRecord]:
        return []

    async def resolve_dlq_records(self, tenant_id: str, chunk_ids: Sequence[str]) -> None:
        """Removes the failure records of chunks that have been read since."""
        return None

    async def list_sync_jobs(
        self, tenant_id: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[SyncJobRecord]:
        return []

    async def list_kb_documents(
        self,
        tenant_id: str,
        kb_id: str,
        limit: int = 50,
        offset: int = 0,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[dict[str, Any]]:
        return []

    async def save_community_summaries(
        self, tenant_id: str, summaries: Sequence[CommunitySummaryRecord]
    ) -> None:
        return None

    async def load_community_summaries(
        self, tenant_id: str, include_shared: bool = False
    ) -> list[CommunitySummaryRecord]:
        return []

    async def get_legacy_sync_cursor(self, kb_id: str) -> str | None:
        return None

    async def set_legacy_sync_cursor(self, kb_id: str, cursor_iso: str) -> None:
        return None

    async def save_content_source(self, config: Any, state: dict[str, Any] | None = None) -> None:
        """`state=None` keeps what is stored."""
        raise NotImplementedError

    async def list_content_sources(self, tenant_id: str | None = None) -> list[tuple[Any, dict[str, Any]]]:
        raise NotImplementedError

    async def delete_content_source(self, tenant_id: str, source_id: str) -> bool:
        raise NotImplementedError

    async def load_source_items(self, tenant_id: str, source_id: str) -> dict[str, Any]:
        raise NotImplementedError

    async def save_source_items(self, items: Sequence[Any]) -> None:
        raise NotImplementedError

    async def delete_source_items(self, tenant_id: str, source_id: str, item_ids: Sequence[str]) -> None:
        raise NotImplementedError

    async def save_warehouse_connector(self, config: Any) -> None:
        raise NotImplementedError

    async def list_warehouse_connectors(self, tenant_id: str | None = None) -> list[Any]:
        raise NotImplementedError

    async def delete_warehouse_connector(self, tenant_id: str, connector_id: str) -> bool:
        raise NotImplementedError

    async def save_ontology_proposal(self, proposal: Any) -> None:
        raise NotImplementedError

    async def get_ontology_proposal(self, tenant_id: str, proposal_id: str) -> Any | None:
        raise NotImplementedError

    async def list_ontology_proposals(
        self, tenant_id: str, status: str | None = None
    ) -> list[Any]:
        raise NotImplementedError

    async def save_build_saga(self, saga: GraphBuildSagaRecord) -> None:
        return None

    async def get_build_saga(self, tenant_id: str, saga_id: str) -> GraphBuildSagaRecord | None:
        return None

    async def get_build_saga_by_idempotency_key(
        self, tenant_id: str, idempotency_key: str
    ) -> GraphBuildSagaRecord | None:
        return None

    async def list_build_sagas(
        self,
        tenant_id: str,
        stages: Sequence[str] | None = None,
        limit: int = 50,
    ) -> list[GraphBuildSagaRecord]:
        return []

    async def save_held_facts(self, records: Sequence[HeldFactRecord]) -> int:
        return 0

    async def get_held_fact(
        self,
        tenant_id: str,
        held_id: str,
        caller_acl_groups: Sequence[str] | None = None,
    ) -> HeldFactRecord | None:
        return None

    async def list_held_facts(
        self,
        tenant_id: str,
        status: str | None = None,
        kb_id: str | None = None,
        caller_acl_groups: Sequence[str] | None = None,
        limit: int = 100,
    ) -> list[HeldFactRecord]:
        return []

    async def delete_held_facts_for_chunks(
        self, tenant_id: str, chunk_ids: Sequence[str], only_held: bool = True
    ) -> int:
        return 0

    async def delete_watermarks_for_chunks(
        self, kb_chunk_pairs: Sequence[tuple[str, str]]
    ) -> int:
        return 0

    async def invalidate_chunk_watermarks(
        self,
        tenant_id: str,
        kb_ids: Sequence[str] | None = None,
        domain_paths: Sequence[str] | None = None,
        lexical_terms: Sequence[str] | None = None,
        chunk_ids: Sequence[str] | None = None,
    ) -> int:
        return 0

    async def rename_entity_ontology_class(
        self, tenant_id: str, old_class: str, new_class: str
    ) -> int:
        return 0

    async def find_deleted_source_chunk_ids(
        self, kb: VectorKBRegistration, page_size: int = 10_000
    ) -> list[str]:
        """Chunk ids the fabric holds for an existing KB whose row no longer exists at the source."""
        return []

    async def delete_chunks_by_ids(
        self, tenant_id: str, kb_id: str, chunk_ids: Sequence[str]
    ) -> list[str]:
        raise NotImplementedError

    async def try_acquire_advisory_lock(self, lock_key: int) -> bool:
        return True

    async def release_advisory_lock(self, lock_key: int) -> None:
        return None

    async def unregister_kb(self, tenant_id: str, kb_id: str) -> int:
        return len(await self.unregister_kb_chunks(tenant_id, kb_id))

    async def unregister_kb_chunks(self, tenant_id: str, kb_id: str) -> list[str]:
        return []

    async def delete_document(self, tenant_id: str, kb_id: str, doc_id: str) -> int:
        return len(await self.delete_document_chunks(tenant_id, kb_id, doc_id))

    async def delete_document_chunks(self, tenant_id: str, kb_id: str, doc_id: str) -> list[str]:
        return []

    async def delete_canonical_entity_embeddings(
        self, tenant_id: str, entity_ids: Sequence[str]
    ) -> int:
        return 0

    async def fetch_tenant_chunk_acl_map(
        self, tenant_id: str, chunk_ids: Sequence[str] | None = None
    ) -> dict[str, list[str]]:
        return {}

    async def ping(self) -> None:
        """Raises if the database cannot be reached."""

    async def fetch_row_readers(self, tenant_id: str, kb_id: str) -> dict[str, tuple[list[str], list[str] | None]]:
        """Of every stored row of a source table: its readers, and the readers its source named at the last sync."""
        return {}

    async def note_source_readers(self, tenant_id: str, kb_id: str, readers: dict[tuple[str, ...], list[str]]) -> None:
        """Remember what the source said, by readers: the ids of the rows."""

    async def update_chunks_acls(
        self,
        tenant_id: str,
        kb_id: str,
        acl_groups: Sequence[str],
        doc_id: str | None = None,
        table_fqn: str | None = None,
        chunk_ids: Sequence[str] | None = None,
    ) -> list[str]:
        """Updates `acl_groups` in-place on matching chunks without re-embedding; returns affected chunk_ids."""
        return []

    async def inspect_legacy_source_acls(
        self, registration: VectorKBRegistration
    ) -> dict[str, dict[str, Any] | None]:
        """Returns `{fabric_chunk_id: source_metadata_dict_or_None}` across every synced row of `registration`."""
        return {}

    async def upsert_page_metadata(
        self, records: Sequence[ImportedPageMetadataRecord]
    ) -> int:
        return 0

    async def fetch_page_metadata_map(
        self, tenant_id: str, kb_id: str
    ) -> dict[str, ImportedPageMetadataRecord]:
        return {}

    async def rekey_reindexed_chunks(
        self,
        tenant_id: str,
        kb_id: str,
        old_to_new: dict[str, VectorChunkRecord],
    ) -> int:
        return 0

    async def save_page_selections(self, selections: Sequence[Any]) -> int:
        return 0

    async def list_page_selections(
        self,
        tenant_id: str,
        kb_id: str | None = None,
        statuses: Sequence[str] | None = None,
        caller_acl_groups: Sequence[str] | None = None,
    ) -> list[Any]:
        return []

    async def list_page_states(self, tenant_id: str) -> dict[tuple[str, str], PageState]:
        """For builds, by (kb_id, page_id), whoever may read the pages."""
        return {
            (s.kb_id, s.page_id): PageState(
                (s.status.value if hasattr(s.status, "value") else str(s.status)).upper(),
                s.page_version,
                s.content_sha256,
                {k: s.score_json[k] for k in PAGE_NOTES if k in s.score_json},
            )
            for s in await self.list_page_selections(tenant_id, caller_acl_groups=None)
        }

    async def save_concepts(self, concepts: Sequence[Any]) -> int:
        return 0

    async def get_concept(
        self,
        tenant_id: str,
        concept_id: str,
        *,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
        include_hidden_internal: bool = False,
    ) -> Any | None:
        return None

    async def list_concepts(
        self,
        tenant_id: str,
        *,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        include_shared: bool = True,
        include_hidden_internal: bool = False,
    ) -> list[Any]:
        return []

    async def append_concept_audit(self, entry: OntologyAuditEntry) -> None:
        return None

    async def list_concept_audit(self, tenant_id: str, limit: int = 200) -> list[OntologyAuditEntry]:
        """Newest first."""
        return []

    async def record_query_miss(self, miss: QueryMissRecord) -> None:
        return None

    async def list_query_misses(self, tenant_id: str, limit: int = 1000) -> list[QueryMissRecord]:
        return []

    async def list_miss_callers(self, tenant_id: str) -> dict[tuple[str, str], set[str]]:
        """`(kb_id, chunk_id)` of text that answered concept misses, with the callers who asked."""
        return {}

    async def prune_query_misses(self, tenant_id: str, *, max_age_days: int) -> int:
        return 0

    async def has_concepts(
        self, tenant_id: str, *, caller_acl_groups: Sequence[str] | None = None
    ) -> bool:
        """True when the caller can see at least one concept that is not deprecated."""
        return False

    async def search_concept_records(
        self,
        tenant_id: str,
        query_text: str,
        query_embedding: Sequence[float],
        *,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 40,
        include_shared: bool = True,
    ) -> list[dict[str, Any]]:
        return []

    async def delete_concept(self, tenant_id: str, concept_id: str) -> bool:
        return False

    async def save_concept_conflicts(self, conflicts: Sequence[Any]) -> int:
        return 0

    async def get_concept_conflict(
        self, tenant_id: str, conflict_id: str, *, include_shared: bool = True
    ) -> Any | None:
        return None

    async def list_concept_conflicts(
        self,
        tenant_id: str,
        *,
        status: str | None = None,
        concept_id: str | None = None,
        concept_ids: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[Any]:
        return []

    async def delete_concept_conflicts(self, tenant_id: str, conflict_ids: Sequence[str]) -> int:
        return 0

    async def purge_tenant(self, tenant_id: str) -> dict[str, int]:
        return {}

    async def close(self) -> None:
        return None

    @abstractmethod
    async def register_kb(self, registration: VectorKBRegistration) -> None:
        raise NotImplementedError

    @abstractmethod
    async def list_registered_kbs(
        self, tenant_id: str | None = None, include_shared: bool = False
    ) -> list[VectorKBRegistration]:
        raise NotImplementedError

    @abstractmethod
    async def upsert_kb_chunks(self, kb_id: str, chunks: Sequence[VectorChunkRecord]) -> int:
        raise NotImplementedError

    @abstractmethod
    async def fetch_kb_chunks(
        self,
        kb_id: str,
        only_unindexed_or_changed: bool = False,
        target_tbox_version: str | None = None,
        tenant_id: str | None = None,
        resolve_reference_text: bool = False,
        limit: int | None = None,
        target_extraction_version: str | None = None,
        doc_ids: Sequence[str] | None = None,
        with_vectors: bool = True,
    ) -> list[VectorChunkRecord]:
        raise NotImplementedError

    @abstractmethod
    def iter_passage_heads(
        self, kb_id: str, tenant_id: str, batch_size: int = 2000
    ) -> AsyncIterator[list[PassageHead]]:
        """All passages of one KB in stored order, without texts and vectors, a batch at a time."""
        raise NotImplementedError

    @abstractmethod
    async def fetch_passages(
        self, kb_id: str, tenant_id: str, chunk_ids: Sequence[str], resolve_reference_text: bool = True
    ) -> list[VectorChunkRecord]:
        """These passages of one KB with their text and without vectors, in the order asked for."""
        raise NotImplementedError

    @abstractmethod
    async def kb_fingerprint(self, kb_id: str, tenant_id: str) -> str:
        """Changes when any text, metadata or permission of the KB changes."""
        raise NotImplementedError

    @abstractmethod
    async def list_outdated_chunk_ids(self, kb_id: str, tenant_id: str) -> list[str]:
        """Passages that facts were taken from and whose text has changed since."""
        raise NotImplementedError

    async def fetch_watermarks_for_kb(self, kb_id: str) -> dict[str, KBWatermarkState]:
        return {}

    async def fetch_kb_chunk_hashes(
        self, kb_id: str, tenant_id: str | None = None
    ) -> dict[str, str]:
        return {
            c.chunk_id: c.content_sha256
            for c in await self.fetch_kb_chunks(kb_id=kb_id, tenant_id=tenant_id)
        }

    async def resolve_reference_text(
        self, chunks: Sequence[VectorChunkRecord], tenant_id: str | None = None
    ) -> None:
        return None

    def iter_kb_vectors(
        self, kb: VectorKBRegistration, page_size: int = 5000
    ) -> AsyncIterator[tuple[list[str], list[list[float]], list[list[str]]]]:
        """Streams `(chunk_ids, vectors, acl_groups)` pages for one KB, in that KB's own embedding space."""
        raise NotImplementedError

    async def count_kb_chunks(
        self,
        kb_id: str,
        tenant_id: str | None = None,
    ) -> int:
        return len(
            await self.fetch_kb_chunks(
                kb_id=kb_id, only_unindexed_or_changed=False, tenant_id=tenant_id
            )
        )

    async def fetch_chunks_by_ids(
        self,
        tenant_id: str,
        chunk_ids: Sequence[str],
        kb_filter: list[str] | None = None,
        domain_filter: list[str] | None = None,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[RetrievedChunkContext]:
        return []

    async def readable_kb_ids(self, tenant_id: str, caller_acl_groups: Sequence[str] | None) -> set[str]:
        """Knowledge bases, shared ones included, of which the caller may read at least one passage."""
        return set()

    async def replace_kb_profiles(self, tenant_id: str, kb_id: str, profiles: Sequence[KBProfile]) -> None:
        """Word statistics of one KB, one entry per set of readers."""
        return None

    async def list_kb_profiles(self, tenant_id: str, kb_id: str | None = None, include_shared: bool = False) -> list[KBProfile]:
        return []

    async def best_passage_of_pages(
        self, tenant_id: str, pages: Sequence[tuple[str, str]], query_embedding: Sequence[float], *,
        domain_filter: list[str] | None = None, caller_acl_groups: list[str] | None = None,
    ) -> list[RetrievedChunkContext]:
        """
        For each (kb_id, page_id) the passage nearest to the question, if the caller may read one. In the order
        given. Tables that are only referenced hold their vectors elsewhere: their pages give the first passage.
        """
        return []

    async def fetch_document_chunk_ids(self, tenant_id: str, chunk_id: str, limit: int = 200) -> list[str]:
        """Ids of the passages around this one in its document, in reading order. Read them with `fetch_chunks_by_ids`, which checks permissions."""
        return []

    @abstractmethod
    async def mark_chunks_watermarked(
        self,
        watermarks: Sequence[KBWatermarkState],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def upsert_canonical_entity_embeddings(
        self,
        entities: Sequence[KGEntityNode],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def hybrid_search_chunks(
        self,
        tenant_id: str,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 6,
        kb_filter: list[str] | None = None,
        domain_filter: list[str] | None = None,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[RetrievedChunkContext]:
        raise NotImplementedError

    @abstractmethod
    async def search_similar_entities(
        self,
        tenant_id: str,
        query_embedding: list[float],
        top_k: int = 5,
        include_shared: bool = True,
    ) -> list[tuple[KGEntityNode, float]]:
        raise NotImplementedError


class InMemoryPgVectorStoreEmulator(PgVectorStorePort):
    """
    High-fidelity in-process emulator of a multi-database PostgreSQL + `pgvector` cluster.
    Simulates 100s of heterogeneous vector KBs (with native 384/768/1536-dim vectors),
    SHA-256 incremental CDC watermarks, HNSW dense cosine search, BM25 lexical search,
    and Reciprocal Rank Fusion (RRF) + tenant Row-Level Security (RLS).
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        canonical_dim: int = 256,
        model_router: FederatedEmbeddingModelRouter | None = None,
    ):
        self.embedding_provider = embedding_provider
        self.canonical_dim = canonical_dim
        self.model_router = model_router or FederatedEmbeddingModelRouter(embedding_provider)
        self._kb_registry: dict[str, VectorKBRegistration] = {}
        self._kb_tables: dict[str, dict[str, VectorChunkRecord]] = {}
        self._watermarks: dict[tuple[str, str], KBWatermarkState] = {}
        self._entity_index: dict[tuple[str, str], KGEntityNode] = {}
        self._tboxes: dict[str, EnterpriseCompiledTBox] = {}
        self._sync_jobs: dict[str, SyncJobRecord] = {}
        self._dlq_records: list[DLQFailedChunkRecord] = []
        self._kb_profiles: dict[tuple[str, str], list[KBProfile]] = {}
        self._communities: dict[str, list[CommunitySummaryRecord]] = {}
        self._legacy_cursors: dict[str, str] = {}
        self._advisory_locks: set[int] = set()
        self._connectors: dict[tuple[str, str], Any] = {}
        self._sources: dict[tuple[str, str], tuple[Any, dict[str, Any]]] = {}
        self._source_items: dict[tuple[str, str], dict[str, Any]] = {}
        self._proposals: dict[tuple[str, str], Any] = {}
        self._build_sagas: dict[tuple[str, str], GraphBuildSagaRecord] = {}
        self._held_facts: dict[tuple[str, str], HeldFactRecord] = {}
        self._page_metadata: dict[tuple[str, str, str], ImportedPageMetadataRecord] = {}
        self._page_selections: dict[tuple[str, str, str], Any] = {}
        self._concepts: dict[tuple[str, str], Any] = {}
        self._query_misses: dict[tuple[str, str], QueryMissRecord] = {}
        self._concept_audit: list[OntologyAuditEntry] = []
        self._concept_embeddings: dict[tuple[str, str], list[float]] = {}
        self._concept_conflicts: dict[tuple[str, str], Any] = {}
        self._legacy_source_tables: dict[str, list[dict[str, Any]]] = {}
        self._legacy_source_errors: dict[str, Exception] = {}
        self.last_skipped_missing_acl: dict[str, int] = {}
        self.last_refused_rows: dict[str, list[str]] = {}

    async def upsert_page_metadata(
        self, records: Sequence[ImportedPageMetadataRecord]
    ) -> int:
        for rec in records:
            self._page_metadata[(rec.tenant_id, rec.kb_id, rec.page_id)] = rec.model_copy(deep=True)
        return len(records)

    async def fetch_page_metadata_map(
        self, tenant_id: str, kb_id: str
    ) -> dict[str, ImportedPageMetadataRecord]:
        return {
            pid: rec.model_copy(deep=True)
            for (tid, kid, pid), rec in self._page_metadata.items()
            if tid == tenant_id and kid == kb_id
        }

    async def save_page_selections(self, selections: Sequence[Any]) -> int:
        for sel in selections:
            self._page_selections[(sel.tenant_id, sel.kb_id, sel.page_id)] = sel.model_copy(deep=True)
        return len(selections)

    async def list_page_selections(
        self,
        tenant_id: str,
        kb_id: str | None = None,
        statuses: Sequence[str] | None = None,
        caller_acl_groups: Sequence[str] | None = None,
    ) -> list[Any]:
        allow_st = {str(s).upper() for s in statuses} if statuses else None
        out = []
        for (tid, kid, _), sel in self._page_selections.items():
            if tid != tenant_id:
                continue
            if kb_id is not None and kid != kb_id:
                continue
            st_val = sel.status.value if hasattr(sel.status, "value") else str(sel.status)
            if allow_st is not None and st_val.upper() not in allow_st:
                continue
            if not self._held_acl_visible(sel.acl_groups, caller_acl_groups):
                continue
            out.append(sel.model_copy(deep=True))
        out.sort(key=lambda s: (-float(s.score), s.kb_id, s.page_id))
        return out

    @staticmethod
    def _build_concept_search_text(concept: Any) -> str:
        parts = [
            concept.title,
            " ".join(concept.aliases),
            concept.description,
        ]
        for sec in concept.sections:
            parts.append(sec.heading)
            for clm in sec.claims:
                parts.append(clm.text)
        return "\n".join(p for p in parts if p).strip()

    async def save_concepts(self, concepts: Sequence[Any]) -> int:
        if not concepts:
            return 0
        search_texts = [self._build_concept_search_text(c) or c.title for c in concepts]
        # In a thread: with thousands of concepts this takes minutes, and a job that is silent for 45 s counts as lost
        vecs = await run_blocking(lambda: self.embedding_provider.embed_batch(search_texts, dim=self.canonical_dim))
        for c, vec in zip(concepts, vecs):
            key = (c.tenant_id, c.concept_id)
            self._concepts[key] = c.model_copy(deep=True)
            self._concept_embeddings[key] = list(vec)
        return len(concepts)

    async def get_concept(
        self,
        tenant_id: str,
        concept_id: str,
        *,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
        include_hidden_internal: bool = False,
    ) -> Any | None:
        allowed_tenants = {tenant_id, SHARED_TENANT_ID} if include_shared else {tenant_id}
        for tid in (tenant_id, SHARED_TENANT_ID):
            if tid not in allowed_tenants:
                continue
            rec = self._concepts.get((tid, concept_id))
            if rec is None:
                continue
            if not include_hidden_internal and "__acl_conflict_hidden__" in rec.acl_groups:
                continue
            if self._held_acl_visible(rec.acl_groups, caller_acl_groups):
                return rec.model_copy(deep=True)
        return None

    async def list_concepts(
        self,
        tenant_id: str,
        *,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        include_shared: bool = True,
        include_hidden_internal: bool = False,
    ) -> list[Any]:
        allowed_tenants = {tenant_id, SHARED_TENANT_ID} if include_shared else {tenant_id}
        allow_st = {str(s).lower() for s in statuses} if statuses else None
        dom_list = list(domain_filter) if domain_filter else None
        out = []
        for (tid, _), rec in self._concepts.items():
            if tid not in allowed_tenants:
                continue
            if not include_hidden_internal and "__acl_conflict_hidden__" in rec.acl_groups:
                continue
            if allow_st is not None and rec.status.lower() not in allow_st:
                continue
            if dom_list is not None and not domain_matches_filter(rec.domain_path, dom_list):
                continue
            if not self._held_acl_visible(rec.acl_groups, caller_acl_groups):
                continue
            out.append(rec.model_copy(deep=True))
        out.sort(key=lambda c: (c.domain_path, c.concept_id))
        return out

    async def append_concept_audit(self, entry: OntologyAuditEntry) -> None:
        self._concept_audit.append(entry.model_copy(deep=True))

    async def list_concept_audit(self, tenant_id: str, limit: int = 200) -> list[OntologyAuditEntry]:
        rows = [e.model_copy(deep=True) for e in reversed(self._concept_audit) if e.tenant_id == tenant_id]
        return rows[:limit]

    async def record_query_miss(self, miss: QueryMissRecord) -> None:
        self._query_misses[(miss.tenant_id, miss.miss_id)] = miss.model_copy(deep=True)

    async def list_query_misses(self, tenant_id: str, limit: int = 1000) -> list[QueryMissRecord]:
        rows = [m for (tid, _), m in self._query_misses.items() if tid == tenant_id]
        rows.sort(key=lambda m: (m.created_at, m.miss_id), reverse=True)
        return [m.model_copy(deep=True) for m in rows[:limit]]

    async def list_miss_callers(self, tenant_id: str) -> dict[tuple[str, str], set[str]]:
        out: dict[tuple[str, str], set[str]] = {}
        for (tid, _), miss in self._query_misses.items():
            if tid == tenant_id:
                for key in miss.chunk_keys:
                    kb_id, chunk_id = key.split("::", 1)
                    out.setdefault((kb_id, chunk_id), set()).add(miss.caller_hash)
        return out

    async def prune_query_misses(self, tenant_id: str, *, max_age_days: int) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
        old = [
            k
            for k, m in self._query_misses.items()
            if k[0] == tenant_id and datetime.fromisoformat(m.created_at.replace("Z", "+00:00")) <= cutoff
        ]
        for k in old:
            del self._query_misses[k]
        return len(old)

    def _forget_misses_for(
        self, tenant_id: str, kb_id: str, chunk_ids: Sequence[str] | None = None
    ) -> None:
        gone = None if chunk_ids is None else {f"{kb_id}::{cid}" for cid in chunk_ids}
        for key, miss in list(self._query_misses.items()):
            if key[0] == tenant_id and any(
                ck in gone if gone is not None else ck.startswith(f"{kb_id}::")
                for ck in miss.chunk_keys
            ):
                del self._query_misses[key]

    async def has_concepts(
        self, tenant_id: str, *, caller_acl_groups: Sequence[str] | None = None
    ) -> bool:
        return bool(
            await self.list_concepts(
                tenant_id, caller_acl_groups=caller_acl_groups, statuses=["stable", "draft"]
            )
        )

    async def search_concept_records(
        self,
        tenant_id: str,
        query_text: str,
        query_embedding: Sequence[float],
        *,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 40,
        include_shared: bool = True,
    ) -> list[dict[str, Any]]:
        from ..concept_retrieval import (
            compute_lexical_concept_score,
            extract_query_concept_target,
            match_concept_tier,
            query_content_tokens,
        )

        visible = await self.list_concepts(
            tenant_id,
            caller_acl_groups=caller_acl_groups,
            domain_filter=domain_filter,
            statuses=statuses,
            include_shared=include_shared,
            include_hidden_internal=False,
        )
        if not visible:
            return []
        norm_q, core_q = extract_query_concept_target(query_text)
        q_tokens = query_content_tokens(query_text)
        q_vec = list(query_embedding)
        rows: list[dict[str, Any]] = []
        for rec in visible:
            c_vec = self._concept_embeddings.get((rec.tenant_id, rec.concept_id))
            if c_vec is None:
                stxt = self._build_concept_search_text(rec) or rec.title
                c_vec = self.embedding_provider.embed_text(stxt, dim=self.canonical_dim)
                self._concept_embeddings[(rec.tenant_id, rec.concept_id)] = list(c_vec)
            vec_sim = cosine_similarity(q_vec, c_vec) if q_vec and c_vec else 0.0
            lex_sc = compute_lexical_concept_score(rec, q_tokens)
            tier = match_concept_tier(rec, norm_q, core_q)
            rows.append(
                {
                    "concept": rec,
                    "lexical_score": lex_sc,
                    "vector_score": max(0.0, float(vec_sim)),
                    "_tier": tier,
                }
            )
        rows.sort(
            key=lambda r: (
                -r["_tier"],
                -(r["lexical_score"] + 0.5 * r["vector_score"]),
                r["concept"].concept_id,
            )
        )
        return rows[: max(1, int(limit))]

    async def delete_concept(self, tenant_id: str, concept_id: str) -> bool:
        existed = self._concepts.pop((tenant_id, concept_id), None) is not None
        self._concept_embeddings.pop((tenant_id, concept_id), None)
        return existed

    async def save_concept_conflicts(self, conflicts: Sequence[Any]) -> int:
        for conf in conflicts:
            self._concept_conflicts[(conf.tenant_id, conf.conflict_id)] = conf.model_copy(deep=True)
        return len(conflicts)

    async def get_concept_conflict(
        self, tenant_id: str, conflict_id: str, *, include_shared: bool = True
    ) -> Any | None:
        allowed_tenants = {tenant_id, SHARED_TENANT_ID} if include_shared else {tenant_id}
        for tid in (tenant_id, SHARED_TENANT_ID):
            if tid not in allowed_tenants:
                continue
            conf = self._concept_conflicts.get((tid, conflict_id))
            if conf is not None:
                return conf.model_copy(deep=True)
        return None

    async def list_concept_conflicts(
        self,
        tenant_id: str,
        *,
        status: str | None = None,
        concept_id: str | None = None,
        concept_ids: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[Any]:
        allowed_tenants = {tenant_id, SHARED_TENANT_ID} if include_shared else {tenant_id}
        st_norm = status.strip().lower() if status else None
        out = []
        for (tid, _), conf in self._concept_conflicts.items():
            if tid not in allowed_tenants:
                continue
            if st_norm is not None and conf.status.lower() != st_norm:
                continue
            if concept_id is not None and concept_id not in conf.concept_ids:
                continue
            if concept_ids is not None and not set(concept_ids) & set(conf.concept_ids):
                continue
            out.append(conf.model_copy(deep=True))
        out.sort(key=lambda x: x.conflict_id)
        return out

    async def delete_concept_conflicts(self, tenant_id: str, conflict_ids: Sequence[str]) -> int:
        removed = 0
        for cid in conflict_ids:
            if self._concept_conflicts.pop((tenant_id, cid), None) is not None:
                removed += 1
        return removed

    async def rekey_reindexed_chunks(
        self,
        tenant_id: str,
        kb_id: str,
        old_to_new: dict[str, VectorChunkRecord],
    ) -> int:
        if not old_to_new:
            return 0
        table = self._kb_tables.setdefault(kb_id, {})
        moved = 0
        for old_cid, new_chk in old_to_new.items():
            old_chk = table.pop(old_cid, None)
            if old_chk is None or old_chk.tenant_id != tenant_id:
                continue
            table[new_chk.chunk_id] = new_chk
            old_wm = self._watermarks.pop((kb_id, old_cid), None)
            if old_wm is not None:
                self._watermarks[(kb_id, new_chk.chunk_id)] = KBWatermarkState(
                    kb_id=kb_id,
                    chunk_id=new_chk.chunk_id,
                    content_sha256=old_wm.content_sha256,
                    tbox_version=old_wm.tbox_version,
                    extraction_version=old_wm.extraction_version,
                    last_indexed_at=old_wm.last_indexed_at,
                )
            for (tid, _), hrec in self._held_facts.items():
                if tid == tenant_id and hrec.kb_id == kb_id and hrec.chunk_id == old_cid:
                    hrec.chunk_id = new_chk.chunk_id
            moved += 1
        return moved

    def seed_legacy_source_rows(
        self,
        table_name: str,
        rows: Sequence[dict[str, Any]],
        *,
        raise_on_read: Exception | None = None,
    ) -> None:
        """Test/emulator helper seeding an external legacy `pgvector` table (`id`, `doc_id`, `content`, `metadata`, `embedding`, `updated_at`)."""
        self._legacy_source_tables[table_name] = [dict(r) for r in rows]
        if raise_on_read is not None:
            self._legacy_source_errors[table_name] = raise_on_read
        else:
            self._legacy_source_errors.pop(table_name, None)

    async def reverse_hydrate_from_legacy_pgvector_table(
        self,
        registration: VectorKBRegistration,
        *,
        enforce_allowlist: bool = True,
        since_updated_at: str | None = None,
        compute_canonical: bool = True,
        include_native_embedding: bool = True,
    ) -> list[VectorChunkRecord]:
        from ..acl import resolve_row_acl

        if registration.table_name in self._legacy_source_errors:
            raise self._legacy_source_errors[registration.table_name]
        cm = registration.column_mapping
        src_rows = list(self._legacy_source_tables.get(registration.table_name, []))
        if src_rows and cm.layout == "custom":
            sample_cols = set(src_rows[0].keys())
            if cm.id_column not in sample_cols:
                if {"node_id", "text", "metadata_"}.issubset(sample_cols):
                    raise ValueError(
                        f"Table '{registration.table_name}' uses LlamaIndex columns (node_id, text, metadata_). "
                        "Register it with column_mapping={'layout': 'llamaindex'} instead of switching silently."
                    )
                raise KeyError(
                    f"Source table '{registration.table_name}' has no '{cm.id_column}' column."
                )
        if cm.updated_at_column and since_updated_at:
            src_rows = [
                r
                for r in src_rows
                if str(r.get(cm.updated_at_column) or "") > since_updated_at
            ]
        page_meta_map = await self.fetch_page_metadata_map(
            registration.tenant_id, registration.kb_id
        )
        skipped = 0
        hydrated: list[VectorChunkRecord] = []
        for r in src_rows:
            raw_meta = r.get(cm.metadata_column)
            meta_dict = dict(raw_meta) if isinstance(raw_meta, dict) else None
            doc_id_val, page_id_val = _extract_legacy_doc_and_page_id(
                r, meta_dict, cm, registration.page_mapping
            )
            imp_meta = page_meta_map.get(page_id_val)
            resolved_acls = resolve_row_acl(
                meta_dict,
                registration.default_acl_groups,
                acl_metadata_keys=registration.acl_metadata_keys,
                page_acl_override=imp_meta.acl_groups if imp_meta is not None else None,
            )
            if resolved_acls is None:
                skipped += 1
                continue
            merged_meta = _overlay_imported_page_metadata(meta_dict, imp_meta)
            if cm.updated_at_column and r.get(cm.updated_at_column):
                merged_meta.setdefault("updated_at", str(r[cm.updated_at_column]))
            txt = str(r.get(cm.text_column) or "")
            raw_emb = r.get(cm.embedding_column) or []
            native_vec = [float(x) for x in raw_emb] if include_native_embedding and raw_emb else []
            canon_vec = (
                self.embedding_provider.embed_text(txt, dim=self.canonical_dim)
                if compute_canonical
                else []
            )
            upd = (
                str(r[cm.updated_at_column])
                if cm.updated_at_column and r.get(cm.updated_at_column)
                else str(merged_meta.get("updated_at") or utc_now_iso())
            )
            hydrated.append(
                VectorChunkRecord(
                    chunk_id=f"{registration.tenant_id}::{registration.kb_id}::{r[cm.id_column]}",
                    kb_id=registration.kb_id,
                    tenant_id=registration.tenant_id,
                    domain_tag=registration.domain_tag,
                    doc_id=doc_id_val,
                    text=txt,
                    native_embedding=native_vec,
                    native_embedding_dim=len(native_vec) or registration.embedding_dim,
                    canonical_embedding=canon_vec,
                    acl_groups=resolved_acls,
                    metadata=merged_meta,
                    updated_at=upd,
                )
            )
        self.last_skipped_missing_acl[registration.kb_id] = skipped
        return hydrated

    async def find_deleted_source_chunk_ids(
        self, kb: VectorKBRegistration, page_size: int = 10_000
    ) -> list[str]:
        if kb.table_name not in self._legacy_source_tables:
            return []
        cm = kb.column_mapping
        live_ids = {
            f"{kb.tenant_id}::{kb.kb_id}::{r[cm.id_column]}"
            for r in self._legacy_source_tables[kb.table_name]
            if cm.id_column in r
        }
        return [
            cid
            for cid, chk in self._kb_tables.get(kb.kb_id, {}).items()
            if chk.tenant_id == kb.tenant_id and cid not in live_ids
        ]

    async def inspect_legacy_source_acls(
        self, registration: VectorKBRegistration
    ) -> dict[str, dict[str, Any] | None]:
        cm = registration.column_mapping
        src_by_cid: dict[str, dict[str, Any] | None] = {}
        if registration.table_name in self._legacy_source_tables:
            for r in self._legacy_source_tables[registration.table_name]:
                if cm.id_column not in r:
                    continue
                cid = f"{registration.tenant_id}::{registration.kb_id}::{r[cm.id_column]}"
                raw_m = r.get(cm.metadata_column)
                src_by_cid[cid] = dict(raw_m) if isinstance(raw_m, dict) else None
        out: dict[str, dict[str, Any] | None] = {}
        for cid, chk in self._kb_tables.get(registration.kb_id, {}).items():
            if chk.tenant_id != registration.tenant_id:
                continue
            out[cid] = src_by_cid.get(cid)
        return out

    @staticmethod
    def _held_acl_visible(rec_acls: Sequence[str], caller_acls: Sequence[str] | None) -> bool:
        if caller_acls is None:
            return True
        r_set = {str(g).lower() for g in (rec_acls or ["public"])}
        if "public" in r_set:
            return True
        c_set = {str(g).lower() for g in caller_acls}
        return bool(r_set & c_set)

    async def save_held_facts(self, records: Sequence[HeldFactRecord]) -> int:
        for rec in records:
            self._held_facts[(rec.tenant_id, rec.held_id)] = rec.model_copy(deep=True)
        return len(records)

    async def get_held_fact(
        self,
        tenant_id: str,
        held_id: str,
        caller_acl_groups: Sequence[str] | None = None,
    ) -> HeldFactRecord | None:
        rec = self._held_facts.get((tenant_id, held_id))
        if rec is None or not self._held_acl_visible(rec.acl_groups, caller_acl_groups):
            return None
        return rec.model_copy(deep=True)

    async def list_held_facts(
        self,
        tenant_id: str,
        status: str | None = None,
        kb_id: str | None = None,
        caller_acl_groups: Sequence[str] | None = None,
        limit: int = 100,
    ) -> list[HeldFactRecord]:
        st_norm = status.strip().upper() if status else None
        out = [
            r.model_copy(deep=True)
            for (tid, _), r in self._held_facts.items()
            if tid == tenant_id
            and (st_norm is None or r.status.value == st_norm)
            and (kb_id is None or r.kb_id == kb_id)
            and self._held_acl_visible(r.acl_groups, caller_acl_groups)
        ]
        out.sort(key=lambda x: x.updated_at, reverse=True)
        return out[:limit]

    async def delete_held_facts_for_chunks(
        self, tenant_id: str, chunk_ids: Sequence[str], only_held: bool = True
    ) -> int:
        if not chunk_ids:
            return 0
        c_set = set(chunk_ids)
        to_del = [
            k
            for k, r in self._held_facts.items()
            if k[0] == tenant_id
            and r.chunk_id in c_set
            and (not only_held or r.status.value == "HELD")
        ]
        for k in to_del:
            del self._held_facts[k]
        return len(to_del)

    async def save_build_saga(self, saga: GraphBuildSagaRecord) -> None:
        self._build_sagas[(saga.tenant_id, saga.saga_id)] = saga.model_copy(deep=True)

    async def get_build_saga(self, tenant_id: str, saga_id: str) -> GraphBuildSagaRecord | None:
        rec = self._build_sagas.get((tenant_id, saga_id))
        return rec.model_copy(deep=True) if rec is not None else None

    async def get_build_saga_by_idempotency_key(
        self, tenant_id: str, idempotency_key: str
    ) -> GraphBuildSagaRecord | None:
        matches = [
            s.model_copy(deep=True)
            for (tid, _), s in self._build_sagas.items()
            if tid == tenant_id and s.idempotency_key == idempotency_key
        ]
        if not matches:
            return None
        matches.sort(key=lambda s: s.updated_at, reverse=True)
        return matches[0]

    async def list_build_sagas(
        self,
        tenant_id: str,
        stages: Sequence[str] | None = None,
        limit: int = 50,
    ) -> list[GraphBuildSagaRecord]:
        stage_set = {str(st).upper() for st in stages} if stages else None
        items = [
            s.model_copy(deep=True)
            for (tid, _), s in self._build_sagas.items()
            if tid == tenant_id and (stage_set is None or s.stage.value in stage_set)
        ]
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return items[:limit]

    async def delete_watermarks_for_chunks(
        self, kb_chunk_pairs: Sequence[tuple[str, str]]
    ) -> int:
        removed = 0
        for kb_id, cid in kb_chunk_pairs:
            if self._watermarks.pop((kb_id, cid), None) is not None:
                removed += 1
        return removed

    async def invalidate_chunk_watermarks(
        self,
        tenant_id: str,
        kb_ids: Sequence[str] | None = None,
        domain_paths: Sequence[str] | None = None,
        lexical_terms: Sequence[str] | None = None,
        chunk_ids: Sequence[str] | None = None,
    ) -> int:
        kb_allow = set(kb_ids) if kb_ids else None
        cid_allow = set(chunk_ids) if chunk_ids else None
        dom_filters = [normalize_domain_path(d) for d in (domain_paths or []) if d]
        terms = [t.strip().lower() for t in (lexical_terms or []) if len(t.strip()) >= 3]
        if kb_allow is None and cid_allow is None and not dom_filters and not terms:
            return 0
        pairs: list[tuple[str, str]] = []
        for kid, table in self._kb_tables.items():
            if kb_allow is not None and kid not in kb_allow:
                continue
            for cid, chk in table.items():
                if chk.tenant_id != tenant_id:
                    continue
                if (kid, cid) not in self._watermarks:
                    continue
                if cid_allow is not None and cid not in cid_allow:
                    continue
                if dom_filters and not domain_matches_filter(chk.domain_tag, dom_filters):
                    continue
                if terms:
                    low_txt = (chk.text or "").lower()
                    if not any(term in low_txt for term in terms):
                        continue
                pairs.append((kid, cid))
        return await self.delete_watermarks_for_chunks(pairs)

    async def save_ontology_proposal(self, proposal: Any) -> None:
        self._proposals[(proposal.tenant_id, proposal.proposal_id)] = proposal.model_copy(deep=True)

    async def get_ontology_proposal(self, tenant_id: str, proposal_id: str) -> Any | None:
        rec = self._proposals.get((tenant_id, proposal_id))
        return rec.model_copy(deep=True) if rec is not None else None

    async def list_ontology_proposals(
        self, tenant_id: str, status: str | None = None
    ) -> list[Any]:
        items = [
            p.model_copy(deep=True)
            for (tid, _), p in self._proposals.items()
            if tid == tenant_id and (status is None or p.status.value == status.upper())
        ]
        items.sort(key=lambda x: x.updated_at, reverse=True)
        return items

    async def rename_entity_ontology_class(
        self, tenant_id: str, old_class: str, new_class: str
    ) -> int:
        updated = 0
        for (tid, _), ent in self._entity_index.items():
            if tid == tenant_id and ent.ontology_class == old_class:
                ent.ontology_class = new_class
                updated += 1
        return updated

    async def save_content_source(self, config: Any, state: dict[str, Any] | None = None) -> None:
        key = (config.tenant_id, config.source_id)
        old = self._sources.get(key)
        kept = state if state is not None else (old[1] if old else {})
        self._sources[key] = (config.model_copy(deep=True), json.loads(json.dumps(kept)))

    async def list_content_sources(self, tenant_id: str | None = None) -> list[tuple[Any, dict[str, Any]]]:
        return [
            (c.model_copy(deep=True), json.loads(json.dumps(st)))
            for (tid, _), (c, st) in sorted(self._sources.items())
            if tenant_id is None or tid == tenant_id
        ]

    async def delete_content_source(self, tenant_id: str, source_id: str) -> bool:
        self._source_items.pop((tenant_id, source_id), None)
        return self._sources.pop((tenant_id, source_id), None) is not None

    async def load_source_items(self, tenant_id: str, source_id: str) -> dict[str, Any]:
        return {k: v.model_copy(deep=True) for k, v in self._source_items.get((tenant_id, source_id), {}).items()}

    async def save_source_items(self, items: Sequence[Any]) -> None:
        for it in items:
            self._source_items.setdefault((it.tenant_id, it.source_id), {})[it.item_id] = it.model_copy(deep=True)

    async def delete_source_items(self, tenant_id: str, source_id: str, item_ids: Sequence[str]) -> None:
        for i in item_ids:
            self._source_items.get((tenant_id, source_id), {}).pop(i, None)

    async def save_warehouse_connector(self, config: Any) -> None:
        self._connectors[(config.tenant_id, config.connector_id)] = config.model_copy(deep=True)

    async def list_warehouse_connectors(self, tenant_id: str | None = None) -> list[Any]:
        return [
            c.model_copy(deep=True)
            for (tid, _), c in sorted(self._connectors.items())
            if tenant_id is None or tid == tenant_id
        ]

    async def delete_warehouse_connector(self, tenant_id: str, connector_id: str) -> bool:
        return self._connectors.pop((tenant_id, connector_id), None) is not None

    async def delete_chunks_by_ids(
        self, tenant_id: str, kb_id: str, chunk_ids: Sequence[str]
    ) -> list[str]:
        table = self._kb_tables.get(kb_id, {})
        gone = [c for c in chunk_ids if c in table and table[c].tenant_id == tenant_id]
        for cid in gone:
            del table[cid]
            self._watermarks.pop((kb_id, cid), None)
        if gone:
            await self.delete_held_facts_for_chunks(tenant_id, gone, only_held=False)
        return gone

    async def try_acquire_advisory_lock(self, lock_key: int) -> bool:
        if lock_key in self._advisory_locks:
            return False
        self._advisory_locks.add(lock_key)
        return True

    async def release_advisory_lock(self, lock_key: int) -> None:
        self._advisory_locks.discard(lock_key)

    async def save_tbox(self, tbox: EnterpriseCompiledTBox) -> None:
        self._tboxes[tbox.tenant_id] = tbox

    async def load_tbox(self, tenant_id: str) -> EnterpriseCompiledTBox | None:
        return self._tboxes.get(tenant_id)

    async def save_sync_job(self, job: SyncJobRecord) -> None:
        self._sync_jobs[job.job_id] = job.model_copy(deep=True)

    async def enqueue_sync_job(self, job: SyncJobRecord, refuse_if_busy: bool) -> SyncJobRecord | None:
        for old in self._sync_jobs.values():
            if old.tenant_id == job.tenant_id and old.status in (SyncJobStatus.QUEUED, SyncJobStatus.RUNNING):
                if refuse_if_busy:
                    return None
                if old.status == SyncJobStatus.QUEUED and same_job(old, job):
                    return old.model_copy(deep=True)
        self._sync_jobs[job.job_id] = job.model_copy(deep=True)
        return job

    async def claim_sync_job(
        self, worker_id: str, kinds: Sequence[str], job_id: str | None = None
    ) -> SyncJobRecord | None:
        running = {j.tenant_id for j in self._sync_jobs.values() if j.status == SyncJobStatus.RUNNING}
        now = utc_now_iso()
        due = [
            j
            for j in self._sync_jobs.values()
            if j.status == SyncJobStatus.QUEUED and j.resumable and j.kind in kinds and j.tenant_id not in running
            and (j.run_after or "") <= now and job_id in (None, j.job_id)
        ]
        if not due:
            return None
        job = min(due, key=lambda j: (-j.priority, j.created_at))
        start_attempt(job, worker_id)
        return job.model_copy(deep=True)

    async def beat_sync_job(self, job: SyncJobRecord) -> bool:
        job.heartbeat_at = utc_now_iso()
        return await self.finish_sync_job(job, job.attempts)

    async def finish_sync_job(self, job: SyncJobRecord, attempts: int) -> bool:
        cur = self._sync_jobs.get(job.job_id)
        if cur is None or cur.status != SyncJobStatus.RUNNING or cur.attempts != attempts:
            return False
        self._sync_jobs[job.job_id] = job.model_copy(deep=True)
        return True

    async def recover_lost_sync_jobs(
        self, stale_timeout_sec: float, job_id: str | None = None
    ) -> list[SyncJobRecord]:
        out = []
        for j in self._sync_jobs.values():
            if job_id in (None, j.job_id) and is_job_lost(j, stale_timeout_sec):
                settle_lost_job(j)
                out.append(j.model_copy(deep=True))
        return out

    async def get_sync_job(self, job_id: str) -> SyncJobRecord | None:
        rec = self._sync_jobs.get(job_id)
        return rec.model_copy(deep=True) if rec is not None else None

    async def append_dlq_record(self, record: DLQFailedChunkRecord) -> None:
        self._dlq_records.append(record)

    async def list_dlq_records(self, tenant_id: str | None = None) -> list[DLQFailedChunkRecord]:
        if tenant_id is None:
            return list(self._dlq_records)
        return [r for r in self._dlq_records if r.tenant_id == tenant_id]

    async def resolve_dlq_records(self, tenant_id: str, chunk_ids: Sequence[str]) -> None:
        done = set(chunk_ids)
        self._dlq_records = [r for r in self._dlq_records if r.tenant_id != tenant_id or r.chunk_id not in done]

    async def list_sync_jobs(
        self, tenant_id: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[SyncJobRecord]:
        jobs = list(self._sync_jobs.values())
        if tenant_id is not None:
            jobs = [j for j in jobs if j.tenant_id == tenant_id]
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[offset : offset + limit]

    async def list_kb_documents(
        self,
        tenant_id: str,
        kb_id: str,
        limit: int = 50,
        offset: int = 0,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[dict[str, Any]]:
        caller_set = {g.lower() for g in caller_acl_groups} if caller_acl_groups is not None else None
        allowed_tenants = set(_read_tenant_ids(tenant_id, include_shared))
        chunks = []
        for c in self._kb_tables.get(kb_id, {}).values():
            if c.tenant_id not in allowed_tenants:
                continue
            if caller_set is not None:
                c_acls = {g.lower() for g in (c.acl_groups or ["public"])}
                if "public" not in c_acls and not caller_set.intersection(c_acls):
                    continue
            chunks.append(c)
        by_doc: dict[str, dict[str, Any]] = {}
        for c in chunks:
            entry = by_doc.setdefault(
                c.doc_id,
                {
                    "doc_id": c.doc_id,
                    "kb_id": kb_id,
                    "tenant_id": c.tenant_id,
                    "chunk_count": 0,
                    "acl_groups": set(),
                    "title": c.metadata.get("title", c.doc_id),
                    "updated_at": c.updated_at,
                },
            )
            entry["chunk_count"] += 1
            entry["acl_groups"].update(c.acl_groups)
            if c.updated_at > entry["updated_at"]:
                entry["updated_at"] = c.updated_at
        docs = [
            {**d, "acl_groups": sorted(d["acl_groups"])}
            for d in sorted(by_doc.values(), key=lambda x: x["doc_id"])
        ]
        return docs[offset : offset + limit]

    async def save_community_summaries(
        self, tenant_id: str, summaries: Sequence[CommunitySummaryRecord]
    ) -> None:
        self._communities[tenant_id] = list(summaries)

    async def replace_kb_profiles(self, tenant_id: str, kb_id: str, profiles: Sequence[KBProfile]) -> None:
        self._kb_profiles[(tenant_id, kb_id)] = list(profiles)

    async def list_kb_profiles(self, tenant_id: str, kb_id: str | None = None, include_shared: bool = False) -> list[KBProfile]:
        tids = _read_tenant_ids(tenant_id, include_shared)
        return [p for (tid, kid), ps in self._kb_profiles.items() if tid in tids and kb_id in (None, kid) for p in ps]

    async def load_community_summaries(
        self, tenant_id: str, include_shared: bool = False
    ) -> list[CommunitySummaryRecord]:
        out: list[CommunitySummaryRecord] = []
        for tid in _read_tenant_ids(tenant_id, include_shared):
            out.extend(self._communities.get(tid, []))
        return out

    async def get_legacy_sync_cursor(self, kb_id: str) -> str | None:
        return self._legacy_cursors.get(kb_id)

    async def set_legacy_sync_cursor(self, kb_id: str, cursor_iso: str) -> None:
        self._legacy_cursors[kb_id] = cursor_iso

    async def register_kb(self, registration: VectorKBRegistration) -> None:
        existing = self._kb_registry.get(registration.kb_id)
        if existing is not None and existing.tenant_id != registration.tenant_id:
            raise PermissionError(
                f"KB '{registration.kb_id}' is owned by another tenant and cannot be overwritten."
            )
        self._kb_registry[registration.kb_id] = registration
        self._kb_tables.setdefault(registration.kb_id, {})

    async def unregister_kb_chunks(self, tenant_id: str, kb_id: str) -> list[str]:
        existing = self._kb_registry.get(kb_id)
        if existing is None:
            return []
        if existing.tenant_id != tenant_id:
            raise PermissionError(f"KB '{kb_id}' belongs to another tenant.")
        del self._kb_registry[kb_id]
        removed_ids = list(self._kb_tables.pop(kb_id, {}).keys())
        self._kb_profiles.pop((tenant_id, kb_id), None)
        for key in [k for k in self._watermarks if k[0] == kb_id]:
            del self._watermarks[key]
        for key in [k for k, r in self._held_facts.items() if k[0] == tenant_id and r.kb_id == kb_id]:
            del self._held_facts[key]
        for key in [k for k in self._page_metadata if k[0] == tenant_id and k[1] == kb_id]:
            del self._page_metadata[key]
        self._forget_misses_for(tenant_id, kb_id)
        for key in [k for k in self._page_selections if k[0] == tenant_id and k[1] == kb_id]:
            del self._page_selections[key]
        return removed_ids

    async def delete_document_chunks(self, tenant_id: str, kb_id: str, doc_id: str) -> list[str]:
        existing = self._kb_registry.get(kb_id)
        if existing is not None and existing.tenant_id != tenant_id:
            raise PermissionError(f"KB '{kb_id}' belongs to another tenant.")
        table = self._kb_tables.get(kb_id, {})
        to_delete = [
            cid for cid, chk in table.items() if chk.tenant_id == tenant_id and chk.doc_id == doc_id
        ]
        for cid in to_delete:
            del table[cid]
            self._watermarks.pop((kb_id, cid), None)
        if to_delete:
            await self.delete_held_facts_for_chunks(tenant_id, to_delete, only_held=False)
        self._page_metadata.pop((tenant_id, kb_id, doc_id), None)
        self._forget_misses_for(tenant_id, kb_id, to_delete)
        for key in [
            k
            for k, sel in self._page_selections.items()
            if k[0] == tenant_id and k[1] == kb_id and (k[2] == doc_id or sel.doc_id == doc_id)
        ]:
            del self._page_selections[key]
        return to_delete

    async def delete_canonical_entity_embeddings(
        self, tenant_id: str, entity_ids: Sequence[str]
    ) -> int:
        removed = 0
        for eid in entity_ids:
            if self._entity_index.pop((tenant_id, eid), None) is not None:
                removed += 1
        return removed

    async def fetch_tenant_chunk_acl_map(
        self, tenant_id: str, chunk_ids: Sequence[str] | None = None
    ) -> dict[str, list[str]]:
        if chunk_ids is not None and len(chunk_ids) == 0:
            return {}
        allow = set(chunk_ids) if chunk_ids is not None else None
        acl_map: dict[str, list[str]] = {}
        for kb_chunks in self._kb_tables.values():
            for cid, chk in kb_chunks.items():
                if chk.tenant_id == tenant_id and (allow is None or cid in allow):
                    acl_map[cid] = list(chk.acl_groups or ["public"])
        return acl_map

    async def update_chunks_acls(
        self,
        tenant_id: str,
        kb_id: str,
        acl_groups: Sequence[str],
        doc_id: str | None = None,
        table_fqn: str | None = None,
        chunk_ids: Sequence[str] | None = None,
    ) -> list[str]:
        normalized = sorted({str(g).strip().lower() for g in acl_groups if str(g).strip()}) or ["public"]
        cid_allow = set(chunk_ids) if chunk_ids is not None else None
        affected: list[str] = []
        for cid, chk in self._kb_tables.get(kb_id, {}).items():
            if chk.tenant_id != tenant_id:
                continue
            if cid_allow is not None and cid not in cid_allow:
                continue
            if doc_id is not None and chk.doc_id != doc_id:
                continue
            if table_fqn is not None and chk.metadata.get("table_fqn") != table_fqn:
                continue
            chk.acl_groups = list(normalized)
            chk.metadata["acl_groups"] = list(normalized)
            affected.append(cid)
        if affected:
            aff_set = set(affected)
            for (tid, _), hrec in self._held_facts.items():
                if tid == tenant_id and hrec.chunk_id in aff_set:
                    hrec.acl_groups = list(normalized)
        if doc_id is not None:
            for (tid, kid, pid), sel in self._page_selections.items():
                if tid == tenant_id and kid == kb_id and (pid == doc_id or sel.doc_id == doc_id):
                    sel.acl_groups = list(normalized)
        return affected

    async def purge_tenant(self, tenant_id: str) -> dict[str, int]:
        kb_ids = [kid for kid, reg in self._kb_registry.items() if reg.tenant_id == tenant_id]
        chunks_removed = 0
        for kid in kb_ids:
            chunks_removed += await self.unregister_kb(tenant_id, kid)
        ent_removed = 0
        for eid in [k for k, v in self._entity_index.items() if v.tenant_id == tenant_id]:
            del self._entity_index[eid]
            ent_removed += 1
        tbox_removed = 1 if self._tboxes.pop(tenant_id, None) is not None else 0
        self._connectors = {k: v for k, v in self._connectors.items() if k[0] != tenant_id}
        self._sources = {k: v for k, v in self._sources.items() if k[0] != tenant_id}
        self._source_items = {k: v for k, v in self._source_items.items() if k[0] != tenant_id}
        self._proposals = {k: v for k, v in self._proposals.items() if k[0] != tenant_id}
        self._build_sagas = {k: v for k, v in self._build_sagas.items() if k[0] != tenant_id}
        self._held_facts = {k: v for k, v in self._held_facts.items() if k[0] != tenant_id}
        self._page_metadata = {k: v for k, v in self._page_metadata.items() if k[0] != tenant_id}
        self._page_selections = {k: v for k, v in self._page_selections.items() if k[0] != tenant_id}
        self._query_misses = {k: v for k, v in self._query_misses.items() if k[0] != tenant_id}
        self._concepts = {k: v for k, v in self._concepts.items() if k[0] != tenant_id}
        self._concept_embeddings = {k: v for k, v in self._concept_embeddings.items() if k[0] != tenant_id}
        self._concept_conflicts = {k: v for k, v in self._concept_conflicts.items() if k[0] != tenant_id}
        jobs_removed = 0
        for jid in [k for k, v in self._sync_jobs.items() if v.tenant_id == tenant_id]:
            del self._sync_jobs[jid]
            jobs_removed += 1
        before_dlq = len(self._dlq_records)
        self._dlq_records = [r for r in self._dlq_records if r.tenant_id != tenant_id]
        return {
            "kbs_removed": len(kb_ids),
            "chunks_removed": chunks_removed,
            "entity_embeddings_removed": ent_removed,
            "tboxes_removed": tbox_removed,
            "sync_jobs_removed": jobs_removed,
            "dlq_records_removed": before_dlq - len(self._dlq_records),
        }

    async def list_registered_kbs(
        self, tenant_id: str | None = None, include_shared: bool = False
    ) -> list[VectorKBRegistration]:
        all_kbs = list(self._kb_registry.values())
        if tenant_id is not None:
            allowed = set(_read_tenant_ids(tenant_id, include_shared))
            return [kb for kb in all_kbs if kb.tenant_id in allowed]
        return all_kbs

    async def upsert_kb_chunks(self, kb_id: str, chunks: Sequence[VectorChunkRecord]) -> int:
        if not chunks:
            return 0
        if kb_id not in self._kb_registry:
            # Auto-register default KB entry if needed
            first_tenant = chunks[0].tenant_id
            first_domain = chunks[0].domain_tag
            first_dim = chunks[0].native_embedding_dim if chunks[0].native_embedding_dim > 0 else 768
            await self.register_kb(
                VectorKBRegistration(
                    kb_id=kb_id,
                    tenant_id=first_tenant,
                    domain_tag=first_domain,
                    table_name=f"pgvec_{kb_id}",
                    embedding_dim=first_dim,
                )
            )

        reg = self._kb_registry[kb_id]
        for chk in chunks:
            if chk.tenant_id != reg.tenant_id:
                raise PermissionError(
                    f"Cannot write chunk for tenant '{chk.tenant_id}' into KB '{kb_id}' owned by another tenant."
                )

        table = self._kb_tables.setdefault(kb_id, {})
        missing_native = [c for c in chunks if not c.native_embedding]
        if missing_native:
            n_vecs = self.embedding_provider.embed_batch(
                [c.text for c in missing_native], dim=reg.embedding_dim
            )
            for c, nv in zip(missing_native, n_vecs):
                c.native_embedding = nv
                c.native_embedding_dim = reg.embedding_dim
        missing_canon = [c for c in chunks if not c.canonical_embedding]
        if missing_canon:
            c_vecs = self.embedding_provider.embed_batch(
                [c.text for c in missing_canon], dim=self.canonical_dim
            )
            for c, cv in zip(missing_canon, c_vecs):
                c.canonical_embedding = cv

        count = 0
        for chk in chunks:
            prev = table.get(chk.chunk_id)
            if prev is not None and prev.tenant_id != chk.tenant_id:
                raise PermissionError(
                    f"Chunk '{chk.chunk_id}' belongs to another tenant and cannot be overwritten."
                )
            table[chk.chunk_id] = chk
            count += 1
        return count

    async def fetch_kb_chunk_hashes(
        self, kb_id: str, tenant_id: str | None = None
    ) -> dict[str, str]:
        table = self._kb_tables.get(kb_id, {})
        return {
            cid: chk.content_sha256
            for cid, chk in table.items()
            if tenant_id is None or chk.tenant_id == tenant_id
        }

    async def count_kb_chunks(
        self,
        kb_id: str,
        tenant_id: str | None = None,
    ) -> int:
        table = self._kb_tables.get(kb_id, {})
        if tenant_id is None:
            return len(table)
        return sum(1 for c in table.values() if c.tenant_id == tenant_id)

    async def readable_kb_ids(self, tenant_id: str, caller_acl_groups: Sequence[str] | None) -> set[str]:
        tids = _read_tenant_ids(tenant_id, True)
        mine = None if caller_acl_groups is None else {g.lower() for g in caller_acl_groups} | {"public"}
        return {
            kb_id for kb_id, table in self._kb_tables.items()
            if any(c.tenant_id in tids and (mine is None or mine & {g.lower() for g in c.acl_groups or ["public"]}) for c in table.values())
        }

    async def best_passage_of_pages(
        self, tenant_id: str, pages: Sequence[tuple[str, str]], query_embedding: Sequence[float], *,
        domain_filter: list[str] | None = None, caller_acl_groups: list[str] | None = None,
    ) -> list[RetrievedChunkContext]:
        ids: list[str] = []
        for kb_id, page_id in dict.fromkeys(pages):
            near: list[tuple[float, str]] = []
            for c in self._kb_tables.get(kb_id, {}).values():
                if str(c.metadata.get("page_id") or c.doc_id) != page_id:
                    continue
                if await self.fetch_chunks_by_ids(tenant_id, [c.chunk_id], None, domain_filter, caller_acl_groups):
                    near.append((-sum(a * b for a, b in zip(c.canonical_embedding or [], query_embedding)), c.chunk_id))
            if near:
                ids.append(min(near)[1])
        return await self.fetch_chunks_by_ids(tenant_id, ids, None, domain_filter, caller_acl_groups)

    async def fetch_document_chunk_ids(self, tenant_id: str, chunk_id: str, limit: int = 200) -> list[str]:
        for table in self._kb_tables.values():
            hit = table.get(chunk_id)
            if hit is not None and hit.tenant_id in _read_tenant_ids(tenant_id, True):
                same = [(c.chunk_id, c.metadata.get("chunk_index")) for c in table.values() if (c.tenant_id, c.doc_id) == (hit.tenant_id, hit.doc_id)]
                return _in_reading_order(same, chunk_id, limit)
        return []

    async def fetch_chunks_by_ids(
        self,
        tenant_id: str,
        chunk_ids: Sequence[str],
        kb_filter: list[str] | None = None,
        domain_filter: list[str] | None = None,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[RetrievedChunkContext]:
        if not chunk_ids:
            return []
        target_ids = set(chunk_ids)
        allowed_tenants = set(_read_tenant_ids(tenant_id, include_shared))
        caller_acls = {g.lower() for g in caller_acl_groups} if caller_acl_groups is not None else None
        out_by_id: dict[str, RetrievedChunkContext] = {}
        for kid, table in self._kb_tables.items():
            if kb_filter is not None and kid not in kb_filter:
                continue
            for cid, chk in table.items():
                if cid not in target_ids or chk.tenant_id not in allowed_tenants:
                    continue
                if domain_filter is not None and not domain_matches_filter(chk.domain_tag, domain_filter):
                    continue
                chk_acls = list(chk.acl_groups or ["public"])
                if caller_acls is not None:
                    c_set = {g.lower() for g in chk_acls}
                    if "public" not in c_set and not caller_acls.intersection(c_set):
                        continue
                out_by_id[cid] = RetrievedChunkContext(
                    chunk_id=chk.chunk_id,
                    kb_id=chk.kb_id,
                    domain_tag=chk.domain_tag,
                    doc_id=chk.doc_id,
                    text=chk.text,
                    rrf_score=0.0,
                    retrieval_channels=["hipporag2_bipartite_passage_ppr"],
                    acl_groups=chk_acls,
                    metadata=dict(chk.metadata or {}),
                )
        return [out_by_id[cid] for cid in chunk_ids if cid in out_by_id]

    async def fetch_kb_chunks(
        self,
        kb_id: str,
        only_unindexed_or_changed: bool = False,
        target_tbox_version: str | None = None,
        tenant_id: str | None = None,
        resolve_reference_text: bool = False,
        limit: int | None = None,
        target_extraction_version: str | None = None,
        doc_ids: Sequence[str] | None = None,
        with_vectors: bool = True,
    ) -> list[VectorChunkRecord]:
        if doc_ids is not None and len(doc_ids) == 0:
            return []
        doc_allow = set(doc_ids) if doc_ids is not None else None
        table = self._kb_tables.get(kb_id, {})
        values = [
            chk
            for chk in table.values()
            if (tenant_id is None or chk.tenant_id == tenant_id)
            and (doc_allow is None or chk.doc_id in doc_allow)
        ]
        if not only_unindexed_or_changed:
            return values[:limit] if limit else values

        delta_chunks: list[VectorChunkRecord] = []
        for chk in values:
            wm = self._watermarks.get((kb_id, chk.chunk_id))
            if wm is None:
                delta_chunks.append(chk)
            elif wm.content_sha256 != chk.content_sha256:
                delta_chunks.append(chk)
            elif target_tbox_version is not None and wm.tbox_version != target_tbox_version:
                delta_chunks.append(chk)
            elif (
                target_extraction_version is not None
                and wm.extraction_version != target_extraction_version
            ):
                delta_chunks.append(chk)
        return delta_chunks[:limit] if limit else delta_chunks

    async def iter_passage_heads(  # type: ignore[override]
        self, kb_id: str, tenant_id: str, batch_size: int = 2000
    ) -> AsyncIterator[list[PassageHead]]:
        found = await self.fetch_kb_chunks(kb_id, tenant_id=tenant_id)
        for i in range(0, len(found), batch_size):
            yield [PassageHead(c.chunk_id, c.doc_id, c.metadata or {}) for c in found[i : i + batch_size]]

    async def fetch_passages(
        self, kb_id: str, tenant_id: str, chunk_ids: Sequence[str], resolve_reference_text: bool = True
    ) -> list[VectorChunkRecord]:
        table = self._kb_tables.get(kb_id, {})
        return [c for cid in chunk_ids if (c := table.get(cid)) is not None and c.tenant_id == tenant_id]

    async def kb_fingerprint(self, kb_id: str, tenant_id: str) -> str:
        seen = hashlib.sha256()
        for c in await self.fetch_kb_chunks(kb_id, tenant_id=tenant_id):
            row = [c.chunk_id, c.doc_id, c.domain_tag, c.content_sha256, c.acl_groups, c.metadata]
            seen.update(json.dumps(row, sort_keys=True, default=str).encode())
        return seen.hexdigest()

    async def list_outdated_chunk_ids(self, kb_id: str, tenant_id: str) -> list[str]:
        return [
            c.chunk_id
            for c in await self.fetch_kb_chunks(kb_id, tenant_id=tenant_id)
            if (wm := self._watermarks.get((kb_id, c.chunk_id))) is not None and wm.content_sha256 != c.content_sha256
        ]

    async def iter_kb_vectors(  # type: ignore[override]
        self, kb: VectorKBRegistration, page_size: int = 5000
    ) -> AsyncIterator[tuple[list[str], list[list[float]], list[list[str]]]]:
        rows = [
            c
            for c in self._kb_tables.get(kb.kb_id, {}).values()
            if c.tenant_id == kb.tenant_id and (c.native_embedding or c.canonical_embedding)
        ]
        for i in range(0, len(rows), page_size):
            page = rows[i : i + page_size]
            yield (
                [c.chunk_id for c in page],
                [list(c.native_embedding or c.canonical_embedding) for c in page],
                [list(c.acl_groups or ["public"]) for c in page],
            )

    async def mark_chunks_watermarked(
        self,
        watermarks: Sequence[KBWatermarkState],
    ) -> None:
        for wm in watermarks:
            self._watermarks[(wm.kb_id, wm.chunk_id)] = wm

    async def fetch_watermarks_for_kb(self, kb_id: str) -> dict[str, KBWatermarkState]:
        return {
            cid: wm.model_copy(deep=True)
            for (kid, cid), wm in self._watermarks.items()
            if kid == kb_id and cid != "__legacy_cursor__"
        }

    async def upsert_canonical_entity_embeddings(
        self,
        entities: Sequence[KGEntityNode],
    ) -> None:
        missing = [ent for ent in entities if not ent.embedding]
        if missing:
            vecs = self.embedding_provider.embed_batch(
                [f"{e.ontology_class} {e.canonical_name} {e.summary}" for e in missing],
                dim=self.canonical_dim,
            )
            for ent, vec in zip(missing, vecs):
                ent.embedding = vec
        for ent in entities:
            self._entity_index[(ent.tenant_id, ent.entity_id)] = ent

    @staticmethod
    def _tokenize_bm25(text: str) -> list[str]:
        return re.findall(r"[a-z0-9_\-]+", text.lower())

    async def hybrid_search_chunks(
        self,
        tenant_id: str,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 6,
        kb_filter: list[str] | None = None,
        domain_filter: list[str] | None = None,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[RetrievedChunkContext]:
        candidate_chunks: list[VectorChunkRecord] = []
        kb_allow = set(kb_filter) if kb_filter else None
        allowed_tenants = set(_read_tenant_ids(tenant_id, include_shared))
        caller_acls = {g.lower() for g in caller_acl_groups} if caller_acl_groups is not None else None

        for kb_id, table in self._kb_tables.items():
            if kb_allow is not None and kb_id not in kb_allow:
                continue
            for chk in table.values():
                if chk.tenant_id not in allowed_tenants:
                    continue
                if domain_filter is not None and not domain_matches_filter(chk.domain_tag, domain_filter):
                    continue
                if caller_acls is not None:
                    chk_acls = {g.lower() for g in chk.acl_groups}
                    if "public" not in chk_acls and not caller_acls.intersection(chk_acls):
                        continue
                candidate_chunks.append(chk)

        if not candidate_chunks:
            return []

        # 1. Multi-Model Federated Dense Search:
        # Group KBs by (embedding_model_id, embedding_dim) so 100s of KBs with different
        # models (e.g. 384d BGE, 768d Gecko, 1024d Cohere, 1536d OpenAI) are searched natively
        # without re-embedding legacy chunks, then fused via scale-invariant rank-based RRF.
        chunks_by_model_group: dict[tuple[str, int], list[VectorChunkRecord]] = {}
        for chk in candidate_chunks:
            reg = self._kb_registry.get(chk.kb_id)
            model_id = reg.embedding_model_id if reg else "canonical"
            dim = chk.native_embedding_dim or (reg.embedding_dim if reg else self.canonical_dim)
            chunks_by_model_group.setdefault((model_id, dim), []).append(chk)

        query_vecs_by_model = self.model_router.embed_query_per_model_group(
            query_text, set(chunks_by_model_group.keys())
        )

        # 2. Lexical BM25-style ranking
        q_tokens = set(self._tokenize_bm25(query_text))
        lexical_scored: list[tuple[VectorChunkRecord, float]] = []
        for chk in candidate_chunks:
            c_tokens = self._tokenize_bm25(chk.text)
            c_set = set(c_tokens)
            overlap = q_tokens & c_set
            # Boost exact hyphenated identifiers (e.g. payment-router-01, PCI-DSS-4.0, CVE-2026-9981)
            score = sum(2.5 if "-" in tok or any(ch.isdigit() for ch in tok) else 1.0 for tok in overlap)
            lexical_scored.append((chk, score))
        lexical_scored.sort(key=lambda x: x[1], reverse=True)

        # 3. Scale-Invariant Reciprocal Rank Fusion (RRF, k=60) across all Model Groups + BM25
        w_dense, w_lex = _rank_weights()
        rrf_k = 60.0
        rrf_scores: dict[str, float] = {}
        channels: dict[str, list[str]] = {}
        chunk_lookup: dict[str, VectorChunkRecord] = {}

        for (model_id, dim), group_chunks in chunks_by_model_group.items():
            q_vec_native = query_vecs_by_model[(model_id, dim)]
            group_scored = [
                (
                    chk,
                    cosine_similarity(
                        q_vec_native,
                        chk.native_embedding if len(chk.native_embedding) == dim else chk.canonical_embedding,
                    ),
                )
                for chk in group_chunks
            ]
            group_scored.sort(key=lambda x: x[1], reverse=True)
            channel_tag = f"pgvector_native_{model_id}_{dim}d"
            for rank, (chk, _sim) in enumerate(group_scored[: max(top_k * 3, 15)], start=1):
                chunk_lookup[chk.chunk_id] = chk
                rrf_scores[chk.chunk_id] = rrf_scores.get(chk.chunk_id, 0.0) + (w_dense / (rrf_k + rank))
                if channel_tag not in channels.setdefault(chk.chunk_id, []):
                    channels[chk.chunk_id].append(channel_tag)

        for rank, (chk, lex_score) in enumerate(lexical_scored[: max(top_k * 4, 25)], start=1):
            if lex_score <= 0:
                continue
            chunk_lookup[chk.chunk_id] = chk
            rrf_scores[chk.chunk_id] = rrf_scores.get(chk.chunk_id, 0.0) + (w_lex / (rrf_k + rank))
            if "pg_tsvector_bm25" not in channels.setdefault(chk.chunk_id, []):
                channels[chk.chunk_id].append("pg_tsvector_bm25")

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[: max(top_k * 4, 40)]
        hits = [
            RetrievedChunkContext(
                chunk_id=cid,
                kb_id=chunk_lookup[cid].kb_id,
                domain_tag=chunk_lookup[cid].domain_tag,
                doc_id=chunk_lookup[cid].doc_id,
                text=chunk_lookup[cid].text,
                rrf_score=round(rrf_scores[cid], 5),
                retrieval_channels=channels.get(cid, []),
                metadata=_citation_fields(chunk_lookup[cid].metadata),
            )
            for cid in ranked_ids
        ]
        return _spread_documents(hits, top_k)

    async def search_similar_entities(
        self,
        tenant_id: str,
        query_embedding: list[float],
        top_k: int = 5,
        include_shared: bool = True,
    ) -> list[tuple[KGEntityNode, float]]:
        allowed_tenants = set(_read_tenant_ids(tenant_id, include_shared))
        scored: list[tuple[KGEntityNode, float]] = []
        for ent in self._entity_index.values():
            if ent.tenant_id not in allowed_tenants:
                continue
            sim = cosine_similarity(query_embedding, ent.embedding)
            scored.append((ent, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


def rank_hits_across_models(
    by_model: dict[Any, list[tuple[float, str]]],
    common_scores: dict[str, float] | None = None,
) -> dict[str, int]:
    """
    Rank (1 = best) of every hit from a search across existing KBs. `by_model` holds
    `(distance, chunk_id)` per embedding model: distances are comparable inside one model, so each
    model's hits are ranked together. Distances from different models are not comparable; when
    `common_scores` is given (similarity to the query in the fabric's own embedding space, for the
    best hits of each model) those hits are ranked together by that score, ahead of all others.
    """
    rank = {cid: pos for hits in by_model.values() for pos, (_, cid) in enumerate(sorted(hits), start=1)}
    if common_scores:
        best_first = sorted(common_scores, key=lambda cid: common_scores[cid], reverse=True)
        rank = {cid: len(best_first) + pos for cid, pos in rank.items()}
        rank.update({cid: pos for pos, cid in enumerate(best_first, start=1)})
    return rank


def scores_in_common_space(
    by_model: dict[Any, list[tuple[float, str]]], own_models: set[Any], per_model: int, per_foreign_model: int
) -> tuple[dict[str, float], list[str]]:
    """
    What is needed to rank hits of several embedding models together: the scores already known, and the
    chunk ids whose text must still be embedded. A model that is the fabric's own has distances in the
    common space already. Only the best hits of the others are embedded: that is the slow part of a query.
    """
    known = {cid: 1.0 - dist for m in own_models & set(by_model) for dist, cid in sorted(by_model[m])[:per_model]}
    missing = [cid for m, hits in by_model.items() if m not in own_models for _, cid in sorted(hits)[:per_foreign_model]]
    return known, missing


def _is_reference(metadata: dict[str, Any] | None) -> bool:
    return bool(metadata) and metadata.get("storage") == "reference"


class PostgresPgVectorStoreAdapter(PgVectorStorePort):
    """
    Production `asyncpg` PostgreSQL + `pgvector` Multi-KB Adapter.
    Reads heterogeneous legacy pgvector tables via `VectorKBColumnMapping`,
    tracks SHA-256 incremental watermarks in `kb_ingestion_watermarks`,
    and executes hybrid HNSW (`<=>`) + `ts_rank_cd` RRF queries.
    """

    def __init__(
        self,
        dsn: str,
        embedding_provider: EmbeddingProvider,
        canonical_dim: int = 256,
        auto_init_schema: bool = True,
        allowed_legacy_tables: Sequence[str] | None = None,
        model_router: FederatedEmbeddingModelRouter | None = None,
        dsn_aliases: dict[str, str] | None = None,
        existing_kb_storage: str | None = None,
    ):
        # "reference" (default): existing KBs keep only a pointer row (id, hash, ACL); text and
        # vectors stay in the source table. "copy": the old behaviour (text + 256-d vector copied).
        self.existing_kb_storage = (
            existing_kb_storage or os.getenv("KG_FABRIC_EXISTING_KB_STORAGE", "reference")
        ).strip().lower()
        if self.existing_kb_storage not in {"reference", "copy"}:
            raise ValueError("existing_kb_storage must be 'reference' or 'copy'.")
        self.dsn = dsn
        self.embedding_provider = embedding_provider
        # Best hits per foreign embedding model that are embedded again to rank them with the others
        self.rescore_per_model = max(1, int(os.getenv("KG_FABRIC_RESCORE_PER_MODEL", "20")))
        self._passage_vector_cache: dict[tuple[int, bytes], Any] = {}
        self._source_again_at: dict[str, float] = {}
        self.slow_sources: dict[str, str] = {}  # KB -> the index that its source table lacks, from its last sync
        self._index_pays: dict[tuple[Any, ...], tuple[float, bool]] = {}
        self._kb_again_at: dict[str, float] = {}  # source tables that cannot be searched as they are
        self.opensearch = OpenSearchSource()
        self._few_vectors: dict[tuple[str, ...], tuple[float, bool]] = {}
        self._kbs_seen: dict[tuple[str | None, bool], tuple[float, list[VectorKBRegistration]]] = {}
        self.canonical_dim = canonical_dim
        self.auto_init_schema = auto_init_schema
        self.model_router = model_router or FederatedEmbeddingModelRouter(embedding_provider)
        if allowed_legacy_tables is not None:
            self.allowed_legacy_tables = [p.strip() for p in allowed_legacy_tables if p.strip()]
        else:
            raw_env = os.getenv("KG_FABRIC_ALLOWED_LEGACY_TABLES", "").strip()
            self.allowed_legacy_tables = [p.strip() for p in raw_env.split(",") if p.strip()]
        if dsn_aliases is not None:
            self.dsn_aliases = dict(dsn_aliases)
        else:
            raw_aliases = os.getenv("KG_FABRIC_PG_DSN_ALIASES", "").strip()
            if raw_aliases.startswith("{"):
                parsed = json.loads(raw_aliases)
                self.dsn_aliases = {str(k): str(v) for k, v in parsed.items()} if isinstance(parsed, dict) else {}
            else:
                self.dsn_aliases = {}
        self._pool: Any = None
        self._pool_lock = asyncio.Lock()
        self._alias_pools: dict[str, Any] = {}
        self._advisory_lock_conns: dict[int, Any] = {}
        self.write_parallel = max(1, min(16, int(os.getenv("KG_FABRIC_WRITE_PARALLEL", "4"))))
        self._lex_refreshing: set[str] = set()
        self._bm25_index = False  # looked up until it is there
        self._bm25_missing_said = False
        self._iterative_scan: bool | None = None  # whether this pgvector can read on after filtering
        self._lex_tasks: set[asyncio.Task[Any]] = set()
        self._source_id_types: dict[str, str] = {}
        self.last_skipped_missing_acl: dict[str, int] = {}
        self.last_refused_rows: dict[str, list[str]] = {}
        self.source_search_failures_total = 0
        # async (tenant_id, query_text, existing_kbs, caller_acl_groups) -> the existing KBs worth searching; set by the service
        self.kb_router: Any = None
        # async (tenant_id, query_text, caller_acl_groups) -> WordCounts | None; set by the service
        self.word_counts: Any = None
        # Source tables have vectors only. So many of the nearest passages of each KB are also ranked by the words
        # of the question. 0 turns it off. See docs/scale_results.md
        self.source_keyword_pool = max(0, int(os.getenv("KG_FABRIC_SOURCE_KEYWORD_POOL", "40")))
        self.fanout_concurrency = max(1, int(os.getenv("KG_FABRIC_FANOUT_CONCURRENCY", "8")))
        # Connections of one process: to the app's own database, and to each database of another team
        self.pool_max = max(2, int(os.getenv("KG_FABRIC_PG_POOL_MAX", "10")))
        self.source_pool_max = max(1, int(os.getenv("KG_FABRIC_SOURCE_POOL_MAX", "4")))
        self._alias_locks: dict[str, asyncio.Lock] = {}

    async def _get_pool_for_alias(self, alias: str | None = None) -> Any:
        key = (alias or "primary").strip()
        if not key or key == "primary" or key not in self.dsn_aliases:
            return await self._get_pool()
        if key not in self._alias_pools:
            async with self._alias_locks.setdefault(key, asyncio.Lock()):  # as in _get_pool
                if key not in self._alias_pools:
                    import asyncpg

                    self._alias_pools[key] = await asyncpg.create_pool(
                        dsn=self.dsn_aliases[key], min_size=1, max_size=self.source_pool_max
                    )
        return self._alias_pools[key]

    @asynccontextmanager
    async def _scoped_alias_conn(
        self, alias: str | None, tenant_id: str | None = "*"
    ) -> AsyncIterator[Any]:
        pool = await self._get_pool_for_alias(alias)
        scope_val = tenant_id if tenant_id else "*"
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.current_tenant_id', $1, true)",
                    scope_val,
                )
                yield conn

    async def _get_pool(self) -> Any:
        if self._pool is not None:
            return self._pool
        async with self._pool_lock:  # the first requests come together, and only one of them sets up
            if self._pool is None:
                import asyncpg

                pool = await asyncpg.create_pool(dsn=self.dsn, min_size=1, max_size=self.pool_max)
                if self.auto_init_schema:
                    try:
                        async with pool.acquire() as conn:
                            await self._create_schema(conn)
                    except Exception as exc:
                        # Non-superuser runtime roles (`NOBYPASSRLS`) rely on pre-migrated schema
                        if "InsufficientPrivilege" not in type(exc).__name__ and "permission denied" not in str(exc).lower():
                            await pool.close()
                            raise
                self._pool = pool
        return self._pool

    async def _create_schema(self, conn: Any) -> None:
        """Servers and workers often start together. They take turns, or their index and extension locks cross."""
        await conn.execute("SELECT pg_advisory_lock(hashtextextended('kg_schema', 0))", timeout=None)
        try:
            await conn.execute(get_production_pgvector_ddl(self.canonical_dim))
            await self._ensure_bm25_index(conn)
        finally:
            await conn.execute("SELECT pg_advisory_unlock(hashtextextended('kg_schema', 0))")

    @asynccontextmanager
    async def _scoped_conn(self, tenant_id: str | None = "*") -> AsyncIterator[Any]:
        """
        Acquires a pooled connection inside a transaction and sets transaction-local
        `app.current_tenant_id` so PostgreSQL Row-Level Security policies enforce tenant
        boundaries directly in the database kernel for `NOBYPASSRLS` roles.
        """
        pool = await self._get_pool()
        scope_val = tenant_id if tenant_id else "*"
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    "SELECT set_config('app.current_tenant_id', $1, true)",
                    scope_val,
                )
                yield conn

    async def _widen_vector_scan(self, conn: Any, want: int) -> None:
        """
        The vector index returns its nearest rows first, 40 unless told otherwise, and the filters for
        tenant, permissions and domain apply after that. So ask it for as many as are wanted, and from
        pgvector 0.8 on let it read further until enough of them pass. For this transaction only.
        """
        if self._iterative_scan is None:
            version = str(await conn.fetchval("SELECT extversion FROM pg_extension WHERE extname = 'vector'") or "0")
            self._iterative_scan = tuple(int(x) for x in re.findall(r"\d+", version)[:2]) >= (0, 8)
        # The cost of random reads on an SSD, so that the planner does not avoid indexes
        await conn.execute(
            f"SET LOCAL hnsw.ef_search = {min(1000, max(40, want))}; SET LOCAL random_page_cost = 1.1; "
            "SET LOCAL jit = off; SET LOCAL plan_cache_mode = force_custom_plan"
            + ("; SET LOCAL hnsw.iterative_scan = strict_order" if self._iterative_scan else "")
        )

    async def _take_vector_index(self, conn: Any, tids: list[str], want: int) -> bool:
        """
        Under row-level security the planner expects far too few rows, and reads and sorts all passages of the tenant
        instead of asking the vector index. For this transaction it is made to use it, if the tenant has so large a part
        of the table that `want` of its rows turn up among the 20,000 nearest that pgvector reads at most.
        """
        key = (*tids, want)
        at, pays = self._index_pays.get(key, (0.0, False))
        if not at or time.monotonic() - at > 60.0:
            total = await conn.fetchval("SELECT reltuples::bigint FROM pg_class WHERE oid = 'unified_rag_chunks'::regclass")
            need = max(1, math.ceil(max(0, total) * want / 20_000))
            found = await conn.fetchval(
                f"SELECT count(*) FROM (SELECT 1 FROM unified_rag_chunks WHERE tenant_id = ANY($1::text[]) AND canonical_embedding IS NOT NULL LIMIT {need}) x", tids
            )
            pays = found >= need
            self._index_pays[key] = (time.monotonic(), pays)
        if pays:
            await conn.execute("SET LOCAL enable_sort = off")
        return pays

    async def migrate_schema_and_rls(
        self,
        app_role_name: str | None = None,
        app_role_password: str = "",
    ) -> None:
        """Idempotently applies schema tables, `acl_groups` column, RLS policies, and optional `NOBYPASSRLS` role."""
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await self._create_schema(conn)
            if app_role_name:
                await conn.execute(get_rls_app_role_ddl(app_role_name, app_role_password))

    @staticmethod
    async def _ensure_bm25_index(conn: Any) -> bool:
        """Creates the BM25 index if this server has pg_textsearch. Without it, `hybrid_search_chunks` ranks keywords itself."""
        ready = await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'pg_textsearch') "
            "AND current_setting('shared_preload_libraries') LIKE '%pg_textsearch%'"
        )
        if ready:
            await conn.execute("SET statement_timeout = 0")
            try:
                await conn.execute(BM25_INDEX_SQL, timeout=None)
            finally:
                await conn.execute("RESET statement_timeout")
        return bool(ready)

    async def _has_bm25_index(self, conn: Any) -> bool:
        if not self._bm25_index:
            self._bm25_index = bool(
                await conn.fetchval("SELECT indisvalid FROM pg_index WHERE indexrelid = to_regclass($1)", BM25_INDEX)
            )
            if not self._bm25_index and not self._bm25_missing_said:
                self._bm25_missing_said = True
                logger.warning(
                    "PostgreSQL has no BM25 index (extension pg_textsearch). Keyword search works without it, and gets slow "
                    "with hundreds of thousands of passages. See deploy/postgres/Dockerfile."
                )
        return self._bm25_index

    async def suspend_vector_index(self) -> None:
        """
        For the first load of an empty database: writing is many times faster, and the index is built once
        at the end with `build_vector_index`. Until then vector searches read the whole table.
        """
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            if await conn.fetchval("SELECT EXISTS (SELECT 1 FROM unified_rag_chunks)"):
                raise RuntimeError("The database already holds chunks. Dropping its vector index would slow every search.")
            await conn.execute("DROP INDEX IF EXISTS idx_unified_chunks_hnsw")
            await conn.execute(f"DROP INDEX IF EXISTS {BM25_INDEX}")
            self._bm25_index = False

    async def build_vector_index(self) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute("SET statement_timeout = 0")
            try:
                await conn.execute(VECTOR_INDEX_SQL, timeout=None)
                await self._ensure_bm25_index(conn)
                await conn.execute("ANALYZE unified_rag_chunks", timeout=None)
            finally:
                await conn.execute("RESET statement_timeout")

    async def try_acquire_advisory_lock(self, lock_key: int) -> bool:
        pool = await self._get_pool()
        conn = await pool.acquire()
        acquired = bool(await conn.fetchval("SELECT pg_try_advisory_lock($1)", int(lock_key)))
        if acquired:
            self._advisory_lock_conns[int(lock_key)] = conn
            return True
        await pool.release(conn)
        return False

    async def release_advisory_lock(self, lock_key: int) -> None:
        conn = self._advisory_lock_conns.pop(int(lock_key), None)
        if conn is not None and self._pool is not None:
            try:
                await conn.execute("SELECT pg_advisory_unlock($1)", int(lock_key))
            except Exception as exc:
                # The server drops the lock with the connection. The caller's own error matters more.
                logger.warning("Lock %s was already gone: %s", lock_key, exc)
            finally:
                await self._pool.release(conn)

    async def register_kb(self, registration: VectorKBRegistration) -> None:
        self._kbs_seen.clear()
        self._kb_again_at.pop(registration.kb_id, None)
        async with self._scoped_conn("*") as conn:
            existing_owner = await conn.fetchval(
                "SELECT tenant_id FROM kb_federation_registry WHERE kb_id = $1",
                registration.kb_id,
            )
            if existing_owner is not None and existing_owner != registration.tenant_id:
                raise PermissionError(
                    f"KB '{registration.kb_id}' is owned by another tenant and cannot be overwritten."
                )
        async with self._scoped_conn(registration.tenant_id) as conn:
            await conn.execute(
                """
                INSERT INTO kb_federation_registry (
                    kb_id, tenant_id, domain_tag, source_type, postgres_dsn_alias,
                    schema_name, table_name, embedding_dim, embedding_model_id,
                    column_mapping, page_mapping, acl_metadata_keys, default_acl_groups,
                    acknowledge_no_page_restrictions, owner_team, security_classification
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10::jsonb,$11::jsonb,$12::jsonb,$13::jsonb,$14,$15,$16)
                ON CONFLICT (kb_id) DO UPDATE SET
                    domain_tag = EXCLUDED.domain_tag,
                    source_type = EXCLUDED.source_type,
                    schema_name = EXCLUDED.schema_name,
                    table_name = EXCLUDED.table_name,
                    embedding_dim = EXCLUDED.embedding_dim,
                    embedding_model_id = EXCLUDED.embedding_model_id,
                    column_mapping = EXCLUDED.column_mapping,
                    page_mapping = EXCLUDED.page_mapping,
                    acl_metadata_keys = EXCLUDED.acl_metadata_keys,
                    default_acl_groups = EXCLUDED.default_acl_groups,
                    acknowledge_no_page_restrictions = EXCLUDED.acknowledge_no_page_restrictions
                WHERE kb_federation_registry.tenant_id = EXCLUDED.tenant_id
                """,
                registration.kb_id,
                registration.tenant_id,
                registration.domain_tag,
                registration.source_type.value,
                registration.postgres_dsn_alias,
                registration.schema_name,
                registration.table_name,
                registration.embedding_dim,
                registration.embedding_model_id,
                json.dumps(registration.column_mapping.model_dump()),
                json.dumps(registration.page_mapping.model_dump()),
                json.dumps(registration.acl_metadata_keys),
                (
                    json.dumps(registration.default_acl_groups)
                    if registration.default_acl_groups is not None
                    else None
                ),
                bool(registration.acknowledge_no_page_restrictions),
                registration.owner_team,
                registration.security_classification,
            )

    async def unregister_kb_chunks(self, tenant_id: str, kb_id: str) -> list[str]:
        self._kbs_seen.clear()
        async with self._scoped_conn("*") as conn:
            owner = await conn.fetchval(
                "SELECT tenant_id FROM kb_federation_registry WHERE kb_id = $1", kb_id
            )
            if owner is not None and owner != tenant_id:
                raise PermissionError(f"KB '{kb_id}' belongs to another tenant.")
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                "DELETE FROM unified_rag_chunks WHERE tenant_id = $1 AND kb_id = $2 RETURNING chunk_id",
                tenant_id,
                kb_id,
            )
            chunk_ids = [r["chunk_id"] for r in rows]
            await conn.execute("DELETE FROM kb_ingestion_watermarks WHERE kb_id = $1", kb_id)
            await conn.execute(
                "DELETE FROM kg_held_facts WHERE tenant_id = $1 AND kb_id = $2",
                tenant_id,
                kb_id,
            )
            await conn.execute("DELETE FROM kg_kb_profiles WHERE tenant_id = $1 AND kb_id = $2", tenant_id, kb_id)
            await conn.execute(
                "DELETE FROM kg_page_metadata WHERE tenant_id = $1 AND kb_id = $2",
                tenant_id,
                kb_id,
            )
            await conn.execute(
                "DELETE FROM kg_page_selection WHERE tenant_id = $1 AND kb_id = $2",
                tenant_id,
                kb_id,
            )
            await conn.execute(
                "DELETE FROM kg_query_misses WHERE tenant_id = $1 AND EXISTS ("
                "SELECT 1 FROM jsonb_array_elements_text(chunk_keys) AS k WHERE starts_with(k, $2))",
                tenant_id,
                f"{kb_id}::",
            )
            await conn.execute(
                "DELETE FROM kb_federation_registry WHERE tenant_id = $1 AND kb_id = $2",
                tenant_id,
                kb_id,
            )
            return chunk_ids

    async def delete_document_chunks(self, tenant_id: str, kb_id: str, doc_id: str) -> list[str]:
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                "DELETE FROM unified_rag_chunks WHERE tenant_id = $1 AND kb_id = $2 AND doc_id = $3 RETURNING chunk_id",
                tenant_id,
                kb_id,
                doc_id,
            )
            chunk_ids = [r["chunk_id"] for r in rows]
            if chunk_ids:
                await conn.execute(
                    "DELETE FROM kb_ingestion_watermarks WHERE kb_id = $1 AND chunk_id = ANY($2::text[])",
                    kb_id,
                    chunk_ids,
                )
                await conn.execute(
                    "DELETE FROM kg_held_facts WHERE tenant_id = $1 AND chunk_id = ANY($2::text[])",
                    tenant_id,
                    chunk_ids,
                )
            await conn.execute(
                "DELETE FROM kg_page_metadata WHERE tenant_id = $1 AND kb_id = $2 AND page_id = $3",
                tenant_id,
                kb_id,
                doc_id,
            )
            await conn.execute(
                "DELETE FROM kg_page_selection WHERE tenant_id = $1 AND kb_id = $2 AND (page_id = $3 OR doc_id = $3)",
                tenant_id,
                kb_id,
                doc_id,
            )
            await conn.execute(
                "DELETE FROM kg_query_misses WHERE tenant_id = $1 AND chunk_keys ?| $2::text[]",
                tenant_id,
                [f"{kb_id}::{cid}" for cid in chunk_ids],
            )
            return chunk_ids

    async def save_content_source(self, config: Any, state: dict[str, Any] | None = None) -> None:
        async with self._scoped_conn(config.tenant_id) as conn:
            await conn.execute(
                """
                INSERT INTO kg_content_sources (tenant_id, source_id, config_json, state_json)
                VALUES ($1, $2, $3::jsonb, COALESCE($4::jsonb, '{}'::jsonb))
                ON CONFLICT (tenant_id, source_id) DO UPDATE SET
                    config_json = EXCLUDED.config_json,
                    state_json = COALESCE($4::jsonb, kg_content_sources.state_json),
                    updated_at = NOW()
                """,
                config.tenant_id, config.source_id, config.model_dump_json(),
                json.dumps(state) if state is not None else None,
            )

    async def list_content_sources(self, tenant_id: str | None = None) -> list[tuple[Any, dict[str, Any]]]:
        from ..connectors.base import ContentSourceConfig

        async with self._scoped_conn(tenant_id or "*") as conn:
            rows = await conn.fetch(
                "SELECT config_json, state_json FROM kg_content_sources "
                "WHERE ($1::text IS NULL OR tenant_id = $1) ORDER BY tenant_id, source_id",
                tenant_id,
            )
        return [
            (ContentSourceConfig.model_validate(self._parse_json_safe(r["config_json"])), self._parse_json_safe(r["state_json"]) or {})
            for r in rows
        ]

    async def delete_content_source(self, tenant_id: str, source_id: str) -> bool:
        async with self._scoped_conn(tenant_id) as conn:
            await conn.execute("DELETE FROM kg_source_items WHERE tenant_id = $1 AND source_id = $2", tenant_id, source_id)
            res = await conn.execute("DELETE FROM kg_content_sources WHERE tenant_id = $1 AND source_id = $2", tenant_id, source_id)
        return res.endswith(" 1")

    async def load_source_items(self, tenant_id: str, source_id: str) -> dict[str, Any]:
        from ..connectors.base import SourceItem

        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                "SELECT item_id, item_json FROM kg_source_items WHERE tenant_id = $1 AND source_id = $2", tenant_id, source_id
            )
        return {r["item_id"]: SourceItem.model_validate(self._parse_json_safe(r["item_json"])) for r in rows}

    async def save_source_items(self, items: Sequence[Any]) -> None:
        if not items:
            return
        async with self._scoped_conn(items[0].tenant_id) as conn:
            await conn.executemany(
                """
                INSERT INTO kg_source_items (tenant_id, source_id, item_id, item_json) VALUES ($1, $2, $3, $4::jsonb)
                ON CONFLICT (tenant_id, source_id, item_id) DO UPDATE SET item_json = EXCLUDED.item_json
                """,
                [(i.tenant_id, i.source_id, i.item_id, i.model_dump_json()) for i in items],
            )

    async def delete_source_items(self, tenant_id: str, source_id: str, item_ids: Sequence[str]) -> None:
        async with self._scoped_conn(tenant_id) as conn:
            await conn.execute(
                "DELETE FROM kg_source_items WHERE tenant_id = $1 AND source_id = $2 AND item_id = ANY($3::text[])",
                tenant_id, source_id, list(item_ids),
            )

    async def save_warehouse_connector(self, config: Any) -> None:
        async with self._scoped_conn(config.tenant_id) as conn:
            await conn.execute(
                """
                INSERT INTO kg_warehouse_connectors (tenant_id, connector_id, config_json, updated_at)
                VALUES ($1, $2, $3::jsonb, NOW())
                ON CONFLICT (tenant_id, connector_id)
                DO UPDATE SET config_json = EXCLUDED.config_json, updated_at = NOW()
                """,
                config.tenant_id,
                config.connector_id,
                config.model_dump_json(),
            )

    async def list_warehouse_connectors(self, tenant_id: str | None = None) -> list[Any]:
        from ..catalog_ingestor import WarehouseConnectorConfig

        async with self._scoped_conn(tenant_id or "*") as conn:
            rows = await conn.fetch(
                "SELECT config_json FROM kg_warehouse_connectors "
                "WHERE ($1::text IS NULL OR tenant_id = $1) ORDER BY tenant_id, connector_id",
                tenant_id,
            )
        return [WarehouseConnectorConfig.model_validate(self._parse_json_safe(r["config_json"])) for r in rows]

    async def delete_warehouse_connector(self, tenant_id: str, connector_id: str) -> bool:
        async with self._scoped_conn(tenant_id) as conn:
            res = await conn.execute(
                "DELETE FROM kg_warehouse_connectors WHERE tenant_id = $1 AND connector_id = $2",
                tenant_id,
                connector_id,
            )
        return res.endswith(" 1")

    async def save_ontology_proposal(self, proposal: Any) -> None:
        async with self._scoped_conn(proposal.tenant_id) as conn:
            await conn.execute(
                """
                INSERT INTO kg_ontology_proposals (tenant_id, proposal_id, status, proposal_json, updated_at)
                VALUES ($1, $2, $3, $4::jsonb, NOW())
                ON CONFLICT (tenant_id, proposal_id)
                DO UPDATE SET
                    status = EXCLUDED.status,
                    proposal_json = EXCLUDED.proposal_json,
                    updated_at = NOW()
                """,
                proposal.tenant_id,
                proposal.proposal_id,
                proposal.status.value,
                proposal.model_dump_json(),
            )

    async def get_ontology_proposal(self, tenant_id: str, proposal_id: str) -> Any | None:
        from ..ontology_governance import OntologyProposalRecord

        async with self._scoped_conn(tenant_id) as conn:
            row = await conn.fetchrow(
                "SELECT proposal_json FROM kg_ontology_proposals WHERE tenant_id = $1 AND proposal_id = $2",
                tenant_id,
                proposal_id,
            )
            if not row:
                return None
            return OntologyProposalRecord.model_validate(self._parse_json_safe(row["proposal_json"]))

    async def list_ontology_proposals(
        self, tenant_id: str, status: str | None = None
    ) -> list[Any]:
        from ..ontology_governance import OntologyProposalRecord

        norm_status = status.upper() if status else None
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT proposal_json
                FROM kg_ontology_proposals
                WHERE tenant_id = $1 AND ($2::text IS NULL OR status = $2)
                ORDER BY updated_at DESC
                """,
                tenant_id,
                norm_status,
            )
        return [
            OntologyProposalRecord.model_validate(self._parse_json_safe(r["proposal_json"]))
            for r in rows
        ]

    async def rename_entity_ontology_class(
        self, tenant_id: str, old_class: str, new_class: str
    ) -> int:
        async with self._scoped_conn(tenant_id) as conn:
            cnt = await conn.fetchval(
                """
                WITH u AS (
                    UPDATE canonical_entity_embeddings
                    SET ontology_class = $3, updated_at = NOW()
                    WHERE tenant_id = $1 AND ontology_class = $2
                    RETURNING 1
                )
                SELECT count(*) FROM u
                """,
                tenant_id,
                old_class,
                new_class,
            )
        return int(cnt or 0)

    async def _source_id_type(self, kb: VectorKBRegistration) -> str:
        """
        The SQL type of the source table's key column, read from the catalog (never from a caller).
        Comparing in that type, instead of casting every key to text, keeps the key's index usable.
        """
        cached = self._source_id_types.get(kb.kb_id)
        if cached:
            return cached
        async with self._scoped_alias_conn(kb.postgres_dsn_alias, kb.tenant_id) as src:
            id_type = await src.fetchval(
                "SELECT format_type(a.atttypid, a.atttypmod) FROM pg_attribute a "
                "WHERE a.attrelid = to_regclass($1) AND a.attname = $2 AND NOT a.attisdropped",
                f'"{kb.schema_name}"."{kb.table_name}"',
                kb.column_mapping.id_column,
            )
        if not id_type:
            raise RuntimeError(f"Source table for KB '{kb.kb_id}' is missing.")
        self._source_id_types[kb.kb_id] = id_type
        return id_type

    async def find_deleted_source_chunk_ids(
        self, kb: VectorKBRegistration, page_size: int = 10_000
    ) -> list[str]:
        """
        Pages through the fabric's rows for the KB and asks the source table, by primary key,
        which of them still exist. Memory stays bounded and the source's own key index is used.
        """
        if kb.source_type not in OUTSIDE_SOURCES:
            return []
        cm = kb.column_mapping
        in_index = kb.source_type == KBSourceType.EXISTING_OPENSEARCH_KB
        source = id_type = ""
        if in_index:
            await self.opensearch.vector_size(kb)  # raises if the index is gone: never "all deleted"
        else:
            validate_legacy_table_access(
                schema_name=kb.schema_name,
                table_name=kb.table_name,
                column_names=[cm.id_column],
                allowed_patterns=self.allowed_legacy_tables,
                enforce_allowlist=True,
            )
            source = f'"{kb.schema_name}"."{kb.table_name}"'
            id_type = await self._source_id_type(kb)  # raises if the table is gone: never "all deleted"
        prefix = f"{kb.tenant_id}::{kb.kb_id}::"
        missing: list[str] = []
        last = ""
        while True:
            async with self._scoped_conn(kb.tenant_id) as conn:
                rows = await conn.fetch(
                    "SELECT chunk_id FROM unified_rag_chunks WHERE tenant_id = $1 AND kb_id = $2 "
                    "AND chunk_id > $3 ORDER BY chunk_id LIMIT $4",
                    kb.tenant_id,
                    kb.kb_id,
                    last,
                    page_size,
                )
            if not rows:
                return missing
            last = rows[-1]["chunk_id"]
            row_ids = [r["chunk_id"][len(prefix) :] for r in rows if r["chunk_id"].startswith(prefix)]
            if in_index:
                there = await self.opensearch.by_id(kb, row_ids, [cm.id_column])
                missing.extend(prefix + rid for rid in row_ids if rid not in there)
                continue
            async with self._scoped_alias_conn(kb.postgres_dsn_alias, kb.tenant_id) as src:
                found = {
                    r["cid"]
                    for r in await src.fetch(
                        f'SELECT "{cm.id_column}"::text AS cid FROM {source} '
                        f'WHERE "{cm.id_column}" = ANY($1::text[]::{id_type}[])',
                        row_ids,
                    )
                }
            missing.extend(prefix + rid for rid in row_ids if rid not in found)

    async def delete_chunks_by_ids(
        self, tenant_id: str, kb_id: str, chunk_ids: Sequence[str]
    ) -> list[str]:
        if not chunk_ids:
            return []
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                "DELETE FROM unified_rag_chunks WHERE tenant_id = $1 AND kb_id = $2 "
                "AND chunk_id = ANY($3::text[]) RETURNING chunk_id",
                tenant_id,
                kb_id,
                list(chunk_ids),
            )
            gone = [r["chunk_id"] for r in rows]
            await conn.execute(
                "DELETE FROM kb_ingestion_watermarks WHERE kb_id = $1 AND chunk_id = ANY($2::text[])",
                kb_id,
                gone,
            )
            if gone:
                await conn.execute(
                    "DELETE FROM kg_held_facts WHERE tenant_id = $1 AND chunk_id = ANY($2::text[])",
                    tenant_id,
                    gone,
                )
            return gone

    async def delete_canonical_entity_embeddings(
        self, tenant_id: str, entity_ids: Sequence[str]
    ) -> int:
        if not entity_ids:
            return 0
        async with self._scoped_conn(tenant_id) as conn:
            removed = await conn.fetchval(
                "WITH d AS (DELETE FROM canonical_entity_embeddings WHERE tenant_id = $1 AND entity_id = ANY($2::text[]) RETURNING 1) SELECT count(*) FROM d",
                tenant_id,
                list(entity_ids),
            )
            return int(removed or 0)

    async def fetch_tenant_chunk_acl_map(
        self, tenant_id: str, chunk_ids: Sequence[str] | None = None
    ) -> dict[str, list[str]]:
        if chunk_ids is not None and len(chunk_ids) == 0:
            return {}
        async with self._scoped_conn(tenant_id) as conn:
            if chunk_ids is not None:
                rows = await conn.fetch(
                    "SELECT chunk_id, acl_groups FROM unified_rag_chunks "
                    "WHERE tenant_id = $1 AND chunk_id = ANY($2::text[])",
                    tenant_id,
                    list(chunk_ids),
                )
            else:
                rows = await conn.fetch(
                    "SELECT chunk_id, acl_groups FROM unified_rag_chunks WHERE tenant_id = $1",
                    tenant_id,
                )
            acl_map: dict[str, list[str]] = {}
            for r in rows:
                raw_acls = r["acl_groups"]
                if isinstance(raw_acls, str):
                    parsed = json.loads(raw_acls)
                elif isinstance(raw_acls, list):
                    parsed = raw_acls
                else:
                    parsed = ["public"]
                acl_map[str(r["chunk_id"])] = [str(g) for g in parsed] if parsed else ["public"]
            return acl_map

    async def ping(self) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute("SELECT 1")

    async def fetch_row_readers(self, tenant_id: str, kb_id: str) -> dict[str, tuple[list[str], list[str] | None]]:
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                "SELECT chunk_id, acl_groups, metadata->'source_acl' AS known FROM unified_rag_chunks WHERE tenant_id = $1 AND kb_id = $2",
                tenant_id, kb_id,
            )
        return {
            str(r["chunk_id"]): (self._parse_json_safe(r["acl_groups"]) or ["public"], None if r["known"] is None else self._parse_json_safe(r["known"]))
            for r in rows
        }

    async def note_source_readers(self, tenant_id: str, kb_id: str, readers: dict[tuple[str, ...], list[str]]) -> None:
        async with self._scoped_conn(tenant_id) as conn:
            for groups, ids in readers.items():
                await conn.execute(
                    "UPDATE unified_rag_chunks SET metadata = jsonb_set(metadata, '{source_acl}', $3::jsonb, true) "
                    "WHERE tenant_id = $1 AND kb_id = $2 AND chunk_id = ANY($4::text[])",
                    tenant_id, kb_id, json.dumps(list(groups)), ids,
                )

    async def update_chunks_acls(
        self,
        tenant_id: str,
        kb_id: str,
        acl_groups: Sequence[str],
        doc_id: str | None = None,
        table_fqn: str | None = None,
        chunk_ids: Sequence[str] | None = None,
    ) -> list[str]:
        normalized = sorted({str(g).strip().lower() for g in acl_groups if str(g).strip()}) or ["public"]
        acls_json = json.dumps(normalized)
        async with self._scoped_conn(tenant_id) as conn:
            clauses = ["tenant_id = $1", "kb_id = $2"]
            params: list[Any] = [tenant_id, kb_id, acls_json]
            if chunk_ids is not None:
                params.append(list(chunk_ids))
                clauses.append(f"chunk_id = ANY(${len(params)}::text[])")
            if doc_id is not None:
                params.append(doc_id)
                clauses.append(f"doc_id = ${len(params)}")
            if table_fqn is not None:
                params.append(table_fqn)
                clauses.append(f"metadata->>'table_fqn' = ${len(params)}")
            where_sql = " AND ".join(clauses)
            rows = await conn.fetch(
                f"""
                UPDATE unified_rag_chunks
                SET acl_groups = $3::jsonb,
                    metadata = jsonb_set(coalesce(metadata, '{{}}'::jsonb), '{{acl_groups}}', $3::jsonb, true)
                WHERE {where_sql}
                RETURNING chunk_id
                """,
                *params,
            )
            updated_cids = [str(r["chunk_id"]) for r in rows]
            if updated_cids:
                await conn.execute(
                    """
                    UPDATE kg_held_facts
                    SET acl_groups = $3::jsonb,
                        held_json = jsonb_set(held_json, '{acl_groups}', $3::jsonb, true),
                        updated_at = NOW()
                    WHERE tenant_id = $1 AND chunk_id = ANY($2::text[])
                    """,
                    tenant_id,
                    updated_cids,
                    acls_json,
                )
            return updated_cids

    async def purge_tenant(self, tenant_id: str) -> dict[str, int]:
        self._kbs_seen.clear()
        async with self._scoped_conn(tenant_id) as conn:
            kbs = await conn.fetch(
                "SELECT kb_id FROM kb_federation_registry WHERE tenant_id = $1", tenant_id
            )
            kb_ids = [r["kb_id"] for r in kbs]
            chunks_removed = int(
                await conn.fetchval(
                    "WITH d AS (DELETE FROM unified_rag_chunks WHERE tenant_id = $1 RETURNING 1) SELECT count(*) FROM d",
                    tenant_id,
                )
                or 0
            )
            if kb_ids:
                await conn.execute(
                    "DELETE FROM kb_ingestion_watermarks WHERE kb_id = ANY($1::text[])", kb_ids
                )
            kbs_removed = int(
                await conn.fetchval(
                    "WITH d AS (DELETE FROM kb_federation_registry WHERE tenant_id = $1 RETURNING 1) SELECT count(*) FROM d",
                    tenant_id,
                )
                or 0
            )
            ents_removed = int(
                await conn.fetchval(
                    "WITH d AS (DELETE FROM canonical_entity_embeddings WHERE tenant_id = $1 RETURNING 1) SELECT count(*) FROM d",
                    tenant_id,
                )
                or 0
            )
            tbox_removed = int(
                await conn.fetchval(
                    "WITH d AS (DELETE FROM enterprise_tbox_registry WHERE tenant_id = $1 RETURNING 1) SELECT count(*) FROM d",
                    tenant_id,
                )
                or 0
            )
            jobs_removed = int(
                await conn.fetchval(
                    "WITH d AS (DELETE FROM kg_sync_jobs WHERE tenant_id = $1 RETURNING 1) SELECT count(*) FROM d",
                    tenant_id,
                )
                or 0
            )
            dlq_removed = int(
                await conn.fetchval(
                    "WITH d AS (DELETE FROM kg_dlq_chunks WHERE tenant_id = $1 RETURNING 1) SELECT count(*) FROM d",
                    tenant_id,
                )
                or 0
            )
            await conn.execute(
                "DELETE FROM kg_community_summaries WHERE tenant_id = $1",
                tenant_id,
            )
            await conn.execute("DELETE FROM kg_kb_profiles WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_warehouse_connectors WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_source_items WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_lexeme_stats WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_search_stats WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_content_sources WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_ontology_proposals WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_build_sagas WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_held_facts WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_page_metadata WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_page_selection WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_concept_audit WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_query_misses WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_concepts WHERE tenant_id = $1", tenant_id)
            await conn.execute("DELETE FROM kg_concept_conflicts WHERE tenant_id = $1", tenant_id)
            return {
                "kbs_removed": kbs_removed,
                "chunks_removed": chunks_removed,
                "entity_embeddings_removed": ents_removed,
                "tboxes_removed": tbox_removed,
                "sync_jobs_removed": jobs_removed,
                "dlq_records_removed": dlq_removed,
            }

    async def list_registered_kbs(
        self, tenant_id: str | None = None, include_shared: bool = False
    ) -> list[VectorKBRegistration]:
        async with self._scoped_conn(tenant_id or "*") as conn:
            if tenant_id:
                tids = _read_tenant_ids(tenant_id, include_shared)
                rows = await conn.fetch(
                    "SELECT * FROM kb_federation_registry WHERE tenant_id = ANY($1::text[]) ORDER BY kb_id",
                    tids,
                )
            else:
                rows = await conn.fetch("SELECT * FROM kb_federation_registry ORDER BY kb_id")
            return [
                VectorKBRegistration(
                    kb_id=r["kb_id"],
                    tenant_id=r["tenant_id"],
                    domain_tag=r["domain_tag"],
                    shared_across_tenants=(r["tenant_id"] == SHARED_TENANT_ID),
                    source_type=r["source_type"],
                    postgres_dsn_alias=r["postgres_dsn_alias"],
                    schema_name=r["schema_name"],
                    table_name=r["table_name"],
                    embedding_dim=r["embedding_dim"],
                    embedding_model_id=r["embedding_model_id"],
                    column_mapping=json.loads(r["column_mapping"]),
                    page_mapping=(
                        self._parse_json_safe(r["page_mapping"])
                        if ("page_mapping" in r and r["page_mapping"] is not None)
                        else {}
                    ),
                    acl_metadata_keys=(
                        self._parse_json_safe(r["acl_metadata_keys"])
                        if ("acl_metadata_keys" in r and r["acl_metadata_keys"] is not None)
                        else []
                    ),
                    default_acl_groups=(
                        self._parse_json_safe(r["default_acl_groups"])
                        if ("default_acl_groups" in r and r["default_acl_groups"] is not None)
                        else None
                    ),
                    acknowledge_no_page_restrictions=bool(
                        r["acknowledge_no_page_restrictions"]
                        if "acknowledge_no_page_restrictions" in r
                        else False
                    ),
                    owner_team=r["owner_team"],
                    security_classification=r["security_classification"],
                )
                for r in rows
            ]

    @staticmethod
    def _parse_json_safe(val: Any) -> Any:
        if isinstance(val, str):
            return json.loads(val)
        return val

    async def close(self) -> None:
        await self.opensearch.close()
        for lock_key in list(self._advisory_lock_conns.keys()):
            await self.release_advisory_lock(lock_key)
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
        for a_pool in list(self._alias_pools.values()):
            try:
                await a_pool.close()
            except Exception:
                pass
        self._alias_pools.clear()

    async def save_tbox(self, tbox: EnterpriseCompiledTBox) -> None:
        async with self._scoped_conn(tbox.tenant_id) as conn:
            await conn.execute(
                """
                INSERT INTO enterprise_tbox_registry (tenant_id, tbox_version, tbox_json)
                VALUES ($1, $2, $3::jsonb)
                ON CONFLICT (tenant_id) DO UPDATE SET
                    tbox_version = EXCLUDED.tbox_version,
                    tbox_json = EXCLUDED.tbox_json,
                    updated_at = NOW()
                """,
                tbox.tenant_id,
                tbox.version,
                tbox.model_dump_json(),
            )

    async def load_tbox(self, tenant_id: str) -> EnterpriseCompiledTBox | None:
        async with self._scoped_conn(tenant_id) as conn:
            row = await conn.fetchrow(
                "SELECT tbox_json FROM enterprise_tbox_registry WHERE tenant_id = $1",
                tenant_id,
            )
            if not row:
                return None
            raw = self._parse_json_safe(row["tbox_json"])
            return EnterpriseCompiledTBox.model_validate(raw)

    async def initialize_schema(self) -> None:
        await self.migrate_schema_and_rls()

    @staticmethod
    def _parse_iso_dt(raw_iso: str | None) -> datetime:
        if raw_iso:
            try:
                dt = datetime.fromisoformat(raw_iso.replace("Z", "+00:00"))
                return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
            except Exception:
                pass
        return datetime.now(timezone.utc)

    async def save_sync_job(self, job: SyncJobRecord) -> None:
        hb_dt = self._parse_iso_dt(job.heartbeat_at or job.created_at)
        async with self._scoped_conn(job.tenant_id) as conn:
            await conn.execute(
                """
                INSERT INTO kg_sync_jobs (job_id, tenant_id, status, job_json, heartbeat_at, updated_at)
                VALUES ($1, $2, $3, $4::jsonb, $5, NOW())
                ON CONFLICT (job_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    job_json = EXCLUDED.job_json,
                    heartbeat_at = EXCLUDED.heartbeat_at,
                    updated_at = NOW()
                """,
                job.job_id,
                job.tenant_id,
                job.status.value,
                job.model_dump_json(),
                hb_dt,
            )

    async def _write_job(self, conn: Any, job: SyncJobRecord) -> None:
        await conn.execute(
            """
            UPDATE kg_sync_jobs SET status = $2, job_json = $3::jsonb, heartbeat_at = $4, attempts = $5,
                run_after = $6, updated_at = NOW()
            WHERE job_id = $1
            """,
            job.job_id, job.status.value, job.model_dump_json(), self._parse_iso_dt(job.heartbeat_at or job.created_at),
            job.attempts, self._parse_iso_dt(job.run_after),
        )

    async def enqueue_sync_job(self, job: SyncJobRecord, refuse_if_busy: bool) -> SyncJobRecord | None:
        async with self._scoped_conn(job.tenant_id) as conn:
            # One submission of a tenant at a time, so that two cannot both find the queue empty
            await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended('kg_jobs:' || $1, 0))", job.tenant_id)
            rows = await conn.fetch(
                "SELECT job_json FROM kg_sync_jobs WHERE tenant_id = $1 AND status IN ('QUEUED', 'RUNNING')", job.tenant_id
            )
            if rows and refuse_if_busy:
                return None
            for r in rows:
                old = SyncJobRecord.model_validate(self._parse_json_safe(r["job_json"]))
                if old.status == SyncJobStatus.QUEUED and same_job(old, job):
                    return old
            await conn.execute(
                """
                INSERT INTO kg_sync_jobs (job_id, tenant_id, status, job_json, heartbeat_at, kind, priority, run_after)
                VALUES ($1, $2, $3, $4::jsonb, NOW(), $5, $6, $7)
                """,
                job.job_id, job.tenant_id, job.status.value, job.model_dump_json(), job.kind, job.priority,
                self._parse_iso_dt(job.run_after),
            )
            return job

    async def claim_sync_job(
        self, worker_id: str, kinds: Sequence[str], job_id: str | None = None
    ) -> SyncJobRecord | None:
        import asyncpg

        try:
            async with self._scoped_conn("*") as conn:
                row = await conn.fetchrow(
                    """
                    SELECT job_json FROM kg_sync_jobs q
                    WHERE status = 'QUEUED' AND run_after <= NOW() AND kind = ANY($1::text[])
                      AND ($2::text IS NULL OR job_id = $2)
                      AND (job_json->>'resumable')::boolean IS TRUE
                      AND NOT EXISTS (
                          SELECT 1 FROM kg_sync_jobs r WHERE r.tenant_id = q.tenant_id AND r.status = 'RUNNING'
                      )
                    ORDER BY priority DESC, queued_at
                    LIMIT 1 FOR UPDATE SKIP LOCKED
                    """,
                    list(kinds), job_id,
                )
                if row is None:
                    return None
                job = SyncJobRecord.model_validate(self._parse_json_safe(row["job_json"]))
                start_attempt(job, worker_id)
                await self._write_job(conn, job)
                return job
        except asyncpg.UniqueViolationError:
            return None  # another worker started a job of this tenant a moment earlier

    async def beat_sync_job(self, job: SyncJobRecord) -> bool:
        job.heartbeat_at = utc_now_iso()
        return await self.finish_sync_job(job, job.attempts)

    async def finish_sync_job(self, job: SyncJobRecord, attempts: int) -> bool:
        async with self._scoped_conn(job.tenant_id) as conn:
            mine = await conn.fetchval(
                "SELECT 1 FROM kg_sync_jobs WHERE job_id = $1 AND status = 'RUNNING' AND attempts = $2 FOR UPDATE",
                job.job_id, attempts,
            )
            if mine:
                await self._write_job(conn, job)
            return bool(mine)

    async def recover_lost_sync_jobs(
        self, stale_timeout_sec: float, job_id: str | None = None
    ) -> list[SyncJobRecord]:
        out = []
        async with self._scoped_conn("*") as conn:
            rows = await conn.fetch(
                """
                SELECT job_json, heartbeat_at FROM kg_sync_jobs
                WHERE status IN ('QUEUED', 'RUNNING') AND ($1::text IS NULL OR job_id = $1)
                  AND heartbeat_at < NOW() - ($2 * INTERVAL '1 second')
                FOR UPDATE SKIP LOCKED
                """,
                job_id, float(stale_timeout_sec),
            )
            for r in rows:
                job = SyncJobRecord.model_validate(self._parse_json_safe(r["job_json"]))
                if is_job_lost(job, stale_timeout_sec):
                    settle_lost_job(job)
                    await self._write_job(conn, job)
                    out.append(job)
        return out

    async def get_sync_job(self, job_id: str) -> SyncJobRecord | None:
        async with self._scoped_conn("*") as conn:
            row = await conn.fetchrow(
                "SELECT job_json FROM kg_sync_jobs WHERE job_id = $1",
                job_id,
            )
            if not row:
                return None
            raw = self._parse_json_safe(row["job_json"])
            return SyncJobRecord.model_validate(raw)

    async def append_dlq_record(self, record: DLQFailedChunkRecord) -> None:
        async with self._scoped_conn(record.tenant_id) as conn:
            await conn.execute(
                """
                INSERT INTO kg_dlq_chunks (tenant_id, kb_id, chunk_id, record_json)
                VALUES ($1, $2, $3, $4::jsonb)
                """,
                record.tenant_id,
                record.kb_id,
                record.chunk_id,
                record.model_dump_json(),
            )

    async def resolve_dlq_records(self, tenant_id: str, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            async with self._scoped_conn(tenant_id) as conn:
                await conn.execute(
                    "DELETE FROM kg_dlq_chunks WHERE tenant_id = $1 AND chunk_id = ANY($2::text[])", tenant_id, list(chunk_ids)
                )

    async def list_dlq_records(self, tenant_id: str | None = None) -> list[DLQFailedChunkRecord]:
        async with self._scoped_conn(tenant_id or "*") as conn:
            if tenant_id is not None:
                rows = await conn.fetch(
                    "SELECT record_json FROM kg_dlq_chunks WHERE tenant_id = $1 ORDER BY dlq_id ASC",
                    tenant_id,
                )
            else:
                rows = await conn.fetch(
                    "SELECT record_json FROM kg_dlq_chunks ORDER BY dlq_id ASC"
                )
            return [
                DLQFailedChunkRecord.model_validate(self._parse_json_safe(r["record_json"]))
                for r in rows
            ]

    async def list_sync_jobs(
        self, tenant_id: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[SyncJobRecord]:
        async with self._scoped_conn(tenant_id or "*") as conn:
            if tenant_id is not None:
                rows = await conn.fetch(
                    "SELECT job_json FROM kg_sync_jobs WHERE tenant_id = $1 ORDER BY updated_at DESC LIMIT $2 OFFSET $3",
                    tenant_id,
                    limit,
                    offset,
                )
            else:
                rows = await conn.fetch(
                    "SELECT job_json FROM kg_sync_jobs ORDER BY updated_at DESC LIMIT $1 OFFSET $2",
                    limit,
                    offset,
                )
            return [
                SyncJobRecord.model_validate(self._parse_json_safe(r["job_json"]))
                for r in rows
            ]

    async def list_kb_documents(
        self,
        tenant_id: str,
        kb_id: str,
        limit: int = 50,
        offset: int = 0,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[dict[str, Any]]:
        tids = _read_tenant_ids(tenant_id, include_shared)
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT doc_id,
                       MIN(tenant_id) AS owner_tenant_id,
                       count(*) AS chunk_count,
                       MAX(updated_at) AS last_updated,
                       MIN(metadata->>'title') AS title
                FROM unified_rag_chunks
                WHERE tenant_id = ANY($1::text[])
                  AND kb_id = $2
                  AND ($5::text[] IS NULL OR acl_groups ? 'public' OR acl_groups ?| $5::text[])
                GROUP BY doc_id
                ORDER BY doc_id ASC
                LIMIT $3 OFFSET $4
                """,
                tids,
                kb_id,
                limit,
                offset,
                list(caller_acl_groups) if caller_acl_groups is not None else None,
            )
            return [
                {
                    "doc_id": str(r["doc_id"]),
                    "kb_id": kb_id,
                    "tenant_id": str(r["owner_tenant_id"] or tenant_id),
                    "chunk_count": int(r["chunk_count"]),
                    "title": r["title"] or str(r["doc_id"]),
                    "updated_at": r["last_updated"].isoformat() if r["last_updated"] else utc_now_iso(),
                }
                for r in rows
            ]

    async def save_community_summaries(
        self, tenant_id: str, summaries: Sequence[CommunitySummaryRecord]
    ) -> None:
        async with self._scoped_conn(tenant_id) as conn:
            await conn.execute(
                "DELETE FROM kg_community_summaries WHERE tenant_id = $1",
                tenant_id,
            )
            if summaries:
                rows = [
                    (tenant_id, s.community_id, s.model_dump_json())
                    for s in summaries
                ]
                await conn.executemany(
                    """
                    INSERT INTO kg_community_summaries (tenant_id, community_id, summary_json)
                    VALUES ($1, $2, $3::jsonb)
                    ON CONFLICT (tenant_id, community_id) DO UPDATE SET
                        summary_json = EXCLUDED.summary_json,
                        updated_at = NOW()
                    """,
                    rows,
                )

    async def replace_kb_profiles(self, tenant_id: str, kb_id: str, profiles: Sequence[KBProfile]) -> None:
        async with self._scoped_conn(tenant_id) as conn:
            await conn.execute("DELETE FROM kg_kb_profiles WHERE tenant_id = $1 AND kb_id = $2", tenant_id, kb_id)
            await conn.executemany(
                "INSERT INTO kg_kb_profiles (tenant_id, kb_id, readers, acl_groups, passages, words, keys, counts) "
                "VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7, $8)",
                [(tenant_id, kb_id, ",".join(p.acl_groups), json.dumps(p.acl_groups), p.passages, p.words, p.keys, p.counts) for p in profiles],
            )

    async def list_kb_profiles(self, tenant_id: str, kb_id: str | None = None, include_shared: bool = False) -> list[KBProfile]:
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                "SELECT kb_id, acl_groups, passages, words, keys, counts FROM kg_kb_profiles "
                "WHERE tenant_id = ANY($1::text[]) AND ($2::text IS NULL OR kb_id = $2) ORDER BY kb_id, readers",
                _read_tenant_ids(tenant_id, include_shared),
                kb_id,
            )
        return [
            KBProfile(
                kb_id=r["kb_id"], acl_groups=self._parse_json_safe(r["acl_groups"]), passages=r["passages"], words=r["words"],
                keys=bytes(r["keys"]), counts=bytes(r["counts"]),
            )
            for r in rows
        ]

    async def load_community_summaries(
        self, tenant_id: str, include_shared: bool = False
    ) -> list[CommunitySummaryRecord]:
        tids = _read_tenant_ids(tenant_id, include_shared)
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                "SELECT summary_json FROM kg_community_summaries WHERE tenant_id = ANY($1::text[]) ORDER BY community_id ASC",
                tids,
            )
            return [
                CommunitySummaryRecord.model_validate(self._parse_json_safe(r["summary_json"]))
                for r in rows
            ]

    async def get_legacy_sync_cursor(self, kb_id: str) -> str | None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            val = await conn.fetchval(
                "SELECT content_sha256 FROM kb_ingestion_watermarks WHERE kb_id = $1 AND chunk_id = '__legacy_cursor__'",
                kb_id,
            )
            return str(val) if val else None

    async def set_legacy_sync_cursor(self, kb_id: str, cursor_iso: str) -> None:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO kb_ingestion_watermarks (kb_id, chunk_id, content_sha256, tbox_version)
                VALUES ($1, '__legacy_cursor__', $2, 'cursor')
                ON CONFLICT (kb_id, chunk_id) DO UPDATE SET
                    content_sha256 = EXCLUDED.content_sha256,
                    last_indexed_at = NOW()
                """,
                kb_id,
                cursor_iso,
            )

    @staticmethod
    def _check_size(registration: VectorKBRegistration, size: int | None) -> None:
        if size and size != registration.embedding_dim:
            raise ValueError(
                f"The vectors in '{registration.schema_name}.{registration.table_name}' have {size} numbers, but the KB "
                f"is registered with embedding_dim={registration.embedding_dim} (model '{registration.embedding_model_id}'). "
                "Register it again with the model that made these vectors."
            )

    async def _read_source_table(
        self, registration: VectorKBRegistration, enforce_allowlist: bool, since_updated_at: str | None, include_native_embedding: bool
    ) -> tuple[list[Any], bool]:
        cm = registration.column_mapping
        col_list = [
            cm.id_column,
            cm.text_column,
            cm.embedding_column,
            cm.metadata_column,
        ]
        if cm.doc_id_column:
            col_list.append(cm.doc_id_column)
        if cm.updated_at_column:
            col_list.append(cm.updated_at_column)
        validate_legacy_table_access(
            schema_name=registration.schema_name,
            table_name=registration.table_name,
            column_names=col_list,
            allowed_patterns=self.allowed_legacy_tables,
            enforce_allowlist=enforce_allowlist,
        )
        schema_q = f'"{registration.schema_name}"'
        table_q = f'"{registration.table_name}"'
        emb_select = f'"{cm.embedding_column}"::text AS emb, ' if include_native_embedding else ""
        did_select = f'"{cm.doc_id_column}" AS did, ' if cm.doc_id_column else "NULL::text AS did, "
        core_sql = (
            f'SELECT "{cm.id_column}" AS cid, {did_select}'
            f'"{cm.text_column}" AS txt, {emb_select}'
            f'"{cm.metadata_column}" AS meta'
        )
        has_upd_col = False
        async with self._scoped_alias_conn(
            registration.postgres_dsn_alias, registration.tenant_id
        ) as conn:
            src_cols = {
                str(r["column_name"])
                for r in await conn.fetch(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = $1 AND table_name = $2",
                    registration.schema_name,
                    registration.table_name,
                )
            }
            if src_cols and cm.layout == "custom" and cm.id_column not in src_cols:
                if {"node_id", "text", "metadata_"}.issubset(src_cols):
                    raise ValueError(
                        f"Table '{registration.schema_name}.{registration.table_name}' uses LlamaIndex columns "
                        "(node_id, text, metadata_). Register it with column_mapping={'layout': 'llamaindex'} "
                        "instead of switching silently."
                    )
            sample = await conn.fetchval(
                f'SELECT "{cm.embedding_column}"::text FROM {schema_q}.{table_q} WHERE "{cm.embedding_column}" IS NOT NULL LIMIT 1'
            )
            self._check_size(registration, str(sample).count(",") + 1 if sample else None)
            if cm.updated_at_column:
                has_upd_col = cm.updated_at_column in src_cols
            if has_upd_col:
                sql_with_ts = f'{core_sql}, "{cm.updated_at_column}"::text AS upd_ts FROM {schema_q}.{table_q}'
                if since_updated_at:
                    rows = await conn.fetch(
                        f'{sql_with_ts} WHERE "{cm.updated_at_column}"::text > $1 ORDER BY "{cm.updated_at_column}" ASC',
                        since_updated_at,
                    )
                else:
                    rows = await conn.fetch(sql_with_ts)
            else:
                rows = await conn.fetch(f"{core_sql} FROM {schema_q}.{table_q}")
            advice = await self._missing_indexes(conn, f"{schema_q}.{table_q}", cm)
            self.slow_sources.pop(registration.kb_id, None)
            if advice:
                self.slow_sources[registration.kb_id] = advice
                logger.warning("Source table of KB '%s': %s", registration.kb_id, advice)
        return rows, has_upd_col

    @staticmethod
    async def _missing_indexes(conn: Any, table: str, cm: Any) -> str:
        """What the owner of a source table should add, or nothing. Views are left out: their indexes belong to other tables."""
        t = await conn.fetchrow("SELECT relkind::text AS kind, reltuples::bigint AS n FROM pg_class WHERE oid = $1::text::regclass", table)
        if t is None or t["kind"] not in {"r", "p", "m"}:
            return ""
        n = t["n"] if t["n"] >= 0 else await conn.fetchval(f"SELECT count(*) FROM {table}")
        if n < 1000:
            return ""
        have = {
            (r["col"], r["am"] in {"hnsw", "ivfflat"})
            for r in await conn.fetch(
                "SELECT a.attname::text AS col, am.amname::text AS am FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "JOIN pg_am am ON am.oid = c.relam JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = i.indkey[0] "
                "WHERE i.indrelid = $1::text::regclass AND i.indisvalid",
                table,
            )
        }
        lacks = [
            text
            for ok, text in (
                ((cm.embedding_column, True) in have, f"a vector index (HNSW, vector_cosine_ops) on '{cm.embedding_column}'"),
                ((cm.id_column, False) in have, f"an index on '{cm.id_column}'"),
            )
            if not ok
        ]
        return f"{' and '.join(lacks)} is missing. Every question that goes there reads all {n} rows." if lacks else ""

    async def reverse_hydrate_from_legacy_pgvector_table(
        self,
        registration: VectorKBRegistration,
        *,
        enforce_allowlist: bool = True,
        since_updated_at: str | None = None,
        compute_canonical: bool = True,
        include_native_embedding: bool = True,
    ) -> list[VectorChunkRecord]:
        """
        Directly reads an explicitly allowlisted legacy PostgreSQL `pgvector` table
        (supporting multi-DB `postgres_dsn_alias` and incremental `updated_at_column` cursors)
        and reverse-hydrates `VectorChunkRecord`s inside a tenant-scoped transaction.
        """
        cm = registration.column_mapping
        self._kb_again_at.pop(registration.kb_id, None)
        if registration.source_type == KBSourceType.EXISTING_OPENSEARCH_KB:
            self._check_size(registration, await self.opensearch.vector_size(registration))
            rows = await self.opensearch.rows(registration, since_updated_at, include_native_embedding)
            has_upd_col = bool(since_updated_at) or any(r["upd_ts"] for r in rows)
        else:
            rows, has_upd_col = await self._read_source_table(
                registration, enforce_allowlist, since_updated_at, include_native_embedding
            )
        from ..acl import resolve_row_acl

        page_meta_map = await self.fetch_page_metadata_map(
            registration.tenant_id, registration.kb_id
        )
        hydrated: list[VectorChunkRecord] = []
        skipped = 0
        refused: list[str] = []
        valid_rows: list[tuple[Any, str, dict[str, Any], list[str]]] = []
        for r in rows:
            if not str(r["txt"] or "").strip():
                continue
            raw_meta = self._parse_json_safe(r["meta"]) if r["meta"] else None
            meta_dict = raw_meta if isinstance(raw_meta, dict) else None
            row_map = {"did": r["did"], cm.id_column: r["cid"]}
            if cm.doc_id_column:
                row_map[cm.doc_id_column] = r["did"]
            doc_id_val, page_id_val = _extract_legacy_doc_and_page_id(
                row_map, meta_dict, cm, registration.page_mapping
            )
            imp_meta = page_meta_map.get(page_id_val)
            resolved_acls = resolve_row_acl(
                meta_dict,
                registration.default_acl_groups,
                acl_metadata_keys=registration.acl_metadata_keys,
                page_acl_override=imp_meta.acl_groups if imp_meta is not None else None,
            )
            if resolved_acls is None:
                skipped += 1
                refused.append(f"{registration.tenant_id}::{registration.kb_id}::{r['cid']}")
                continue
            merged_meta = _overlay_imported_page_metadata(meta_dict, imp_meta)
            if has_upd_col and r["upd_ts"]:
                merged_meta.setdefault("updated_at", str(r["upd_ts"]))
            valid_rows.append((r, doc_id_val, merged_meta, resolved_acls))

        raw_texts = [str(r["txt"]) for r, _, _, _ in valid_rows]
        canon_vecs = (
            await run_blocking(lambda: self.embedding_provider.embed_batch(raw_texts, dim=self.canonical_dim))
            if raw_texts and compute_canonical
            else [[] for _ in raw_texts]
        )
        for (r, doc_id_val, merged_meta, resolved_acls), canon_vec in zip(valid_rows, canon_vecs):
            native_vec = (
                self._parse_json_safe(r["emb"])
                if include_native_embedding and r["emb"]
                else []
            )
            text_val = str(r["txt"])
            hydrated.append(
                VectorChunkRecord(
                    chunk_id=f"{registration.tenant_id}::{registration.kb_id}::{r['cid']}",
                    kb_id=registration.kb_id,
                    tenant_id=registration.tenant_id,
                    domain_tag=registration.domain_tag,
                    doc_id=doc_id_val,
                    text=text_val,
                    native_embedding=[float(x) for x in native_vec],
                    native_embedding_dim=len(native_vec) or registration.embedding_dim,
                    canonical_embedding=canon_vec,
                    acl_groups=resolved_acls,
                    metadata=merged_meta,
                    updated_at=(
                        str(r["upd_ts"])
                        if has_upd_col and r["upd_ts"]
                        else str(merged_meta.get("updated_at") or utc_now_iso())
                    ),
                )
            )
        self.last_refused_rows[registration.kb_id] = refused
        self.last_skipped_missing_acl[registration.kb_id] = skipped
        return hydrated

    async def inspect_legacy_source_acls(
        self, registration: VectorKBRegistration
    ) -> dict[str, dict[str, Any] | None]:
        cm = registration.column_mapping
        in_index = registration.source_type == KBSourceType.EXISTING_OPENSEARCH_KB
        if not in_index:
            validate_legacy_table_access(
                schema_name=registration.schema_name,
                table_name=registration.table_name,
                column_names=[cm.id_column, cm.metadata_column],
                allowed_patterns=self.allowed_legacy_tables,
                enforce_allowlist=True,
            )
        async with self._scoped_conn(registration.tenant_id) as conn:
            synced_rows = await conn.fetch(
                "SELECT chunk_id FROM unified_rag_chunks WHERE tenant_id = $1 AND kb_id = $2",
                registration.tenant_id,
                registration.kb_id,
            )
        prefix = f"{registration.tenant_id}::{registration.kb_id}::"
        synced_cids = [str(r["chunk_id"]) for r in synced_rows if str(r["chunk_id"]).startswith(prefix)]
        if not synced_cids:
            return {}
        row_ids = [cid[len(prefix) :] for cid in synced_cids]
        if in_index:
            docs = await self.opensearch.by_id(registration, row_ids, [cm.metadata_column])
            return {
                cid: meta if isinstance(meta := (docs.get(rid) or {}).get("meta"), dict) else None for cid, rid in zip(synced_cids, row_ids)
            }
        src_type = await self._source_id_type(registration)
        async with self._scoped_alias_conn(
            registration.postgres_dsn_alias, registration.tenant_id
        ) as conn:
            src_rows = await conn.fetch(
                f'SELECT "{cm.id_column}"::text AS cid, "{cm.metadata_column}" AS meta '
                f'FROM "{registration.schema_name}"."{registration.table_name}" '
                f'WHERE "{cm.id_column}" = ANY($1::text[]::{src_type}[])',
                row_ids,
            )
        by_src_id: dict[str, dict[str, Any] | None] = {}
        for sr in src_rows:
            parsed = self._parse_json_safe(sr["meta"]) if sr["meta"] else None
            by_src_id[str(sr["cid"])] = parsed if isinstance(parsed, dict) else None
        return {
            cid: by_src_id.get(cid[len(prefix) :])
            for cid in synced_cids
        }

    async def resolve_reference_text(
        self, chunks: Sequence[VectorChunkRecord], tenant_id: str | None = None
    ) -> None:
        """Fills text and native vectors on pointer rows of existing KBs from their source tables."""
        await self._resolve_reference_text(chunks, tenant_id=tenant_id, with_vectors=True)

    async def _resolve_reference_text(
        self,
        items: Sequence[Any],
        tenant_id: str | None = None,
        with_vectors: bool = False,
        kbs: Sequence[VectorKBRegistration] | None = None,
    ) -> None:
        """
        Fills `text` (and optionally `native_embedding`) on pointer rows by reading the source
        table by primary key. Items are `VectorChunkRecord`s or `RetrievedChunkContext`s.
        Chunk ids are `{tenant}::{kb}::{source_row_id}`. KBs in the same database are read in one
        statement. `kbs` saves re-reading the registry when the caller already has it.
        """
        by_kb: dict[str, list[Any]] = {}
        for it in items:
            if not it.text:
                by_kb.setdefault(it.kb_id, []).append(it)
        if not by_kb:
            return
        regs = {
            kb.kb_id: kb
            for kb in (
                kbs
                if kbs is not None
                else await self._kbs_for_questions(tenant_id, True)
            )
            if kb.source_type in OUTSIDE_SOURCES
        }
        allowed_tenants = set(_read_tenant_ids(tenant_id, include_shared=True)) if tenant_id else None
        todo: dict[tuple[str, str], list[tuple[VectorKBRegistration, list[Any], list[str]]]] = {}
        from_index: list[tuple[VectorKBRegistration, list[Any], list[str]]] = []
        for kb_id, pending in by_kb.items():
            kb = regs.get(kb_id)
            if kb is None:
                continue
            cm = kb.column_mapping
            in_index = kb.source_type == KBSourceType.EXISTING_OPENSEARCH_KB
            if not in_index:
                validate_legacy_table_access(
                    schema_name=kb.schema_name,
                    table_name=kb.table_name,
                    column_names=[cm.id_column, cm.text_column, cm.embedding_column],
                    allowed_patterns=self.allowed_legacy_tables,
                    enforce_allowlist=True,
                )
            # A pointer may only resolve inside the KB owner's tenant: `{tenant}::{kb}::{row_id}`
            pending = [it for it in pending if it.chunk_id.startswith(f"{kb.tenant_id}::{kb.kb_id}::")]
            if not pending or (allowed_tenants is not None and kb.tenant_id not in allowed_tenants):
                continue
            row_ids = [it.chunk_id.split("::", 2)[2] for it in pending]
            if in_index:
                from_index.append((kb, pending, row_ids))
                continue
            todo.setdefault((kb.postgres_dsn_alias or "primary", kb.tenant_id), []).append((kb, pending, row_ids))

        async def _read_index(kb: VectorKBRegistration, pending: list[Any], row_ids: list[str]) -> None:
            cm = kb.column_mapping
            docs = await self.opensearch.by_id(kb, row_ids, [cm.text_column, *([cm.embedding_column] if with_vectors else [])])
            for it, rid in zip(pending, row_ids):
                if (doc := docs.get(rid)) is not None:
                    it.text = str(doc["txt"] or "")
                    if with_vectors and doc["emb"]:
                        it.native_embedding = [float(x) for x in doc["emb"]]

        if from_index:
            await asyncio.gather(*(_read_index(*x) for x in from_index))
        for (alias, kb_tenant), group in todo.items():
            for start in range(0, len(group), 16):
                part = group[start : start + 16]
                selects = []
                for k, (kb, _, _) in enumerate(part):
                    cm = kb.column_mapping
                    vec_sel = f', "{cm.embedding_column}"::text AS emb' if with_vectors else ""
                    selects.append(
                        f'SELECT {k} AS k, "{cm.id_column}"::text AS cid, "{cm.text_column}"::text AS txt{vec_sel} '
                        f'FROM "{kb.schema_name}"."{kb.table_name}" '
                        f'WHERE "{cm.id_column}" = ANY(${k + 1}::text[]::{await self._source_id_type(kb)}[])'
                    )
                async with self._scoped_alias_conn(alias, kb_tenant) as conn:
                    rows = await conn.fetch(" UNION ALL ".join(selects), *[ids for _, _, ids in part])
                by_row = {(r["k"], r["cid"]): r for r in rows}
                for k, (_, pending, row_ids) in enumerate(part):
                    for it, rid in zip(pending, row_ids):
                        src = by_row.get((k, rid))
                        if src is None:
                            continue  # deleted at the source since the last sync
                        it.text = str(src["txt"])
                        if with_vectors and src["emb"]:
                            it.native_embedding = [float(x) for x in self._parse_json_safe(src["emb"])]

    async def iter_kb_vectors(  # type: ignore[override]
        self, kb: VectorKBRegistration, page_size: int = 5000
    ) -> AsyncIterator[tuple[list[str], list[list[float]], list[list[str]]]]:
        """
        Existing (reference) KBs: vectors are streamed from the source table and never stored here;
        only rows the fabric has synced are included, under the fabric's ACLs. Managed KBs: the
        fabric's own vectors.
        """
        async with self._scoped_conn(kb.tenant_id) as conn:
            pointer_rows = await conn.fetch(
                "SELECT chunk_id, acl_groups, (canonical_embedding IS NULL) AS is_pointer "
                "FROM unified_rag_chunks WHERE tenant_id = $1 AND kb_id = $2",
                kb.tenant_id,
                kb.kb_id,
            )
        acls = {r["chunk_id"]: self._parse_json_safe(r["acl_groups"]) or ["public"] for r in pointer_rows}
        from_source = kb.source_type in OUTSIDE_SOURCES and any(r["is_pointer"] for r in pointer_rows)
        if from_source and kb.source_type == KBSourceType.EXISTING_OPENSEARCH_KB:
            got_ids: list[str] = []
            got: list[list[float]] = []
            async for rid, vec in self.opensearch.vectors(kb):
                if (cid := f"{kb.tenant_id}::{kb.kb_id}::{rid}") not in acls:
                    continue
                got_ids.append(cid)
                got.append(vec)
                if len(got_ids) >= page_size:
                    yield got_ids, got, [acls[i] for i in got_ids]
                    got_ids, got = [], []
            if got_ids:
                yield got_ids, got, [acls[i] for i in got_ids]
            return
        if from_source:
            cm = kb.column_mapping
            validate_legacy_table_access(
                schema_name=kb.schema_name,
                table_name=kb.table_name,
                column_names=[cm.id_column, cm.embedding_column],
                allowed_patterns=self.allowed_legacy_tables,
                enforce_allowlist=True,
            )
            sql = (
                f'SELECT "{cm.id_column}"::text AS cid, "{cm.embedding_column}"::real[] AS vec '
                f'FROM "{kb.schema_name}"."{kb.table_name}"'
            )
            params: list[Any] = []
            ctx = self._scoped_alias_conn(kb.postgres_dsn_alias, kb.tenant_id)
            prefix = f"{kb.tenant_id}::{kb.kb_id}::"
        else:
            sql = (
                "SELECT chunk_id AS cid, canonical_embedding::real[] AS vec FROM unified_rag_chunks "
                "WHERE tenant_id = $1 AND kb_id = $2 AND canonical_embedding IS NOT NULL"
            )
            params = [kb.tenant_id, kb.kb_id]
            ctx = self._scoped_conn(kb.tenant_id)
            prefix = ""
        async with ctx as conn:
            ids: list[str] = []
            vecs: list[list[float]] = []
            async for row in conn.cursor(sql, *params, prefetch=page_size):
                cid = prefix + row["cid"]
                if cid not in acls or row["vec"] is None:
                    continue
                ids.append(cid)
                vecs.append(row["vec"])
                if len(ids) >= page_size:
                    yield ids, vecs, [acls[i] for i in ids]
                    ids, vecs = [], []
            if ids:
                yield ids, vecs, [acls[i] for i in ids]

    async def convert_kb_to_reference(self, tenant_id: str, kb_id: str) -> int:
        """Drops text and vectors previously copied for an existing KB, keeping the pointer rows."""
        async with self._scoped_conn(tenant_id) as conn:
            res = await conn.execute(
                """
                UPDATE unified_rag_chunks
                SET text = '', canonical_embedding = NULL,
                    metadata = coalesce(metadata, '{}'::jsonb) || '{"storage": "reference"}'::jsonb
                WHERE tenant_id = $1 AND kb_id = $2 AND text <> ''
                """,
                tenant_id,
                kb_id,
            )
        return int(res.split()[-1])

    async def upsert_kb_chunks(self, kb_id: str, chunks: Sequence[VectorChunkRecord]) -> int:
        if not chunks:
            return 0
        # Enforce KB ownership & cross-tenant chunk_id collision protection (even under DB superuser)
        incoming_tenants = {chk.tenant_id for chk in chunks}
        incoming_cids = [chk.chunk_id for chk in chunks]
        async with self._scoped_conn("*") as conn:
            kb_owner = await conn.fetchval(
                "SELECT tenant_id FROM kb_federation_registry WHERE kb_id = $1", kb_id
            )
            if kb_owner is not None and any(t != kb_owner for t in incoming_tenants):
                raise PermissionError(
                    f"Cannot write chunks into KB '{kb_id}' owned by another tenant."
                )
            existing_rows = await conn.fetch(
                "SELECT chunk_id, tenant_id FROM unified_rag_chunks WHERE chunk_id = ANY($1::text[])",
                incoming_cids,
            )
            existing_owners = {r["chunk_id"]: r["tenant_id"] for r in existing_rows}
            for chk in chunks:
                owner = existing_owners.get(chk.chunk_id)
                if owner is not None and owner != chk.tenant_id:
                    raise PermissionError(
                        f"Chunk '{chk.chunk_id}' belongs to another tenant and cannot be overwritten."
                    )

        # Group by tenant_id so each batch executes under its strict RLS tenant context
        missing_canon = [
            chk for chk in chunks if not chk.canonical_embedding and not _is_reference(chk.metadata)
        ]
        if missing_canon:
            c_vecs = await run_blocking(
                lambda: self.embedding_provider.embed_batch([chk.text for chk in missing_canon], dim=self.canonical_dim)
            )
            for chk, cv in zip(missing_canon, c_vecs):
                chk.canonical_embedding = cv

        by_tenant: dict[str, list[tuple[Any, ...]]] = {}
        for chk in chunks:
            is_ref = _is_reference(chk.metadata)
            vec_str = (
                None if is_ref else "[" + ",".join(f"{v:.6f}" for v in chk.canonical_embedding) + "]"
            )
            meta_copy = dict(chk.metadata)
            acls = list(chk.acl_groups or ["public"])
            meta_copy["acl_groups"] = acls
            by_tenant.setdefault(chk.tenant_id, []).append(
                (
                    chk.chunk_id,
                    kb_id,
                    chk.tenant_id,
                    chk.domain_tag,
                    chk.doc_id,
                    "" if is_ref else chk.text,
                    chk.content_sha256,
                    vec_str,
                    chk.section_path,
                    json.dumps(acls),
                    json.dumps(meta_copy),
                )
            )
        sql = """
            INSERT INTO unified_rag_chunks (
                chunk_id, kb_id, tenant_id, domain_tag, doc_id, text,
                content_sha256, canonical_embedding, section_path, acl_groups, metadata
            ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8::vector,$9,$10::jsonb,$11::jsonb)
            ON CONFLICT (chunk_id) DO UPDATE SET
                text = EXCLUDED.text,
                content_sha256 = EXCLUDED.content_sha256,
                canonical_embedding = EXCLUDED.canonical_embedding,
                acl_groups = EXCLUDED.acl_groups,
                metadata = EXCLUDED.metadata,
                updated_at = NOW()
            WHERE unified_rag_chunks.tenant_id = EXCLUDED.tenant_id
        """

        async def write(t_id: str, rows: list[tuple[Any, ...]]) -> None:
            async with self._scoped_conn(t_id) as conn:
                await conn.executemany(sql, rows)

        for t_id, rows in by_tenant.items():
            if len(rows) <= 200:
                await write(t_id, rows)
                continue
            # Most of the time goes into the vector index, which several connections can fill at once.
            # Sorted and split by document: no two connections write the same row, or half a document.
            rows.sort(key=lambda r: (r[4], r[0]))
            size = -(-len(rows) // self.write_parallel)
            cuts = [0]
            while cuts[-1] < len(rows):
                end = min(cuts[-1] + size, len(rows))
                while end < len(rows) and rows[end][4] == rows[end - 1][4]:
                    end += 1
                cuts.append(end)
            # wait for all of them, so that no write is still running when the caller sees the error
            done = await asyncio.gather(*(write(t_id, rows[i:j]) for i, j in zip(cuts, cuts[1:])), return_exceptions=True)
            for r in done:
                if isinstance(r, BaseException):
                    raise r
        return len(chunks)

    async def fetch_kb_chunks(
        self,
        kb_id: str,
        only_unindexed_or_changed: bool = False,
        target_tbox_version: str | None = None,
        tenant_id: str | None = None,
        resolve_reference_text: bool = False,
        limit: int | None = None,
        target_extraction_version: str | None = None,
        doc_ids: Sequence[str] | None = None,
        with_vectors: bool = True,
    ) -> list[VectorChunkRecord]:
        if doc_ids is not None and len(doc_ids) == 0:
            return []
        doc_list = list(doc_ids) if doc_ids is not None else None
        vector = "{}canonical_embedding::text" if with_vectors else "NULL::text"
        async with self._scoped_conn(tenant_id or "*") as conn:
            if only_unindexed_or_changed:
                rows = await conn.fetch(
                    f"""
                    SELECT c.chunk_id, c.kb_id, c.tenant_id, c.domain_tag, c.doc_id,
                           c.text, c.content_sha256, {vector.format("c.")} AS emb_txt,
                           c.section_path, c.acl_groups, c.metadata, c.updated_at
                    FROM unified_rag_chunks c
                    LEFT JOIN kb_ingestion_watermarks w
                      ON c.kb_id = w.kb_id AND c.chunk_id = w.chunk_id
                    WHERE c.kb_id = $1
                      AND ($3::text IS NULL OR c.tenant_id = $3)
                      AND ($6::text[] IS NULL OR c.doc_id = ANY($6::text[]))
                      AND (w.chunk_id IS NULL OR w.content_sha256 != c.content_sha256
                           OR ($2::text IS NOT NULL AND w.tbox_version != $2)
                           OR ($5::text IS NOT NULL AND w.extraction_version != $5))
                    LIMIT $4::int
                    """,
                    kb_id,
                    target_tbox_version,
                    tenant_id,
                    limit,
                    target_extraction_version,
                    doc_list,
                )
            else:
                rows = await conn.fetch(
                    f"""
                    SELECT chunk_id, kb_id, tenant_id, domain_tag, doc_id,
                           text, content_sha256, {vector.format("")} AS emb_txt,
                           section_path, acl_groups, metadata, updated_at
                    FROM unified_rag_chunks
                    WHERE kb_id = $1
                      AND ($2::text IS NULL OR tenant_id = $2)
                      AND ($4::text[] IS NULL OR doc_id = ANY($4::text[]))
                    LIMIT $3::int
                    """,
                    kb_id,
                    tenant_id,
                    limit,
                    doc_list,
                )
            out = [self._chunk_record(r) for r in rows]
        if resolve_reference_text:
            await self._resolve_reference_text(out, tenant_id=tenant_id, with_vectors=with_vectors)
        return out

    def _chunk_record(self, r: Any) -> VectorChunkRecord:
        meta = self._parse_json_safe(r["metadata"]) if r["metadata"] else {}
        raw_acls = self._parse_json_safe(r["acl_groups"]) if r["acl_groups"] else None
        if not isinstance(raw_acls, list) or not raw_acls:
            raw_acls = meta.get("acl_groups", ["public"]) if isinstance(meta, dict) else ["public"]
        return VectorChunkRecord(
            chunk_id=r["chunk_id"],
            kb_id=r["kb_id"],
            tenant_id=r["tenant_id"],
            domain_tag=r["domain_tag"],
            doc_id=r["doc_id"],
            text=r["text"],
            content_sha256=r["content_sha256"],
            canonical_embedding=self._parse_json_safe(r["emb_txt"]) if r["emb_txt"] else [],
            section_path=r["section_path"],
            acl_groups=[str(g) for g in raw_acls],
            metadata=meta if isinstance(meta, dict) else {},
            updated_at=r["updated_at"].isoformat() if r["updated_at"] else utc_now_iso(),
        )

    async def iter_passage_heads(  # type: ignore[override]
        self, kb_id: str, tenant_id: str, batch_size: int = 2000
    ) -> AsyncIterator[list[PassageHead]]:
        async with self._scoped_conn(tenant_id) as conn:
            cursor = await conn.cursor(
                "SELECT chunk_id, doc_id, metadata FROM unified_rag_chunks "
                "WHERE kb_id = $1 AND tenant_id = $2 ORDER BY ctid",
                kb_id,
                tenant_id,
            )
            while rows := await cursor.fetch(batch_size):
                yield [
                    PassageHead(r["chunk_id"], r["doc_id"], meta if isinstance(meta, dict) else {})
                    for r in rows
                    for meta in [self._parse_json_safe(r["metadata"]) if r["metadata"] else {}]
                ]

    async def fetch_passages(
        self, kb_id: str, tenant_id: str, chunk_ids: Sequence[str], resolve_reference_text: bool = True
    ) -> list[VectorChunkRecord]:
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT chunk_id, kb_id, tenant_id, domain_tag, doc_id, text, content_sha256,
                       NULL::text AS emb_txt, section_path, acl_groups, metadata, updated_at
                FROM unified_rag_chunks
                WHERE kb_id = $1 AND tenant_id = $2 AND chunk_id = ANY($3::text[])
                """,
                kb_id,
                tenant_id,
                list(chunk_ids),
            )
        found = {r["chunk_id"]: self._chunk_record(r) for r in rows}
        out = [found[cid] for cid in chunk_ids if cid in found]
        if resolve_reference_text:
            await self._resolve_reference_text(out, tenant_id=tenant_id)
        return out

    async def kb_fingerprint(self, kb_id: str, tenant_id: str) -> str:
        async with self._scoped_conn(tenant_id) as conn:
            return str(
                await conn.fetchval(
                    """
                    SELECT count(*)::text || ':' || coalesce(sum(hashtextextended(concat_ws(E'\x1f',
                        chunk_id, doc_id, domain_tag, content_sha256, acl_groups::text, metadata::text), 0)), 0)::text
                    FROM unified_rag_chunks
                    WHERE kb_id = $1 AND tenant_id = $2
                    """,
                    kb_id,
                    tenant_id,
                )
            )

    async def list_outdated_chunk_ids(self, kb_id: str, tenant_id: str) -> list[str]:
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT c.chunk_id
                FROM kb_ingestion_watermarks w
                JOIN unified_rag_chunks c ON c.chunk_id = w.chunk_id AND c.kb_id = w.kb_id
                WHERE w.kb_id = $1 AND c.tenant_id = $2 AND w.content_sha256 <> c.content_sha256
                """,
                kb_id,
                tenant_id,
            )
        return [r["chunk_id"] for r in rows]

    async def fetch_kb_chunk_hashes(
        self, kb_id: str, tenant_id: str | None = None
    ) -> dict[str, str]:
        async with self._scoped_conn(tenant_id or "*") as conn:
            rows = await conn.fetch(
                """
                SELECT chunk_id, content_sha256
                FROM unified_rag_chunks
                WHERE kb_id = $1
                  AND ($2::text IS NULL OR tenant_id = $2)
                """,
                kb_id,
                tenant_id,
            )
        return {str(r["chunk_id"]): str(r["content_sha256"]) for r in rows}

    async def count_kb_chunks(
        self,
        kb_id: str,
        tenant_id: str | None = None,
    ) -> int:
        async with self._scoped_conn(tenant_id or "*") as conn:
            val = await conn.fetchval(
                """
                SELECT count(*)
                FROM unified_rag_chunks
                WHERE kb_id = $1
                  AND ($2::text IS NULL OR tenant_id = $2)
                """,
                kb_id,
                tenant_id,
            )
            return int(val or 0)

    async def readable_kb_ids(self, tenant_id: str, caller_acl_groups: Sequence[str] | None) -> set[str]:
        acls = None if caller_acl_groups is None else list(caller_acl_groups)
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT k.kb_id FROM kb_federation_registry k
                WHERE k.tenant_id = ANY($1::text[]) AND EXISTS (
                    SELECT 1 FROM unified_rag_chunks c
                    WHERE c.tenant_id = k.tenant_id AND c.kb_id = k.kb_id
                      AND ($2::text[] IS NULL OR c.acl_groups ? 'public' OR c.acl_groups ?| $2::text[])
                )
                """,
                _read_tenant_ids(tenant_id, True), acls,
            )
        return {r["kb_id"] for r in rows}

    async def best_passage_of_pages(
        self, tenant_id: str, pages: Sequence[tuple[str, str]], query_embedding: Sequence[float], *,
        domain_filter: list[str] | None = None, caller_acl_groups: list[str] | None = None,
    ) -> list[RetrievedChunkContext]:
        wanted = list(dict.fromkeys(pages))
        if not wanted:
            return []
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT DISTINCT ON (p.place) c.chunk_id
                FROM unnest($2::text[], $3::text[]) WITH ORDINALITY AS p(kb_id, page_id, place)
                JOIN unified_rag_chunks c ON c.kb_id = p.kb_id AND COALESCE(c.metadata->>'page_id', c.metadata->>'confluence_page_id', c.metadata->>'file_id', c.metadata->>'ref_doc_id', c.metadata->>'document_id', c.doc_id) = p.page_id
                WHERE c.tenant_id = ANY($1::text[])
                  AND ($5::text[] IS NULL OR c.acl_groups ? 'public' OR c.acl_groups ?| $5::text[])
                ORDER BY p.place, c.canonical_embedding <=> $4::vector NULLS LAST,
                         CASE WHEN c.metadata->>'chunk_index' ~ '^[0-9]{1,9}$' THEN (c.metadata->>'chunk_index')::int END, c.chunk_id
                """,
                _read_tenant_ids(tenant_id, True), [k for k, _ in wanted], [p for _, p in wanted],
                "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]", caller_acl_groups,
            )
        return await self.fetch_chunks_by_ids(
            tenant_id, [r["chunk_id"] for r in rows], domain_filter=domain_filter, caller_acl_groups=caller_acl_groups
        )

    async def fetch_document_chunk_ids(self, tenant_id: str, chunk_id: str, limit: int = 200) -> list[str]:
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT c.chunk_id, c.metadata->>'chunk_index' AS place
                FROM unified_rag_chunks c
                JOIN unified_rag_chunks hit USING (tenant_id, kb_id, doc_id)
                WHERE hit.chunk_id = $1 AND hit.tenant_id = ANY($2::text[])
                LIMIT 5000
                """,
                chunk_id, _read_tenant_ids(tenant_id, True),
            )
        return _in_reading_order([(r["chunk_id"], r["place"]) for r in rows], chunk_id, limit)

    async def fetch_chunks_by_ids(
        self,
        tenant_id: str,
        chunk_ids: Sequence[str],
        kb_filter: list[str] | None = None,
        domain_filter: list[str] | None = None,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[RetrievedChunkContext]:
        if not chunk_ids:
            return []
        tids = _read_tenant_ids(tenant_id, include_shared)
        dom_exact, dom_prefixes = _sql_domain_filters(domain_filter)
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT chunk_id, kb_id, domain_tag, doc_id, text, acl_groups, metadata
                FROM unified_rag_chunks
                WHERE tenant_id = ANY($1::text[])
                  AND chunk_id = ANY($2::text[])
                  AND ($3::text[] IS NULL OR kb_id = ANY($3::text[]))
                  AND (
                        $4::text[] IS NULL
                        OR lower(domain_tag) = ANY($4::text[])
                        OR lower(domain_tag) LIKE ANY($6::text[])
                  )
                  AND ($5::text[] IS NULL OR acl_groups ? 'public' OR acl_groups ?| $5::text[])
                """,
                tids,
                list(chunk_ids),
                kb_filter,
                dom_exact,
                list(caller_acl_groups) if caller_acl_groups is not None else None,
                dom_prefixes,
            )
        caller_acls = {g.lower() for g in caller_acl_groups} if caller_acl_groups is not None else None
        out_by_id: dict[str, RetrievedChunkContext] = {}
        for r in rows:
            raw_acls = self._parse_json_safe(r["acl_groups"]) if r["acl_groups"] else None
            meta = self._parse_json_safe(r["metadata"]) if r["metadata"] else {}
            chk_acls = (
                raw_acls
                if isinstance(raw_acls, list) and raw_acls
                else (meta.get("acl_groups", ["public"]) if isinstance(meta, dict) else ["public"])
            )
            if caller_acls is not None:
                c_set = {str(g).lower() for g in chk_acls}
                if "public" not in c_set and not caller_acls.intersection(c_set):
                    continue
            out_by_id[r["chunk_id"]] = RetrievedChunkContext(
                chunk_id=r["chunk_id"],
                kb_id=r["kb_id"],
                domain_tag=r["domain_tag"],
                doc_id=r["doc_id"],
                text=r["text"],
                rrf_score=0.0,
                retrieval_channels=["hipporag2_bipartite_passage_ppr"],
                acl_groups=[str(g) for g in chk_acls],
                metadata=dict(meta) if isinstance(meta, dict) else {},
            )
        await self._resolve_reference_text(list(out_by_id.values()), tenant_id=tenant_id)
        return [out_by_id[cid] for cid in chunk_ids if cid in out_by_id]

    async def mark_chunks_watermarked(self, watermarks: Sequence[KBWatermarkState]) -> None:
        pool = await self._get_pool()
        rows = [
            (w.kb_id, w.chunk_id, w.content_sha256, w.tbox_version, w.extraction_version)
            for w in watermarks
        ]
        async with pool.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO kb_ingestion_watermarks (
                    kb_id, chunk_id, content_sha256, tbox_version, extraction_version
                )
                VALUES ($1, $2, $3, $4, $5)
                ON CONFLICT (kb_id, chunk_id) DO UPDATE SET
                    content_sha256 = EXCLUDED.content_sha256,
                    tbox_version = EXCLUDED.tbox_version,
                    extraction_version = EXCLUDED.extraction_version,
                    last_indexed_at = NOW()
                """,
                rows,
            )

    async def fetch_watermarks_for_kb(self, kb_id: str) -> dict[str, KBWatermarkState]:
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT kb_id, chunk_id, content_sha256, tbox_version, extraction_version, last_indexed_at
                FROM kb_ingestion_watermarks
                WHERE kb_id = $1 AND chunk_id <> '__legacy_cursor__'
                """,
                kb_id,
            )
        return {
            str(r["chunk_id"]): KBWatermarkState(
                kb_id=str(r["kb_id"]),
                chunk_id=str(r["chunk_id"]),
                content_sha256=str(r["content_sha256"]),
                tbox_version=str(r["tbox_version"]),
                extraction_version=str(r["extraction_version"]),
                last_indexed_at=r["last_indexed_at"].isoformat() if r["last_indexed_at"] else utc_now_iso(),
            )
            for r in rows
        }

    async def save_build_saga(self, saga: GraphBuildSagaRecord) -> None:
        async with self._scoped_conn(saga.tenant_id) as conn:
            await conn.execute(
                """
                INSERT INTO kg_build_sagas (
                    tenant_id, saga_id, idempotency_key, stage, saga_json, updated_at
                )
                VALUES ($1, $2, $3, $4, $5::jsonb, NOW())
                ON CONFLICT (tenant_id, saga_id) DO UPDATE SET
                    idempotency_key = EXCLUDED.idempotency_key,
                    stage = EXCLUDED.stage,
                    saga_json = EXCLUDED.saga_json,
                    updated_at = NOW()
                """,
                saga.tenant_id,
                saga.saga_id,
                saga.idempotency_key,
                saga.stage.value,
                saga.model_dump_json(),
            )

    async def get_build_saga(self, tenant_id: str, saga_id: str) -> GraphBuildSagaRecord | None:
        async with self._scoped_conn(tenant_id) as conn:
            row = await conn.fetchrow(
                "SELECT saga_json FROM kg_build_sagas WHERE tenant_id = $1 AND saga_id = $2",
                tenant_id,
                saga_id,
            )
            if not row:
                return None
            return GraphBuildSagaRecord.model_validate(self._parse_json_safe(row["saga_json"]))

    async def get_build_saga_by_idempotency_key(
        self, tenant_id: str, idempotency_key: str
    ) -> GraphBuildSagaRecord | None:
        async with self._scoped_conn(tenant_id) as conn:
            row = await conn.fetchrow(
                """
                SELECT saga_json
                FROM kg_build_sagas
                WHERE tenant_id = $1 AND idempotency_key = $2
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                tenant_id,
                idempotency_key,
            )
            if not row:
                return None
            return GraphBuildSagaRecord.model_validate(self._parse_json_safe(row["saga_json"]))

    async def list_build_sagas(
        self,
        tenant_id: str,
        stages: Sequence[str] | None = None,
        limit: int = 50,
    ) -> list[GraphBuildSagaRecord]:
        stage_list = [str(s).upper() for s in stages] if stages else None
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT saga_json
                FROM kg_build_sagas
                WHERE tenant_id = $1
                  AND ($2::text[] IS NULL OR stage = ANY($2::text[]))
                ORDER BY updated_at DESC
                LIMIT $3::int
                """,
                tenant_id,
                stage_list,
                limit,
            )
            return [
                GraphBuildSagaRecord.model_validate(self._parse_json_safe(r["saga_json"]))
                for r in rows
            ]

    async def upsert_page_metadata(
        self, records: Sequence[ImportedPageMetadataRecord]
    ) -> int:
        if not records:
            return 0
        by_tenant: dict[str, list[tuple[Any, ...]]] = {}
        for rec in records:
            by_tenant.setdefault(rec.tenant_id, []).append(
                (
                    rec.tenant_id,
                    rec.kb_id,
                    rec.page_id,
                    json.dumps(rec.acl_groups) if rec.acl_groups is not None else None,
                    rec.model_dump_json(),
                )
            )
        for tid, rows in by_tenant.items():
            async with self._scoped_conn(tid) as conn:
                await conn.executemany(
                    """
                    INSERT INTO kg_page_metadata (
                        tenant_id, kb_id, page_id, acl_groups, metadata_json, updated_at
                    ) VALUES ($1, $2, $3, $4::jsonb, $5::jsonb, NOW())
                    ON CONFLICT (tenant_id, kb_id, page_id) DO UPDATE SET
                        acl_groups = EXCLUDED.acl_groups,
                        metadata_json = EXCLUDED.metadata_json,
                        updated_at = NOW()
                    """,
                    rows,
                )
        return len(records)

    async def fetch_page_metadata_map(
        self, tenant_id: str, kb_id: str
    ) -> dict[str, ImportedPageMetadataRecord]:
        tids = _read_tenant_ids(tenant_id, include_shared=True)
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT page_id, metadata_json
                FROM kg_page_metadata
                WHERE tenant_id = ANY($1::text[]) AND kb_id = $2
                """,
                tids,
                kb_id,
            )
        return {
            str(r["page_id"]): ImportedPageMetadataRecord.model_validate(
                self._parse_json_safe(r["metadata_json"])
            )
            for r in rows
        }

    async def rekey_reindexed_chunks(
        self,
        tenant_id: str,
        kb_id: str,
        old_to_new: dict[str, VectorChunkRecord],
    ) -> int:
        if not old_to_new:
            return 0
        async with self._scoped_conn(tenant_id) as conn:
            wm_rows = await conn.fetch(
                """
                SELECT chunk_id, content_sha256, tbox_version, extraction_version, last_indexed_at
                FROM kb_ingestion_watermarks
                WHERE kb_id = $1 AND chunk_id = ANY($2::text[])
                """,
                kb_id,
                list(old_to_new.keys()),
            )
            wm_by_old = {str(r["chunk_id"]): r for r in wm_rows}
            await conn.execute(
                "DELETE FROM unified_rag_chunks WHERE tenant_id = $1 AND kb_id = $2 AND chunk_id = ANY($3::text[])",
                tenant_id,
                kb_id,
                list(old_to_new.keys()),
            )
            await conn.execute(
                "DELETE FROM kb_ingestion_watermarks WHERE kb_id = $1 AND chunk_id = ANY($2::text[])",
                kb_id,
                list(old_to_new.keys()),
            )
            for old_cid, new_chk in old_to_new.items():
                await conn.execute(
                    "UPDATE kg_held_facts SET chunk_id = $4, updated_at = NOW() "
                    "WHERE tenant_id = $1 AND kb_id = $2 AND chunk_id = $3",
                    tenant_id,
                    kb_id,
                    old_cid,
                    new_chk.chunk_id,
                )
                old_wm = wm_by_old.get(old_cid)
                if old_wm is not None:
                    await conn.execute(
                        """
                        INSERT INTO kb_ingestion_watermarks (
                            kb_id, chunk_id, content_sha256, tbox_version, extraction_version, last_indexed_at
                        ) VALUES ($1, $2, $3, $4, $5, $6)
                        ON CONFLICT (kb_id, chunk_id) DO UPDATE SET
                            content_sha256 = EXCLUDED.content_sha256,
                            tbox_version = EXCLUDED.tbox_version,
                            extraction_version = EXCLUDED.extraction_version,
                            last_indexed_at = EXCLUDED.last_indexed_at
                        """,
                        kb_id,
                        new_chk.chunk_id,
                        old_wm["content_sha256"],
                        old_wm["tbox_version"],
                        old_wm["extraction_version"],
                        old_wm["last_indexed_at"],
                    )
        await self.upsert_kb_chunks(kb_id, list(old_to_new.values()))
        return len(old_to_new)

    async def save_held_facts(self, records: Sequence[HeldFactRecord]) -> int:
        if not records:
            return 0
        by_tenant: dict[str, list[tuple[Any, ...]]] = {}
        for rec in records:
            acls = list(rec.acl_groups or ["public"])
            by_tenant.setdefault(rec.tenant_id, []).append(
                (
                    rec.tenant_id,
                    rec.held_id,
                    rec.kb_id,
                    rec.chunk_id,
                    rec.status.value,
                    rec.hold_reason,
                    json.dumps(acls),
                    rec.model_dump_json(),
                )
            )
        for tid, rows in by_tenant.items():
            async with self._scoped_conn(tid) as conn:
                await conn.executemany(
                    """
                    INSERT INTO kg_held_facts (
                        tenant_id, held_id, kb_id, chunk_id, status, hold_reason, acl_groups, held_json, updated_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb, NOW())
                    ON CONFLICT (tenant_id, held_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        hold_reason = EXCLUDED.hold_reason,
                        acl_groups = EXCLUDED.acl_groups,
                        held_json = EXCLUDED.held_json,
                        updated_at = NOW()
                    """,
                    rows,
                )
        return len(records)

    async def get_held_fact(
        self,
        tenant_id: str,
        held_id: str,
        caller_acl_groups: Sequence[str] | None = None,
    ) -> HeldFactRecord | None:
        async with self._scoped_conn(tenant_id) as conn:
            row = await conn.fetchrow(
                "SELECT held_json, acl_groups FROM kg_held_facts WHERE tenant_id = $1 AND held_id = $2",
                tenant_id,
                held_id,
            )
            if not row:
                return None
            rec_acls = self._parse_json_safe(row["acl_groups"]) or ["public"]
            if caller_acl_groups is not None:
                r_set = {str(g).lower() for g in rec_acls}
                c_set = {str(g).lower() for g in caller_acl_groups}
                if "public" not in r_set and not (r_set & c_set):
                    return None
            return HeldFactRecord.model_validate(self._parse_json_safe(row["held_json"]))

    async def list_held_facts(
        self,
        tenant_id: str,
        status: str | None = None,
        kb_id: str | None = None,
        caller_acl_groups: Sequence[str] | None = None,
        limit: int = 100,
    ) -> list[HeldFactRecord]:
        st_norm = status.strip().upper() if status else None
        acl_list = [str(g).lower() for g in caller_acl_groups] if caller_acl_groups is not None else None
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT held_json, acl_groups
                FROM kg_held_facts
                WHERE tenant_id = $1
                  AND ($2::text IS NULL OR status = $2)
                  AND ($3::text IS NULL OR kb_id = $3)
                ORDER BY updated_at DESC
                LIMIT $4::int
                """,
                tenant_id,
                st_norm,
                kb_id,
                max(limit * 2, 100),
            )
            out: list[HeldFactRecord] = []
            for r in rows:
                rec_acls = self._parse_json_safe(r["acl_groups"]) or ["public"]
                if acl_list is not None:
                    r_set = {str(g).lower() for g in rec_acls}
                    if "public" not in r_set and not (r_set & set(acl_list)):
                        continue
                out.append(HeldFactRecord.model_validate(self._parse_json_safe(r["held_json"])))
                if len(out) >= limit:
                    break
            return out

    async def delete_held_facts_for_chunks(
        self, tenant_id: str, chunk_ids: Sequence[str], only_held: bool = True
    ) -> int:
        if not chunk_ids:
            return 0
        async with self._scoped_conn(tenant_id) as conn:
            if only_held:
                res = await conn.execute(
                    "DELETE FROM kg_held_facts WHERE tenant_id = $1 AND chunk_id = ANY($2::text[]) AND status = 'HELD'",
                    tenant_id,
                    list(chunk_ids),
                )
            else:
                res = await conn.execute(
                    "DELETE FROM kg_held_facts WHERE tenant_id = $1 AND chunk_id = ANY($2::text[])",
                    tenant_id,
                    list(chunk_ids),
                )
            return int(res.split()[-1])

    async def save_page_selections(self, selections: Sequence[Any]) -> int:
        if not selections:
            return 0
        by_tenant: dict[str, list[Any]] = {}
        for sel in selections:
            by_tenant.setdefault(sel.tenant_id, []).append(sel)

        def row(sel: Any) -> tuple[Any, ...]:
            return (
                sel.tenant_id,
                sel.kb_id,
                sel.page_id,
                sel.doc_id,
                json.dumps(sel.score_json),
                sel.status.value if hasattr(sel.status, "value") else str(sel.status),
                json.dumps(sel.reasons),
                sel.page_version,
                sel.content_sha256,
                json.dumps(list(sel.acl_groups or ["public"])),
                sel.model_dump_json(),
            )

        for tid, found in by_tenant.items():
            async with self._scoped_conn(tid) as conn:
                await conn.executemany(
                    """
                    INSERT INTO kg_page_selection (
                        tenant_id, kb_id, page_id, doc_id, score_json, status,
                        reasons, page_version, content_sha256, acl_groups, selection_json, updated_at
                    ) VALUES ($1,$2,$3,$4,$5::jsonb,$6,$7::jsonb,$8,$9,$10::jsonb,$11::jsonb,NOW())
                    ON CONFLICT (tenant_id, kb_id, page_id) DO UPDATE SET
                        doc_id = EXCLUDED.doc_id,
                        score_json = EXCLUDED.score_json,
                        status = EXCLUDED.status,
                        reasons = EXCLUDED.reasons,
                        page_version = EXCLUDED.page_version,
                        content_sha256 = EXCLUDED.content_sha256,
                        acl_groups = EXCLUDED.acl_groups,
                        selection_json = EXCLUDED.selection_json,
                        updated_at = NOW()
                    """,
                    map(row, found),  # made while sending: a large tenant has hundreds of thousands
                )
        return len(selections)

    async def list_page_selections(
        self,
        tenant_id: str,
        kb_id: str | None = None,
        statuses: Sequence[str] | None = None,
        caller_acl_groups: Sequence[str] | None = None,
    ) -> list[Any]:
        from ..page_selection import PageSelection

        st_list = [str(s).upper() for s in statuses] if statuses else None
        acl_list = [str(g).lower() for g in caller_acl_groups] if caller_acl_groups is not None else None
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT selection_json, acl_groups
                FROM kg_page_selection
                WHERE tenant_id = $1
                  AND ($2::text IS NULL OR kb_id = $2)
                  AND ($3::text[] IS NULL OR status = ANY($3::text[]))
                  AND ($4::text[] IS NULL OR acl_groups ? 'public' OR acl_groups ?| $4::text[])
                ORDER BY kb_id, page_id
                """,
                tenant_id,
                kb_id,
                st_list,
                acl_list,
            )
        out = [
            PageSelection.model_validate(self._parse_json_safe(r["selection_json"]))
            for r in rows
        ]
        out.sort(key=lambda s: (-float(s.score), s.kb_id, s.page_id))
        return out

    async def list_page_states(self, tenant_id: str) -> dict[tuple[str, str], PageState]:
        out: dict[tuple[str, str], PageState] = {}
        async with self._scoped_conn(tenant_id) as conn:
            async for r in conn.cursor(
                """
                SELECT kb_id, page_id, status, page_version, content_sha256,
                       CASE WHEN score_json ?| $2::text[] THEN score_json END AS notes
                FROM kg_page_selection
                WHERE tenant_id = $1
                """,
                tenant_id,
                list(PAGE_NOTES),
                prefetch=2000,
            ):
                notes = self._parse_json_safe(r["notes"]) if r["notes"] else {}
                out[(r["kb_id"], r["page_id"])] = PageState(
                    r["status"].upper(), r["page_version"], r["content_sha256"], {k: notes[k] for k in PAGE_NOTES if k in notes}
                )
        return out

    async def save_concepts(self, concepts: Sequence[Any]) -> int:
        if not concepts:
            return 0
        search_texts = [
            InMemoryPgVectorStoreEmulator._build_concept_search_text(c) or c.title
            for c in concepts
        ]
        # In a thread: with thousands of concepts this takes minutes, and a job that is silent for 45 s counts as lost
        vecs = await run_blocking(lambda: self.embedding_provider.embed_batch(search_texts, dim=self.canonical_dim))
        by_tenant: dict[str, list[tuple[Any, ...]]] = {}
        for c, stxt, vec in zip(concepts, search_texts, vecs):
            vec_str = "[" + ",".join(f"{v:.6f}" for v in vec) + "]"
            kind_val = c.kind.value if hasattr(c.kind, "value") else str(c.kind)
            src_kbs = sorted({s.kb_id for s in c.sources})
            src_keys = sorted({f"{s.kb_id}::{s.page_id}" for s in c.sources})
            by_tenant.setdefault(c.tenant_id, []).append(
                (
                    c.tenant_id,
                    c.concept_id,
                    c.domain_path,
                    kind_val,
                    c.title,
                    json.dumps(list(c.aliases)),
                    c.description,
                    stxt,
                    vec_str,
                    c.status,
                    json.dumps(list(c.acl_groups or ["public"])),
                    json.dumps(src_kbs),
                    json.dumps(src_keys),
                    c.model_dump_json(),
                )
            )
        for tid, rows in by_tenant.items():
            async with self._scoped_conn(tid) as conn:
                await conn.executemany(
                    """
                    INSERT INTO kg_concepts (
                        tenant_id, concept_id, domain_path, kind, title, aliases,
                        description, search_text, canonical_embedding, status,
                        acl_groups, source_kbs, source_keys, concept_json, updated_at
                    ) VALUES (
                        $1,$2,$3,$4,$5,$6::jsonb,$7,$8,$9::vector,$10,
                        $11::jsonb,$12::jsonb,$13::jsonb,$14::jsonb,NOW()
                    )
                    ON CONFLICT (tenant_id, concept_id) DO UPDATE SET
                        domain_path = EXCLUDED.domain_path,
                        kind = EXCLUDED.kind,
                        title = EXCLUDED.title,
                        aliases = EXCLUDED.aliases,
                        description = EXCLUDED.description,
                        search_text = EXCLUDED.search_text,
                        canonical_embedding = EXCLUDED.canonical_embedding,
                        status = EXCLUDED.status,
                        acl_groups = EXCLUDED.acl_groups,
                        source_kbs = EXCLUDED.source_kbs,
                        source_keys = EXCLUDED.source_keys,
                        concept_json = EXCLUDED.concept_json,
                        updated_at = NOW()
                    """,
                    rows,
                )
        return len(concepts)

    async def get_concept(
        self,
        tenant_id: str,
        concept_id: str,
        *,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
        include_hidden_internal: bool = False,
    ) -> Any | None:
        from ..concept_models import ConceptRecord

        acl_list = (
            [str(g).lower() for g in caller_acl_groups] if caller_acl_groups is not None else None
        )
        tenants = [tenant_id, SHARED_TENANT_ID] if include_shared else [tenant_id]
        async with self._scoped_conn(tenant_id) as conn:
            row = await conn.fetchrow(
                """
                SELECT concept_json
                FROM kg_concepts
                WHERE tenant_id = ANY($1::text[])
                  AND concept_id = $2
                  AND ($5::boolean OR NOT (acl_groups ? '__acl_conflict_hidden__'))
                  AND ($3::text[] IS NULL OR acl_groups ? 'public' OR acl_groups ?| $3::text[])
                ORDER BY CASE WHEN tenant_id = $4 THEN 0 ELSE 1 END
                LIMIT 1
                """,
                tenants,
                concept_id,
                acl_list,
                tenant_id,
                include_hidden_internal,
            )
        if row is None:
            return None
        return ConceptRecord.model_validate(self._parse_json_safe(row["concept_json"]))

    async def list_concepts(
        self,
        tenant_id: str,
        *,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        include_shared: bool = True,
        include_hidden_internal: bool = False,
    ) -> list[Any]:
        from ..concept_models import ConceptRecord

        acl_list = (
            [str(g).lower() for g in caller_acl_groups] if caller_acl_groups is not None else None
        )
        st_list = [str(s).lower() for s in statuses] if statuses else None
        tenants = [tenant_id, SHARED_TENANT_ID] if include_shared else [tenant_id]
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT concept_json
                FROM kg_concepts
                WHERE tenant_id = ANY($1::text[])
                  AND ($4::boolean OR NOT (acl_groups ? '__acl_conflict_hidden__'))
                  AND ($2::text[] IS NULL OR status = ANY($2::text[]))
                  AND ($3::text[] IS NULL OR acl_groups ? 'public' OR acl_groups ?| $3::text[])
                ORDER BY domain_path, concept_id
                """,
                tenants,
                st_list,
                acl_list,
                include_hidden_internal,
            )
        dom_list = list(domain_filter) if domain_filter else None
        out = []
        for r in rows:
            rec = ConceptRecord.model_validate(self._parse_json_safe(r["concept_json"]))
            if dom_list is not None and not domain_matches_filter(rec.domain_path, dom_list):
                continue
            out.append(rec)
        return out

    async def append_concept_audit(self, entry: OntologyAuditEntry) -> None:
        async with self._scoped_conn(entry.tenant_id) as conn:
            await conn.execute(
                "INSERT INTO kg_concept_audit (tenant_id, entry_id, entry_json) VALUES ($1, $2, $3::jsonb)",
                entry.tenant_id,
                entry.entry_id,
                entry.model_dump_json(),
            )

    async def list_concept_audit(self, tenant_id: str, limit: int = 200) -> list[OntologyAuditEntry]:
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                "SELECT entry_json FROM kg_concept_audit WHERE tenant_id = $1 "
                "ORDER BY created_at DESC, entry_id DESC LIMIT $2",
                tenant_id,
                int(limit),
            )
        return [OntologyAuditEntry.model_validate(json.loads(r["entry_json"]) if isinstance(r["entry_json"], str) else r["entry_json"]) for r in rows]

    async def record_query_miss(self, miss: QueryMissRecord) -> None:
        async with self._scoped_conn(miss.tenant_id) as conn:
            await conn.execute(
                """
                INSERT INTO kg_query_misses (tenant_id, miss_id, caller_hash, chunk_keys, miss_json)
                VALUES ($1, $2, $3, $4::jsonb, $5::jsonb)
                ON CONFLICT (tenant_id, miss_id) DO NOTHING
                """,
                miss.tenant_id,
                miss.miss_id,
                miss.caller_hash,
                json.dumps(miss.chunk_keys),
                miss.model_dump_json(),
            )

    async def list_query_misses(self, tenant_id: str, limit: int = 1000) -> list[QueryMissRecord]:
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                "SELECT miss_json FROM kg_query_misses WHERE tenant_id = $1 "
                "ORDER BY created_at DESC, miss_id DESC LIMIT $2",
                tenant_id,
                int(limit),
            )
        return [QueryMissRecord.model_validate(self._parse_json_safe(r["miss_json"])) for r in rows]

    async def list_miss_callers(self, tenant_id: str) -> dict[tuple[str, str], set[str]]:
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT key, array_agg(DISTINCT caller_hash) AS callers
                FROM kg_query_misses, jsonb_array_elements_text(chunk_keys) AS key
                WHERE tenant_id = $1
                GROUP BY key
                """,
                tenant_id,
            )
        return {
            (r["key"].split("::", 1)[0], r["key"].split("::", 1)[1]): set(r["callers"]) for r in rows
        }

    async def prune_query_misses(self, tenant_id: str, *, max_age_days: int) -> int:
        async with self._scoped_conn(tenant_id) as conn:
            return int(
                await conn.fetchval(
                    "WITH d AS (DELETE FROM kg_query_misses WHERE tenant_id = $1 "
                    "AND created_at <= NOW() - make_interval(days => $2) RETURNING 1) SELECT count(*) FROM d",
                    tenant_id,
                    int(max_age_days),
                )
                or 0
            )

    async def has_concepts(
        self, tenant_id: str, *, caller_acl_groups: Sequence[str] | None = None
    ) -> bool:
        acl_list = (
            [str(g).lower() for g in caller_acl_groups] if caller_acl_groups is not None else None
        )
        async with self._scoped_conn(tenant_id) as conn:
            return bool(
                await conn.fetchval(
                    """
                    SELECT EXISTS (
                        SELECT 1
                        FROM kg_concepts
                        WHERE tenant_id = ANY($1::text[])
                          AND status <> 'deprecated'
                          AND NOT (acl_groups ? '__acl_conflict_hidden__')
                          AND ($2::text[] IS NULL OR acl_groups ? 'public' OR acl_groups ?| $2::text[])
                    )
                    """,
                    [tenant_id, SHARED_TENANT_ID],
                    acl_list,
                )
            )

    async def search_concept_records(
        self,
        tenant_id: str,
        query_text: str,
        query_embedding: Sequence[float],
        *,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        statuses: Sequence[str] | None = None,
        limit: int = 40,
        include_shared: bool = True,
    ) -> list[dict[str, Any]]:
        from ..concept_models import ConceptRecord
        from ..concept_retrieval import extract_query_concept_target

        acl_list = (
            [str(g).lower() for g in caller_acl_groups] if caller_acl_groups is not None else None
        )
        st_list = [str(s).lower() for s in statuses] if statuses else None
        dom_exact, dom_prefixes = _sql_domain_filters(domain_filter)
        tenants = [tenant_id, SHARED_TENANT_ID] if include_shared else [tenant_id]
        vec_str = "[" + ",".join(f"{float(v):.6f}" for v in query_embedding) + "]"
        safe_lim = max(1, int(limit))
        norm_q, core_q = extract_query_concept_target(query_text)
        exact_probes = sorted({p for p in (norm_q, core_q) if p})

        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                WITH filtered AS (
                    SELECT
                        concept_id,
                        concept_json,
                        ts_rank_cd(tsv, websearch_to_tsquery('english', $6)) AS lex_score,
                        CASE
                            WHEN canonical_embedding IS NOT NULL
                            THEN GREATEST(0.0, 1.0 - (canonical_embedding <=> $7::vector))
                            ELSE 0.0
                        END AS vec_score,
                        CASE
                            WHEN btrim(regexp_replace(lower(title), '[^a-z0-9]+', ' ', 'g')) = ANY($9::text[])
                              OR EXISTS (
                                    SELECT 1
                                    FROM jsonb_array_elements_text(aliases) AS al(val)
                                    WHERE btrim(regexp_replace(lower(al.val), '[^a-z0-9]+', ' ', 'g')) = ANY($9::text[])
                              )
                            THEN 100.0
                            ELSE 0.0
                        END AS exact_boost
                    FROM kg_concepts
                    WHERE tenant_id = ANY($1::text[])
                      AND NOT (acl_groups ? '__acl_conflict_hidden__')
                      AND ($2::text[] IS NULL OR status = ANY($2::text[]))
                      AND ($3::text[] IS NULL OR acl_groups ? 'public' OR acl_groups ?| $3::text[])
                      AND (
                            $4::text[] IS NULL
                            OR lower(domain_path) = ANY($4::text[])
                            OR lower(domain_path) LIKE ANY($5::text[])
                      )
                ),
                exact_or_top AS (
                    SELECT *
                    FROM filtered
                    ORDER BY (exact_boost + lex_score + 0.5 * vec_score) DESC, concept_id ASC
                    LIMIT $8
                )
                SELECT concept_json, lex_score, vec_score
                FROM exact_or_top
                """,
                tenants,
                st_list,
                acl_list,
                dom_exact,
                dom_prefixes,
                query_text,
                vec_str,
                safe_lim,
                exact_probes,
            )
        return [
            {
                "concept": ConceptRecord.model_validate(self._parse_json_safe(r["concept_json"])),
                "lexical_score": float(r["lex_score"] or 0.0),
                "vector_score": float(r["vec_score"] or 0.0),
            }
            for r in rows
        ]

    async def delete_concept(self, tenant_id: str, concept_id: str) -> bool:
        async with self._scoped_conn(tenant_id) as conn:
            removed = await conn.fetchval(
                "DELETE FROM kg_concepts WHERE tenant_id = $1 AND concept_id = $2 RETURNING concept_id",
                tenant_id,
                concept_id,
            )
        return removed is not None

    async def save_concept_conflicts(self, conflicts: Sequence[Any]) -> int:
        if not conflicts:
            return 0
        by_tenant: dict[str, list[tuple[Any, ...]]] = {}
        for conf in conflicts:
            by_tenant.setdefault(conf.tenant_id, []).append(
                (
                    conf.tenant_id,
                    conf.conflict_id,
                    json.dumps(list(conf.concept_ids)),
                    conf.status,
                    conf.model_dump_json(),
                )
            )
        for tid, rows in by_tenant.items():
            async with self._scoped_conn(tid) as conn:
                await conn.executemany(
                    """
                    INSERT INTO kg_concept_conflicts (
                        tenant_id, conflict_id, concept_ids, status, conflict_json, updated_at
                    ) VALUES ($1,$2,$3::jsonb,$4,$5::jsonb,NOW())
                    ON CONFLICT (tenant_id, conflict_id) DO UPDATE SET
                        concept_ids = EXCLUDED.concept_ids,
                        status = EXCLUDED.status,
                        conflict_json = EXCLUDED.conflict_json,
                        updated_at = NOW()
                    """,
                    rows,
                )
        return len(conflicts)

    async def get_concept_conflict(
        self, tenant_id: str, conflict_id: str, *, include_shared: bool = True
    ) -> Any | None:
        from ..concept_models import ConceptConflict

        tenants = [tenant_id, SHARED_TENANT_ID] if include_shared else [tenant_id]
        async with self._scoped_conn(tenant_id) as conn:
            row = await conn.fetchrow(
                """
                SELECT conflict_json
                FROM kg_concept_conflicts
                WHERE tenant_id = ANY($1::text[]) AND conflict_id = $2
                ORDER BY CASE WHEN tenant_id = $3 THEN 0 ELSE 1 END
                LIMIT 1
                """,
                tenants,
                conflict_id,
                tenant_id,
            )
        if row is None:
            return None
        return ConceptConflict.model_validate(self._parse_json_safe(row["conflict_json"]))

    async def list_concept_conflicts(
        self,
        tenant_id: str,
        *,
        status: str | None = None,
        concept_id: str | None = None,
        concept_ids: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[Any]:
        from ..concept_models import ConceptConflict

        tenants = [tenant_id, SHARED_TENANT_ID] if include_shared else [tenant_id]
        st_norm = status.strip().lower() if status else None
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT conflict_json
                FROM kg_concept_conflicts
                WHERE tenant_id = ANY($1::text[])
                  AND ($2::text IS NULL OR status = $2)
                  AND ($3::text IS NULL OR concept_ids ? $3)
                  AND ($4::text[] IS NULL OR concept_ids ?| $4::text[])
                ORDER BY conflict_id
                """,
                tenants,
                st_norm,
                concept_id,
                list(concept_ids) if concept_ids is not None else None,
            )
        return [
            ConceptConflict.model_validate(self._parse_json_safe(r["conflict_json"])) for r in rows
        ]

    async def delete_concept_conflicts(self, tenant_id: str, conflict_ids: Sequence[str]) -> int:
        if not conflict_ids:
            return 0
        async with self._scoped_conn(tenant_id) as conn:
            cnt = await conn.fetchval(
                "WITH d AS (DELETE FROM kg_concept_conflicts WHERE tenant_id = $1 AND conflict_id = ANY($2::text[]) RETURNING 1) SELECT count(*) FROM d",
                tenant_id,
                list(conflict_ids),
            )
        return int(cnt or 0)

    async def delete_watermarks_for_chunks(
        self, kb_chunk_pairs: Sequence[tuple[str, str]]
    ) -> int:
        if not kb_chunk_pairs:
            return 0
        by_kb: dict[str, list[str]] = {}
        for kb_id, cid in kb_chunk_pairs:
            by_kb.setdefault(kb_id, []).append(cid)
        removed = 0
        pool = await self._get_pool()
        async with pool.acquire() as conn:
            for kb_id, cids in by_kb.items():
                res = await conn.execute(
                    "DELETE FROM kb_ingestion_watermarks WHERE kb_id = $1 AND chunk_id = ANY($2::text[])",
                    kb_id,
                    cids,
                )
                parts = str(res).split()
                if parts and parts[-1].isdigit():
                    removed += int(parts[-1])
        return removed

    async def invalidate_chunk_watermarks(
        self,
        tenant_id: str,
        kb_ids: Sequence[str] | None = None,
        domain_paths: Sequence[str] | None = None,
        lexical_terms: Sequence[str] | None = None,
        chunk_ids: Sequence[str] | None = None,
    ) -> int:
        kb_list = list(kb_ids) if kb_ids else None
        cid_list = list(chunk_ids) if chunk_ids else None
        dom_exact, dom_prefixes = _sql_domain_filters(domain_paths)
        terms = [t.strip().lower() for t in (lexical_terms or []) if len(t.strip()) >= 3]
        if kb_list is None and cid_list is None and dom_exact is None and not terms:
            return 0
        async with self._scoped_conn(tenant_id) as conn:
            rows = await conn.fetch(
                """
                SELECT c.kb_id, c.chunk_id, c.text, c.domain_tag, c.doc_id
                FROM unified_rag_chunks c
                INNER JOIN kb_ingestion_watermarks w
                  ON c.kb_id = w.kb_id AND c.chunk_id = w.chunk_id
                WHERE c.tenant_id = $1
                  AND ($2::text[] IS NULL OR c.kb_id = ANY($2::text[]))
                  AND ($3::text[] IS NULL OR c.chunk_id = ANY($3::text[]))
                  AND (
                        $4::text[] IS NULL
                        OR lower(c.domain_tag) = ANY($4::text[])
                        OR lower(c.domain_tag) LIKE ANY($5::text[])
                  )
                """,
                tenant_id,
                kb_list,
                cid_list,
                dom_exact,
                dom_prefixes,
            )
        if not rows:
            return 0
        if not terms:
            return await self.delete_watermarks_for_chunks(
                [(str(r["kb_id"]), str(r["chunk_id"])) for r in rows]
            )
        probes = [
            RetrievedChunkContext(
                chunk_id=str(r["chunk_id"]),
                kb_id=str(r["kb_id"]),
                domain_tag=str(r["domain_tag"]),
                doc_id=str(r["doc_id"]),
                text=str(r["text"] or ""),
                rrf_score=0.0,
            )
            for r in rows
        ]
        await self._resolve_reference_text(probes, tenant_id=tenant_id)
        matched_pairs = [
            (p.kb_id, p.chunk_id)
            for p in probes
            if any(term in (p.text or "").lower() for term in terms)
        ]
        return await self.delete_watermarks_for_chunks(matched_pairs)

    async def upsert_canonical_entity_embeddings(self, entities: Sequence[KGEntityNode]) -> None:
        if not entities:
            return
        missing_ent = [ent for ent in entities if not ent.embedding]
        if missing_ent:
            names = [f"{e.ontology_class} {e.canonical_name} {e.summary}" for e in missing_ent]
            e_vecs = await run_blocking(lambda: self.embedding_provider.embed_batch(names, dim=self.canonical_dim))
            for ent, ev in zip(missing_ent, e_vecs):
                ent.embedding = ev
        by_tenant: dict[str, list[tuple[Any, ...]]] = {}
        for ent in entities:
            vec_str = "[" + ",".join(f"{v:.6f}" for v in ent.embedding) + "]"
            by_tenant.setdefault(ent.tenant_id, []).append(
                (
                    ent.entity_id,
                    ent.tenant_id,
                    ent.canonical_name,
                    ent.ontology_class,
                    ent.upper_category.value,
                    json.dumps(ent.source_kb_ids),
                    vec_str,
                )
            )
        for t_id, rows in by_tenant.items():
            async with self._scoped_conn(t_id) as conn:
                await conn.executemany(
                    """
                    INSERT INTO canonical_entity_embeddings (
                        entity_id, tenant_id, canonical_name, ontology_class,
                        upper_category, source_kb_ids, embedding
                    ) VALUES ($1,$2,$3,$4,$5,$6::jsonb,$7::vector)
                    ON CONFLICT (tenant_id, entity_id) DO UPDATE SET
                        canonical_name = EXCLUDED.canonical_name,
                        ontology_class = EXCLUDED.ontology_class,
                        source_kb_ids = EXCLUDED.source_kb_ids,
                        embedding = EXCLUDED.embedding,
                        updated_at = NOW()
                    """,
                    rows,
                )

    async def _search_permitted_rows(
        self, kb: VectorKBRegistration, query_vector: str, caller_acls: set[str], top_k: int
    ) -> list[Any]:
        """Exact nearest rows of one source table among those the caller may read."""
        cm = kb.column_mapping
        did = f'src."{cm.doc_id_column}"::text' if cm.doc_id_column else "NULL::text"
        async with self._scoped_conn(kb.tenant_id) as conn:
            return list(
                await conn.fetch(
                    f"""
                    SELECT src."{cm.id_column}"::text AS cid, {did} AS did,
                           (src."{cm.embedding_column}" <=> $1::vector) AS dist,
                           p.acl_groups, p.doc_id, p.metadata->>'page_id' AS page_id,
                           p.metadata->>'title' AS title, p.metadata->>'url' AS url
                    FROM unified_rag_chunks p
                    JOIN "{kb.schema_name}"."{kb.table_name}" src
                      ON p.chunk_id = $2 || src."{cm.id_column}"::text
                    WHERE p.tenant_id = $3 AND p.kb_id = $4
                      AND (p.acl_groups ? 'public' OR p.acl_groups ?| $5::text[])
                    ORDER BY (src."{cm.embedding_column}" <=> $1::vector) + 0
                    LIMIT $6
                    """,
                    query_vector,
                    f"{kb.tenant_id}::{kb.kb_id}::",
                    kb.tenant_id,
                    kb.kb_id,
                    sorted(caller_acls),
                    top_k,
                )
            )

    async def _search_permitted_documents(
        self, kb: VectorKBRegistration, vector: Sequence[float], words: str, caller_acls: set[str], top_k: int, most: int = 10_000
    ) -> list[Any]:
        """The same for an OpenSearch index: its search is limited to the documents the caller may read."""
        prefix = f"{kb.tenant_id}::{kb.kb_id}::"
        async with self._scoped_conn(kb.tenant_id) as conn:
            rows = await conn.fetch(
                "SELECT chunk_id, acl_groups, doc_id, metadata->>'page_id' AS page_id, metadata->>'title' AS title, "
                "metadata->>'url' AS url FROM unified_rag_chunks WHERE tenant_id = $1 AND kb_id = $2 "
                "AND (acl_groups ? 'public' OR acl_groups ?| $3::text[]) LIMIT $4",
                kb.tenant_id, kb.kb_id, sorted(caller_acls), most,
            )
        may_read = {r["chunk_id"][len(prefix) :]: r for r in rows}
        if not may_read:
            return []
        hits = await self.opensearch.nearest(kb, vector, words, top_k, only_ids=list(may_read))
        return [{**dict(may_read[h["cid"]]), **h} for h in hits if h["cid"] in may_read]

    # ---- BM25 -------------------------------------------------------------------------

    _LEX_SAMPLE = 50_000
    _LEX_MAX_AGE_SEC = 3600.0

    async def refresh_search_stats(self, tenant_id: str) -> None:
        """
        Estimates how many chunks of the tenant hold each word, from up to 50,000 chunks. Words are
        counted over all chunks, also those a caller may not see. That shifts scores a little and shows
        no text.
        """
        async with self._scoped_conn(tenant_id) as conn:
            if not await conn.fetchval("SELECT pg_try_advisory_xact_lock(hashtext('kg_search_stats:' || $1))", tenant_id):
                return  # another process does it now
            await conn.execute("SET LOCAL statement_timeout = 0")
            total = int(await conn.fetchval("SELECT count(*) FROM unified_rag_chunks WHERE tenant_id = $1", tenant_id) or 0)
            whole = int(await conn.fetchval("SELECT greatest(reltuples, 0)::bigint FROM pg_class WHERE oid = 'unified_rag_chunks'::regclass") or 0)
            pct = 100.0 if total <= self._LEX_SAMPLE else max(0.01, 100.0 * self._LEX_SAMPLE / total)
            sample = f"TABLESAMPLE SYSTEM ({pct:.4f}) REPEATABLE (7)" if pct < 100 and whole > self._LEX_SAMPLE else ""
            owner = tenant_id.replace("'", "''")  # ts_stat takes a statement as text, not parameters
            text_sql = f"SELECT tsv FROM unified_rag_chunks {sample} WHERE tenant_id = '{owner}'"
            head = await conn.fetchrow(f"SELECT count(*) AS n, avg(length(tsv))::float8 AS avg_len FROM ({text_sql}) s")
            seen, avg_len = int(head["n"]), float(head["avg_len"] or 1.0)
            scale = total / seen if seen else 1.0
            await conn.execute("DELETE FROM kg_lexeme_stats WHERE tenant_id = $1", tenant_id)
            await conn.execute(
                "INSERT INTO kg_lexeme_stats (tenant_id, lexeme, df) "
                "SELECT $1, word, ndoc * $2::float8 FROM ts_stat($3) WHERE ndoc > 1 AND length(word) <= 200",
                tenant_id, scale, text_sql,
            )
            await conn.execute(
                "INSERT INTO kg_search_stats (tenant_id, chunks, avg_len, rare_df, updated_at) VALUES ($1, $2, $3, $4, NOW()) "
                "ON CONFLICT (tenant_id) DO UPDATE SET chunks = EXCLUDED.chunks, avg_len = EXCLUDED.avg_len, "
                "rare_df = EXCLUDED.rare_df, updated_at = NOW()",
                tenant_id, total, max(1.0, avg_len), scale,
            )

    async def _lexical_plan(self, tenant_id: str, query_text: str, include_shared: bool = False) -> _LexicalPlan:
        """The words of the question with their weights, and which of them to look up."""
        tids = _read_tenant_ids(tenant_id, include_shared)
        for last_try in (False, True):
            # Only numbers of these tenants are read. A tenant's own scope would hide those of the shared one.
            async with self._scoped_conn("*") as conn:
                known = {
                    r["tenant_id"]
                    for r in await conn.fetch("SELECT tenant_id FROM kg_search_stats WHERE tenant_id = ANY($1::text[])", tids)
                }
                meta = await conn.fetchrow(
                    "SELECT sum(chunks)::float8 AS chunks, max(rare_df) AS rare_df, "
                    "(sum(chunks * avg_len) / greatest(sum(chunks), 1))::float8 AS avg_len, "
                    "extract(epoch FROM NOW() - min(updated_at))::float8 AS age "
                    "FROM kg_search_stats WHERE tenant_id = ANY($1::text[]) HAVING count(*) > 0", tids,
                )
                rows = await conn.fetch(
                    "SELECT t.lexeme, sum(s.df)::float8 AS df FROM unnest(to_tsvector('english', $2)) AS t "
                    "LEFT JOIN kg_lexeme_stats s ON s.tenant_id = ANY($1::text[]) AND s.lexeme = t.lexeme GROUP BY t.lexeme",
                    tids, query_text[:4000],
                )
            if last_try or not (missing := set(tids) - known):
                break
            for tid in sorted(missing):
                await self.refresh_search_stats(tid)
        if meta is not None and meta["age"] > self._LEX_MAX_AGE_SEC and tenant_id not in self._lex_refreshing:
            self._lex_refreshing.add(tenant_id)
            task = asyncio.create_task(self._refresh_stats_quietly(tenant_id, tids))
            self._lex_tasks.add(task)
            task.add_done_callback(self._lex_tasks.discard)
        n = max(1.0, float(meta["chunks"]) if meta is not None else 1.0)
        rare = float(meta["rare_df"]) if meta is not None else 1.0
        return _plan_lexemes(
            [(r["lexeme"], float(r["df"]) if r["df"] is not None else rare) for r in rows], n,
            max(1.0, float(meta["avg_len"])) if meta is not None else 100.0, _max_candidates(n),
        )

    async def _refresh_stats_quietly(self, tenant_id: str, read_too: Sequence[str]) -> None:
        try:
            for tid in read_too:
                await self.refresh_search_stats(tid)
        except Exception as exc:  # the old numbers are good enough until the next try
            logger.warning("Word statistics of tenant %s could not be refreshed: %s", tenant_id, exc)
        finally:
            self._lex_refreshing.discard(tenant_id)

    async def _kbs_for_questions(self, tenant_id: str | None, include_shared: bool) -> list[VectorKBRegistration]:
        """The registry, read again after five seconds. One question needs it several times, with hundreds of KBs in it."""
        at, kbs = self._kbs_seen.get((tenant_id, include_shared), (0.0, []))
        if not at or time.monotonic() - at > 5.0:
            kbs = await self.list_registered_kbs(tenant_id=tenant_id, include_shared=include_shared)
            self._kbs_seen[(tenant_id, include_shared)] = (time.monotonic(), kbs)
        return list(kbs)

    async def _has_few_vectors(self, conn: Any, tids: list[str], few: int = 5000) -> bool:
        key = tuple(tids)
        at, known = self._few_vectors.get(key, (0.0, False))
        if time.monotonic() - at > 60.0 or not at:
            n = await conn.fetchval(
                "SELECT count(*) FROM (SELECT 1 FROM unified_rag_chunks WHERE tenant_id = ANY($1::text[]) "
                f"AND canonical_embedding IS NOT NULL LIMIT {few + 1}) x", tids,
            )
            known = n <= few
            self._few_vectors[key] = (time.monotonic(), known)
        return known

    async def hybrid_search_chunks(
        self,
        tenant_id: str,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 6,
        kb_filter: list[str] | None = None,
        domain_filter: list[str] | None = None,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[RetrievedChunkContext]:
        vec_str = "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]"
        tids = _read_tenant_ids(tenant_id, include_shared)
        dom_exact, dom_prefixes = _sql_domain_filters(domain_filter)
        weight_vector, weight_words = _rank_weights()
        pool_k = max(top_k * 4, 40)
        acl_list = list(caller_acl_groups) if caller_acl_groups is not None else None
        async with self._scoped_conn(tenant_id) as conn:
            indexed = await self._has_bm25_index(conn)
        if indexed:
            words, scoring = " ".join(query_text.replace("\x00", " ").split())[:4000], ()
        else:
            lex = await self._lexical_plan(tenant_id, query_text, include_shared)
            words, scoring = lex.candidates, ([q for q, _ in lex.terms], [idf for _, idf in lex.terms], lex.avg_len)
        sql = """
                WITH @extra@dense AS (
                    SELECT chunk_id, kb_id, domain_tag, doc_id, text, acl_groups, metadata,
                           ROW_NUMBER() OVER (ORDER BY canonical_embedding <=> $2::vector) AS dense_rank
                    FROM unified_rag_chunks
                    WHERE tenant_id = ANY($1::text[])
                      AND ($5::text[] IS NULL OR kb_id = ANY($5::text[]))
                      AND (
                            $6::text[] IS NULL
                            OR lower(domain_tag) = ANY($6::text[])
                            OR lower(domain_tag) LIKE ANY($9::text[])
                      )
                      AND ($8::text[] IS NULL OR acl_groups ? 'public' OR acl_groups ?| $8::text[])
                      AND canonical_embedding IS NOT NULL
                    ORDER BY canonical_embedding <=> $2::vector
                    LIMIT $4
                ),
@best@                lexical AS (
                    SELECT c.chunk_id, c.kb_id, c.domain_tag, c.doc_id, c.text, c.acl_groups, c.metadata,
                           ROW_NUMBER() OVER (ORDER BY best.score DESC, c.chunk_id) AS lex_rank
                    FROM best JOIN unified_rag_chunks c USING (chunk_id)
                ),
                fused AS (
                    SELECT COALESCE(d.chunk_id, l.chunk_id) AS chunk_id,
                           COALESCE(d.kb_id, l.kb_id) AS kb_id,
                           COALESCE(d.domain_tag, l.domain_tag) AS domain_tag,
                           COALESCE(d.doc_id, l.doc_id) AS doc_id,
                           COALESCE(d.text, l.text) AS text,
                           COALESCE(d.acl_groups, l.acl_groups) AS acl_groups,
                           COALESCE(d.metadata, l.metadata) AS metadata,
                           COALESCE(@wv@ / (60.0 + d.dense_rank), 0.0)
                             + COALESCE(@wk@ / (60.0 + l.lex_rank), 0.0) AS rrf_score,
                           (d.dense_rank IS NOT NULL) AS hit_dense,
                           (l.lex_rank IS NOT NULL) AS hit_lex
                    FROM dense d
                    FULL OUTER JOIN lexical l ON d.chunk_id = l.chunk_id
                )
                SELECT *, (SELECT count(*) FROM dense) AS n_dense FROM fused
                ORDER BY rrf_score DESC
                LIMIT $7
                """
        sql = (
            sql.replace("@extra@", "" if indexed else _KEYWORD_TERMS)
            .replace("@best@", _KEYWORDS_FROM_INDEX if indexed else _KEYWORDS_WORKED_OUT)
            .replace("@wv@", f"{weight_vector:.6f}")
            .replace("@wk@", f"{weight_words:.6f}")
        )
        args = (tids, vec_str, words, pool_k, kb_filter, dom_exact, pool_k, acl_list, dom_prefixes, *scoring)
        async with self._scoped_conn(tenant_id) as conn:
            # `+ 0` keeps the vector index out. Reading in full is cheap where a tenant has few passages of its own,
            # or where only a small part of the table passes the filters and the index gave up too early
            exact = sql.replace("canonical_embedding <=> $2::vector", "(canonical_embedding <=> $2::vector) + 0")
            if await self._has_few_vectors(conn, tids):
                rows = await conn.fetch(exact, *args)
            else:
                await self._widen_vector_scan(conn, pool_k)
                if kb_filter is None and domain_filter is None:
                    await self._take_vector_index(conn, tids, pool_k)
                rows = await conn.fetch(sql, *args)
                if not rows or rows[0]["n_dense"] < pool_k:
                    rows = await conn.fetch(exact, *args)
            caller_acls = {g.lower() for g in caller_acl_groups} if caller_acl_groups is not None else None
            results: list[RetrievedChunkContext] = []
            for r in rows:
                raw_acls = self._parse_json_safe(r["acl_groups"]) if r["acl_groups"] else None
                meta = self._parse_json_safe(r["metadata"]) if r["metadata"] else {}
                chk_acls = (
                    raw_acls
                    if isinstance(raw_acls, list) and raw_acls
                    else (meta.get("acl_groups", ["public"]) if isinstance(meta, dict) else ["public"])
                )
                if caller_acls is not None:
                    chk_set = {str(g).lower() for g in chk_acls}
                    if "public" not in chk_set and not caller_acls.intersection(chk_set):
                        continue
                chans = []
                if r["hit_dense"]:
                    chans.append("pgvector_hnsw_dense")
                if r["hit_lex"]:
                    chans.append("pg_tsvector_bm25")
                results.append(
                    RetrievedChunkContext(
                        chunk_id=r["chunk_id"],
                        kb_id=r["kb_id"],
                        domain_tag=r["domain_tag"],
                        doc_id=r["doc_id"],
                        text=r["text"],
                        rrf_score=round(float(r["rrf_score"]), 5),
                        retrieval_channels=chans,
                        acl_groups=[str(g) for g in chk_acls],
                        metadata=_citation_fields(meta),
                    )
                )

        # Native-dimension vector fan-out over allowlisted legacy pgvector tables + RRF fusion
        # (Executed AFTER releasing the primary `_scoped_conn` above to prevent asyncpg pool exhaustion!)
        spread = False
        if self.allowed_legacy_tables or self.opensearch.aliases:
            try:
                kbs = await self._kbs_for_questions(tenant_id, include_shared)
            except Exception:
                kbs = []
            legacy_kbs = [
                kb
                for kb in kbs
                if kb.source_type in OUTSIDE_SOURCES
                and (kb_filter is None or kb.kb_id in kb_filter)
                and (domain_filter is None or domain_matches_filter(kb.domain_tag, domain_filter))
            ]
            if legacy_kbs and kb_filter is None and self.kb_router is not None:
                legacy_kbs = await self.kb_router(tenant_id, query_text, legacy_kbs, caller_acl_groups)
            if legacy_kbs:
                fused_map: dict[str, RetrievedChunkContext] = {r.chunk_id: r for r in results}
                model_groups = {(kb.embedding_model_id, kb.embedding_dim) for kb in legacy_kbs}
                group_vecs = await run_blocking(
                    self.model_router.embed_query_per_model_group, query_text, model_groups
                )
                group_vec_lits = {
                    k: "[" + ",".join(f"{v:.6f}" for v in vec) + "]"
                    for k, vec in group_vecs.items()
                }
                sem = asyncio.Semaphore(self.fanout_concurrency)
                # Source tables do not hold the fabric's permissions, so hits are filtered after this
                # read. Fetch more for a restricted caller, or hidden rows would crowd out visible ones.
                per_kb = max(top_k, self.source_keyword_pool)
                fetch_k = per_kb if caller_acl_groups is None else max(per_kb, top_k * 10)
                # Most tables hide few rows from a caller: twice what is needed first, all of it only where that was not enough
                first_k = min(fetch_k, 2 * per_kb)

                def _legacy_select(kb: VectorKBRegistration, k: int) -> str:
                    cm = kb.column_mapping
                    validate_legacy_table_access(
                        schema_name=kb.schema_name,
                        table_name=kb.table_name,
                        column_names=[
                            cm.id_column,
                            *([cm.doc_id_column] if cm.doc_id_column else []),
                            cm.embedding_column,
                        ],
                        allowed_patterns=self.allowed_legacy_tables,
                        enforce_allowlist=True,
                    )
                    # ids and distances only: text is read later, for the final results
                    # LlamaIndex tables have no document column; the synced pointer row knows it
                    did = f'"{cm.doc_id_column}"::text' if cm.doc_id_column else "NULL::text"
                    return (
                        f'(SELECT {k} AS k, "{cm.id_column}"::text AS cid, {did} AS did, '
                        f'"{cm.embedding_column}" <=> $1::vector AS dist '
                        f'FROM "{kb.schema_name}"."{kb.table_name}" '
                        # hits are merged by distance, so top_k per KB is sufficient
                        f'ORDER BY "{cm.embedding_column}" <=> $1::vector LIMIT $2)'
                    )

                async def _query_legacy_batch(batch: list[VectorKBRegistration], k_rows: int) -> list[Any]:
                    """
                    One statement for a few KBs that share a database and an embedding model: a
                    transaction per KB cost five round trips each, which capped an API process at
                    ~15 searches/s. If the statement fails (a dropped table), each KB is retried on
                    its own so one broken KB cannot hide the others.
                    """
                    n_vec_str = group_vec_lits[(batch[0].embedding_model_id, batch[0].embedding_dim)]
                    alias = batch[0].postgres_dsn_alias or "primary"
                    async with sem:
                        if time.monotonic() < self._source_again_at.get(alias, 0.0):
                            self.source_search_failures_total += len(batch)
                            return [ConnectionError(alias)] * len(batch)
                        try:
                            selects = [_legacy_select(kb, k) for k, kb in enumerate(batch)]
                            async with self._scoped_alias_conn(batch[0].postgres_dsn_alias, batch[0].tenant_id) as lconn:
                                await lconn.execute(f"SET LOCAL hnsw.ef_search = {min(1000, max(40, k_rows))}")
                                rows = await lconn.fetch(" UNION ALL ".join(selects), n_vec_str, k_rows)
                            return [(kb, [r for r in rows if r["k"] == k]) for k, kb in enumerate(batch)]
                        except Exception as exc:
                            if store_is_gone(exc):
                                # The database does not answer: asking it once per KB would only take time
                                self._source_again_at[alias] = time.monotonic() + 10.0
                                self.source_search_failures_total += len(batch)
                                logger.warning("The source database '%s' cannot be reached: %s", alias, exc)
                                return [exc] * len(batch)
                            if len(batch) == 1:
                                # Results still come from the other KBs, so say that this one is missing
                                self.source_search_failures_total += 1
                                if table_is_unusable(exc):
                                    # In a batch it would make the healthy tables run twice, for every question
                                    self._kb_again_at[batch[0].kb_id] = time.monotonic() + 60.0
                                logger.warning(
                                    "Search of source table for KB '%s' failed: %s", batch[0].kb_id, exc
                                )
                                return [exc]
                    retried = await asyncio.gather(*[_query_legacy_batch([kb], k_rows) for kb in batch])
                    return [o for outs in retried for o in outs]

                async def _query_index(kb: VectorKBRegistration, k_rows: int) -> list[Any]:
                    alias = f"opensearch:{kb.postgres_dsn_alias}"
                    async with sem:
                        if time.monotonic() >= self._source_again_at.get(alias, 0.0):
                            try:
                                vec = group_vecs[(kb.embedding_model_id, kb.embedding_dim)]
                                return [(kb, await self.opensearch.nearest(kb, vec, query_text, k_rows))]
                            except Exception as exc:
                                if store_is_gone(exc):
                                    self._source_again_at[alias] = time.monotonic() + 10.0
                                self.source_search_failures_total += 1
                                logger.warning("Search of the OpenSearch index for KB '%s' failed: %s", kb.kb_id, exc)
                                return [exc]
                        self.source_search_failures_total += 1
                        return [ConnectionError(alias)]

                async def _search_tables(sources: list[VectorKBRegistration], k_rows: int) -> list[Any]:
                    by_source: dict[tuple[str, str, str, int], list[VectorKBRegistration]] = {}
                    now = time.monotonic()
                    usable = [kb for kb in sources if now >= self._kb_again_at.get(kb.kb_id, 0.0)]
                    self.source_search_failures_total += len(sources) - len(usable)
                    sources = usable
                    indexes = [kb for kb in sources if kb.source_type == KBSourceType.EXISTING_OPENSEARCH_KB]
                    for kb in sources:
                        if kb.source_type == KBSourceType.EXISTING_OPENSEARCH_KB:
                            continue
                        by_source.setdefault(
                            (kb.postgres_dsn_alias or "primary", kb.tenant_id, kb.embedding_model_id, kb.embedding_dim), []
                        ).append(kb)
                    per_stmt = 4  # measured: latency as low as one KB per statement, twice the throughput
                    return [
                        o
                        for outs in await asyncio.gather(
                            *[
                                _query_legacy_batch(group[i : i + per_stmt], k_rows)
                                for group in by_source.values()
                                for i in range(0, len(group), per_stmt)
                            ],
                            *[_query_index(kb, k_rows) for kb in indexes],
                        )
                        for o in outs
                    ]

                pointers: dict[str, Any] = {}
                pointer_acls: dict[str, Any] = {}

                async def _read_rights(outcomes: list[Any]) -> None:
                    wanted = [
                        cid
                        for o in outcomes
                        if not isinstance(o, BaseException)
                        for lr in o[1]
                        if (cid := f"{o[0].tenant_id}::{o[0].kb_id}::{lr['cid']}") not in pointers
                    ]
                    if not wanted:
                        return
                    async with self._scoped_conn(tenant_id) as pconn:
                        found = await pconn.fetch(
                            "SELECT chunk_id, acl_groups, doc_id, metadata->>'page_id' AS page_id, "
                            "metadata->>'title' AS title, metadata->>'url' AS url FROM unified_rag_chunks "
                            "WHERE tenant_id = ANY($1::text[]) AND chunk_id = ANY($2::text[])",
                            tids,
                            wanted,
                        )
                    parsed: dict[str, tuple[list[str], bool]] = {}  # thousands of rows share a few lists of readers
                    for ptr in found:
                        cid, raw = ptr["chunk_id"], ptr["acl_groups"]
                        pointers[cid] = ptr
                        if (known := parsed.get(raw)) is None:
                            groups = self._parse_json_safe(raw) or ["public"]
                            held = {str(g).lower() for g in groups}
                            known = parsed[raw] = (groups, caller_acls is None or "public" in held or bool(caller_acls & held))
                        groups, may_read = known
                        if may_read:
                            pointer_acls[cid] = groups

                leg_outcomes = await _search_tables(legacy_kbs, first_k)
                await _read_rights(leg_outcomes)
                short = [
                    o[0]
                    for o in leg_outcomes
                    if first_k < fetch_k and not isinstance(o, BaseException) and len(o[1]) >= first_k
                    and sum(f"{o[0].tenant_id}::{o[0].kb_id}::{lr['cid']}" in pointer_acls for lr in o[1]) < per_kb
                ]
                if short:
                    again = await _search_tables(short, fetch_k)
                    await _read_rights(again)
                    ids = {kb.kb_id for kb in short}
                    leg_outcomes = [o for o in leg_outcomes if isinstance(o, BaseException) or o[0].kb_id not in ids] + again
                if caller_acls is not None:
                    # So many near hits were hidden that visible ones may have been cut off:
                    # search those KBs again exactly, among permitted rows only
                    for pos, o in enumerate(leg_outcomes):
                        if isinstance(o, BaseException) or len(o[1]) < fetch_k:
                            continue
                        kb = o[0]
                        prefix = f"{kb.tenant_id}::{kb.kb_id}::"
                        if sum(f"{prefix}{lr['cid']}" in pointer_acls for lr in o[1]) >= top_k:
                            continue
                        if kb.source_type == KBSourceType.EXISTING_OPENSEARCH_KB:
                            extra = await self._search_permitted_documents(
                                kb, group_vecs[(kb.embedding_model_id, kb.embedding_dim)], query_text, caller_acls, top_k
                            )
                        elif (kb.postgres_dsn_alias or "primary") in self.dsn_aliases:
                            continue  # pointers and source are in different databases
                        else:
                            extra = await self._search_permitted_rows(
                                kb, group_vec_lits[(kb.embedding_model_id, kb.embedding_dim)], caller_acls, top_k
                            )
                        leg_outcomes[pos] = (kb, extra)
                        for ptr in extra:
                            cid = f"{prefix}{ptr['cid']}"
                            pointers[cid] = ptr
                            pointer_acls[cid] = self._parse_json_safe(ptr["acl_groups"]) or ["public"]
                # Rank only what this caller may see: ranks must not reveal that hidden rows exist
                leg_outcomes = [
                    o
                    if isinstance(o, BaseException)
                    else (
                        o[0],
                        [lr for lr in o[1] if f"{o[0].tenant_id}::{o[0].kb_id}::{lr['cid']}" in pointer_acls][
                            :per_kb
                        ],
                    )
                    for o in leg_outcomes
                ]
                # KBs sharing an embedding model have comparable distances: rank their hits together.
                # Ranking each KB separately would give every KB's best hit the same score, so a
                # 10-KB estate returned one passage per KB instead of the 10 closest passages.
                by_model: dict[tuple[str, int], list[tuple[float, str]]] = {}
                for outcome in leg_outcomes:
                    if isinstance(outcome, BaseException):
                        continue
                    for lr in outcome[1]:
                        by_model.setdefault(
                            (outcome[0].embedding_model_id, outcome[0].embedding_dim), []
                        ).append((float(lr["dist"]), f"{outcome[0].tenant_id}::{outcome[0].kb_id}::{lr['cid']}"))
                model_rank = rank_hits_across_models(by_model)
                common_text: dict[str, str] = {}
                word_rank: dict[str, int] = {}
                if self.source_keyword_pool:
                    pool = [
                        RetrievedChunkContext(chunk_id=f"{o[0].tenant_id}::{o[0].kb_id}::{lr['cid']}", kb_id=o[0].kb_id, domain_tag="", doc_id="", text="", rrf_score=0.0)
                        for o in leg_outcomes
                        if not isinstance(o, BaseException)
                        for lr in o[1]
                    ]
                    await self._resolve_reference_text(pool, tenant_id=tenant_id, kbs=kbs)
                    pool = [c for c in pool if c.text]
                    known = await self.word_counts(tenant_id, query_text, caller_acl_groups) if self.word_counts else None
                    scores = await run_blocking(keyword_scores, query_text, [c.text for c in pool], known)
                    best = sorted((-s, c.chunk_id) for s, c in zip(scores, pool) if s > 0)
                    word_rank = {cid: pos for pos, (_, cid) in enumerate(best, start=1)}
                    common_text = {c.chunk_id: c.text for c in pool}
                if len(by_model) > 1:
                    # Distances from different embedding models are not comparable, and ranking each
                    # model separately gives a model holding 10% of the data half of every result
                    # list. The best few hits of each model are re-scored against the query in one
                    # space (the fabric's own embedding model) and ranked together.
                    kb_of = {
                        f"{o[0].tenant_id}::{o[0].kb_id}::{lr['cid']}": o[0]
                        for o in leg_outcomes
                        if not isinstance(o, BaseException)
                        for lr in o[1]
                    }
                    own_models = {
                        m for m, vec in group_vecs.items()
                        if len(vec) == len(query_embedding) and cosine_similarity(query_embedding, vec) > 0.9999
                    }
                    known_scores, missing = scores_in_common_space(
                        by_model, own_models, top_k, min(top_k, self.rescore_per_model)
                    )
                    shortlist = [
                        RetrievedChunkContext(
                            chunk_id=cid, kb_id=kb_of[cid].kb_id, domain_tag=kb_of[cid].domain_tag,
                            doc_id="", text="", rrf_score=0.0,
                        )
                        for cid in missing
                        if cid in pointer_acls
                    ]
                    await self._resolve_reference_text(shortlist, tenant_id=tenant_id, kbs=kbs)
                    shortlist = [c for c in shortlist if c.text]
                    if shortlist:
                        vecs = await run_blocking(
                            self._passage_vectors, [c.text for c in shortlist], len(query_embedding)
                        )
                        common_text.update({c.chunk_id: c.text for c in shortlist})
                        known_scores.update(
                            {c.chunk_id: cosine_similarity(query_embedding, v) for c, v in zip(shortlist, vecs)}
                        )
                        model_rank = rank_hits_across_models(by_model, known_scores)
                for outcome in leg_outcomes:
                    if isinstance(outcome, BaseException):
                        continue
                    kb, lrows = outcome
                    chan_name = f"pgvector_native_{kb.embedding_model_id}({kb.embedding_dim}d)"
                    for lr in lrows:
                        cid = f"{kb.tenant_id}::{kb.kb_id}::{lr['cid']}"
                        # Only rows the fabric has synced are served, under the fabric's own ACLs
                        # (so POST /v1/acls/sync also governs source-table hits).
                        l_acls = pointer_acls[cid]
                        boost = 1.0 / (60.0 + model_rank[cid])
                        if word_rank:
                            boost *= weight_vector
                            if cid in word_rank:
                                boost += weight_words / (60.0 + word_rank[cid])
                        if cid in fused_map:
                            fused_map[cid].rrf_score = round(fused_map[cid].rrf_score + boost, 5)
                            if chan_name not in fused_map[cid].retrieval_channels:
                                fused_map[cid].retrieval_channels.append(chan_name)
                        else:
                            fused_map[cid] = RetrievedChunkContext(
                                chunk_id=cid,
                                kb_id=kb.kb_id,
                                domain_tag=kb.domain_tag,
                                doc_id=str(lr["did"] or pointers[cid]["doc_id"]),
                                text=common_text.get(cid, ""),
                                metadata={
                                    k: pointers[cid][k] for k in ("page_id", "title", "url") if pointers[cid][k]
                                },
                                rrf_score=round(boost, 5),
                                retrieval_channels=[chan_name],
                                acl_groups=[str(g) for g in l_acls],
                            )
                results = _spread_documents(list(fused_map.values()), top_k)
                spread = True
                # Text is read only for what is returned: with hundreds of KBs the
                # candidates outnumber the results by two orders of magnitude.
                await self._resolve_reference_text(results, tenant_id=tenant_id, kbs=kbs)

        return results if spread else _spread_documents(results, top_k)

    def _passage_vectors(self, texts: list[str], dim: int) -> list[Any]:
        """Vectors of passages from tables of other embedding models; popular passages are embedded once."""
        keys = [(dim, hashlib.sha256(t.encode("utf-8", "replace")).digest()) for t in texts]
        have = {k: self._passage_vector_cache[k] for k in keys if k in self._passage_vector_cache}
        new = {k: t for k, t in zip(keys, texts) if k not in have}
        if new:
            for k, vec in zip(new, self.embedding_provider.embed_batch(list(new.values()), dim)):
                have[k] = array("f", vec)
            if len(self._passage_vector_cache) + len(new) > 20_000:
                self._passage_vector_cache.clear()
            self._passage_vector_cache.update({k: have[k] for k in new})
        return [have[k] for k in keys]

    async def search_similar_entities(
        self,
        tenant_id: str,
        query_embedding: list[float],
        top_k: int = 5,
        include_shared: bool = True,
    ) -> list[tuple[KGEntityNode, float]]:
        from ..models import UpperOntologyCategory

        vec_str = "[" + ",".join(f"{v:.6f}" for v in query_embedding) + "]"
        tids = _read_tenant_ids(tenant_id, include_shared)
        async with self._scoped_conn(tenant_id) as conn:
            await self._widen_vector_scan(conn, top_k)
            rows = await conn.fetch(
                """
                SELECT entity_id, tenant_id, canonical_name, ontology_class,
                       upper_category, source_kb_ids,
                       (1.0 - (embedding <=> $2::vector)) AS cosine_sim
                FROM canonical_entity_embeddings
                WHERE tenant_id = ANY($1::text[])
                ORDER BY embedding <=> $2::vector
                LIMIT $3
                """,
                tids,
                vec_str,
                top_k,
            )
            out: list[tuple[KGEntityNode, float]] = []
            for r in rows:
                node = KGEntityNode(
                    entity_id=r["entity_id"],
                    tenant_id=r["tenant_id"],
                    canonical_name=r["canonical_name"],
                    ontology_class=r["ontology_class"],
                    upper_category=UpperOntologyCategory(r["upper_category"]),
                    source_kb_ids=self._parse_json_safe(r["source_kb_ids"]),
                )
                out.append((node, float(r["cosine_sim"])))
            return out
