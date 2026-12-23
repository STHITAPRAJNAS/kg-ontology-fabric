-- Schema shipped with 0.2.0 (canonical_dim=64). Used only to test upgrades.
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
    owner_team TEXT NOT NULL,
    security_classification TEXT NOT NULL,
    registered_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS kb_ingestion_watermarks (
    kb_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    tbox_version TEXT NOT NULL,
    last_indexed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (kb_id, chunk_id)
);

CREATE TABLE IF NOT EXISTS unified_rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    domain_tag TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    text TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    canonical_embedding vector(64) NOT NULL,
    section_path TEXT NOT NULL DEFAULT '',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_unified_chunks_hnsw
    ON unified_rag_chunks USING hnsw (canonical_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_unified_chunks_tsv
    ON unified_rag_chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_unified_chunks_tenant_kb
    ON unified_rag_chunks (tenant_id, kb_id, domain_tag);

CREATE TABLE IF NOT EXISTS canonical_entity_embeddings (
    entity_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    ontology_class TEXT NOT NULL,
    upper_category TEXT NOT NULL,
    source_kb_ids JSONB NOT NULL,
    embedding vector(64) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_canonical_entities_hnsw
    ON canonical_entity_embeddings USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS enterprise_tbox_registry (
    tenant_id TEXT PRIMARY KEY,
    tbox_version TEXT NOT NULL,
    tbox_json JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

ALTER TABLE unified_rag_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE canonical_entity_embeddings ENABLE ROW LEVEL SECURITY;
