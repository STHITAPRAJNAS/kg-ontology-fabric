# Changelog

All notable changes to `enterprise-kg-ontology-fabric` are documented in this file.

## [0.3.0] - 2026-11-23
### Added — Chunk Cluster Layer: a graph over existing KBs without per-chunk LLM calls (2026-12-02)
- `POST /v1/clusters/rebuild` groups similar chunks of each KB using the vectors the KB already holds (spherical k-means, CPU, two streaming passes) and stores `(:ChunkCluster)` nodes in the graph: centroid, id of the most central chunk, ids of member chunks, label, summary, `[:NEAR]` links to similar clusters and `[:MENTIONS]` links to extracted entities. No chunk text or chunk vectors are copied. Chunks with different ACLs never share a cluster.
- `POST /v1/search/clusters` returns the clusters closest to a query, with chunk references and optionally the text of each cluster's most central chunks (read from the source KB under the caller's ACLs).
- No LLM is needed. `summarize_with_llm=true` adds one call per cluster, never one per chunk.
- Measured on live Postgres + Neo4j with real MS MARCO passages: 1,000,000 chunks -> 20,000 clusters in 269 s on CPU with zero LLM calls (3,716 chunks/s; per-chunk Haiku extraction runs at 4 chunks/s). On 1,000 passages, 40 LLM summaries cost $0.006 against $0.22 for per-chunk extraction, and 75% of chunk pairs that share a Haiku-extracted entity fall in the same cluster (2% for random pairs).
- Limits: rebuild is a full pass per KB (no incremental assignment yet) and runs inline in the request; cluster routing alone found the labelled passage in the top 10 clusters for 71% of queries at 1M chunks, so it complements vector search and does not replace it; Neptune is not supported.

### Added — Anthropic (Claude) LLM Provider (2026-12-02)
- `KG_FABRIC_LLM_PROVIDER=anthropic` (default model `claude-haiku-5-5`, extra `[llm]`) for LLM ontology induction, triple extraction and answer synthesis, using the official SDK with schema-constrained output. Keys that are not scoped to one workspace also need `ANTHROPIC_WORKSPACE_ID`. `auto` never selects Anthropic from a key that merely happens to be set.
- Token usage is tracked on the extractor (`llm_usage`).
- Live result on 1,000 real MS MARCO passages (reference mode): 14 classes, 11 relations, 719 entities and 561 facts where the rule packs found none; 239 s at concurrency 8; $0.22 per 1,000 chunks.

### Changed — Scale Fixes from the 1M-Passage Test (2026-12-02)
- **Background graph hydration is batched and resumable.** `POST /v1/jobs/build` now processes `KG_FABRIC_BUILD_BATCH_CHUNKS` (default 2000) chunks per batch, saving watermarks and progress (`chunks_done`, `batches_done`) after each one, and refreshes communities once at the end. A crash or restart loses at most one batch; the next job resumes.
- **A build with nothing to do is cheap again.** When induction had found no classes, every build re-ran it. Induction now runs once. No-change build at 100,000 chunks: 96 s -> 0.4 s.
- **Ontology induction no longer reads every chunk.** Representatives are chosen from a bounded, stable pool of 2,000 chunks per KB, and source text is fetched only for that pool. Induction at 100,000 chunks: 107 s -> 4 s.
- **Search is faster and closer to the raw vectors.** Only returned results are PII-scrubbed (200 texts were scrubbed to return 10), fewer candidates are fetched per KB, and the default reranker's word-overlap bonus is now a tie-breaker instead of a re-sort. On 1,000,000 MS MARCO passages: 107 ms -> 50 ms median, MRR@10 0.30 -> 0.32 (direct query on the same vectors: 0.35).
- Cold build at 100,000 chunks: 919 s -> 500 s (200 chunks/s, rule-based extraction).
- Regression note: on the synthetic 10k harness the vector-only baseline mode dropped from 0.40 to 0.38 recall; the GraphRAG modes are unchanged (0.66 / 0.77).

### Fixed — Cross-KB Result Merging (found by the 1M-passage scale test, 2026-12-02)
- Hits from existing KBs that share an embedding model are now ranked together by actual vector distance. Each KB used to be ranked separately, so every KB's best hit got the same score and a 10-KB estate returned roughly one passage per KB. On 1,000,000 real MS MARCO passages across 10 KBs: MRR@10 0.20 -> 0.30, recall@10 0.41 -> 0.66 (a direct query on the same vectors gives MRR@10 0.35).

### Changed — Reference-Only Storage for Existing KBs & Expert Ontology Input (2026-12-02)
- **Existing pgvector KBs are no longer copied.** The fabric keeps one pointer row per chunk (id, content hash, ACL) plus the graph triplets that reference it. Text and native vectors stay in the source table: text is read by primary key for extraction and results (PII-scrubbed on every read), and search runs on the KB's own vectors. Edges from these KBs carry chunk references, not text snippets. `KG_FABRIC_EXISTING_KB_STORAGE=copy` restores the old behaviour; KBs copied earlier are stripped on their next sync.
- Source-table hits are now governed by the fabric's own ACLs (so `POST /v1/acls/sync` applies to them) and row-level `acl_groups` in source metadata are honoured at sync. Before, native-vector hits returned unscrubbed text and ignored synced grants.
- **`POST /v1/ontology/seed`** (admin): experts add approved classes and relations with synonyms, recorded in the audit trail.
- **Re-running induction no longer discards the ontology.** It used to replace the whole TBox, wiping expert approve / reject / merge decisions, the audit trail and schema-induced classes. It now only adds, and re-applies every recorded expert decision.
- Trade-offs in reference mode: no keyword (BM25) search over existing KBs, one source read per returned chunk, and rows deleted at the source are not yet detected.

### Added — Simulated-Warehouse Harness & Crawler Completeness (2026-12-02)
- `examples/live_docker_simulated_warehouses_real_schemas_ablation.py`: runs the real Databricks, Snowflake and SQLite crawlers against simulated endpoints that serve real benchmark schemas, checks crawl fidelity, and measures what the ontology and graph add over plain schema-text search on real questions.
- **Databricks Unity Catalog crawler now follows `next_page_token`** on the schemas and tables list APIs; before, anything beyond the first page was silently dropped.
- **Snowflake crawler now reads primary and foreign keys** (`SHOW PRIMARY KEYS` / `SHOW IMPORTED KEYS IN DATABASE`); before, Snowflake tables arrived with no keys, so no relations were induced. Falls back to tables and columns only if the role cannot run `SHOW`. Verified against a stub driver, not a real Snowflake account.

### Fixed — Sixth Security & Correctness Review (2026-12-02)
- **Warehouse connectors could read the service's own secrets and any server file**: `POST /v1/catalog/connectors` now requires a platform admin (tenant writers can still sync), and connector `*_env` fields must name `KG_FABRIC_CONN_*` env vars (`validate_connector_secret_refs`, enforced at registration and at crawl). Previously a tenant writer could name `PGVECTOR_DSN` and crawl other tenants' physical tables, or point a SQLite connector at any absolute path.
- **`POST /v1/acls/sync` failed on PostgreSQL** (`acl_groups` is `jsonb`; the update cast to `text[]`). Live grant sync now works on Postgres + Neo4j.
- Connector crawl failures return `502` with a generic message (no driver/DSN text); a non-SQLite file returns `400`.
- SQL query-history mining no longer turns CTE names into phantom tables (sqlglot and regex paths); `sqlglot` is now declared (`[sql]` / `[all]` extras).
- Schema-ontology singularizer no longer maps `archives` to `archif`.
- `examples/live_docker_10k_volume_and_retrieval_ablation.py`: fixed a loop variable that overwrote the service object.

### Added — PyPI Release Readiness, `adk-memory-platform` Hardening Parity & Live-Docker RLS Verification
- **CLI Entrypoint (`kg-fabric`)**: Added `[project.scripts]` CLI (`kg-fabric serve`, `kg-fabric mcp`, `kg-fabric init-db`, `kg-fabric migrate-db --app-role kg_app_user`, `kg-fabric version`) with a strict non-loopback (`0.0.0.0`) unauthenticated bind guard and env-only secrets (no CLI secret flags).
- **Hardened Authentication, BYOA, Rate Limiting & Service-Layer `contextvars` Enforcement (`auth.py`, `api.py`, `service.py`, `mcp_server.py`)**:
  - Supports `KG_FABRIC_AUTH_MODE=api_key`, `jwt` (strict `exp` + `tenant_id` + **minimum 32-byte secret**), and `custom` Bring-Your-Own-Auth (BYOA) hooks (`custom_request_authenticator(headers)` for API Gateway/Envoy/Kong/IAP and `custom_token_verifier(token)`).
  - Enforces bounded API rate limiting (`BoundedApiRateLimiter`, `429`), query-vs-body `tenant_id` smuggling rejection (`403`), and propagates `AuthPrincipal` via `contextvars` (`get_current_principal` / `set_current_principal`) into `EnterpriseKGOntologyService` and `KGFabricMcpServer` (closing direct SDK, MCP `stdio`, and MCP resource-read bypasses).
- **Fail-Closed PostgreSQL 16 Row-Level Security (`NOBYPASSRLS`) & Live Adapter Fixes (`adapters/pgvector_store.py`, `adapters/graph_stores.py`)**:
  - Added fail-closed `CREATE POLICY` RLS rules across all 6 multi-tenant PostgreSQL tables + transaction-local `SET LOCAL app.current_tenant_id` + `get_rls_app_role_ddl()` (`NOBYPASSRLS` role provisioning).
  - Persisted and restored `acl_groups` across PostgreSQL `unified_rag_chunks` (JSONB column + GIN index + SQL filter) and Neo4j 5 nodes/edges, persisted N-ary `qualifiers_json` on live Neo4j 5 edges, added Neo4j composite indexes (`:Entity(tenant_id, entity_id)`), and batched non-functional edge upserts via `UNWIND`.
- **Pre-Flight Answerability Check, Multi-Replica Sync Worker, Metrics & Governance Console**:
  - Added `POST /v1/rag/check-answerable` & 13th MCP tool `check_answerable` (`ANSWERABLE` | `PARTIAL` | `UNANSWERABLE`).
  - Added opt-in multi-replica-safe background incremental CDC sync worker (`start_sync_worker` / `run_scheduled_sync_cycle`) coordinated via `asyncio.Lock` + PostgreSQL `pg_try_advisory_lock`.
  - Added `GET /metrics` (Prometheus exposition), `GET /v1/metrics` (JSON), and lightweight Governance Console SPA at `GET /ui`.
- **Pluggable Domain Packs (`domain_packs.py`)**: Extracted fallback ontology rules into `DomainRulePack` with built-in `CLOUD_SRE_DOMAIN_PACK` and domain-neutral `GENERIC_DOMAIN_PACK` (`KG_FABRIC_DOMAIN_PACK=generic|cloud_sre`).
- **Automated Ontology & KG Quality Scorecard (`quality_auditor.py`, `GET /v1/quality/report`, MCP `audit_kg_quality`) + Vector-vs-GraphRAG Eval Lift (`eval_harness.py`)**:
  - Evaluates 4 quality dimensions (`0–100` grade): **Ontology/TBox** (W3C SHACL, schema utilization, near-duplicate classes, domain/range compliance), **Extraction Fidelity** (zero-extraction chunk rate, DLQ rate, edge provenance, deterministic or optional Gemini LLM-as-a-Judge triple faithfulness), **Entity Resolution** (suspected unmerged duplicates + over-merged alias/sibling conflicts), and **Graph Topology** (orphan entity rate, connected components, GCC ratio, cross-KB linkage coverage, hub skew, Newman-Girvan community modularity).
  - Surfaces quality score in Prometheus (`kg_fabric_quality_score{tenant_id=...}`), Governance Console (`GET /ui`), and 14th MCP tool (`audit_kg_quality`).
  - Enhanced `POST /v1/eval/run` (`EvalSuiteReport`) with automated `vector_only_baseline_recall` and `graphrag_recall_lift`.
- **Live-Docker Adversarial & SOTA Verification (`examples/live_docker_v03_full_verification.py`)**: Verified live on Docker PostgreSQL 16 (`NOBYPASSRLS` `kg_app_user`) + Neo4j 5 + live Uvicorn HTTP server.
### Core Pipeline, Scalability & Governance Upgrades (Milestones A & B)
- **Env-Selectable Real Embeddings (`vector_clustering.py`, `service.py`)**: Added `OpenAIEmbeddingProvider`, `BedrockEmbeddingProvider`, `SentenceTransformerEmbeddingProvider`, and `create_embedding_provider_from_env()` (`KG_FABRIC_EMBEDDING_PROVIDER=hash|gemini|openai|bedrock|sentence_transformers`), wired into `EnterpriseKGOntologyService.from_env()`.
- **Changed-Chunk Fact Retraction (`service.py`)**: Incremental rebuilds now retract stale graph edges/entities and embeddings via `delete_chunks_provenance` for modified chunks before re-extraction.
- **Zero Full-Graph Loads Per Query & Build-Time Persisted Communities (`pgvector_store.py`, `graph_stores.py`, `graph_analytics.py`, `rag_engine.py`, `service.py`)**: Added RLS-protected `kg_community_summaries` persistence at build time (with strict ABAC entity stripping on read), indexed entity lookup (`get_entity_by_id`, `search_entities_indexed`), and bounded K-hop `fetch_ego_subgraph` for HippoRAG 2 PPR.
- **Non-Blocking Concurrent LLM Extraction & Truly Async Build Jobs (`llm_extractor.py`, `service.py`, `api.py`)**: Added `extract_batch_async` (`asyncio.Semaphore` + `asyncio.to_thread`, `KG_FABRIC_LLM_CONCURRENCY=8`), made `POST /v1/jobs/build` return `202 Accepted` immediately on a background worker, and added `GET /v1/jobs`, `POST /v1/jobs/{id}/cancel`, `GET /v1/kbs`, `GET /v1/kbs/{kb}/documents`, and `GET /v1/entities/{entity_id}`.
- **Per-Concept Ontology Governance, Writable `/ui`, & 15-Tool `stdio` MCP Parity (`models.py`, `service.py`, `api.py`, `mcp_server.py`)**: Added `POST /v1/ontology/review` (`approve`/`reject`/`merge` propagating to Neo4j/Neptune), immutable `GET /v1/ontology/audit` trail, interactive review actions in `/ui`, 15th MCP tool `review_ontology_concept`, and full 15-tool parity on `kg-fabric mcp` (`stdio` FastMCP).
- **Federation, Live AI & OIDC/JWKS (`pgvector_store.py`, `ontology_inducer.py`, `rag_engine.py`, `auth.py`)**: Added `updated_at_column` incremental legacy sync cursors, multi-DB `KG_FABRIC_PG_DSN_ALIASES` pool routing, Postgres native-vector RRF fan-out over allowlisted legacy tables, writer-gated grounded LLM answer synthesis (`synthesize_with_llm=True`), optional LLM-assisted ontology induction & structured JSON-plan OpenCypher template compilation (never executing raw model-written Cypher), and non-blocking OIDC/JWKS JWT verification (`KG_FABRIC_JWKS_URL`, requiring `issuer` + `audience`).
- **Fourth & Fifth Red-Team Hardening Passes**: Eliminated raw model-written Cypher execution (`CALL` blocked globally; fail-closed `(source, predicate, target)` ABAC post-filter), enforced document ACLs on `GET /v1/kbs/{kb_id}/documents`, enforced atomic cross-replica & concurrent-request 1-job-per-tenant limits via PostgreSQL partial unique index (`uq_kg_sync_jobs_active_tenant`) + heartbeat leases (`heartbeat_at`, preventing second-replica false-positive `FAILED` transitions) + immediate `0ms` job cancellation, gated reader LLM calls & redacted physical DB fields on `GET /v1/kbs` / MCP registry, pushed Neo4j entity search ABAC filter before `LIMIT` with `TEXT INDEX`, and moved chunk fact retraction after extraction succeeds so transient DLQ failures never drop live facts.

### Security & Correctness Hardening (External Red-Team Reviews #1 & #2)
- **Fail-Closed Legacy Table Access (`validate_legacy_table_access`, `KG_FABRIC_ALLOWED_LEGACY_TABLES`)**: Unconditionally denies PostgreSQL system schemas (`pg_catalog`, `information_schema`, `pg_toast`, `pg_temp*`), internal KG Fabric tables (`unified_rag_chunks`, etc.), and invalid SQL identifiers; disables legacy physical table hydration by default unless explicitly allowlisted; requires global `platform_admin` (`roles=["admin"]`, `tenant_id="*"` / unscoped) to register `EXISTING_PGVECTOR_KB` in authenticated mode; executes inside `_scoped_conn(tenant_id)`; and skips unchanged rows incrementally via `content_sha256`.
- **Platform Admin vs. Tenant-Bound Admin Separation (`AuthPrincipal.is_platform_admin`, `require_platform_admin`)**: Raw OpenCypher (`POST /v1/search/cypher`, MCP `execute_readonly_opencypher`) now requires global `platform_admin` (blocking tenant-bound admins with `403`); `GET /v1/jobs/dlq`, `GET /v1/metrics`, and `GET /metrics` strictly isolate non-platform-admins to their own `tenant_id`.
- **Cross-Tenant Entity Embedding Isolation**: Scoped generated `entity_id`s to `ent::<tenant_id>::<class>::<slug>` and upgraded `canonical_entity_embeddings` to composite `PRIMARY KEY (tenant_id, entity_id)` with idempotent migration so same-named entities across tenants never collide.
- **Complete Document & KB Deletion (`delete_chunks_provenance`, `delete_canonical_entity_embeddings`)**: `DELETE /v1/documents/{kb}/{doc}` and `DELETE /v1/kbs/{kb}` now prune graph edge/entity provenance across Neo4j, Neptune, and In-Memory backends and delete orphaned entities, edges, and `canonical_entity_embeddings`.
- **Additional Hardening**: Fixed plural MCP write RBAC + nested tenant validation, cross-tenant KB takeover & chunk overwrite guards (even under DB superuser), prevented tenant writers from re-pointing an existing `EXISTING_PGVECTOR_KB` by changing `source_type` (and kept `source_type`/`schema_name`/`column_mapping` synced on conflict), wired `service.pii_redactor` (`HMAC_PSEUDONYMIZE` / `REPLACE_TAG`) through `LlamaIndexHierarchicalNodeParser.parse_document` on raw document ingest, narrowed surviving entity/edge `acl_groups` from remaining provenance on document/KB delete across In-Memory/Neo4j/Neptune, gated `use_llm_judge=true` on quality reports to `writer`/`admin`, real Neptune `/openCypher` & OpenAI/Bedrock LLM extractor implementations, persistent idempotent `promote_quarantined_ontology_concepts`, fail-closed `KG_FABRIC_AUTH_MODE`, and `ruff` linting CI gate.

## [0.2.0] - 2026-11-23
### Added — 2024–2026 SOTA GraphRAG & Enterprise Production Capabilities
- Structured-output LLM extraction (`google-genai`, Bedrock, OpenAI) with `AsyncCircuitBreaker` and N-ary reified claim qualifiers (`qualifiers`).
- HippoRAG 2 Personalized PageRank (PPR) with inverse-degree hub damping (`POST /v1/search/ppr`, MCP `search_ppr_subgraph`).
- Microsoft GraphRAG Leiden/Louvain hierarchical community detection and global sensemaking (`POST /v1/search/global`, MCP `query_global_communities`).
- Adaptive-RAG query router + pluggable Cross-Encoder reranker.
- End-to-end ABAC security trimming (`caller_acl_groups`) across `pgvector` and Neo4j/Neptune.
- IBM Docling multimodal ingestion + Markdown/CSV table-to-triples parser.
- Persistent PostgreSQL TBox store (`enterprise_tbox_registry`), OpenTelemetry tracing, and Continuous GraphRAG Evaluation Harness (`POST /v1/eval/run`).

## [0.1.0] - 2026-11-23
### Added — Initial Enterprise Multi-KB Ontology & KG Fabric
- Multi-KB `pgvector` federation (`384d`/`768d`/`1024d`/`1536d`), Sub-Linear Vector Centroid Sampling, W3C OWL 2 / SHACL compiler (`rdflib`/`pyshacl`), `SiblingCollisionGuard`, bi-temporal functional edges, Microsoft Presidio PII redaction, Neo4j 5 & Amazon Neptune `openCypher` adapters, co-hosted FastAPI + MCP server, and Amazon EKS manifests.
