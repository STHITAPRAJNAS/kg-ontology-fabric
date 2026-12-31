# Enterprise Usage Guide, Multi-Model Vector Federation, Operational Readiness & AWS EKS Deployment

This guide covers:
1. **Three-Service Bounded-Context Architecture & Independent Role Scaling (`--role all|ingestion|governance|query`)**
2. **Operational Warmup, Readiness (`GET /readyz`), Per-Route Latency Budgets & Saga Recovery**
3. **How the Service Handles 100s of KBs with Different Embedding Models** (Zero-Re-Embedding Dual-Space Architecture)
4. **Masking of personal data and secrets in answers and exports**
5. **CLI, Environment Matrix, REST API & MCP Workflow**
6. **Production Deployment on Amazon EKS** (with Role-Split Pods, Amazon Neptune, Aurora PostgreSQL `pgvector`, and IRSA)

---

## 1. Three-Service Bounded-Context Architecture & Role-Scoped Scaling

`enterprise-kg-ontology-fabric` separates ingestion/ETL, ontology governance, and low-latency retrieval into **three standalone domain services** communicating strictly via `typing.Protocol` contracts ([`../src/enterprise_kg_fabric/services/contracts.py`](../src/enterprise_kg_fabric/services/contracts.py)):

| Bounded-Context Service | `--role` / `KG_FABRIC_SERVICE_ROLE` | Module | Responsibility & Scaling Profile |
| :--- | :---: | :--- | :--- |
| **`GraphQueryAndRetrievalService`** | `query` | [`../src/enterprise_kg_fabric/services/query_service.py`](../src/enterprise_kg_fabric/services/query_service.py) | Low-latency Adaptive Hybrid GraphRAG (`/v1/rag/query`), multi-model vector search, `:ChunkCluster` routing, `/v1/discover`, `/readyz`, `/v1/warmup`, per-route `p50`/`p95` latency budgets, and router evaluation (`/v1/eval/router`). Autoscale horizontally on CPU/QPS (`--role query --warmup`). |
| **`GraphIngestionAndBuildService`** | `ingestion` | [`../src/enterprise_kg_fabric/services/ingestion_build_service.py`](../src/enterprise_kg_fabric/services/ingestion_build_service.py) | Zero-copy `pgvector` federation, raw/multimodal document ingestion, warehouse crawlers (`Databricks`, `Snowflake`, `Postgres`, `SQLite`, `dbt`), durable `GraphBuildSaga` checkpoints (`/v1/graph/sagas/*`), targeted watermark invalidation, and multi-replica async sync jobs (`--role ingestion --enable-sync-worker`). |
| **`OntologyGovernanceService`** | `governance` | [`../src/enterprise_kg_fabric/services/governance_service.py`](../src/enterprise_kg_fabric/services/governance_service.py) | Sub-linear TBox induction, Git-like `OntologyProposalRecord` branches & 3-way merge, `OntologyCompatibilityReport` (`COMPATIBLE_NO_REBUILD` / `ADDITIVE_TARGETED` / `BREAKING_GLOBAL`), Cypher blast-radius checks, ODCS/OSI contracts, bidirectional OKF bundles, and `/ui` Governance Console (`--role governance`). |
| **`EnterpriseKGOntologyService` (Facade)** | `all` *(default)* | [`../src/enterprise_kg_fabric/service.py`](../src/enterprise_kg_fabric/service.py) | Thin composition facade (~530 lines) wiring all three domain services in one process for single-binary local/developer deployments and 100% Python SDK backward compatibility. |

When launched with a scoped role (e.g. `kg-fabric serve --role query --warmup`), routes belonging to other planes are **not mounted** (returning `HTTP 404`), isolating public/agent query pods from write-heavy ETL and schema administration.

---

## 2. Operational Warmup, Readiness (`GET /readyz`), Per-Route Latency Budgets & Sagas

### A. Eliminating Cold-Start Latency (`--warmup`, `POST /v1/warmup`, `GET /readyz`)
In multi-GB tenants with `20,000+` Neo4j `:ChunkCluster` centroids and multiple neural `SentenceTransformer` / Ollama encoders, an unwarmed process pays a one-time initialization cost on its first query while loading weights and caching cluster centroids over Bolt.

Treat warmup and readiness as **first-class operational primitives**:
* **Startup Warmup**: Pass `--warmup` to `kg-fabric serve` (or set `KG_FABRIC_WARMUP_ON_STARTUP=true` and optional comma-separated `KG_FABRIC_WARMUP_TENANTS=tenant_a,tenant_b`). During ASGI lifespan startup—*before* Kubernetes routes traffic—the service initializes all registered embedding models and pre-populates `_cluster_cache` from Neo4j.
* **Automatic Post-Rebuild Priming**: `POST /v1/clusters/rebuild` primes the in-memory `_cluster_cache` immediately from the freshly built cluster records rather than invalidating to cold.
* **Readiness Probe (`GET /readyz`)**: Returns `HTTP 200` (`{"ready": true, "service_role": "query", "cached_clusters_total": ..., "registered_models": ...}`) once stores are reachable and startup warmup has completed, or `HTTP 503` while warmup is still in progress or if a backing store is unreachable. Exported to Prometheus as `kg_fabric_ready` (`1` or `0`).
* **On-Demand Admin Warmup (`POST /v1/warmup`)**: Triggers model + tenant cluster-cache warmup dynamically without restarting pods.

### B. Per-Route Latency Budgets (`DEFAULT_ROUTE_LATENCY_BUDGETS_MS`)
Every query and retrieval path tracks a rolling window of latencies (`p50`, `p95`, `max`, `count`) against an explicit per-route `p95` budget (configurable via `KG_FABRIC_ROUTE_BUDGETS_JSON`):

| Route / Operation | Default `p95` Budget (`ms`) | Cost Tier | Typical Execution Profile |
| :--- | :---: | :---: | :--- |
| **`FACTUAL_VECTOR`** | `1,800 ms` | `low` | Multi-model `pgvector` HNSW + GIN BM25 RRF + common-space shortlist re-scoring |
| **`STRUCTURED_AGGREGATION`** | `2,000 ms` | `low` | Guarded `{tenant_id}` OpenCypher template + fail-closed ABAC post-filter |
| **`GLOBAL_SENSEMAKING`** | `2,000 ms` | `medium` | Build-time persisted Leiden `kg_community_summaries` (ABAC-stripped) + RRF chunks |
| **`VECTOR_CHUNK_SEARCH`** | `2,200 ms` | `low` | Direct `POST /v1/search/chunks` / MCP `search_vector_chunks` |
| **`LOCAL_MULTIHOP_PPR`** | `2,500 ms` | `medium` | Indexed entity seeds + Hub-Fanout Gate (`degree <= 30`) + HippoRAG-2 Bipartite PPR |
| **`HYBRID_DRIFT`** | `2,800 ms` | `high` | Macro Leiden community priming + local HippoRAG-2 entity/passage drill-down |
| **`DISCOVER_KNOWLEDGE`** | `2,800 ms` | `medium` | One-call topic clusters + graph entities + passages (`POST /v1/discover`) |

Live budget compliance and breach counters are surfaced in `GET /v1/metrics` (`route_latency_stats`), `GET /v1/telemetry`, and Prometheus `GET /metrics` (`kg_fabric_route_p50_ms`, `kg_fabric_route_p95_ms`, `kg_fabric_route_budget_p95_ms`, `kg_fabric_route_budget_breaches_total`).

### C. Durable Cross-Store `GraphBuildSaga` Checkpoints & Reconciliation
Because PostgreSQL (`pgvector` + watermarks) and Neo4j/Neptune cannot commit in a single distributed ACID transaction, `POST /v1/graph/build` (and MCP `build_or_update_knowledge_graph`) executes as an explicit **durable Saga** persisted in PostgreSQL `kg_build_sagas` (with `NOBYPASSRLS` tenant isolation):
1. **Stage Checkpoints**: `PLANNED` → `PROVENANCE_RETRACTED` → `GRAPH_UPSERTED` → `ENTITY_EMBEDDINGS_SYNCED` → `WATERMARKS_COMMITTED` → `COMPLETED` (or `FAILED`).
2. **Idempotent Retries**: Pass `idempotency_key` on `POST /v1/graph/build` or MCP `build_or_update_knowledge_graph`; replaying a completed key returns the saved report immediately (`idempotency_hit: true`) without re-extracting or double-writing.
3. **Crash Reconciliation (`POST /v1/graph/sagas/reconcile`, `GET /v1/graph/sagas`)**:
   * If a worker crashed **after** `GRAPH_UPSERTED` / `ENTITY_EMBEDDINGS_SYNCED`, reconciliation **completes forward** (`RECONCILED_FORWARD`), syncing any missing entity embeddings and committing `kb_ingestion_watermarks`.
   * If a worker failed or stalled **before** `GRAPH_UPSERTED` (e.g. at `PROVENANCE_RETRACTED`), reconciliation **compensates** (`COMPENSATED`), clearing watermarks for affected delta chunks so the next incremental build cleanly re-extracts and restores their facts.

### D. Decoupled Ontology Evolution vs. Extraction Versions
Routine vocabulary governance no longer triggers accidental corpus-wide LLM re-extraction:
* `KBWatermarkState` tracks **`extraction_version`** (extractor/model prompt epoch, default `"ext-v1"`) separately from **`tbox.extraction_schema_epoch`** (`"1.0.0"`).
* Every ontology mutation (`promote`, `seed`, `review`, `proposals/{id}/merge`) computes an `OntologyCompatibilityReport` (`GET /v1/ontology/proposals/{id}/compatibility`):
  * **`COMPATIBLE_NO_REBUILD`**: Synonym additions, descriptions, candidate promotions, and metadata refinements bump `tbox.version` while leaving `extraction_schema_epoch` unchanged (`0` watermarks invalidated).
  * **`ADDITIVE_TARGETED`**: New classes or relations invalidate watermarks **only** for chunks matching the new concepts' lexical terms/domains (`POST /v1/graph/watermarks/invalidate`), leaving unrelated KBs untouched.
  * **`BREAKING_GLOBAL`**: Destructive class/relation removals without relinking bump `extraction_schema_epoch` when a full rebuild is explicitly warranted.

---

## 3. How the Service Handles 100s of KBs with Different Embedding Models

In an enterprise with 100+ existing `pgvector` stores, teams inevitably run **incompatible embedding spaces** (`bge-small-en-v1.5` `384d`, `all-MiniLM-L6-v2` `384d`, `nomic-embed-text` `768d`, `embed-english-v3.0` `1024d`, `text-embedding-3-large` `1536d`). You can never directly compare raw cosine scores across incompatible manifolds, and re-embedding millions of legacy rows is expensive.

`enterprise-kg-ontology-fabric` solves this without copying or re-embedding legacy tables:
1. **Zero-Copy Reference Pointers (`KG_FABRIC_EXISTING_KB_STORAGE=reference`)**: Registered `pgvector` tables stay in place; the fabric stores lightweight pointer rows (`chunk_id`, SHA-256 hash, `acl_groups` — `92.8%` smaller than physical source tables at `2.12M` rows) and reads passage text by primary key only for shortlisted hits.
2. **Centroid-Routed Multi-Model Query Fan-Out (`FederatedEmbeddingModelRouter`)**: Queries are embedded once per distinct `(embedding_model_id, embedding_dim)` family, sent to the KBs that fit best by topic group, words and word pairs (`KG_FABRIC_FANOUT_MAX_KBS=24`), searched in each KB's native HNSW index, and re-scored in the fabric's canonical space so no model dominates result lists.
3. **Compact Canonical Entity Index (`canonical_entity_embeddings`)**: Only extracted canonical entities (~1–3% of total chunk volume) are embedded into one shared HNSW entity index for cross-KB entity resolution and HippoRAG-2 seed matching.

---

## 4. Masking personal data in what leaves the service

**Documents and tables are stored and searched as the source holds them. Masking happens at the exits:** every request to a language model or a hosted embedding model, every answer of the REST API and of the MCP server (HTTP and stdio), exports and OKF bundles, and `kg-fabric extract`. One place covers all routes ([`output_masking.py`](../src/enterprise_kg_fabric/output_masking.py)), so a new route cannot forget it. An answer that cannot be checked is not sent.

| Masked by default | Readable by default |
|---|---|
| US social security numbers, card numbers (checked with the Luhn sum), IBANs, bank account numbers named as such, access tokens, AWS keys, private keys, passwords | Names of people, email addresses, phone numbers, IP addresses |

Names stay readable because the graph has to say who owns or approved something. `PII_ENTITIES` changes the list. Names (`PERSON`) are found by Microsoft Presidio, which needs the extra `pii` and its language model. The other kinds need neither.

* `PII_REDACTION_MODE`: `replace_tag` gives `<US_SSN>`, `mask` keeps the last four characters, and `hmac_pseudonymize` gives the same token for the same value and needs `PII_HMAC_SECRET_KEY`.
* **The database now holds the original values.** Protect it like the source: encryption at rest, few people with direct access, and `acl_groups` that match the source.
* **Your LLM never gets these values, a local one neither.** It sees `<CREDIT_CARD_1>`. The app uses the number only to find the quote in its source. Bedrock, OpenAI and Gemini embedding models get `<CREDIT_CARD>`; a local embedding model gets the text. All the rest of a passage, with names and email addresses, does go to the model, unless `PII_ENTITIES` lists them.
* **Only the document itself holds a secret.** The graph, the concepts, their quotes and the answers of a model hold `<US_SSN>` in its place, and a fact whose subject or object is a secret is left out. This matters for passwords, tokens and numbers without a form of their own: they are recognized by the words before them ("SSN: 536904399"), and a name or a short quote no longer has these words. With `hmac_pseudonymize` such a fact stays, because the token says which value is meant.
* **Search reads the original text, on purpose.** Someone who may read a page can search for a full number and see that the page has it, although the answer shows `<US_SSN>`. Who may read the page decides that. If nobody should be able to check this, take the numbers out in the source.
* **Not covered:** a number that stands in one passage while the words that explain it stand at the end of the passage before.
* Python code that calls `EnterpriseKGOntologyService` directly gets the original values. `service.pii_redactor.mask(answer)` masks them.
* Questions and notes kept for the list of gaps come from users. They are stored without the values above and without email addresses and phone numbers.
* Documents loaded with an earlier version were changed on the way in. Load them again to get the original text.

---

## 5. CLI, Environment Matrix, REST API & MCP Workflow

### A. Running Locally (`kg-fabric` CLI)
```bash
cd enterprise-kg-ontology-fabric

# 1. Start local PostgreSQL 16 (pgvector) + Neo4j 5
docker compose up -d --wait

# 2. Migrate all 10 RLS-enforced tables + provision least-privilege NOBYPASSRLS runtime role
export PGVECTOR_DSN="postgresql://kg_admin:local_dev_only@127.0.0.1:5434/enterprise_kg_fabric"
export KG_FABRIC_APP_ROLE_PASSWORD="change_me_rls_password"
kg-fabric migrate-db --app-role kg_app_user

# 3. Start warmed co-hosted FastAPI REST + HTTP MCP (/mcp) + Governance Console (/ui)
export PGVECTOR_DSN="postgresql://kg_app_user:change_me_rls_password@127.0.0.1:5434/enterprise_kg_fabric"
export NEO4J_URI="bolt://127.0.0.1:7688"
export NEO4J_PASSWORD="local_dev_only"
export KG_FABRIC_EMBEDDING_PROVIDER="ollama"
export KG_FABRIC_EMBEDDING_MODEL="nomic-embed-text"
export KG_FABRIC_EXTRA_EMBEDDING_MODELS="all-MiniLM-L6-v2=sentence_transformers:all-MiniLM-L6-v2:384,bge-small-en-v1.5=sentence_transformers:BAAI/bge-small-en-v1.5:384"
export KG_FABRIC_AUTH_MODE="api_key"
export KG_FABRIC_API_KEYS="local_dev_api_key_change_me"
export KG_FABRIC_WARMUP_TENANTS="acme"

# Run unified service (--role all) OR scale individual planes (--role query | ingestion | governance)
kg-fabric serve --host 127.0.0.1 --port 8080 --role all --warmup --enable-sync-worker

# 4. Or launch standalone stdio MCP (27 tools, 100% HTTP & FastMCP parity)
kg-fabric mcp --transport stdio
```

### B. Key Production Environment Variables
| Variable | Values / Format | Purpose |
| :--- | :--- | :--- |
| `KG_FABRIC_SERVICE_ROLE` | `all` (default) · `query` · `ingestion` · `governance` | Selects which bounded-context plane(s) `kg-fabric serve` mounts |
| `KG_FABRIC_WARMUP_ON_STARTUP` | `false` (default) · `true` (or `--warmup`) | Warms registered embedding models and Neo4j `:ChunkCluster` caches before `/readyz` returns `200` |
| `KG_FABRIC_WARMUP_TENANTS` | Comma-separated tenant IDs | Specific high-scale tenants whose Neo4j `:ChunkCluster` centroids are pre-cached on startup |
| `KG_FABRIC_ROUTE_BUDGETS_JSON` | JSON map `{"LOCAL_MULTIHOP_PPR": 2500}` | Overrides per-route `p95` latency budgets (`ms`) tracked in `/v1/metrics` & Prometheus `/metrics` |
| `KG_FABRIC_CLUSTER_CACHE_TTL_SEC` | Seconds (`3600` default) | In-memory `:ChunkCluster` centroid cache TTL (automatically invalidated on ACL sync & primed on rebuild) |
| `KG_FABRIC_EMBEDDING_PROVIDER` | `hash` · `ollama` · `sentence_transformers` · `gemini` · `openai` · `bedrock` | Primary chunk & canonical entity embedding provider (`KG_FABRIC_EMBEDDING_MODEL` sets model ID) |
| `KG_FABRIC_EXTRA_EMBEDDING_MODELS` | JSON map or `alias=provider:model[:dim],...` | Secondary native query encoders for zero-copy federated `pgvector` KBs (`KG_FABRIC_AUTO_RESOLVE_MODELS=true` auto-resolves known models) |
| `KG_FABRIC_EXISTING_KB_STORAGE` | `reference` (default) · `copy` | `reference` keeps lightweight pointer rows (`92.8%` storage reduction) and queries legacy tables in place |
| `KG_FABRIC_FANOUT_MAX_KBS` | Integer (`24` default, `0` = all) | How many source tables one question searches at most. They are chosen by topic group, words and word pairs. Run `POST /v1/clusters/rebuild` once after loading, and once after updating from a version before 2026-12-29 |
| `KG_FABRIC_PG_POOL_MAX` | Integer (`10`) | Most connections of one process to the app's own PostgreSQL. A server has `UVICORN_WORKERS` processes, a worker has one |
| `KG_FABRIC_SOURCE_POOL_MAX` | Integer (`4`) | Most connections of one process to each database in `KG_FABRIC_PG_DSN_ALIASES`. All servers and workers together take at most: processes x databases x this number. Agree on it with the team that owns the database, or set `ALTER ROLE ... CONNECTION LIMIT` there |
| `KG_FABRIC_SOURCE_KEYWORD_POOL` | Integer (`40` default, `0` = off) | How many of the nearest passages of each searched source table are read and ranked by the words of the question. Nothing of them is stored |
| `KG_FABRIC_LLM_BUDGET_MAX_CALLS` | Integer (no limit if unset) | Most LLM calls one build may make. Unfinished pages continue in the next build |
| `KG_FABRIC_LLM_BUDGET_MAX_CALLS_PER_DOMAIN` / `KG_FABRIC_LLM_STAGE_SHARES` | Integer / JSON map | Limits per domain, and how the budget is divided between steps |
| `KG_FABRIC_BUILD_LOCK_WAIT_SEC` | Seconds (`600` default) | How long a build waits for another build of the same tenant before it stops with an error. The lock is a PostgreSQL session lock, so do not put a transaction-mode connection pooler in front of the build pods |
| `KG_FABRIC_OLLAMA_NUM_CTX` | Tokens (`8192` default) | Context window for Ollama. Raise it if the log says that a request was cut |
| `KG_FABRIC_CLAIM_CHECK` | `auto` (default), `page` or `quote` | What the second check of a fact reads: the whole passage or only the quoted sentence. `auto` takes `page` for hosted models and for local ones with 20 billion parameters or more in their name (`qwen3.8:27b`), and `quote` for smaller ones. [Why](./scale_results.md#a-larger-model-checks-facts-against-the-whole-passage-2026-12-30) |
| `KG_FABRIC_LOCAL_LLM_TIMEOUT_SEC` | Seconds (`120` default) | How long to wait for one answer of a local model (Ollama or an OpenAI-compatible server). Raise it for large models on slow machines |
| `KG_FABRIC_CLAUDE_EFFORT` / `KG_FABRIC_CLAUDE_MAX_TOKENS` | `low` / `8000` | For the providers `bedrock` and `anthropic`. See [Production with Claude on Amazon Bedrock](./bedrock_production.md) |
| `KG_FABRIC_LOG_QUERY_MISSES` / `KG_FABRIC_QUERY_MISS_RETENTION_DAYS` | `true` / `90` | Stores questions no concept could answer, and for how long |
| `KG_FABRIC_ONTOLOGY_SOURCE` | `builds` (default) or `files` | With `files`, a class or relation that a build finds waits until its ontology file is approved. See [Writing the ontology as OKF files](./ontology_as_files.md) |
| `KG_FABRIC_PROMOTION_POLICY` / `KG_FABRIC_RETRIEVAL_POLICY` | Paths to YAML files | Rules for what enters the graph and OKF, and the evidence thresholds |
| `KG_FABRIC_USE_LIVE_LLM` | `false` (default) · `true` | Enables concurrent structured LLM extraction (`KG_FABRIC_LLM_PROVIDER=ollama\|anthropic\|gemini\|openai\|bedrock`) & synthesis |
| `KG_FABRIC_EXTRACTOR` / `KG_FABRIC_ONTOLOGY_ANYTHING_URL` | `builtin` (default) or `ontology_anything` / private address | Which tool reads facts out of passages. See [section D](#d-optional-extractor-ontology-anything) |
| `KG_FABRIC_AUTH_MODE` | `none` (loopback only) · `api_key` · `jwt` · `custom` | Pure-ASGI authentication mode (unknown values fail closed) |
| `KG_FABRIC_JWT_SECRET` / `KG_FABRIC_JWKS_URL` | `>=32B` HS256 secret **or** OIDC JWKS URL + `ISSUER` + `AUDIENCE` | Tenant-scoped & platform-admin JWT verification |
| `KG_FABRIC_ALLOWED_LEGACY_TABLES` | Comma-separated `schema.table` globs (`public.legacy_*`) | Fail-closed allowlist required before reading physical `EXISTING_PGVECTOR_KB` tables |
| `KG_FABRIC_OPENSEARCH_ALIASES` | JSON, name to address | OpenSearch clusters with indexes of other teams, for `EXISTING_OPENSEARCH_KB`. The address can hold user and password, so keep it in a secret |
| `KG_FABRIC_ALLOWED_OPENSEARCH_INDEXES` | Comma-separated `cluster/index`, with `*` | Which indexes may be read. Empty means none |
| `KG_FABRIC_RESCORE_PER_MODEL` | Integer (`20` default) | With source tables of several embedding models, so many of the best hits of each other model are embedded again to rank all together |
| `KG_FABRIC_TOPICS_CHECK_SEC` | Seconds (`5` default) | How soon a server notices topics and permissions that another one changed |
| `KG_FABRIC_KEEP_ALIVE_SEC`, `KG_FABRIC_WORKER_HANG_SEC` | Seconds (`75` and `60` default) | How long an idle connection stays open (longer than your load balancer's limit), and after how long without an answer a server process is replaced |
| `PII_REDACTION_MODE` / `PII_HMAC_SECRET_KEY` / `PII_ENTITIES` | `replace_tag` · `hmac_pseudonymize` · `mask` | How and what is masked in answers and exports, see section 4 |

### C. Core Operational & Retrieval REST Calls (`curl`)
```bash
# 1. Check pod readiness & cached cluster count (use as Kubernetes readinessProbe)
curl http://127.0.0.1:8080/readyz

# 2. Run idempotent saga-backed Knowledge Graph build (or async POST /v1/jobs/build)
curl -X POST http://127.0.0.1:8080/v1/graph/build \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "incremental": true, "idempotency_key": "sync-acme-2026-12-14-01"}'

# 3. Reconcile any interrupted build sagas (completes forward or compensates watermarks)
curl -X POST http://127.0.0.1:8080/v1/graph/sagas/reconcile \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "stale_timeout_sec": 300}'

# 4. Evaluate AdaptiveQueryRouter accuracy & paraphrase stability (50-query suite or custom cases)
curl -X POST http://127.0.0.1:8080/v1/eval/router \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{"min_confidence": 0.55}'

# 5. Query Adaptive Hybrid GraphRAG (returns route_taken + route_explanation with confidence & signals)
curl -X POST http://127.0.0.1:8080/v1/rag/query \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "acme",
    "query": "Which compliance standards govern the downstream database of payment-router-01?",
    "use_adaptive_routing": true
  }'

# 6. Inspect per-route p50/p95 latencies, budget breaches, and Prometheus metrics
curl -H "X-API-Key: local_dev_api_key_change_me" "http://127.0.0.1:8080/v1/metrics?tenant_id=acme"
curl -H "X-API-Key: local_dev_api_key_change_me" "http://127.0.0.1:8080/metrics"
```

### D. Optional Extractor: ontology-anything

[ontology-anything](https://github.com/gogoymh/ontology-anything) is an open source tool in Rust that reads facts out of text with an LLM. You can use it instead of the built-in extractor. It is off by default. Only the step that reads a passage changes. Everything it finds then goes through the usual checks: the exact quote, the direction, the approved relations, the permissions of the passage, and the held list.

**When to choose it.** If it finds more facts in your own pages than the built-in extractor. In [our tests](./competitor_results.md) with a small local model it found far fewer true facts on company pages. On short sentences it found more, and let more false ones through. Try both on a sample. Stay with the built-in extractor if you want one service less.

**Switch it on**

```bash
KG_FABRIC_EXTRACTOR=ontology_anything
KG_FABRIC_ONTOLOGY_ANYTHING_URL=http://ontology-anything:8080
KG_FABRIC_USE_LIVE_LLM=true                      # the app's own LLM checks the facts
# KG_FABRIC_ONTOLOGY_ANYTHING_TIMEOUT_SEC=300    # for one passage
```

A full example with a local Ollama, pinned to commit `83b10846`:

```bash
docker compose -f docker-compose.yml -f docker-compose.ontology-anything.yml --profile app up -d --build
```

Pages that were read before are not read again. To read them with the new extractor, also change `KG_FABRIC_EXTRACTION_VERSION`.

**Where the text goes.** Passages, their section titles and the names in your ontology go to this one address. The app takes the address only from its own settings, never from a request. It refuses a public address, ignores proxy settings and follows no redirects. From there the text goes to the model that *you* set in the service. Without a config file that is OpenRouter, a cloud service, so set a local model as the example does. The service has no login: do not publish its port. It keeps its latest answers in memory until it restarts.

**Limits**

- If the service is down, too slow, or gives half an answer, the passage counts as failed and the next build reads it again. One case cannot be seen from outside: the service asks its model a second time for missed relations, and if that call fails it only says so in its own log.
- The service reports its LLM calls after it made them, often two for a passage. They count against `KG_FABRIC_LLM_BUDGET_MAX_CALLS`, but the last passages of a build can go a little over the limit. Calls that failed are not reported.
- If both use the same model in one Ollama, give both the same context window (`KG_FABRIC_OLLAMA_NUM_CTX` here, `num_ctx` there). With two sizes, Ollama loads the model again each time the other one calls. The compose example sets both.
- It gets approved classes and relations only, at most 36 relations per passage, those closest to the text. It cannot propose new ones.
- A relation there has one class at each end. If yours allows several, it is told so in words only.
- Facts that it held itself appear in the held list with a reason that starts with `ONTOLOGY_ANYTHING:`. Entities and single values that it held are not shown.

**Licence.** Apache-2.0. It runs as a separate service, and none of its code is in this project.

---

## 6. Production Deployment Guide for Amazon EKS

### Recommended Role-Split EKS Topology
For production enterprise workloads, deploy separate Kubernetes `Deployment` pools from the same container image using `KG_FABRIC_SERVICE_ROLE`:
1. **`kg-fabric-query` Deployment (`--role query --warmup`)**:
   * Serves low-latency `/v1/rag/query`, `/v1/discover`, `/v1/search/*`, and read-only MCP tools.
   * Configure Kubernetes `readinessProbe` on **`GET /readyz`** (port `8080`) and `livenessProbe` on **`GET /healthz`** so newly scaled pods receive zero user traffic until embedding models and `:ChunkCluster` centroids are warm.
   * Autoscale independently (`3–20` replicas) on CPU / request latency (`kg_fabric_route_p95_ms`).
2. **`kg-fabric-ingestion` Deployment / CronJob (`--role ingestion --enable-sync-worker`)**:
   * Isolates CPU/LLM-intensive document parsing (IBM Docling + Presidio), warehouse crawls, `:ChunkCluster` training, and durable `GraphBuildSaga` extraction workers (`1–4` replicas coordinated via `pg_try_advisory_lock` and `kg_sync_jobs` heartbeats) so bulk ETL bursts never contend with query tail latency.
3. **`kg-fabric-governance` Deployment (`--role governance`)**:
   * Hosts `/ui` Governance Console, TBox proposal diffs, `OntologyCompatibilityReport` checks, Cypher blast-radius analysis, and ODCS/OSI/OKF imports behind internal steward SSO (`1–2` replicas).

### Step-by-Step EKS Rollout
1. **Build & Push Pre-Baked Image to Amazon ECR**:
   ```bash
   docker build -t enterprise-kg-ontology-fabric:0.3.0 .
   docker tag enterprise-kg-ontology-fabric:0.3.0 123456789012.dkr.ecr.us-east-1.amazonaws.com/enterprise-kg-ontology-fabric:0.3.0
   docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/enterprise-kg-ontology-fabric:0.3.0
   ```
2. **Provision Least-Privilege EKS IRSA Role** (`neptune-db:ReadDataViaQuery`, `neptune-db:WriteDataViaQuery`, `bedrock:InvokeModel`, `rds-db:connect`, `secretsmanager:GetSecretValue`).
3. **Migrate Aurora PostgreSQL 16 (`pgvector`) Schema & `NOBYPASSRLS` Role**:
   ```bash
   kg-fabric migrate-db --app-role kg_app_user
   ```
4. **Apply Kubernetes Manifests ([`../deploy/eks/`](../deploy/eks/))**:
   ```bash
   kubectl apply -f deploy/eks/deployment-api.yaml
   kubectl apply -f deploy/eks/cronjob-incremental-sync.yaml
   kubectl -n kg-ontology-fabric rollout status deployment/kg-fabric-api
   ```
