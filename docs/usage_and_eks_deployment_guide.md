# Enterprise Usage Guide, Multi-Model Vector Federation, Presidio PII & AWS EKS Deployment

This guide covers:
1. **Microsoft Presidio PII & Secret Redaction** (including protecting technical KG entities from false positives)
2. **How the Service Handles 100s of KBs with Different Embedding Models** (Zero-Re-Embedding Dual-Space Architecture)
3. **Developer & Operator Usage Guide** (Python SDK & FastAPI REST API)
4. **Production Deployment on Amazon EKS** (with Amazon Neptune, Amazon Aurora PostgreSQL `pgvector`, and IRSA)
5. **Enterprise Maturity & Product Improvement Blueprint**

---

## 1. Robust PII & Secret Redaction with Microsoft Presidio

Every chunk hydrated from legacy `pgvector` KBs and every raw document ingested via LlamaIndex passes through [`PresidioPIIRedactor`](../src/enterprise_kg_fabric/pii_redaction.py) **before** embeddings, ontology induction, or graph writes occur.

### Key Capabilities
* **Native Microsoft Presidio Engine (`presidio-analyzer` + `presidio-anonymizer`)**:
  Install the `pii` extra (`pip install "enterprise-kg-ontology-fabric[pii]"` + `python -m spacy download en_core_web_lg`). In production EKS containers ([`Dockerfile`](../Dockerfile)), the spaCy model is **pre-baked** into the Docker image so pods start in private subnets with zero internet egress.
* **Custom Enterprise Secret `PatternRecognizer`s**:
  Stock Presidio detects `PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `US_SSN`, `CREDIT_CARD`, `IBAN_CODE`, and `IP_ADDRESS`. We register additional custom Presidio `PatternRecognizer`s for enterprise secrets:
  * `BEARER_JWT_TOKEN` (HTTP Authorization JWT tokens)
  * `AWS_ACCESS_KEY_ID` (IAM access key identifiers)
  * `PRIVATE_KEY_HEADER` (PEM RSA/EC/OpenSSH private key headers)
  * `GENERIC_API_SECRET` (inline key-value credentials)
* **Technical KG Entity Allow-List Guard (Critical for Knowledge Graphs!)**:
  Standard NLP PII models frequently misclassify technical identifiers as phone numbers or SSNs (e.g., `CVE-2026-9981`, `PCI-DSS-4.0`, `CC-209-Global`, `INC-99421`, `WAF-Shield-Rule-904`, `us-east-1`). `PresidioPIIRedactor` computes protected technical spans **first** and suppresses overlapping PII false positives so your Knowledge Graph topology stays 100% intact.
* **3 Redaction Modes (`PIIRedactionMode`)**:
  1. `REPLACE_TAG` (default): Replaces PII with `<US_SSN>`, `<EMAIL_ADDRESS>`, `<BEARER_JWT_TOKEN>`.
  2. `HMAC_PSEUDONYMIZE`: Uses a KMS-managed HMAC secret key to replace PII with deterministic tokens like `<EMAIL_ADDRESS_a91f3c2d>` — enabling cross-KB graph linking across multiple KBs *without ever storing raw PII in Neo4j/Neptune or `pgvector`*.
  3. `MASK`: Partial masking (`***-**-6789`).

### Example: Configuring Presidio Redaction
```python
from enterprise_kg_fabric import (
    EnterpriseKGOntologyService,
    PIIRedactionMode,
    PresidioPIIRedactor,
)

redactor = PresidioPIIRedactor(
    mode=PIIRedactionMode.HMAC_PSEUDONYMIZE,
    hmac_secret_key="loaded-from-aws-secrets-manager",
    score_threshold=0.70,
    custom_allow_list=["InternalProject-4091"],
)

result = redactor.analyze_and_redact(
    "Contact alice@bank.com (SSN 123-45-6789) regarding CVE-2026-9981 on payment-router-01."
)
print(result.scrubbed_text)
# -> Contact <EMAIL_ADDRESS_...> (SSN <US_SSN_...>) regarding CVE-2026-9981 on payment-router-01.
print(result.redaction_counts)
# -> {'EMAIL_ADDRESS': 1, 'US_SSN': 1}
```

---

## 2. How the Service Handles 100s of KBs with Different Embedding Models

In an enterprise with 100+ existing `pgvector` stores, you will inevitably have **incompatible embedding spaces**:
* SRE KBs (`kb_001..020`): `bge-small-en-v1.5` (`384-dim`)
* FinOps & SecOps KBs (`kb_021..040`, `kb_061..080`): `text-embedding-004` (`768-dim`)
* Customer SLA KBs (`kb_081..100`): `embed-english-v3.0` (`1024-dim`)
* Compliance KBs (`kb_041..060`): `text-embedding-3-large` (`1536-dim`)

**Golden Rule of Vector Math**: You can **never** directly compare a cosine score from a `384-dim` BGE vector against a `1536-dim` OpenAI vector (even with padding/PCA, their latent manifolds and similarity score distributions are incompatible). And re-embedding 50 million legacy chunks into one model is slow and expensive.

`enterprise-kg-ontology-fabric` solves this with a **3-Layer Dual-Space Federation Architecture**:

```text
                       USER QUERY: "Which PCI standard governs payment-router-01?"
                                                |
                   +----------------------------+----------------------------+
                   |                                                         |
                   v                                                         v
+----------------------------------------------------+   +-----------------------------------------+
| A. MULTI-MODEL NATIVE QUERY FAN-OUT                |   | B. UNIFIED CANONICAL ENTITY INDEX       |
|    (`FederatedEmbeddingModelRouter`)               |   |    (`canonical_entity_embeddings`)      |
|                                                    |   |                                         |
| 120 KBs collapse to ONLY 4 distinct model groups:  |   | ONLY extracted canonical entities       |
|  - Group 1: bge-small-en-v1.5 (384d) -> 40 KBs     |   | (~1-3% of total chunk volume!) are      |
|  - Group 2: text-embedding-004 (768d) -> 40 KBs    |   | embedded using ONE enterprise canonical |
|  - Group 3: embed-english-v3.0 (1024d) -> 20 KBs   |   | model (e.g. Amazon Titan v2 / Gecko).   |
|  - Group 4: text-embedding-3-large (1536d) -> 20KB |   |                                         |
|                                                    |   | Used for:                               |
| Embeds query ONCE per model group (4 tiny calls!)  |   |  - Cross-KB Entity Resolution           |
| Searches each group in its OWN native pgvector     |   |  - Seed Entity Matching -> Neo4j/Neptune|
| HNSW index (ZERO chunk re-embedding required!)     |   +-----------------------------------------+
+-------------------------+--------------------------+
                          |
                          v
+--------------------------------------------------------------------------------------------------+
| C. SCALE-INVARIANT RANK-BASED RECIPROCAL RANK FUSION (RRF)                                       |
|    RRF_score(chunk) = SUM_channel [ 1 / (60 + rank_in_channel) ]                                 |
|    Uses ONLY rank positions (1st, 2nd, 3rd) across each model group + BM25, completely           |
|    eliminating raw cosine scale bias between OpenAI, Cohere, BGE, and Gemini embeddings!         |
+--------------------------------------------------------------------------------------------------+
```

1. **Ontology Induction (Intra-KB Native Space)**: `SubLinearVectorCentroidSampler` runs K-Means++ medoid & boundary outlier sampling **inside each KB's native vector space** (`384d`, `768d`, `1024d`, `1536d`). No cross-KB vector comparison is needed during centroid sampling!
2. **Chunk Retrieval (Zero-Re-Embedding Multi-Model Fan-Out)**: `FederatedEmbeddingModelRouter` groups all 120 KBs by `(embedding_model_id, embedding_dim)` (usually only 3–5 distinct models), embeds the query once per model family in parallel (`<20ms`), searches each family's native `pgvector` HNSW index, and merges results via **scale-invariant rank-based RRF**.
3. **Cross-KB Entity Resolution (Tiny Canonical Entity Space)**: Only extracted entities (e.g., 5,000 canonical nodes instead of 5,000,000 raw chunks) are embedded with one canonical enterprise embedding model into `canonical_entity_embeddings` for Cross-KB deduplication.

---

## 3. Usage Guide (CLI, Environment Matrix, REST API & MCP)

### A. Running Locally (`kg-fabric` CLI or Docker Compose)
```bash
cd enterprise-kg-ontology-fabric

# 1. Start local PostgreSQL 16 (pgvector) + Neo4j 5 via Docker Compose
docker compose up -d --wait

# 2. Initialize/migrate all 9 RLS tables + provision least-privilege NOBYPASSRLS role
export PGVECTOR_DSN="postgresql://kg_admin:local_dev_only@127.0.0.1:5434/enterprise_kg_fabric"
export KG_FABRIC_APP_ROLE_PASSWORD="change_me_rls_password"
kg-fabric migrate-db --app-role kg_app_user

# 3. Start co-hosted FastAPI REST + HTTP MCP (/mcp) + Governance Console (/ui)
export PGVECTOR_DSN="postgresql://kg_app_user:change_me_rls_password@127.0.0.1:5434/enterprise_kg_fabric"
export NEO4J_URI="bolt://127.0.0.1:7688"
export NEO4J_PASSWORD="local_dev_only"
export KG_FABRIC_EMBEDDING_PROVIDER="ollama"                # hash | ollama | sentence_transformers | gemini | openai | bedrock
export KG_FABRIC_EMBEDDING_MODEL="nomic-embed-text"
export KG_FABRIC_EXTRA_EMBEDDING_MODELS="all-MiniLM-L6-v2=sentence_transformers:all-MiniLM-L6-v2:384,bge-small-en-v1.5=sentence_transformers:BAAI/bge-small-en-v1.5:384"
export KG_FABRIC_AUTH_MODE="api_key"                        # none (loopback only) | api_key | jwt | custom
export KG_FABRIC_API_KEYS="local_dev_api_key_change_me"
kg-fabric serve --host 127.0.0.1 --port 8080 --enable-sync-worker

# 4. Or launch standalone stdio MCP (27 tools, HTTP & FastMCP parity)
kg-fabric mcp --transport stdio
```

### B. Key Production Environment Variables
| Variable | Values / Format | Purpose |
| :--- | :--- | :--- |
| `KG_FABRIC_EMBEDDING_PROVIDER` | `hash` (default) · `ollama` · `sentence_transformers` · `gemini` · `openai` · `bedrock` | Selects primary chunk & canonical entity embedding provider (`KG_FABRIC_EMBEDDING_MODEL` overrides model name) |
| `KG_FABRIC_EXTRA_EMBEDDING_MODELS` | JSON map or `alias=provider:model[:dim],...` | Registers secondary native query encoders on standalone `kg-fabric serve` (`KG_FABRIC_AUTO_RESOLVE_MODELS=true` also auto-resolves known HuggingFace/Ollama/OpenAI/Bedrock/Gemini model IDs) |
| `KG_FABRIC_EXISTING_KB_STORAGE` | `reference` (default) · `copy` | `reference` stores lightweight pointer rows (`92.8%` payload reduction at 2.1M rows) and queries legacy `pgvector` tables in place; sync deltas via `POST /v1/kbs/sync-legacy` or MCP `register_vector_kbs(sync_legacy=true)` |
| `KG_FABRIC_FANOUT_MAX_KBS` | Integer (`16` default, `0` = all) | Routes queries via Neo4j `:ChunkCluster` centroids to the best-matching KBs per model family |
| `KG_FABRIC_USE_LIVE_LLM` | `false` (default) · `true` | Enables concurrent structured LLM extraction (`KG_FABRIC_LLM_PROVIDER=ollama\|anthropic\|gemini\|openai\|bedrock`, `KG_FABRIC_LLM_CONCURRENCY=8`), LLM ontology induction, and writer-gated `synthesize_with_llm` |
| `KG_FABRIC_AUTH_MODE` | `none` (loopback only) · `api_key` · `jwt` · `custom` | Pure-ASGI authentication mode (unknown values fail closed) |
| `KG_FABRIC_JWT_SECRET` / `KG_FABRIC_JWKS_URL` | `>=32B` HS256 secret **or** OIDC JWKS URL + `KG_FABRIC_JWT_ISSUER` + `KG_FABRIC_JWT_AUDIENCE` | Verifies tenant-scoped & platform-admin JWTs (non-blocking `to_thread` JWKS fetch) |
| `KG_FABRIC_ALLOWED_LEGACY_TABLES` | Comma-separated `schema.table` globs (e.g. `public.legacy_*`) | Fail-closed allowlist required before reading physical `EXISTING_PGVECTOR_KB` tables |
| `KG_FABRIC_PG_DSN_ALIASES` | JSON map `{"analytics_replica": "postgresql://..."}` | Multi-DB PostgreSQL DSN aliases for federated legacy `pgvector` overlays |
| `PII_REDACTION_MODE` / `PII_HMAC_SECRET_KEY` | `replace_tag` · `hmac_pseudonymize` · `mask` | Controls Presidio PII transformation across both raw ingest and legacy hydration |

### C. REST API Workflow (`curl`)
```bash
AUTH="-H 'X-API-Key: local_dev_api_key_change_me'"

# 1. Ingest raw Markdown/table docs (Presidio PII scrubbing + Contextual Retrieval chunking)
curl -X POST http://127.0.0.1:8080/v1/documents/ingest \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{
    "documents": [{
      "doc_id": "runbook_payments",
      "kb_id": "kb_001_sre",
      "tenant_id": "acme",
      "domain_tag": "sre",
      "title": "Payments Topology",
      "acl_groups": ["public"],
      "content": "# Core Topology\npayment-router-01 depends on aurora-ledger-01 and is deployed in primary eu-central-1."
    }]
  }'

# 2. Induce & align enterprise ontology (TBox) across all registered KBs
curl -X POST http://127.0.0.1:8080/v1/ontology/induce \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "tbox_version": "1.0.0"}'

# 3. Enqueue async Knowledge Graph build (returns 202 immediately; 409 on duplicate active tenant job)
curl -X POST http://127.0.0.1:8080/v1/jobs/build \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "incremental": true, "validate_shacl": true}'

# 4. Per-concept ontology governance review (approve / reject / merge) + audit log
curl -X POST http://127.0.0.1:8080/v1/ontology/review \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "concept_kind": "CLASS", "concept_name": "ServiceMeshProxy", "action": "approve", "reason": "Verified"}'

# 5. Pre-flight answerability check + Adaptive 5-Route Hybrid GraphRAG query (HippoRAG 2 + MMR + DRIFT)
curl -X POST http://127.0.0.1:8080/v1/rag/check-answerable \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "query": "Which compliance standards govern payment-router-01?"}'

curl -X POST http://127.0.0.1:8080/v1/rag/query \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "acme",
    "query": "Which compliance standards govern the downstream database of payment-router-01?",
    "max_graph_hops": 3,
    "use_adaptive_routing": true,
    "enable_bipartite_passage_ppr": true,
    "enable_mmr_diversity": true
  }'

# 6. Ingest Databricks Unity Catalog / Snowflake / dbt manifest.json structured metadata
curl -X POST http://127.0.0.1:8080/v1/catalog/ingest \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{
    "tenant_id": "acme",
    "kb_id": "kb_databricks_uc",
    "platform": "databricks",
    "tables": [{
      "catalog_name": "prod",
      "schema_name": "payments",
      "table_name": "ledger_txns",
      "columns": [{"name": "customer_id", "data_type": "STRING", "nullable": false}],
      "foreign_keys": [{"from_column": "customer_id", "to_table": "prod.payments.customers", "to_column": "customer_id"}],
      "source_services": ["payment-router-01"],
      "compliance_tags": ["PCI-DSS-4.0"]
    }]
  }'

# 7. Quality scorecard (0-100), Prometheus metrics, Governance UI, and GDPR tenant purge
curl -H "X-API-Key: local_dev_api_key_change_me" "http://127.0.0.1:8080/v1/quality/report?tenant_id=acme"
curl -H "X-API-Key: local_dev_api_key_change_me" "http://127.0.0.1:8080/metrics"
# Open Governance Console in browser: http://127.0.0.1:8080/ui
```

---

## 4. Production Deployment Guide for Amazon EKS

### Architecture on AWS
* **Compute**: Amazon EKS (managed node groups or Karpenter) running:
  * `kg-fabric-api` Deployment (stateless FastAPI + MCP + pre-baked Presidio, autoscaled 3–15 pods via HPA)
  * `kg-fabric-incremental-sync` CronJob (or built-in `--enable-sync-worker` coordinated via `pg_try_advisory_lock` + partial unique active-job index + `heartbeat_at` leases)
* **Graph Store**: **Amazon Neptune Database** or **Amazon Neptune Analytics** (OpenCypher over HTTPS `:8182`, authenticated via EKS IRSA SigV4 — zero static passwords) or **Neo4j 5 Enterprise**.
* **Vector & Control-Plane Store**: **Amazon Aurora PostgreSQL 16 (`pgvector` 0.7+ HNSW + GIN + `NOBYPASSRLS` RLS)** with RDS Proxy.
* **LLM & Embeddings**: **Amazon Bedrock** (`Claude` / `Nova` + `amazon.titan-embed-text-v2:0`), **Google Gemini**, **OpenAI**, or local **`sentence-transformers`**.

### Step-by-Step EKS Deployment
1. **Build & Push Pre-Baked Image to Amazon ECR**:
   ```bash
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin 123456789012.dkr.ecr.us-east-1.amazonaws.com
   docker build -t enterprise-kg-ontology-fabric:0.3.0 .
   docker tag enterprise-kg-ontology-fabric:0.3.0 123456789012.dkr.ecr.us-east-1.amazonaws.com/enterprise-kg-ontology-fabric:0.3.0
   docker push 123456789012.dkr.ecr.us-east-1.amazonaws.com/enterprise-kg-ontology-fabric:0.3.0
   ```

2. **Create EKS IRSA Role (`eks-kg-ontology-fabric-role`)** with least-privilege permissions:
   * `neptune-db:ReadDataViaQuery`, `neptune-db:WriteDataViaQuery` (scoped to your Neptune cluster ARN)
   * `bedrock:InvokeModel` (scoped to embedding & extraction model ARNs)
   * `rds-db:connect` (for Aurora PostgreSQL IAM auth)
   * `secretsmanager:GetSecretValue` (for `PII_HMAC_SECRET_KEY`, JWT/JWKS config, and DSNs via External Secrets Operator)

3. **Initialize Aurora PostgreSQL `pgvector` Schema & `NOBYPASSRLS` Role**:
   Run `kg-fabric migrate-db --app-role kg_app_user` once as the DB admin role (creates all 7 RLS-enforced tables, partial unique active-job index, HNSW/GIN indexes, and least-privilege runtime grants).

4. **Apply Kubernetes Manifests**:
   ```bash
   kubectl apply -f deploy/eks/deployment-api.yaml
   kubectl apply -f deploy/eks/cronjob-incremental-sync.yaml

   # Verify rollout and health
   kubectl -n kg-ontology-fabric rollout status deployment/kg-fabric-api
   kubectl -n kg-ontology-fabric get hpa,ingress,cronjob
   ```

---

## 5. Production Readiness Status (`v0.3.0`) & Hyperscale Extension Notes

All 8 foundational enterprise capabilities are **implemented and verified in `v0.3.0`**, with clear scaling guidance for hyperscale (`500K–5M+` chunk) deployments:

| # | Enterprise Capability | Status in `v0.3.0` | Scaling Envelope / Hyperscale Extension (`500K+` Chunks) |
| :--- | :--- | :--- | :--- |
| **1** | **Document & Entity-Level ABAC + Kernel RLS + Live Grant Sync** | **Shipped & live-verified** (`NOBYPASSRLS` 7 tables, Neo4j/Neptune ABAC before `LIMIT`, community ACL stripping, dynamic ACL narrowing on delete, plus zero-re-extraction `POST /v1/acls/sync`) | Scales linearly via `GIN(acl_groups)` + `TEXT INDEX` |
| **2** | **Incremental CDC Sync, Legacy Overlay & Warehouse Auto-Ontology** | **Shipped & live-verified** (SHA-256 watermarks, `updated_at_column` cursors, `KG_FABRIC_PG_DSN_ALIASES`, Databricks OAuth M2M + `updated_since_ms`, Snowflake RS256 Key-Pair JWT + `LAST_ALTERED`, SQL Query-History miner `POST /v1/catalog/mine-sql-history`, `column_graph_mode="key_and_tagged"`) | Attach Debezium / AWS DMS → SQS for sub-second streaming CDC across 500+ source tables |
| **3** | **Dead-Letter Queue (DLQ), Circuit Breaker & Atomic Multi-Replica Jobs** | **Shipped & live-verified** (`kg_dlq_chunks`, `AsyncCircuitBreaker`, partial unique active-job index, `heartbeat_at` leases, `0ms` cancel, post-extract retraction) | Production-ready across EKS replicas |
| **4** | **Human-in-the-Loop (HITL) Ontology Governance & Writable `/ui`** | **Shipped & live-verified** (`POST /v1/ontology/review` `approve`/`reject`/`merge`, immutable `GET /v1/ontology/audit`, writable `/ui` console) | Add Slack/Jira approval webhooks for regulated CAB workflows |
| **5** | **HippoRAG 2 Bipartite PPR, Hub-Fanout Gate, MMR & Neptune OpenCypher 9** | **Shipped & live-verified** (Neo4j 5 `COUNT { ... } <= 30` & strict Amazon Neptune OpenCypher 9 `OPTIONAL MATCH` Hub-Fanout Gate, bipartite entity–passage PPR + `fetch_chunks_by_ids`, Multi-Seed MMR, `HYBRID_DRIFT`) | Ready up to `1M+` chunks on the query plane (soak-test live AWS Neptune cluster before EKS cutover) |
| **6** | **HNSW-Backed Incremental ER & Decoupled Leiden Communities** | **Shipped & live-verified** (`O(delta * K)` HNSW candidate ER via `get_entities_by_ids` with zero full-graph RAM load, `max_inline_community_entities` ceiling + out-of-band `POST /v1/graph/communities/refresh`, bounded SHACL validation) | Offload `POST /v1/graph/communities/refresh` to scheduled batch pods or Neo4j GDS / Spark above 25K+ entities |
| **7** | **Multi-Tenant Isolation & Zero-Residue GDPR Purge** | **Shipped & live-verified** (`DELETE /v1/documents/{kb}/{doc}`, `/v1/kbs/{kb}`, `/v1/tenants/{tid}` across Postgres + Neo4j/Neptune) | Production-ready; pair with per-tenant KMS keys if required |
| **8** | **Quality Scorecard, Eval Lift Harness & Prometheus/OTel** | **Shipped & live-verified** (`GET /v1/quality/report` `0–100`, `POST /v1/eval/run`, `GET /metrics`, OpenTelemetry spans) | Front multi-pod EKS deployments with Redis/API Gateway rate limiting & Prometheus scrape aggregation |
