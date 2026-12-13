# Enterprise Multi-KB Automated Ontology & Knowledge Graph Fabric (`enterprise-kg-ontology-fabric` v0.3.0)

An enterprise-grade **Python SDK, CLI (`kg-fabric`), and self-hostable FastAPI + MCP microservice** that automatically induces, aligns, and governs **formal domain ontologies (W3C OWL 2 / SHACL TBox)** and **bi-temporal, ABAC-trimmed knowledge graphs (ABox)** across **heterogeneous PostgreSQL `pgvector` embedding stores** (`384d` / `768d` / `1024d` / `1536d`), **multimodal/raw document streams**, and **structured enterprise data platforms (`Databricks Unity Catalog`, `Snowflake INFORMATION_SCHEMA / ACCOUNT_USAGE`, `dbt manifest.json`)**, backed by **PostgreSQL 16 (`pgvector` + RLS)**, **Neo4j 5 / Amazon Neptune (`openCypher`)**, **HippoRAG 2 PPR**, **Leiden/Louvain Global Search**, **Microsoft Presidio PII**, **IBM Docling**, **Automated KG Quality Scorecard**, and co-hosted **FastAPI + MCP (`2025-11-25`)**.

> **Dual-Mode Distribution**: Use it **as a Python library/CLI** embedded into your existing Python/ADK/LangGraph/FastAPI apps **OR clone & self-host** the full containerized service via `docker compose --profile app up -d --build` or Amazon EKS (`deploy/eks/`).

---

## Documentation Hub

* **[Multi-GB (`10.24 GB` / `2.12M`-Passage / `251`-KB / `3`-Model) Black-Box CLI, REST & MCP `HotpotQA` Benchmark Report](./docs/multigb_hotpotqa_benchmark_results.md)** & **[Harness (`examples/live_docker_multigb_hotpotqa_federated_benchmark.py`)](./examples/live_docker_multigb_hotpotqa_federated_benchmark.py)** — Frozen-hash (`47df320fa32c...`), zero-SDK-import black-box evaluation driving `kg-fabric migrate-db` and a standalone `kg-fabric serve` subprocess (`kg_app_user` `NOBYPASSRLS` + JWT auth) over HTTP REST (`/v1/...`) and MCP JSON-RPC (`POST /mcp`) across **`10.238 GB` (`2,119,445` passages, `251` KBs, `21,201` Neo4j `:ChunkCluster` centroids, and `3` incompatible neural embedding models: `nomic-embed-text`, `all-MiniLM-L6-v2`, `bge-small-en-v1.5`)**: Reference-Mode pointer payload **`611.53 MB` vs `8,440.81 MB` source tables (`92.76%` reduction, `9,018 rows/s`)**, unmodified `HotpotQA` validation (`n = 60`: `30 bridge + 30 comparison`) Supporting-Article Recall@5 **`24.2% -> 59.2%` (`+35W / 0L`, $p = 5.82 \times 10^{-11}$)**, All-Supporting-Articles `SupEM@5` **`6.7% -> 31.7%` (`4.75x`, `+15W / 0L`, McNemar $p = 0.000061$; cross-model subset `0.0% -> 35.0%`, $p = 0.000122$)**, live `qwen3:8b` Answer EM **`26.7% -> 43.3%` (`+13W / 3L`, McNemar $p = 0.0213`)** and Answer F1 **`33.1% -> 56.4%` (`+21W / 5L`, sign $p = 0.0025`)** at identical warm `p50` latency (`1.80 s` vs `1.86 s`), with all 5 Answer F1 losses and `Grade B` quality findings reported verbatim.
* **[How the App Works — Plain-Spoken End-to-End Explainer](./docs/how_the_app_works.md)** — Clear walkthrough of what `enterprise-kg-ontology-fabric` solves, how `tenant_id` vs `__shared__` vs `Domain / Subdomain` vs `acl_groups` compose, how data flows across all 5 planes (Reference-Only `pgvector` overlay, Topic Clusters, Git-like Ontology Proposals & OKF bundles, Bi-Temporal KG construction, and Adaptive 5-Route GraphRAG), local Docker + Ollama quickstart, and practical operational limits.
* **[Interactive Design & Architecture Explorer (HTML)](./docs/design_and_architecture.html)** — Self-contained visual walkthrough of the 6-stage pipeline, SVG topology, Adaptive 5-Route Query Router simulator (`HYBRID_DRIFT`, HippoRAG 2 Bipartite PPR, Leiden Global, Safe Cypher, Fast Vector), Multi-Tenant Security & Concurrency matrix, and storage/REST/27-MCP catalog.
* **[Architecture, Algorithms & Explainer Guide](./docs/architecture_and_explainer_guide.md)** — Deep dive into Sub-Linear Vector Centroid Sampling, Contextual Chunking, `O(N)` Token-Blocked Entity Resolution, `SiblingCollisionGuard`, Bi-Temporal Functional Edges, W3C OWL/SHACL Validation, HippoRAG 2 Bipartite Passage–Entity PPR, MMR Diversification, and `HYBRID_DRIFT`.
* **[Usage, Multi-Model Vector Federation, Presidio PII & AWS EKS Deployment Guide](./docs/usage_and_eks_deployment_guide.md)** — End-to-end CLI/SDK/REST/MCP usage, environment configuration matrix, Multi-Model Vector Federation, Microsoft Presidio PII modes, Amazon EKS manifests (`deploy/eks/`), and Hyperscale Architecture Notes.
* **[Local Ollama (`qwen3:8b` + `nomic-embed-text`) E2E Usability & Large-Corpus Benchmark Report](./docs/ollama_large_corpus_test_setup_and_results.md)** — Complete reproduction guide, multi-tenant + `__shared__` + 3-level `Domain → Subdomain` topology diagram, stage-by-stage latencies, full 288-sentence public `DFKI-SLT/conll04` ablation (`0.229 → 0.431` F1), `2,986`-chunk paired 36-query retrieval results (`94.4%` vs `77.8%` Recall@5, wins/losses, Wilson 95% CIs, McNemar $p$-values), verbatim `KGQualityAuditor` warnings (`75.66 Grade B`), and all 10 production defects caught and fixed.
* **[Large-Corpus 54-Article, 6-Domain, 18-Subdomain (`2,986` Chunk, `24`-KB) Live Ollama Usability & Paired Retrieval Benchmark](./examples/live_docker_ollama_large_corpus_usability.py)** — Frozen-hash (`f64920fcb8b1...`) live Docker PostgreSQL 16 (`kg_app_user` `NOBYPASSRLS`) + Neo4j 5 + local Ollama (`qwen3:8b` + `nomic-embed-text`) evaluation over `54` full-text Wikipedia articles (`1,233,981` chars → `2,935` chunks embedded at `79.8 chunks/s` across 6 domains and 18 subdomains up to 3 levels deep), 4 OKF bundles, and a 6-table SQLite schema (`24` KBs across 2 isolated tenants + `__shared__` and 4 ABAC groups): extracts `535` canonical entities & `653` active edges (`0` DLQ, SHACL `true`, `21` Neo4j `domain_path`s), clusters `2,986` chunks into `47` `qwen3:8b`-summarized topics (`46.2s`), round-trips a `135`-file (`109 KB` `.zip`) 5-subdomain `finance` OKF export with `0` unresolved links (`11.2s`), and improves 36-query all-target Recall@5 from `77.8%` (Vector+BM25, 95% CI `[61.9%, 88.3%]`) to **`94.4%`** (4-Path GraphRAG, 95% CI `[81.9%, 98.5%]`; `7` wins vs `1` loss, McNemar two-sided $p = 0.0703$; mean concept recall `90.3% → 97.7%`).
* **[Live Docker + Local Ollama (`qwen3:8b` + `nomic-embed-text`) Full Usability Suite](./examples/live_docker_ollama_qwen_full_usability_e2e.py)** — Exercises all 8 enterprise workflows end-to-end with zero cloud API keys against Docker PostgreSQL 16 (`kg_app_user` `NOBYPASSRLS`), Neo4j 5, and local Ollama (`qwen3:8b` + `nomic-embed-text`): cross-tenant `__shared__` KB RLS kernel audit, hierarchical `enterprise_finance` (`finance` → `finance/billing`, `finance/treasury`) OKF bundle, live `qwen3:8b` ontology induction + natural-language steward review comment revision + 3-way merge, grammar-constrained JSON KG extraction, neural topic cluster summarization + `/v1/discover`, 4-path Hybrid GraphRAG + hierarchical `domain_filter`, live `qwen3:8b` LLM-as-a-Judge quality scorecard (`93.58 Grade A`, `1.00` faithfulness), and scoped `KB -> OKF` `.zip` export + clean round-trip re-import (`18/18` checks in `79.54s`).
* **[Simulated Warehouses, Real Schemas: Connector Fidelity + Retrieval Ablation](./examples/live_docker_simulated_warehouses_real_schemas_ablation.py)** — No cloud accounts needed. Serves the real schemas of BIRD mini-dev, Spider dev and Chinook (19 databases, 113 tables, 761 columns, 108 foreign keys) through a fake Databricks Unity Catalog REST API (OAuth M2M + pagination), a stub Snowflake driver and the real SQLite connector, so the actual crawlers run end to end (crawl matched the source exactly on all three). On 502 held-out real questions at top-5: gold-table recall 70.0% for schema text alone, 79.2% with induced ontology documents, 87.8% with GraphRAG; multi-table questions with every table found 34.0% / 48.1% / 70.5%. Mining the other half's SQL as query history added nothing on these schemas, where foreign keys are already declared. Full numbers: `simulated_warehouse_ablation_report.json`.
* **[10,000+ Chunk Volume & 3-Way SOTA Retrieval Ablation Benchmark](./examples/live_docker_10k_volume_and_retrieval_ablation.py)** — Live Docker PostgreSQL 16 (`NOBYPASSRLS`) + Neo4j 5 + real `all-MiniLM-L6-v2` embeddings benchmark across `10,104` chunks (31 Wikipedia articles across 8 heterogeneous legacy tables + 2,770 enterprise docs) comparing Vector+BM25 vs. Entity-Only GraphRAG vs. HippoRAG 2 Bipartite PPR + MMR + `HYBRID_DRIFT`.
* **[Large-Scale All-Surface Verification (Real Embeddings + RS256 JWKS + Multi-Replica)](./examples/live_docker_large_scale_all_surfaces_e2e.py)** — Exercises all 6 surfaces live (CLI, `NOBYPASSRLS`, real `all-MiniLM-L6-v2`, 31 Wikipedia articles, RS256 OIDC/JWKS server, 2 Uvicorn pods with 10× job burst, 20-case eval lift, `88.26 (A-)` quality scorecard, and 15-tool HTTP + `stdio` MCP).
* **[Live Docker v0.3.0 Adversarial & RLS Verification](./examples/live_docker_v03_full_verification.py)** — Full live-Docker security verification (JWT, anti-smuggling, ABAC, legacy allowlist, `pg_try_advisory_lock`, `KGQualityAuditor`, and cold-start hydration).
* **[Live Docker Messy Cross-KB Benchmark](./examples/live_docker_messy_enterprise_test.py)** & **[120-KB Enterprise Scale Simulation](./examples/simulate_120_kbs_end_to_end.py)**.

---

## Key Capabilities (`v0.3.0`)

Designed to **reuse proven industry libraries** when installed while providing deterministic zero-dependency offline fallbacks for air-gapped CI & tests:

| Capability | Module / Surface | Library / Standard |
| :--- | :--- | :--- |
| **Structured-Output LLM Extraction + Local Ollama Support** | `llm_extractor.py`, `vector_clustering.py` | Native `ollama` (`/api/chat` grammar-constrained JSON `format` + `think: False` + `OllamaEmbeddingProvider` `/api/embed` fail-loud), `google-genai` (Gemini), `openai`, `anthropic` (Claude), `boto3` (AWS Bedrock Converse), `AsyncCircuitBreaker`, concurrent `extract_batch_async` |
| **HippoRAG 2 Bipartite Passage–Entity PPR + Hub-Fanout Gate** | `graph_analytics.py`, `rag_engine.py`, `POST /v1/search/ppr`, MCP `search_ppr_subgraph` | `networkx.pagerank` (`max_iter=150` + sparse fallback), bipartite entity–passage random walk with dense-sparse reset & `fetch_chunks_by_ids` provenance recovery, plus `O(1)` Neo4j degree-header Hub-Fanout Gate (`COUNT { (b)-[:KG_RELATION]-() } <= 30`) |
| **Microsoft GraphRAG Leiden Global + `HYBRID_DRIFT` Search** | `graph_analytics.py`, `adaptive_router.py`, `POST /v1/search/global`, MCP `query_global_communities` | Build-time persisted `leidenalg` + `python-igraph` / `networkx` Louvain communities with ABAC entity stripping; `HYBRID_DRIFT` primes macro themes and drills down into local entities & passages |
| **Adaptive 5-Route Router + Multi-Seed MMR & Cross-Encoder Reranker** | `adaptive_router.py`, `rag_engine.py`, `llama_index_bridge.py` | `sentence-transformers` (`CrossEncoder` + batched `encode`), Maximal Marginal Relevance ($\lambda=0.78$) + multi-entity seed coverage anti-starvation, and Contextual Retrieval `[Domain \| KB \| Section]` chunk headers |
| **Multi-Tenant Auth, Fail-Closed RLS, Shared KBs (`__shared__`) & ABAC** | `auth.py`, `adapters/pgvector_store.py`, `adapters/graph_stores.py` | Pure-ASGI JWT (`>=32B` HS256 or OIDC/JWKS RS256/ES256 requiring `iss`+`aud`), API Key, BYOA hooks, bounded rate limiter (`429`), PostgreSQL 16 `NOBYPASSRLS` RLS (9 tables + read-shared / write-protected `SHARED_TENANT_ID = "__shared__"` reference KBs), Neo4j `READ_ACCESS` sessions, hierarchical `domain_filter`, end-to-end `caller_acl_groups` |
| **4-Dimension Ontology & KG Quality Scorecard** | `quality_auditor.py`, `GET /v1/quality/report`, MCP `audit_kg_quality` | W3C `pyshacl`, schema utilization, domain/range compliance, sampled faithfulness (deterministic or writer/admin-gated LLM-as-a-Judge), ER duplicate/over-merge detection, orphan/GCC/modularity metrics + Vector-vs-GraphRAG lift in `POST /v1/eval/run` |
| **Multimodal, Tabular & Multi-DB Legacy Vector Federation** | `multimodal_ingestor.py`, `adapters/pgvector_store.py`, `vector_clustering.py` | **IBM Docling** (`DocumentConverter`), Markdown/CSV table-to-triples parser, batched neural encoding (`embed_batch`), `O(N)` token-blocked ER, concurrent native-vector RRF fan-out across allowlisted legacy tables & `KG_FABRIC_PG_DSN_ALIASES` |
| **Persistent Multi-Pod TBox, Atomic Async Jobs/DLQ & Sync Worker** | `adapters/pgvector_store.py`, `service.py` | PostgreSQL `enterprise_tbox_registry`, `kg_sync_jobs` (partial unique active-tenant index + distributed `heartbeat_at` leases + `0ms` cancel), `kg_dlq_chunks`, multi-replica `pg_try_advisory_lock` sync worker, `DELETE` & GDPR purge APIs |
| **Schema-to-Domain-Ontology Inducer & Auto-Hydrating Connectors** | `schema_ontology_inducer.py`, `catalog_ingestor.py`, `POST /v1/catalog/induce-ontology`, `POST /v1/catalog/connectors`, `POST /v1/catalog/connectors/{id}/sync`, MCP `induce_ontology_from_schema` | W3C Direct Mapping / BootOX relational-to-OWL induction (`DOMAIN_ENTITY`, `FACT_EVENT`, `SCD_ENTITY`, M:N `ASSOCIATIVE_JOIN_RELATION`, `SKIPPED_STAGING`), abbreviation/plural normalization (`dim_customers` + `cust_master` → `EnterpriseCustomer`), implicit FK → semantic functional ObjectProperties (`BILLED_TO_CUSTOMER`), shared-PK `SUBCLASS_OF`, dbt/Cortex semantic-first overrides (`0.99`), plus live **Databricks, Snowflake, PostgreSQL & SQLite** auto-hydration with scheduled **schema-drift retraction** |
| **Structured Data Platform Auto-Ontology (Databricks / Snowflake / dbt + SQL Miner)** | `catalog_ingestor.py`, `domain_packs.py`, `POST /v1/catalog/ingest`, `POST /v1/catalog/dbt-manifest`, `POST /v1/catalog/mine-sql-history`, MCP `ingest_data_platform_catalog` | Compiles **Databricks Unity Catalog** (OAuth 2.0 M2M + `updated_since_ms`), **Snowflake `INFORMATION_SCHEMA` / `ACCOUNT_USAGE`** (RS256 Key-Pair JWT + `LAST_ALTERED`), **`dbt manifest.json`**, and **SQL Query-History implicit joins & CTAS/INSERT/MERGE lineage** (`sqlglot` + regex fallback) with `column_graph_mode` (`all` \| `key_and_tagged` \| `none`) pruning into the unified Layer-0 TBox & cross-plane bridges |
| **Hyperscale HNSW ER, Decoupled Leiden & Live Zero-Re-Extract ACL Sync** | `service.py`, `adapters/graph_stores.py`, `POST /v1/graph/communities/refresh`, `POST /v1/acls/sync` | `O(delta * K)` HNSW-backed incremental ER (`get_entities_by_ids`, zero full-graph RAM load), bounded/decoupled Leiden community refresh, in-place zero-re-extraction Okta/Entra/Unity Catalog/Snowflake ACL grant sync, and strict **OpenCypher 9** Amazon Neptune dialect parity |
| **Reference-Only Storage of Existing KBs** | `adapters/pgvector_store.py` | Registered pgvector tables are not copied: the fabric keeps pointer rows and reads text and vectors from the source table by primary key. Rows deleted at the source are retracted (refused above `KG_FABRIC_MAX_SOURCE_DELETE_FRACTION`) |
| **Topic Clusters & One-Call Discovery** | `chunk_clusters.py`, `POST /v1/search/clusters`, `POST /v1/discover`, MCP `discover_knowledge` / `search_topic_clusters` | Spherical k-means over source vectors, no LLM needed; clusters never mix ACLs and follow ACL syncs. Also routes each query to the best-matching KBs (`KG_FABRIC_FANOUT_MAX_KBS`) and ranks hits from different embedding models in one space |
| **Expert-Seeded Ontology & Measured Extraction** | `POST /v1/ontology/seed`, `llm_extractor.py`, `examples/score_llm_extraction_on_labelled_data.py` | Seed classes and relations with descriptions; the prompt explains them to the model. CoNLL04 relaxed F1 (`288` sentences, `406` facts): `claude-haiku-5-5` 0.60–0.63, `qwen2.5:14b` 0.46, `qwen2.5:7b` 0.44, native Ollama `qwen3:8b` (`think: False` + flat JSON schema) 0.431 (`1.2%` out-of-ontology predicates vs `17.8%` on `qwen2.5:7b`). Search on 1M MS MARCO passages in 200 KBs: MRR@10 0.32 (see `CHANGELOG.md`) |
| **Ontology Change Proposals, Blast Radius & Data Contracts** | `ontology_governance.py`, `/v1/ontology/proposals`, `/v1/ontology/blast-radius`, `/v1/contracts/ingest`, MCP `propose_ontology_changes` / `get_ontology_proposals` / `merge_ontology_proposal` / `close_ontology_proposal` / `check_ontology_blast_radius` / `ingest_data_contract` | Ontology edits go through a reviewed proposal (diff, comments, admin merge). Before a class or relation is retired, targeted Cypher subgraphs compute the blast radius (tables, columns, contracts, owner teams) under the caller's ACLs; in-use concepts must be relinked, and relinking moves the graph entities and the Postgres entity index together. ODCS v3 and OSI semantic models import as proposals; OSI export round-trips |
| **Open Knowledge Format (OKF v0.2/v0.3) Domain & Subdomain Bundles** | `okf_bundles.py`, `GET /v1/okf/builtin`, `POST /v1/okf/ingest`, `GET /v1/ontology/export.okf.json`, `GET /v1/ontology/export.okf.zip`, MCP `ingest_okf_bundle` / `export_okf_bundle` | Bidirectional Git-native Markdown knowledge bundles with nested `domains/<domain>/<subdomain>/index.md` progressive-disclosure maps, `extends:` → `SUBCLASS_OF` (`rdfs:subClassOf`) class specialization & property inheritance, cross-bundle `okf://<bundle_id>/<path>` links, Neo4j/Neptune `domain_path` + custom `properties_json` persistence, 4 starter domain bundles (`payments_sre`, `healthcare_clinical`, `financial_risk`, `enterprise_finance`), zip-slip/symlink/YAML-alias guards, cross-ACL link narrowing, and scoped `KB -> OKF` export (`domain_prefix`, `kb_ids`, `include_evidence_passages=true`) |
| **Co-Hosted FastAPI + MCP Server (`2025-11-25`)** | `mcp_server.py`, `POST /mcp`, `/mcp/http`, `/v1/mcp/call` | `mcp` v2 (`MCPServer`) & v1 (`FastMCP`) — **27 MCP Tools (100% HTTP + `stdio` parity), 4 Resources, 2 Prompts**, `GET /metrics` (Prometheus), `GET /ui` writable Governance Console |

---

## 1. Why This Exists: Verified Live Docker Comparison (`Vector-Only RAG` vs. `KG Fabric`)

When enterprise knowledge is scattered across siloed vector KBs (SRE runbooks, FinOps ledgers, Compliance audits, SecOps CVE bulletins, CRM contracts), **standard vector search fails on multi-hop cross-KB questions** because no single chunk contains the full chain.

On a messy multi-division audit query (*"If VIP customer `Acme-Global-Bank` escalates an audit, what downstream database, compliance mandates, active CVEs, WAF rules, active cloud region, and active cost center are in its blast radius?"*) across **5 real separate legacy PostgreSQL `pgvector` tables (`384d`, `768d`, `1024d`, `1536d`) + raw Markdown postmortems** on live Docker **PostgreSQL 16 + Neo4j 5**:

| Capability Verified Live on Docker Postgres (`pgvector`) & Neo4j 5 | Baseline Vector-Only RAG | Enterprise Ontology + KG Fabric |
| :--- | :---: | :---: |
| **3-Hop Hidden Cross-KB Blast-Radius Recall** | **`3 / 9` (33%)** | **`9 / 9` (100%)** across all 6 siloed KBs |
| **Cross-KB Entity Resolution** (`"Payment Router 01"` ↔ `payment-router-01`) | None | **Merged** into 1 canonical Neo4j bridge vertex |
| **Stale Fact Filtering** (`us-east-1` & `CC-104-Core` superseded) | Returns conflicting chunks | **Closed** automatically (`t_invalid`) |
| **Bi-Temporal Forensic Time-Travel** (`as_of_iso="2026-06-01"`) | Impossible | **Verified** (recalls `us-east-1` & `CC-104-Core`) |
| **Sibling Canary Isolation** (`payment-router-02`, `PCI-DSS-3.2`, `CVE-2026-9982`) | Pollutes context | **Strictly isolated** (`SiblingCollisionGuard`) |
| **Pre-Ingestion Microsoft Presidio PII Redaction** | Raw PII embedded | **`0` PII leaks** (`CVE`/`PCI`/`CC` preserved) |
| **Incremental SHA-256 Watermark Sync (Pass 2)** | Re-extracts everything | **`100%` unchanged chunks skipped** (`0` delta) |
| **Cold Process Restart Persistence (Zero RAM Cache)** | N/A | **Verified** directly from Postgres + Neo4j disk |
| **W3C OWL 2 / SHACL Conformance (`pyshacl`)** | None | **Passed (`true`)** |

#### 10,104-Chunk Live Volume & 3-Way Retrieval Ablation (Docker Postgres 16 `NOBYPASSRLS` + Neo4j 5 + `all-MiniLM-L6-v2`)
On `10,104` real vector chunks (`31` live Wikipedia articles across `8` heterogeneous `384d–1536d` legacy tables + `2,770` multi-section enterprise documents across `40` KBs → `2,495` entities, `4,460` edges, `239,082` sibling collisions prevented; ingested at `89.1 chunks/sec`, cold KG built at `138.3 chunks/sec`):

| Retrieval Mode (60 Stratified Queries) | Overall Recall | Q1 Direct Factual | Q3 Multi-Entity Comparative | Q4 Macro+Micro (`HYBRID_DRIFT`) | ABAC Zero-Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Hybrid Vector + BM25 RRF Only** | `27.92%` | `70.00%` | `16.67%` | `25.00%` | `100%` |
| **2. Entity-Only GraphRAG (HippoRAG 1)** | `64.72%` | `100.00%` | `88.89%` | `70.00%` | `100%` |
| **3. SOTA HippoRAG 2 Bipartite PPR + MMR + `HYBRID_DRIFT`** | **`71.53%`** *(+43.61 pp vs Vec)* | **`100.00%`** | **`91.11%`** | **`95.00%`** | **`100%`** |

---

## 2. Architecture Overview

> **Interactive Design & Architecture Explorer**: Open [`docs/design_and_architecture.html`](./docs/design_and_architecture.html) in any browser for a self-contained visual walkthrough of the 6-stage pipeline, SVG data-flow topology, Adaptive 4-Path Query Router simulator, Multi-Tenant Security & Concurrency matrix, and full Postgres/Neo4j schema & 25-tool MCP catalog.

```text
+---------------------------------------------------------------------------------------+
| 1. MULTI-KB FEDERATION & LLAMAINDEX RAW DOCUMENT INGESTION                            |
|                                                                                       |
|  [100s of Legacy pgvector KBs]                 [Raw Unstructured Docs: MD/PDF/S3]     |
|   - SRE (384-dim BGE)  | FinOps (768-dim)       - Microsoft Presidio PII Redactor     |
|   - Compliance (1536d) | CRM (1024-dim)         - Technical Entity Allow-List Guard   |
|   - Zero re-embedding of legacy rows            - LlamaIndexHierarchicalNodeParser    |
|                         |                                       |                     |
|                         +-------------------+-------------------+                     |
|                                             v                                         |
|                 PostgreSQL `pgvector` Federation + SHA-256 CDC Watermarks             |
+---------------------------------------------+-----------------------------------------+
                                              |
                                              v
+---------------------------------------------------------------------------------------+
| 2. SUB-LINEAR VECTOR-CLUSTER ONTOLOGY INDUCTION & CROSS-KB ALIGNMENT (TBox)           |
|                                                                                       |
|  - SubLinearVectorCentroidSampler: K-Means++ medoids + boundary outliers per KB       |
|  - AutomatedOntologyInducer: Aligns synonyms across divisions into Layer-0 anchored   |
|    `EnterpriseCompiledTBox` (`APPROVED` vs `QUARANTINED_CANDIDATE` Two-Bucket model)  |
|  - OWLSHACLCompiler: Compiles W3C OWL 2 / RDFS / SHACL `.ttl` & validates with pyshacl|
+---------------------------------------------+-----------------------------------------+
                                              |
                                              v
+---------------------------------------------------------------------------------------+
| 3. LLAMAINDEX PROPERTY GRAPH EXTRACTION & CROSS-KB ENTITY RESOLUTION (ABox)           |
|                                                                                       |
|  - Incremental SHA-256 Watermark CDC: Skips 99%+ unchanged chunks across 100s of KBs  |
|  - LlamaIndex SchemaLLMPathExtractor + DynamicLLMPathExtractor + Conjunction CarryOver|
|  - CrossKBEntityResolver + SiblingCollisionGuard + Bi-Temporal Functional Edges       |
+---------------------------------------------+-----------------------------------------+
                                              |
                        +---------------------+---------------------+
                        v                                           v
+-------------------------------------------+ +-----------------------------------------+
| PostgreSQL 16 (`pgvector` HNSW + GIN)     | | Neo4j 5 (`bolt://`) or AWS Neptune      |
| - `kb_federation_registry`                | | (`openCypher` HTTPS SigV4)              |
| - `kb_ingestion_watermarks` (SHA-256 CDC) | | - `:OntologyClass` & `:OntologyRelation`|
| - `unified_rag_chunks` (HNSW + tsvector)  | | - `:Entity` with cross-KB `source_kbs`  |
| - `canonical_entity_embeddings` (HNSW)    | | - Bi-Temporal `:KG_RELATION` edges      |
+-------------------------------------------+ +-----------------------------------------+
                        ^                                           ^
                        +---------------------+---------------------+
                                              |
+---------------------------------------------+-----------------------------------------+
| 4. ADAPTIVE 5-ROUTE HYBRID GraphRAG ENGINE (`EnterpriseHybridGraphRAGEngine`)         |
|                                                                                       |
|  Routes: FACTUAL_VECTOR | LOCAL_MULTIHOP_PPR | STRUCTURED_AGGREGATION |               |
|          GLOBAL_SENSEMAKING (Cached Leiden) | HYBRID_DRIFT (Macro + Local Drilldown)  |
|  - Path 1 & 2: Concurrent Multi-Model Native Vector RRF + Disjunctive GIN BM25        |
|  - Path 3: Indexed Seeds + Hub-Gated Ego-Subgraph + HippoRAG 2 Bipartite Passage PPR  |
|  - Path 4: TBox-Validated Safe Template OpenCypher + Fail-Closed ABAC Row Filter      |
|  - Rerank: Multi-Seed Coverage + Maximal Marginal Relevance (MMR) / Cross-Encoder     |
+---------------------------------------------------------------------------------------+
```

---

## 3. How to Use This Service Practically (Real-World Adoption Playbook)

Rather than ripping and replacing existing RAG pipelines, deploy `kg-ontology-fabric` in **4 practical stages**:

1. **Stage 1 — Non-Invasive Overlay on Existing `pgvector` KBs (Week 1)**:
   * Keep all existing team RAG pipelines and `pgvector` tables untouched (regardless of whether they use OpenAI `1536d`, Cohere `1024d`, Gemini `768d`, or BGE `384d`).
   * Register their Postgres tables via `POST /v1/kbs/register-batch` with their `VectorKBColumnMapping`.
   * Run `POST /v1/ontology/induce` to automatically discover a unified **Enterprise TBox Ontology** across all teams at a fraction of LLM cost (centroid sampling), and export W3C OWL/SHACL Turtle (`GET /v1/ontology/export.ttl`) for Data Governance review.
2. **Stage 2 — Continuous Incremental Sync Worker (Week 2)**:
   * Deploy the **EKS CronJob** ([`deploy/eks/cronjob-incremental-sync.yaml`](./deploy/eks/cronjob-incremental-sync.yaml)) calling `POST /v1/graph/build` (`incremental=true`) every 15 minutes.
   * Only new or modified chunks (detected via PostgreSQL `kb_ingestion_watermarks` SHA-256 hashes) are scrubbed by Microsoft Presidio and extracted into Neo4j / Amazon Neptune.
3. **Stage 3 — Power Enterprise AI Agents via `POST /v1/rag/query` (Week 3)**:
   * Wire your **Google ADK**, **LangGraph**, or **LlamaIndex** agents to call `POST /v1/rag/query` as a unified cross-enterprise retrieval tool.
   * Agents immediately gain **multi-hop blast-radius analysis**, **cross-division entity resolution**, **bi-temporal audit history (`as_of_iso`)**, and **exact KB/chunk provenance citations**.
4. **Stage 4 — Governed Bottom-Up Ontology Evolution (Ongoing)**:
   * As new KBs introduce novel concepts (e.g., new compliance mandates or Zero-Day classes), they land safely in `QUARANTINED_CANDIDATE` without polluting production graphs, and stewards promote validated concepts via `POST /v1/ontology/promote` or reviewed `OntologyProposalRecord` branches (`/v1/ontology/proposals`).

---

## 3.5 `tenant_id` vs. `Domain / Subdomain` vs. Shared KBs (`__shared__`) & Bidirectional OKF

### 1. Choosing the Right Boundary: `tenant_id` vs. `domain_path` vs. `shared_across_tenants`

| Layer | Field / Mechanism | What It Models | Isolation & Sharing Semantics |
| :--- | :--- | :--- | :--- |
| **Hard Database Isolation** | `tenant_id` (default: `enterprise_default`) | Separate SaaS customers, legally firewalled subsidiaries, or dev/prod environments sharing one Postgres + Neo4j cluster | Enforced at the PostgreSQL kernel (`NOBYPASSRLS` RLS `app.current_tenant_id`) and Neo4j/Neptune (`tenant_id`). One enterprise normally uses **one** `tenant_id`. |
| **Business Domain & Subdomain Hierarchy** | `domain_path` / `domain_tag` (`"finance"`, `"finance/billing"`, `"finance/treasury"`) + `acl_groups` | Business units, divisions, product lines, and specialized sub-teams inside an enterprise | Hierarchical prefix filtering (`domain_filter=["finance"]` matches `finance`, `finance/billing`, and `finance/treasury`; `["finance/treasury"]` scopes strictly to Treasury) across Postgres `pgvector` and Neo4j/Neptune, combined with document/entity/edge ABAC `acl_groups`. |
| **Cross-Tenant Shared Reference KBs** | `shared_across_tenants=True` (`SHARED_TENANT_ID = "__shared__"`) | Corporate standards, regulatory frameworks (`PCI-DSS`, `Basel III`), or shared foundation KBs visible across multiple isolated `tenant_id`s | **Read-shared, write-protected**: Dedicated PostgreSQL `FOR SELECT` RLS policies (`rls_*_shared_read`) and graph read inclusion (`include_shared=True`) let every authenticated tenant read `__shared__` rows that pass their `caller_acl_groups`, while `require_platform_admin` + PostgreSQL `FOR ALL` write policies block `INSERT`, `UPDATE`, and `DELETE` from tenant sessions. |

### 2. Bidirectional `KB <-> OKF` (`okf.md` v0.2/v0.3) Domain & Subdomain Modeling
- **OKF → KB (`POST /v1/okf/ingest`, MCP `ingest_okf_bundle`)**:
  - Supports nested progressive-disclosure maps (`index.md`, `domains/finance/index.md`, `domains/finance/treasury/index.md`) where child subdomains specialize parent domain classes via `extends: Customer` (compiling `parent_class`, `SUBCLASS_OF` TBox relations, `rdfs:subClassOf` Turtle triples, and inherited `upper_category` + `required_properties`).
  - Resolves intra-bundle relative Markdown links, cross-bundle `okf://<bundle_id>/<path>` references against existing entities (with strict ABAC intersection narrowing), and `resource:` warehouse table bridges (`DESCRIBES_ASSET`), persisting `domain_path` and custom YAML properties (`properties_json`) on `:Entity` nodes in Neo4j and Neptune.
  - Try the built-in multi-subdomain bundle immediately via `builtin_bundle="enterprise_finance"`.
- **KB → OKF (`GET /v1/ontology/export.okf.json` & `.zip`, MCP `export_okf_bundle`)**:
  - Exports live or induced knowledge bases into hierarchical `domains/<domain>/<subdomain>/<class>/<entity>.md` bundles with generated progressive-disclosure `domains/<domain>/index.md` maps.
  - Scope exports to a single division or KB via `?domain_prefix=finance/billing&kb_ids=...`, and pass `include_evidence_passages=true` to embed ABAC-filtered `## Source Evidence Passages` and `TopicCluster` summaries that round-trip cleanly back into `/v1/okf/ingest` with `0` unresolved links.

### 3. Running 100% Locally with Ollama (`qwen3:8b` + `nomic-embed-text`)
No cloud API keys are required to exercise live LLM ontology induction, natural-language steward proposal revisions, grammar-constrained JSON triple extraction, topic-cluster summarization, grounded GraphRAG synthesis, and LLM-as-a-Judge quality scoring:
```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text

export OLLAMA_BASE_URL=http://127.0.0.1:11434
export KG_FABRIC_USE_LIVE_LLM=true
export KG_FABRIC_LLM_PROVIDER=ollama
export KG_FABRIC_LLM_MODEL=qwen3:8b
export KG_FABRIC_EMBEDDING_PROVIDER=ollama
export KG_FABRIC_EMBEDDING_MODEL=nomic-embed-text

# Run the full 8-stage live Docker Postgres 16 (NOBYPASSRLS) + Neo4j 5 + Ollama usability suite:
python examples/live_docker_ollama_qwen_full_usability_e2e.py
```

---

## 4. Quickstart — Two Ways to Use It

### Mode 1: Install as a Python Package / CLI (PyPI-Ready SDK)
Embed the engine in your own FastAPI/ADK/LangGraph app, plug in a custom `DomainRulePack` (or `GENERIC_DOMAIN_PACK`), or launch via the built-in `kg-fabric` CLI:
```bash
# Install core SDK + CLI (or add optional extras: pii,aws,mcp,llm,graph-analytics,multimodal,rerank,eval,otel,auth)
pip install -e ".[mcp,auth,graph-analytics]"

# 1. Start co-hosted FastAPI REST + MCP HTTP server on loopback (or set KG_FABRIC_AUTH_MODE=jwt|api_key for 0.0.0.0)
kg-fabric serve --host 127.0.0.1 --port 8080

# 2. Or start standalone FastMCP over stdio for Claude Desktop / Cursor / Windsurf / ADK
kg-fabric mcp --transport stdio

# 3. Initialize/migrate PostgreSQL pgvector schema & least-privilege NOBYPASSRLS role
kg-fabric migrate-db --app-role kg_app_user
```

### Mode 2: Clone & Self-Host as a Full Service (Docker Compose / Amazon EKS)
```bash
git clone https://github.com/STHITAPRAJNAS/kg-ontology-fabric.git
cd kg-ontology-fabric
cp .env.example .env

# Start PostgreSQL 16 (pgvector) + Neo4j 5 + FastAPI/MCP API container in one command:
docker compose --profile app up -d --build

# Or start only Postgres + Neo4j for local benchmarks & tests:
docker compose up -d --wait
python examples/live_docker_large_scale_all_surfaces_e2e.py
python examples/live_docker_10k_volume_and_retrieval_ablation.py

# Run full offline pytest suite (50 tests, no Docker required) & ruff lint:
pip install -e ".[dev,mcp,auth]"
ruff check src tests
pytest tests/ -v

# Amazon EKS Deployment (see docs/usage_and_eks_deployment_guide.md)
kubectl apply -f deploy/eks/deployment-api.yaml
kubectl apply -f deploy/eks/cronjob-incremental-sync.yaml
```
Inspect the live induced ontology and knowledge graph in Neo4j Browser at `http://localhost:7475` (`bolt://localhost:7688`).

### Security, Multi-Tenant Isolation & Honest Implementation Scope
- **Auth, OIDC/JWKS & Isolation**: Supports `KG_FABRIC_AUTH_MODE=jwt` (strict `exp`, `tenant_id`, minimum `32`-byte HS256 secret, or built-in OIDC/JWKS RS256/ES256 verification via `KG_FABRIC_JWKS_URL` + `KG_FABRIC_JWT_ISSUER`/`AUDIENCE`), `api_key`, and `custom` BYOA hooks. Unknown `KG_FABRIC_AUTH_MODE` values fail closed (`ValueError`). Global **platform admins** (`roles=["admin"]` with `tenant_id="*"` or unscoped) are distinguished from **tenant-bound admins** (`roles=["admin"]` with a specific `tenant_id`).
- **Tenant & ABAC Guards**: Enforces tenant boundaries across REST, MCP (27 tools with full HTTP + `stdio` parity, including nested `documents`/`registrations` and MCP resources), PostgreSQL `NOBYPASSRLS` RLS policies (`kg-fabric migrate-db --app-role kg_app_user`), cross-tenant KB/chunk overwrite guards (even under DB superuser), composite `(tenant_id, entity_id)` primary keys & tenant-scoped `entity_id`s in `canonical_entity_embeddings`, tenant-scoped `/v1/jobs`, `/v1/jobs/dlq`, `/v1/metrics`, and `/metrics`, and Path 4 OpenCypher post-filtering. Arbitrary raw Cypher (`POST /v1/search/cypher` & MCP `execute_readonly_opencypher`) requires **global platform admin** in authenticated mode and runs inside Neo4j `READ_ACCESS` sessions.
- **Fail-Closed Legacy Table Hydration, Incremental Sync & Complete Deletion**: Reading physical `EXISTING_PGVECTOR_KB` tables is **disabled by default** — operators must explicitly allowlist tables via `KG_FABRIC_ALLOWED_LEGACY_TABLES` (comma-separated `schema.table` globs) and register/modify them as a global platform admin; PostgreSQL system catalogs and internal KG Fabric tables are unconditionally denied. Incremental sync supports `updated_at_column` cursors, multi-DB `KG_FABRIC_PG_DSN_ALIASES`, SHA-256 skip, and stale-fact retraction when modified chunks are re-extracted. `DELETE /v1/documents/{kb}/{doc}`, `DELETE /v1/kbs/{kb}`, and `DELETE /v1/tenants/{tenant_id}` prune chunks, graph provenance/entities/edges, narrow surviving entity/edge `acl_groups`, invalidate cached communities, and delete orphaned `canonical_entity_embeddings`.
- **Core Pipeline, Scale & Governance**:
  - **Embeddings & Live AI**: `from_env()` wires `KG_FABRIC_EMBEDDING_PROVIDER` (`hash` zero-key default | `ollama` fail-loud `/api/embed` | `gemini` | `openai` | `bedrock` | `sentence_transformers`). When `KG_FABRIC_USE_LIVE_LLM=true` (`ollama` native `/api/chat` with grammar-constrained JSON `format` & `think: False`, `gemini`, `openai`, `anthropic`, or AWS `bedrock`), extraction runs concurrently (`KG_FABRIC_LLM_CONCURRENCY=8`, non-blocking `asyncio.to_thread` + semaphore), and optional LLM-assisted ontology induction, natural-language steward proposal comment revision, structured JSON intent-to-Cypher template compilation (never executing raw model-written Cypher), LLM-as-a-Judge faithfulness scoring, and writer/admin-gated cited answer synthesis (`synthesize_with_llm=True`) activate cleanly. Plain `reader` callers trigger zero LLM calls and see redacted physical DB fields on `GET /v1/kbs`.
  - **Scalable Queries & Async Jobs**: Query paths use indexed entity lookup (`canonical_entity_embeddings` HNSW + Neo4j `TEXT INDEX` with Cypher-level ABAC filtering before `LIMIT`), bounded K-hop ego-subgraphs for PPR, and build-time persisted `kg_community_summaries` (with ABAC filtering) rather than full-tenant graph scans. `POST /v1/jobs/build` returns `202 Accepted` immediately on a per-tenant concurrency-limited background worker (`409` on overlap, automatic orphan recovery on restart) alongside `GET /v1/jobs`, `POST /v1/jobs/{id}/cancel`, `GET /v1/kbs`, ABAC-filtered `GET /v1/kbs/{kb}/documents`, and `GET /v1/entities/{entity_id}`.
  - **Per-Concept Ontology Governance**: `POST /v1/ontology/review` (`approve` / `reject` / `merge` propagating to Neo4j/Neptune) + immutable `GET /v1/ontology/audit` trail + interactive `/ui` Governance Console controls.
- **Storage Backend Notes**: PostgreSQL 16 (`pgvector`, supporting native-vector RRF fan-out over allowlisted legacy tables + `KG_FABRIC_PG_DSN_ALIASES`) + Neo4j 5 are live-Docker verified. Amazon Neptune (`boto3` `neptunedata` `/openCypher`) is implemented for full read/write/governance operations and unit-tested, but not tested against a live AWS Neptune cluster in this repo.
- **Per-Worker State**: Compiled TBoxes refresh from PostgreSQL on `load_or_get_tbox`, while the built-in `BoundedApiRateLimiter` and Prometheus counters are per-worker (front multi-worker/EKS pods with API Gateway/Redis rate limiting and Prometheus scrape aggregation).
- See [CHANGELOG.md](./CHANGELOG.md) for full release history and `.github/workflows/release.yml` for tag-triggered PyPI Trusted Publishing (`v*.*.*`).

---

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
