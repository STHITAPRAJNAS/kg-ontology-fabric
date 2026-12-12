# Enterprise Multi-KB Automated Ontology & Knowledge Graph Fabric — Design & Explainer Guide

This guide explains the architectural design, algorithms, data models, and execution flows of **`enterprise-kg-ontology-fabric`** ([`src/enterprise_kg_fabric/`](../src/enterprise_kg_fabric/)), engineered to build **automated domain ontologies (TBox)** and **bi-temporal knowledge graphs (ABox)** from **100s of heterogeneous PostgreSQL `pgvector` embedding stores** and **raw unstructured document streams** using **LlamaIndex**, **Neo4j / Amazon Neptune (`openCypher`)**, and **PostgreSQL (`pgvector`)**.

---

## 1. The Core Problem: Why Building a Unified KG from 100s of Vector KBs is Hard

In a large enterprise, knowledge does not sit in a single clean folder of PDFs. Instead, it is fragmented across:
1. **100s of Pre-Existing `pgvector` Knowledge Bases**:
   - **SRE & Cloud Ops** has 20 KBs embedded with `bge-small-en-v1.5` (`384-dim`).
   - **FinOps & Cloud Economics** has 20 KBs embedded with `text-embedding-004` (`768-dim`).
   - **Regulatory Compliance & Legal** has 20 KBs embedded with `text-embedding-3-large` (`1536-dim`).
   - **SecOps, Customer SLA, and Data/ML Teams** have dozens more KBs (`768-dim` / `1024-dim`).
2. **Continuous Streams of Raw Unstructured Documents**:
   - Architecture runbooks, postmortems, compliance audits, and security bulletins arriving as Markdown/HTML/PDF files.

If you attempt to run a naive LLM triple extractor over all 100+ KBs, **four enterprise failure modes occur**:

| Failure Mode | What Goes Wrong in Naive Pipelines | How `enterprise-kg-ontology-fabric` Solves It |
| :--- | :--- | :--- |
| **1. LLM Token & Cost Explosion** | Passing 500,000 vector chunks across 100 KBs into an LLM just to discover the ontology costs thousands of dollars and overflows context windows. | **`SubLinearVectorCentroidSampler`**: Uses the native vectors already sitting in each KB's `pgvector` table to run **K-Means++ / MaxMin Diversity Medoid Seeding + Boundary Outlier Sampling**, compressing ontology induction volume by **60–97%** with zero re-embedding. |
| **2. "Spaghetti Ontology" Schema Drift** | KB #1 calls a service `Microservice`, KB #22 calls it `ServiceComponent`, KB #45 calls it `BackendService`, and relations drift (`DEPENDS_ON` vs `CALLS_UPSTREAM` vs `REQUIRES_SERVICE`). | **`AutomatedOntologyInducer`**: Aligns candidate classes and predicates across all 100+ KBs into a single governed `EnterpriseCompiledTBox` anchored to Layer-0 `UpperOntologyCategory`, storing `synonyms` and alias maps. |
| **3. Catastrophic Sibling Entity Merges** | Vector similarity between `payment-router-01` and `payment-router-02` (or `PCI-DSS-4.0` and `PCI-DSS-3.2`, or `us-east-1` and `eu-central-1`) is `>0.95`, causing vector-based entity resolvers to collapse distinct systems into one corrupted node. | **`CrossKBEntityResolver` + `SiblingCollisionGuard`**: Merges true cross-KB surface variations (`payment-router-01` ↔ `"Payment Router 01"`) while strictly blocking merges when numeric IDs, cloud regions, environments, or version numbers differ. |
| **4. Re-Extracting Unchanged Vector KBs** | Nightly batch runs re-extract 100% of rows across 100s of vector KBs even when only 0.1% of chunks changed. | **Incremental SHA-256 CDC Watermarks (`kb_ingestion_watermarks`)**: Tracks `(kb_id, chunk_id, content_sha256, tbox_version)` in PostgreSQL so incremental runs skip **99%+** of unchanged chunks in sub-millisecond time. |

---

## 2. Four-Stage End-to-End Pipeline Architecture

```mermaid
flowchart TD
    subgraph S1["Stage 1: Multi-KB Federation & LlamaIndex Raw Doc Ingestion"]
        VKB["100s of Existing pgvector KBs\n(384 / 768 / 1024 / 1536-dim)"] --> REG["KB Federation Registry\n(VectorKBRegistration)"]
        RAW["Raw Unstructured Docs\n(Markdown / Runbooks / Policies)"] --> PII["PIIRedactor\n(Scrubs JWTs, AWS Keys, SSNs)"]
        PII --> LNP["LlamaIndexHierarchicalNodeParser\n(Parent / Child / Prev / Next Links)"]
        REG --> PGV[("PostgreSQL + pgvector\n- Native KB Tables\n- unified_rag_chunks (HNSW + GIN)\n- kb_ingestion_watermarks (SHA-256)")]
        LNP --> PGV
    end

    subgraph S2["Stage 2: Sub-Linear Vector-Cluster Ontology Induction (TBox)"]
        PGV -->|"Native Vector Space"| SAMP["SubLinearVectorCentroidSampler\n(K-Means++ Medoids + Boundary Outliers)"]
        SAMP --> IND["AutomatedOntologyInducer\n(Cross-KB Synonym & Schema Alignment)"]
        IND --> GOV["Two-Bucket Governance\n- APPROVED (Multi-KB Corroborated)\n- QUARANTINED_CANDIDATE (Emergent)"]
        GOV --> SHACL["OWLSHACLCompiler\n(W3C OWL 2 / RDFS / SHACL .ttl)"]
    end

    subgraph S3["Stage 3: LlamaIndex PropertyGraph Extraction & Cross-KB Entity Resolution (ABox)"]
        PGV -->|"Delta Chunks Only (SHA-256 CDC)"| EXT["LlamaIndexSchemaAndDynamicExtractor\n(SchemaLLMPathExtractor + DynamicLLMPathExtractor)"]
        GOV --> EXT
        EXT --> ER["CrossKBEntityResolver + SiblingCollisionGuard\n(Merges Cross-KB Variants, Blocks Sibling Collisions)"]
        ER --> SHACL_VAL["pyshacl Conformance Gate"]
        SHACL_VAL --> GRAPH[("Neo4j (Bolt) / AWS Neptune (openCypher)\n- TBox Meta-Graph (:OntologyClass)\n- ABox Entities (:Entity {source_kb_ids})\n- Bi-Temporal Edges (t_valid, t_invalid)")]
        ER -->|"Canonical Entity Vectors"| PGV
    end

    subgraph S4["Stage 4: LlamaIndex 4-Path Hybrid GraphRAG Engine"]
        Q["Enterprise User / Agent Query"] --> P1["Path 1: pgvector HNSW Dense Search"]
        Q --> P2["Path 2: PostgreSQL tsvector BM25 Search"]
        Q --> P3["Path 3: K-Hop Graph Expansion + Cross-KB Bridges\n+ Bi-Temporal Point-in-Time (as_of_iso)"]
        Q --> P4["Path 4: Ontology-Grounded Text-to-OpenCypher"]
        P1 --> RRF["Reciprocal Rank Fusion (RRF)\n+ Grounded Cross-KB Lineage Synthesizer"]
        P2 --> RRF
        P3 --> RRF
        P4 --> RRF
    end
```

---

## 3. Deep-Dive Into Each Component

### 3.1 Stage 1: Multi-KB Federation, Contextual Chunking & PII Redaction
* **Files**: [`src/enterprise_kg_fabric/models.py`](../src/enterprise_kg_fabric/models.py), [`src/enterprise_kg_fabric/llama_index_bridge.py`](../src/enterprise_kg_fabric/llama_index_bridge.py), [`src/enterprise_kg_fabric/pii_redaction.py`](../src/enterprise_kg_fabric/pii_redaction.py), [`src/enterprise_kg_fabric/multimodal_ingestor.py`](../src/enterprise_kg_fabric/multimodal_ingestor.py)
* **Fail-Closed Legacy `pgvector` Overlay (`VectorKBRegistration`)**:
  Existing `pgvector` tables (`384d`, `768d`, `1024d`, `1536d`) are registered with explicit `VectorKBColumnMapping` and optional `updated_at_column` cursors + multi-DB `KG_FABRIC_PG_DSN_ALIASES`. Legacy table access is **fail-closed by default**: operators must allowlist patterns via `KG_FABRIC_ALLOWED_LEGACY_TABLES`, register/modify legacy KBs as a global `platform_admin`, and system/internal tables (`pg_catalog`, `information_schema`, `unified_rag_chunks`, etc.) are unconditionally denied.
* **Contextual Retrieval Chunking & Batched Neural Encoding (`LlamaIndexHierarchicalNodeParser`)**:
  Raw documents (plus PDF/DOCX via IBM Docling and embedded Markdown/CSV table triples) pass through `PresidioPIIRedactor` (`REPLACE_TAG`, `HMAC_PSEUDONYMIZE`, or `MASK`, with technical entity allow-list guards for `CVE-*`, `PCI-DSS-*`, `CC-*`, `WAF-*`, cloud regions). Each chunk is prefixed with a deterministic `[Domain: <domain> | KB: <kb_id> | Section: <title > header>]` contextual header and encoded via batched `embed_batch` (`SentenceTransformer.encode(batch_size=128)` with forward-pass reuse across native & canonical dims).

* **Structured Data Platform Auto-Ontology (`DataPlatformCatalogIngestor`)**:
  Structured warehouse metadata from **Databricks Unity Catalog** (`/api/2.1/unity-catalog/tables` + `system.access.table_lineage`), **Snowflake `INFORMATION_SCHEMA` / `ACCOUNT_USAGE`**, and **`dbt manifest.json`** is compiled into Layer-0 anchored TBox definitions (`DataCatalog`, `DataSchema`, `DataTable`, `DataColumn`, `MetricDefinition`, `BusinessTerm`, `JOINS_WITH`, `DERIVED_FROM`) plus Presidio-scrubbable Contextual Retrieval `RawDocumentInput`s carrying deterministic (`confidence=1.0`) `structured_triples` with N-ary qualifiers (`from_column`, `to_column`, `data_type`, `nullable`). This automatically bridges analytical warehouse tables to operational microservices (`SOURCED_FROM_SERVICE`) and regulatory policies (`GOVERNED_BY`) discovered in unstructured `pgvector` KBs under the exact same RLS/ABAC and bi-temporal invariants.

### 3.2 Stage 2: Sub-Linear Vector-Cluster Ontology Induction & Steward Governance (TBox)
* **Files**: [`src/enterprise_kg_fabric/vector_clustering.py`](../src/enterprise_kg_fabric/vector_clustering.py), [`src/enterprise_kg_fabric/ontology_inducer.py`](../src/enterprise_kg_fabric/ontology_inducer.py), [`src/enterprise_kg_fabric/domain_packs.py`](../src/enterprise_kg_fabric/domain_packs.py)
* **How `SubLinearVectorCentroidSampler` works**:
  1. **MaxMin Diversity / K-Means++ Furthest-Point Seeding**: Operates directly on each KB's native vectors (`chk.native_embedding`) without re-embedding.
  2. **Spherical Cluster Medoid Selection**: Selects the real chunk closest to each L2-normalized cluster mean.
  3. **High-Entropy Boundary Outlier Capture**: Selects chunks furthest from all medoids so rare emergent concepts (e.g., Zero-Day advisories) are never missed.
* **Two-Bucket Governance, Per-Concept Review & W3C OWL 2 / SHACL Export (`OWLSHACLCompiler`)**:
  - Vocabulary variations across divisions align into Layer-0 anchored `EnterpriseCompiledTBox` classes (`CloudService`, `DatabaseCluster`, etc.) and functional/non-functional predicates (`DEPENDS_ON`, `DEPLOYED_IN_PRIMARY`, `OWNED_BY_PRIMARY`, `GOVERNED_BY`, `AFFECTS_ASSET`, `MITIGATED_BY_CONTROL`).
  - Novel concepts land in `QUARANTINED_CANDIDATE`. Stewards can bulk-promote (`POST /v1/ontology/promote`) or run per-concept `approve` / `reject` / `merge` via `POST /v1/ontology/review` (or `/ui`), propagating renames/status updates to Neo4j/Neptune and recording an immutable `OntologyAuditEntry` trail (`GET /v1/ontology/audit`).

### 3.3 Stage 3: Concurrent Delta Extraction, `O(N)` Token-Blocked ER & Bi-Temporal Edges
* **Files**: [`src/enterprise_kg_fabric/llm_extractor.py`](../src/enterprise_kg_fabric/llm_extractor.py), [`src/enterprise_kg_fabric/entity_resolution.py`](../src/enterprise_kg_fabric/entity_resolution.py), [`src/enterprise_kg_fabric/adapters/graph_stores.py`](../src/enterprise_kg_fabric/adapters/graph_stores.py)
* **Incremental SHA-256 Watermark CDC + `count_kb_chunks` + Concurrent Extraction**:
  Unchanged chunks are skipped without loading vectors into Python RAM. Delta chunks run through `extract_batch_async` (`asyncio.Semaphore` + non-blocking `asyncio.to_thread`) with per-chunk Dead-Letter Queue (`kg_dlq_chunks`) isolation. Modified chunks retract prior graph provenance **only after** new extraction succeeds so DLQ failures never drop live facts.
* **Linear-Time `O(N)` Token-Blocked Entity Resolution (`CrossKBEntityResolver` + `SiblingCollisionGuard`)**:
  Pre-batches unique mention embeddings via `embed_batch` and blocks candidates by `(ontology_class, core_token)` inverted index, reducing comparison complexity from `O(N^2)` to `O(N)` while keeping `SiblingCollisionGuard` 100% intact across numeric IDs, cloud regions, environments, and version numbers (`payment-router-01` vs `-02`, `PCI-DSS-3.2` vs `-4.0`).
* **Bi-Temporal Functional Edges & Build-Time Leiden Communities**:
  Functional predicates (`is_functional=True`) close superseded targets (`t_invalid = new_edge.t_valid`) while preserving historical `as_of_iso` time-travel. After graph upsert, `leidenalg` / `igraph` (or NetworkX Louvain) materializes and persists tenant community summaries into PostgreSQL `kg_community_summaries` so global queries run in `O(communities)`.

### 3.4 Stage 4: Zero-Full-Scan Adaptive 5-Route Hybrid GraphRAG Engine
* **Files**: [`src/enterprise_kg_fabric/adaptive_router.py`](../src/enterprise_kg_fabric/adaptive_router.py), [`src/enterprise_kg_fabric/rag_engine.py`](../src/enterprise_kg_fabric/rag_engine.py), [`src/enterprise_kg_fabric/graph_analytics.py`](../src/enterprise_kg_fabric/graph_analytics.py)
* `AdaptiveQueryRouter` dispatches queries across **5 cost-aware routes** without ever scanning the full tenant graph:
  1. **`FACTUAL_VECTOR`**: Fast multi-model native `pgvector` HNSW + disjunctive `GIN(tsv)` BM25 RRF + MMR reranking (skips graph traversal on simple lookups).
  2. **`LOCAL_MULTIHOP_PPR` (HippoRAG 2 Bipartite Passage–Entity PPR)**:
     - Resolves seeds via Neo4j `TEXT INDEX` (stopword-filtered `match_tier` ranking + ABAC before `LIMIT`) + `canonical_entity_embeddings` HNSW.
     - Expands a bounded ego-subgraph using Neo4j's `O(1)` node-degree header **Hub-Fanout Frontier Gate** (`COUNT { (b)-[:KG_RELATION]-() } <= 30`) so edges into shared taxonomy hubs (`PCI-DSS-4.0`, `eu-central-1`) are recorded without bouncing out into hundreds of unrelated sibling services.
     - Runs **HippoRAG 2 Bipartite Entity–Passage Personalized PageRank** (`networkx.pagerank` with `max_iter=150` + sparse fallback): connects entity nodes and `passage::<chunk_id>` provenance nodes weighted by inverse entity frequency ($0.65 / \sqrt{\text{df}(e)}$), seeds PPR with a **dense-sparse personalization vector** (matched entities + top initial hybrid RRF chunks), fuses PPR passage ranks onto the **true `1 / (60 + rank)` RRF scale** (reinforcing dual-channel `pgvector+BM25` hits without evicting unextracted passages on partial graphs), and fetches newly discovered multi-hop provenance passages via RLS/ABAC-enforced `fetch_chunks_by_ids`.
     - Applies **Multi-Seed Coverage + Maximal Marginal Relevance (MMR, $\lambda=0.78$)** (or optional `CrossEncoder`) so comparative multi-entity queries never starve secondary entities.
  3. **`STRUCTURED_AGGREGATION`**: Compiles TBox-validated `{predicate, entity_hint}` JSON plans into hardcoded `{tenant_id: $tenant_id}` OpenCypher templates (`WITH seed LIMIT 4`) + fail-closed `(source, predicate, target)` ABAC row filtering — never executing raw model-written Cypher.
  4. **`GLOBAL_SENSEMAKING`**: Reads build-time persisted `kg_community_summaries` in `O(C)`, dynamically strips unauthorized member entities per `caller_acl_groups`, and attaches top supporting vector RRF passages.
  5. **`HYBRID_DRIFT` (Microsoft GraphRAG DRIFT)**: When a query combines macro enterprise-wide themes with specific assets, primes with top ABAC-filtered Leiden community summaries AND drills down into concrete HippoRAG 2 local facts and provenance passages in one bounded pass.

---

## 4. Module Reference Map

| File Path | Key Classes | Responsibility |
| :--- | :--- | :--- |
| [`src/enterprise_kg_fabric/models.py`](../src/enterprise_kg_fabric/models.py) | `VectorKBRegistration`, `EnterpriseCompiledTBox`, `KGEntityNode`, `KGRelationEdge`, `GraphRAGQueryResponse` | Core Pydantic v2 schemas for KBs, TBox ontology, bi-temporal ABox graph, async jobs, DLQ, and GraphRAG responses |
| [`src/enterprise_kg_fabric/auth.py`](../src/enterprise_kg_fabric/auth.py) | `AuthConfig`, `AuthEnforcer`, `AuthPrincipal`, `BoundedApiRateLimiter` | Pure-ASGI JWT (`HS256` & OIDC/JWKS `RS256`/`ES256`), API-key, BYOA hooks, `is_platform_admin` separation, ABAC clamping, rate limiting |
| [`src/enterprise_kg_fabric/vector_clustering.py`](../src/enterprise_kg_fabric/vector_clustering.py) | `SubLinearVectorCentroidSampler`, `FederatedEmbeddingModelRouter`, `OllamaEmbeddingProvider`, `SentenceTransformerEmbeddingProvider`, `GeminiOrFallbackEmbeddingProvider`, `OpenAIEmbeddingProvider`, `BedrockEmbeddingProvider` | K-Means++ medoid/outlier sampling, env-selected batched local Ollama (`nomic-embed-text`), neural & cloud embedding providers, multi-model query routing |
| [`src/enterprise_kg_fabric/pii_redaction.py`](../src/enterprise_kg_fabric/pii_redaction.py) | `PresidioPIIRedactor`, `PIIRedactionMode` | Microsoft Presidio + custom secret recognizers, technical KG entity allow-list guard, `REPLACE_TAG` / `HMAC_PSEUDONYMIZE` / `MASK` |
| [`src/enterprise_kg_fabric/multimodal_ingestor.py`](../src/enterprise_kg_fabric/multimodal_ingestor.py) | `MultimodalDocumentIngestor` | IBM Docling PDF/DOCX parsing + Markdown/CSV table-to-triples extraction |
| [`src/enterprise_kg_fabric/llama_index_bridge.py`](../src/enterprise_kg_fabric/llama_index_bridge.py) | `LlamaIndexHierarchicalNodeParser`, `LlamaIndexSchemaAndDynamicExtractor` | Contextual Retrieval chunking, batched embedding, and schema-guided + dynamic rule extraction |
| [`src/enterprise_kg_fabric/llm_extractor.py`](../src/enterprise_kg_fabric/llm_extractor.py) | `StructuredLLMExtractorAdapter`, `AsyncCircuitBreaker` | Concurrent semaphore-bounded local Ollama (`qwen3:8b`), Anthropic Claude, Gemini, OpenAI, and Bedrock structured JSON extraction with circuit breaker & fallback |
| [`src/enterprise_kg_fabric/ontology_inducer.py`](../src/enterprise_kg_fabric/ontology_inducer.py) | `AutomatedOntologyInducer`, `OWLSHACLCompiler` | Automated bottom-up ontology discovery, cross-KB synonym alignment, Two-Bucket gating, and OWL/SHACL `.ttl` + `pyshacl` validation |
| [`src/enterprise_kg_fabric/domain_packs.py`](../src/enterprise_kg_fabric/domain_packs.py) | `DomainRulePack`, `CLOUD_SRE_DOMAIN_PACK`, `DATA_CATALOG_DOMAIN_PACK`, `UNIFIED_ENTERPRISE_DOMAIN_PACK`, `GENERIC_DOMAIN_PACK` | Pluggable domain vocabulary & extraction rule packs (including unified operational + warehouse catalog pack) |
| [`src/enterprise_kg_fabric/catalog_ingestor.py`](../src/enterprise_kg_fabric/catalog_ingestor.py) | `DataPlatformCatalogIngestor`, `CatalogIngestionRequest`, `WarehouseConnectorConfig`, `ConnectorSyncReport`, `SqlQueryMiningRequest` | Databricks Unity Catalog, Snowflake, PostgreSQL, SQLite, and `dbt` auto-hydrators, OAuth M2M / RS256 JWT auth, SQL query-history miner, and schema-drift connector registry |
| [`src/enterprise_kg_fabric/schema_ontology_inducer.py`](../src/enterprise_kg_fabric/schema_ontology_inducer.py) | `RelationalSchemaOntologyInducer`, `TableArchetype`, `SchemaOntologyInductionRequest`, `SchemaOntologyInductionResult` | W3C Direct Mapping / BootOX relational-to-domain-OWL inducer (table archetype classification, M:N join-table promotion, implicit FK → semantic ObjectProperties, shared-PK `SUBCLASS_OF`, cross-platform duplicate merging, and dbt/Cortex semantic-first overrides) |
| [`src/enterprise_kg_fabric/ontology_governance.py`](../src/enterprise_kg_fabric/ontology_governance.py) | `OntologyProposalRecord`, `OntologyTBoxDiff`, `OntologyBlastRadiusReport`, `DataContractIngestionRequest` | Git-like isolated ontology proposals, 3-way rebase merges, natural-language LLM steward comment patches, targeted Cypher blast radius, and ODCS v3 / OSI v1.0 contract import/export |
| [`src/enterprise_kg_fabric/okf_bundles.py`](../src/enterprise_kg_fabric/okf_bundles.py) | `OKFBundleIngestionRequest`, `OKFBundleExportResponse`, `compile_okf_bundle`, `export_okf_bundle_files` | Bidirectional hierarchical `Domain → Subdomain` Open Knowledge Format (`okf.md` v0.2/v0.3) Markdown/ZIP bundles (`extends:` → `SUBCLASS_OF`, `okf://` cross-bundle links, 4 starter domain bundles, scoped evidence export) |
| [`src/enterprise_kg_fabric/chunk_clusters.py`](../src/enterprise_kg_fabric/chunk_clusters.py) | `ChunkClusterRecord`, `ChunkClusterBuildReport`, `train_centroids`, `assign_to_centroids` | Two-pass streaming spherical k-means topic clustering over native KB vectors, ABAC-pure cluster boundaries, and 200-KB centroid query routing |
| [`src/enterprise_kg_fabric/entity_resolution.py`](../src/enterprise_kg_fabric/entity_resolution.py) | `CrossKBEntityResolver`, `SiblingCollisionGuard` | `O(N)` token-blocked cross-KB entity deduplication and strict sibling numeric/region/env/version collision prevention |
| [`src/enterprise_kg_fabric/graph_analytics.py`](../src/enterprise_kg_fabric/graph_analytics.py) | `GraphAnalyticsEngine` | HippoRAG 2 bipartite entity–passage PPR (`networkx` + sparse fallback) and build-time Leiden/Louvain community summaries with ABAC entity stripping |
| [`src/enterprise_kg_fabric/adaptive_router.py`](../src/enterprise_kg_fabric/adaptive_router.py) | `AdaptiveQueryRouter`, `PluggableCrossEncoderReranker` | 5-route query complexity router (`HYBRID_DRIFT`, `GLOBAL_SENSEMAKING`, `STRUCTURED_AGGREGATION`, `LOCAL_MULTIHOP_PPR`, `FACTUAL_VECTOR`) + Multi-Seed MMR / Cross-Encoder reranking |
| [`src/enterprise_kg_fabric/rag_engine.py`](../src/enterprise_kg_fabric/rag_engine.py) | `EnterpriseHybridGraphRAGEngine` | Zero-full-scan Adaptive Hybrid GraphRAG orchestration, bipartite passage feedback, safe Cypher template compilation, and opt-in cited LLM synthesis |
| [`src/enterprise_kg_fabric/quality_auditor.py`](../src/enterprise_kg_fabric/quality_auditor.py) | `KGQualityAuditor` | 4-dimension `0–100` Ontology & KG Quality Scorecard (SHACL, faithfulness, ER health, modularity/cross-KB bridges) |
| [`src/enterprise_kg_fabric/eval_harness.py`](../src/enterprise_kg_fabric/eval_harness.py) | `GraphRAGEvaluationHarness` | Multi-hop recall, Vector-only baseline recall lift, ABAC zero-leakage, and citation groundedness harness |
| [`src/enterprise_kg_fabric/adapters/pgvector_store.py`](../src/enterprise_kg_fabric/adapters/pgvector_store.py) | `PostgresPgVectorStoreAdapter`, `InMemoryPgVectorStoreEmulator`, `validate_legacy_table_access` | Production `asyncpg` PostgreSQL 16 `NOBYPASSRLS` (9 RLS tables + read-shared / write-protected `__shared__` reference KBs), reference-only legacy pointers, concurrent native-vector RRF, partial unique active-job index, and `heartbeat_at` leases |
| [`src/enterprise_kg_fabric/adapters/graph_stores.py`](../src/enterprise_kg_fabric/adapters/graph_stores.py) | `Neo4jOpenCypherGraphAdapter`, `NeptuneOpenCypherGraphAdapter`, `InMemoryOpenCypherGraphEmulator` | Neo4j 5 (`TEXT INDEX`, `READ_ACCESS`, Hub-Fanout Gate, `:ChunkCluster`, `domain_path` & `properties_json`) & AWS Neptune SigV4 OpenCypher adapters with targeted blast-radius subgraphs and ACL narrowing on delete |
| [`src/enterprise_kg_fabric/service.py`](../src/enterprise_kg_fabric/service.py) | `EnterpriseKGOntologyService` | High-level enterprise orchestrator, scoped/batched KG hydration, `/v1/discover`, zero-re-extraction ACL sync, async job control plane, `pg_try_advisory_lock` sync worker, and GDPR purge |
| [`src/enterprise_kg_fabric/api.py`](../src/enterprise_kg_fabric/api.py) & [`mcp_server.py`](../src/enterprise_kg_fabric/mcp_server.py) & [`cli.py`](../src/enterprise_kg_fabric/cli.py) | `create_kg_fabric_app`, `KGFabricMcpServer`, `create_fastmcp_server`, `main` | Co-hosted FastAPI REST, 27-tool HTTP `/mcp` & `stdio` (`mcp` v2 `MCPServer` / v1 `FastMCP` parity), writable `/ui` proposal diff & governance console, Prometheus `/metrics`, and `kg-fabric` CLI |
