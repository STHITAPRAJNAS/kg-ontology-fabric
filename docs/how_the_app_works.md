# How `enterprise-kg-ontology-fabric` Works — Plain-Spoken End-to-End Explainer

This guide explains what `enterprise-kg-ontology-fabric` does, how every piece fits together, and what happens under the hood from the moment you connect a data source to the moment an AI agent or analyst asks a multi-hop question.

---

## 1. What Problem Does This App Solve?

In most companies, knowledge is split across disconnected systems that do not speak a common language:
1. **Dozens or hundreds of existing `pgvector` RAG tables** built by different teams using different embedding models (`384d` MiniLM/BGE, `768d` Nomic/Gemini, `1024d` Cohere/BGE-Large, `1536d` OpenAI).
2. **Raw documents and runbooks** (Markdown, PDFs, DOCX, CSVs, incident postmortems, regulatory bulletins).
3. **Structured data warehouses** (Databricks Unity Catalog, Snowflake, PostgreSQL, SQLite, `dbt` manifests, and SQL query logs).
4. **Curated domain definitions and data contracts** (Git-native **Open Knowledge Format / OKF** Markdown bundles, **ODCS v3** data contracts, and **OSI v1.0** semantic models).

Standard vector search retrieves single passages that match a query's wording, which breaks whenever an answer spans multiple systems—for example:
> *"Which commercial invoices for `acme-emea-corp` settle through `euroclear-main-account`, what physical warehouse table stores them, and what `PCI-DSS-4.0` rotation rule applies?"*

`enterprise-kg-ontology-fabric` sits **on top of** those sources (without forcing teams to re-embed or copy their existing vector tables) and is organized into **three bounded-context domain services** ([`../src/enterprise_kg_fabric/services/`](../src/enterprise_kg_fabric/services/)) that can run together (`kg-fabric serve --role all`) or scale independently (`--role query`, `--role ingestion`, `--role governance`):
- **`OntologyGovernanceService` (TBox — the schema of concepts & relationships)**: Formal classes (`Customer`, `SovereignCounterparty` `SUBCLASS_OF` `Customer`, `CommercialInvoice`, `SettlementAccount`, `DataTable`), relationship types (`BILLED_TO_CUSTOMER`, `SETTLES_TO_ACCOUNT`, `DESCRIBES_ASSET`, `GOVERNED_BY`), Git-like `OntologyProposalRecord` branches, `OntologyCompatibilityReport` (`COMPATIBLE_NO_REBUILD` / `ADDITIVE_TARGETED` / `BREAKING_GLOBAL`), W3C OWL 2 / SHACL validation, and universal exports (`property_graph`, `jsonld`, `turtle`, `okf.zip`, `osi.yaml`, `graphml`, `neo4j_csv`, `mermaid`).
- **`GraphIngestionAndBuildService` (ETL, Quote Verification & Durable Sagas)**: Zero-copy `pgvector` federation, zero-model deterministic preprocessors (source code ASTs, CSV/TSV/JSONL tables, WebVTT/SRT transcripts, warehouse crawlers), `QuoteProvenanceVerifier` (`--verifier exact|fuzzy|off`) with `kg_held_facts` quarantine and sub-chunk `SourceLocator` coordinates, and durable cross-store `GraphBuildSaga` checkpoints (`kg_build_sagas`).
- **`GraphQueryAndRetrievalService` (ABox Retrieval, Readiness & Latency Budgets)**: Confidence-gated 5-route Adaptive GraphRAG (`route_explanation` + `/v1/eval/router`), spherical k-means `:ChunkCluster` routing, startup `--warmup` + `GET /readyz`, and per-route `p50`/`p95` latency budgets enforced under PostgreSQL Row-Level Security (`NOBYPASSRLS`) and Attribute-Based Access Control (`acl_groups`).

---

## 2. How Isolation & Organization Work: `tenant_id` vs. `__shared__` vs. `Domain / Subdomain` vs. `acl_groups`

Before ingesting data, it helps to distinguish the four boundaries the app enforces:

```text
Database Cluster (PostgreSQL 16 NOBYPASSRLS + Neo4j 5 / Neptune)
│
├── 1. tenant_id  --> Hard DB isolation wall (e.g., separate SaaS customers or dev vs prod).
│      One company normally uses ONE tenant_id ("enterprise_default").
│
├── 2. SHARED_TENANT_ID ("__shared__")  --> Cross-tenant reference KBs (shared_across_tenants=True).
│      Published only by platform_admin. Readable by all tenants (Postgres FOR SELECT RLS),
│      write-blocked against tenant INSERT/UPDATE/DELETE at the Postgres kernel.
│
└── Inside a Tenant (or __shared__):
    ├── 3. domain_path / domain_tag  --> Business Domain & Subdomain hierarchy:
    │      "finance" -> "finance/billing"
    │                -> "finance/treasury" -> "finance/treasury/derivatives"
    │      Supports prefix filtering: domain_filter=["finance"] searches all of Finance;
    │      domain_filter=["finance/treasury"] searches only Treasury and its child subdomains.
    │
    └── 4. acl_groups  --> Fine-grained ABAC visibility on every chunk, cluster, entity & edge:
           e.g. ["public"], ["treasury"], ["secops"], ["clinical"].
           A caller only ever sees facts, passages, clusters, and exports permitted by their groups.
           A fact that several pages state is one edge, but each page keeps its own quotes, names,
           attributes and readers. A caller gets the edge as if only the readable pages existed.
```

---

## 3. End-to-End Lifecycle Across the Five Planes

```mermaid
flowchart LR
    subgraph P1["1. Connect & Ingest"]
        LEG["Existing pgvector KBs\n(Reference-only pointers)"]
        DOC["Raw / PDF / MD Docs"]
        WH["Warehouses & dbt\n(Databricks/Snowflake/SQL)"]
        OKF["OKF Bundles & Contracts\n(okf.md / ODCS / OSI)"]
    end

    subgraph P2["2. Instant Topic Layer"]
        CL["Spherical K-Means Clusters\n(:ChunkCluster + Centroid Routing)"]
    end

    subgraph P3["3. Ontology Governance (TBox)"]
        PROP["Draft Proposals & 3-Way Merge\n+ Blast Radius + OWL/SHACL"]
    end

    subgraph P4["4. Incremental KG Build (ABox)"]
        KG["SHA-256 CDC -> LLM / Rule Extract\n-> Entity Resolution -> Bi-Temporal Edges"]
    end

    subgraph P5["5. Retrieval, Agents & Export"]
        RAG["Adaptive 5-Route GraphRAG\n45 MCP Tools · REST · OKF/OSI Export"]
    end

    P1 --> P2
    P1 --> P3
    P3 --> P4
    P2 --> P5
    P4 --> P5
    P5 -->|"Scoped KB -> OKF .zip"| OKF
```

### Plane 1 — Connect & Ingest (Zero Rip-and-Replace)
*Modules*: [`../src/enterprise_kg_fabric/adapters/pgvector_store.py`](../src/enterprise_kg_fabric/adapters/pgvector_store.py), [`../src/enterprise_kg_fabric/llama_index_bridge.py`](../src/enterprise_kg_fabric/llama_index_bridge.py), [`../src/enterprise_kg_fabric/pii_redaction.py`](../src/enterprise_kg_fabric/pii_redaction.py), [`../src/enterprise_kg_fabric/catalog_ingestor.py`](../src/enterprise_kg_fabric/catalog_ingestor.py), [`../src/enterprise_kg_fabric/okf_bundles.py`](../src/enterprise_kg_fabric/okf_bundles.py)

1. **Existing `pgvector` KBs (Reference-Only Storage)**:
   - Register allowlisted tables via `POST /v1/kbs/register` (or batch `POST /v1/kbs/register-batch` / MCP `register_vector_kbs(sync_legacy=true)`), and sync incremental delta pointers at any time via `POST /v1/kbs/sync-legacy`. By default (`KG_FABRIC_EXISTING_KB_STORAGE=reference`), the fabric **does not copy** source text or vectors: it keeps lightweight pointer rows (`chunk_id`, SHA-256 hash, `acl_groups` — `611.5 MB` for `2,112,552` pointers vs `8,440.8 MB` physical source tables, a **`92.8%` storage reduction**) and queries each table in its own native embedding space (`384d`–`1536d`), reading passage text by primary key only when needed.
   - Standalone `kg-fabric serve` deployments automatically encode queries in each legacy KB's native vector space via `KG_FABRIC_EXTRA_EMBEDDING_MODELS` (e.g. `all-MiniLM-L6-v2=sentence_transformers:all-MiniLM-L6-v2:384,bge-small-en-v1.5=sentence_transformers:BAAI/bge-small-en-v1.5:384`) or automatic known-model resolution (`KG_FABRIC_AUTO_RESOLVE_MODELS=true`).
   - If rows are deleted in the source table, the next sync retracts their pointers, cluster memberships, and orphaned graph facts (refusing accidental mass wipes above `KG_FABRIC_MAX_SOURCE_DELETE_FRACTION`, default `50%`).
2. **Raw Documents, Source Code ASTs, SQL DDL, Tables & Media Transcripts**:
   - `POST /v1/documents/ingest` (and stateless CLI `kg-fabric extract <path>`) parses Markdown/MediaWiki sections, PDFs/DOCX/PPTX/XLSX (IBM Docling with `<!-- page: N -->` coordinates), **source code ASTs** (`.py`, `.ts`, `.js`, `.go`, `.java`, `.rs` with **`0` LLM calls** and exact `line_start..line_end` + `symbol_path`), **`.sql` DDL schemas** (`0` LLM calls with `CREATE TABLE` PK/FK induction + line/char coordinates), **CSV/TSV/JSONL/HTML tables** (`0` LLM calls with exact `row_index` + `cell_ref = R2C4`), and **WebVTT/SRT/Whisper transcripts** (`media_t_start_ms..media_t_end_ms`).
   - Text is stored as the source holds it. Card numbers, social security numbers and secrets are masked in every answer, every export and every request to a language model ([`pii_redaction.py`](../src/enterprise_kg_fabric/pii_redaction.py)).
   - Chunks receive a `[Domain: ... | KB: ... | Section: ...]` contextual header, exact document character/line coordinates (`doc_char_start..doc_char_end`), and batched embeddings (`ollama` `nomic-embed-text`, `sentence_transformers`, `gemini`, `openai`, `bedrock`, or offline `hash`).
3. **Data Warehouses (`WarehouseCatalogAdapterPort`), Contracts & Bidirectional OKF Bundles**:
   - **Warehouse Connectors** (`POST /v1/catalog/connectors`, `POST /v1/catalog/connectors/{id}/sync`) dispatch through pluggable `WarehouseCatalogAdapterPort` implementations (`DatabricksUnityCatalogAdapter`, `SnowflakeCatalogAdapter`, `PostgresCatalogAdapter`, `SqliteCatalogAdapter`, plus `DatabricksUnityCatalogBenchmarkAdapter` for local Unity Catalog v2.1 benchmark testing and `dbt` manifests), inducing both physical `DataTable`/`DataColumn` lineage and business domain classes (`customers` → `Customer`, FKs → semantic `BILLED_TO_CUSTOMER` relations, shared PKs → `SUBCLASS_OF`) with `resource: databricks://<catalog>.<schema>.<table>` URIs while retracting dropped tables automatically.
   - **Data Contracts** (`POST /v1/contracts/ingest`) import ODCS v3 and OSI v1.0 YAML/JSON contracts.
   - **OKF Bundles (Input & Output)** (`POST /v1/okf/ingest`, `GET /v1/ontology/export.okf.zip`, `GET /v1/graph/export?format=okf_zip`, `kg-fabric extract -f okf|okf_zip`) round-trip Git-native Markdown folders or `.zip` archives with nested `domains/<domain>/<subdomain>/index.md` maps, `extends:` class specialization, cross-bundle `okf://<bundle_id>/<path>` links, verified source quote passages, and `resource: databricks://...` / `postgresql://...` warehouse bridges.

---

### Plane 2 — Organize Immediately Without Per-Chunk LLM Calls (Topic Clusters & Discovery)
*Modules*: [`../src/enterprise_kg_fabric/chunk_clusters.py`](../src/enterprise_kg_fabric/chunk_clusters.py), [`../src/enterprise_kg_fabric/service.py`](../src/enterprise_kg_fabric/service.py)

Running an LLM on every chunk of a 1,000,000-passage estate takes hours and money. To make large estates useful **immediately**:
- **`POST /v1/clusters/rebuild`** streams existing KB vectors in two bounded-memory passes on CPU, groups similar chunks with identical `acl_groups` via spherical k-means into `(:ChunkCluster)` nodes in Neo4j, links neighboring topics (`[:NEAR]`) and extracted entities (`[:MENTIONS]`), and optionally summarizes each cluster with **one** LLM call per cluster (`summarize_with_llm=true` — e.g., `47` `qwen3:8b` summaries for `2,986` chunks in `46 s`).
- **200-KB Centroid Routing & Cross-Model Ranking**: When a tenant has more than `KG_FABRIC_FANOUT_MAX_KBS` (default `24`) legacy KBs across different embedding models, queries automatically go to the KBs that fit best by topic group, words and word pairs (topic groups alone: `~47 ms` median across `1,000,000` passages in `200` KBs) and re-score shortlisted hits in the canonical embedding space so no model dominates result lists.
- **One-Call Agent Discovery (`POST /v1/discover`, MCP `discover_knowledge`)**: Returns matching topic clusters, graph entities, passages, and contributing KBs in one ABAC-filtered call.

---

### Plane 3 — Induce, Propose & Govern the Domain Ontology (TBox)
*Modules*: [`../src/enterprise_kg_fabric/ontology_inducer.py`](../src/enterprise_kg_fabric/ontology_inducer.py), [`../src/enterprise_kg_fabric/ontology_governance.py`](../src/enterprise_kg_fabric/ontology_governance.py), [`../src/enterprise_kg_fabric/okf_bundles.py`](../src/enterprise_kg_fabric/okf_bundles.py)

Instead of letting unconstrained LLM extraction invent conflicting schemas across teams, ontology changes follow a **Git-like branch-review-merge workflow**:
1. **Sub-Linear Bottom-Up Induction**: `SubLinearVectorCentroidSampler` picks K-Means++ medoids and boundary outliers from each KB's vectors (compressing corpus scan volume by 85–98%) so `AutomatedOntologyInducer` + live LLM (`qwen3:8b` / Claude / Gemini / OpenAI) proposes aligned classes and predicates anchored to Layer-0 `UpperOntologyCategory`.
2. **Isolated Draft Proposals (`POST /v1/ontology/proposals`)**: Writers, contracts, or OKF imports stage changes on an `OntologyProposalRecord` branch in PostgreSQL (`kg_ontology_proposals`) without touching the live production TBox.
3. **Visual Diffs & Natural-Language Steward Revisions**: Stewards inspect class/relation diffs (`GET /v1/ontology/proposals/{id}` or `GET /ui`) and post review comments (`POST /v1/ontology/proposals/{id}/comments`) that can revise referenced concepts via grammar-constrained LLM JSON patches while whole-identifier guards prevent prompt-injected edits to unmentioned classes.
4. **Targeted Blast Radius & Atomic Relinking (`POST /v1/ontology/blast-radius`, `POST /v1/ontology/proposals/{id}/merge`)**:
   - Before retiring or merging a class/relation in use, targeted Neo4j/Neptune Cypher subgraphs (`33 ms` median on `20,000+` nodes) report affected entities, warehouse tables, columns, contracts, and owner teams under the caller's ACLs.
   - Merging performs a **3-way rebase** onto the live TBox under a cross-replica PostgreSQL advisory lock, atomically relinks Neo4j/Neptune nodes and PostgreSQL `canonical_entity_embeddings`, records an immutable `OntologyAuditEntry`, and validates W3C OWL 2 / SHACL (`GET /v1/ontology/export.ttl`).
5. **Bidirectional `KB <-> OKF` Export**: At any point, `GET /v1/ontology/export.okf.zip` (scoped by `domain_prefix` or `kb_ids`, optionally with `include_evidence_passages=true`) exports the live domain/subdomain ontology, entities, custom properties, topic clusters, and source passages back into a Git-committable OKF Markdown bundle that round-trips cleanly into `/v1/okf/ingest`.

---

### Plane 4 — Build & Incrementally Maintain the Knowledge Graph (ABox)
*Modules*: [`../src/enterprise_kg_fabric/llm_extractor.py`](../src/enterprise_kg_fabric/llm_extractor.py), [`../src/enterprise_kg_fabric/entity_resolution.py`](../src/enterprise_kg_fabric/entity_resolution.py), [`../src/enterprise_kg_fabric/adapters/graph_stores.py`](../src/enterprise_kg_fabric/adapters/graph_stores.py)

1. **Incremental SHA-256 CDC, Decoupled `extraction_version` & Durable `GraphBuildSaga` Checkpoints**:
   - `POST /v1/graph/build` (or async background `POST /v1/jobs/build`) executes as an explicit cross-store **Saga** (`PLANNED` -> `PROVENANCE_RETRACTED` -> `GRAPH_UPSERTED` -> `ENTITY_EMBEDDINGS_SYNCED` -> `WATERMARKS_COMMITTED` -> `COMPLETED`) persisted in PostgreSQL `kg_build_sagas` with `idempotency_key` deduplication and crash recovery (`POST /v1/graph/sagas/reconcile`).
   - `kb_ingestion_watermarks` decouples `extraction_version` (`ext-v1`) from `tbox.extraction_schema_epoch` (`1.0.0`) so compatible vocabulary promotions (`COMPATIBLE_NO_REBUILD`) invalidate `0` watermarks and additive schema edits (`ADDITIVE_TARGETED`) invalidate only matching chunks (`POST /v1/graph/watermarks/invalidate`).
2. **Proof-Before-Output Quote Verification (`--verifier exact|fuzzy|off`), `held` Quarantine & DLQ**:
   - Concurrent `extract_batch_async` extracts structured triples that cite a line number, cuts the verbatim quote out of the source by that number, and runs [`QuoteProvenanceVerifier`](../src/enterprise_kg_fabric/provenance_verifier.py).
   - Verified triples receive exact document `SourceLocator` coordinates (`char_start..char_end`, `line_start..line_end`, `page_number`, `cell_ref`, `symbol_path`, `media_t_start_ms`); unverified or hallucinated triples are quarantined into RLS/ABAC-protected `kg_held_facts` (`GET /v1/graph/held-facts`, `POST /v1/graph/held-facts/{id}/resolve`) with an explicit `hold_reason`; failed chunk calls are isolated in `kg_dlq_chunks` without retracting previously valid facts.
3. **`O(N)` Token-Blocked Entity Resolution & Collision Guards**:
   - `CrossKBEntityResolver` merges surface variations across KBs (`"Payment Router 01"` ↔ `payment-router-01`) in linear time while `SiblingCollisionGuard` prevents catastrophic merges across numeric IDs, versions, regions, and environments (`payment-router-01` vs `-02`, `PCI-DSS-3.2` vs `4.0`), and exact-identity guards keep physical warehouse FQNs (`sales.gold.customers.id` vs `treasury.gold.customers.id`) and restricted attributes isolated across ACLs.
4. **Bi-Temporal Functional Edges & Zero-Re-Extraction ACL Sync**:
   - Functional relations (`is_functional=True`, e.g., `DEPLOYED_IN_PRIMARY`) automatically close superseded edges (`t_invalid = new_edge.t_valid`) instead of overwriting history, enabling forensic point-in-time queries (`as_of_iso`).
   - When enterprise group permissions change in Okta/Entra/Unity Catalog, `POST /v1/acls/sync` updates chunk, cluster, entity, and edge `acl_groups` in place with **zero LLM re-extraction**.

---

### Plane 5 — Answer Questions, Power Agents & Audit Quality
*Modules*: [`../src/enterprise_kg_fabric/adaptive_router.py`](../src/enterprise_kg_fabric/adaptive_router.py), [`../src/enterprise_kg_fabric/rag_engine.py`](../src/enterprise_kg_fabric/rag_engine.py), [`../src/enterprise_kg_fabric/graph_analytics.py`](../src/enterprise_kg_fabric/graph_analytics.py), [`../src/enterprise_kg_fabric/quality_auditor.py`](../src/enterprise_kg_fabric/quality_auditor.py), [`../src/enterprise_kg_fabric/mcp_server.py`](../src/enterprise_kg_fabric/mcp_server.py)

When a user or agent calls `POST /v1/rag/query` (or MCP `query_hybrid_graph_rag`), `AdaptiveQueryRouter` picks the most effective of **5 zero-full-scan routes**:

| Route | Trigger | What Executes |
| :--- | :--- | :--- |
| **`FACTUAL_VECTOR`** | Simple factual lookup | Concurrent multi-model `pgvector` HNSW + PostgreSQL `GIN(tsv)` BM25 Reciprocal Rank Fusion (RRF) + Maximal Marginal Relevance (MMR) |
| **`LOCAL_MULTIHOP_PPR`** | Multi-hop, comparative, or `as_of_iso` query | Indexed entity seed lookup + Neo4j `O(1)` Hub-Fanout Gate (`degree <= 30`) + **HippoRAG 2 Bipartite Passage–Entity Personalized PageRank** fused onto the `1 / (60 + rank)` RRF scale + Multi-Seed Coverage MMR |
| **`STRUCTURED_AGGREGATION`** | Count / list / relational aggregation | LLM or deterministic `{predicate, entity_hint}` intent compiled strictly into **hardcoded `{tenant_id: $tenant_id}` OpenCypher templates** + fail-closed `(source, predicate, target)` ABAC verification (raw model-written Cypher is never executed) |
| **`GLOBAL_SENSEMAKING`** | Macro `"across all / enterprise-wide"` query | Build-time persisted Leiden/Louvain `kg_community_summaries` (with unauthorized member entities stripped per caller ACL) + supporting vector RRF passages |
| **`HYBRID_DRIFT`** | Macro theme + specific asset | Primes with top ABAC-filtered Leiden community summaries AND drills down into local HippoRAG 2 subgraph facts and passages |

- **Agent & Developer Surfaces**: Every capability is exposed simultaneously via **Python SDK** (`EnterpriseKGOntologyService`), **FastAPI REST** (`kg-fabric serve`), **45 MCP Tools** (`POST /mcp` HTTP + `kg-fabric mcp --transport stdio` parity), and the **`GET /ui` Governance Console**.
- **Continuous Quality Scorecard (`GET /v1/quality/report`, MCP `audit_kg_quality`)**: Scores the ontology and graph from `0–100` across 4 dimensions—TBox SHACL & utilization (`25 pts`), extraction provenance & deterministic or LLM-as-a-Judge faithfulness (`25 pts`), entity resolution duplicate/sibling health (`20 pts`), and graph modularity & cross-KB bridge coverage (`30 pts`).

---

## 4. From Pages to Concepts: What the LLM Reads, and How Questions Are Answered

A large wiki is mostly notes, news and old plans. Reading every chunk with an LLM is slow, and it fills the graph with noise. So the app chooses first.

New here? [The First Build, Step by Step](./first_build_explained.md) shows the same with examples.

### Ontology, graph, concepts and OKF are four different things

| Layer | Holds | Does not hold |
|---|---|---|
| Ontology | Kinds of things and the relations allowed between them | Data, text or pointers |
| Graph | Actual things and facts, using those kinds. Each fact has its quote | Definitions |
| Concepts | What a term means, one cited claim at a time, with links to the source pages | New kinds or relations |
| OKF bundle | A package of the other three for people and agents. An export only reads | Anything of its own |

Each can be made alone. `scope: "graph"` in `POST /v1/graph/build` makes the ontology and the facts, `scope: "okf"` writes the concepts, and `"all"` (the default) does both. Writing or reviewing a concept never changes the ontology.

It is not one chain. Facts and concepts are two branches from the same picked pages, and they meet in the bundle. A fact is only "A, relation, B", so a definition or a policy exception cannot be rebuilt from the graph.

An exported concept has two kinds of pointer. `sources` are the pages its words come from. `resource` is the table its data is in: if a source page names a table such as `gold.refunds`, and that name fits exactly one catalog table the reader may see, the export links to it. If two tables fit, it does not guess. The page has to name the table; the app does not work out which table a metric comes from.

### The ontology as files

The classes and relations can also be written as OKF files, reviewed in Git and compiled into the schema. A build then cannot change them. See [Writing the ontology as OKF files](./ontology_as_files.md).

### When a team writes its own OKF bundle

Send it to `POST /v1/okf/ingest` (or `kg-fabric extract <folder or zip>` to try it without a database). No LLM is used.

| In the bundle | Becomes |
|---|---|
| `type:` and the kinds of `relations:` | A proposal to change the ontology |
| Each file | A thing in the graph |
| `relations:`, and links in the text | Facts between things |
| `resource: databricks://...` | A link to the table |
| The text | Searchable passages |

1. **By default nothing changes yet.** The bundle waits as a proposal. A person looks at the difference and merges it, and then the graph is built. An admin can skip the proposal with `stage_as_proposal: false`.
2. **To update, send the bundle again** with the same `kb_id` and `bundle_id`. Changed files replace their old facts. Unchanged files cost nothing.
3. **Removed files** are listed in `files_not_in_bundle`. Send `remove_missing: true` to delete them with their facts. That is off by default, so that sending a few files does not delete the rest.
4. Files marked as made by a machine, with no reviewer, stay quarantined until someone approves them.

One gap: a definition in an imported bundle is found by search and through the graph, but it is not yet a reviewed concept. It does not take part in concept lookup, steward review or conflict checks.

### Writing

1. **Assemble.** Chunks are put back into pages from their metadata (page ID, chunk order, title, permissions). LlamaIndex tables work as they are.
2. **Score, without an LLM.** Each page gets a kind (metric, definition, policy, runbook, system) and a score from its title, labels, structure, links and owner. Near-copies are dropped.
3. **Pick within a budget.** About 10% of pages, with a minimum per space, a small fixed random sample, pages that people asked about, and the other team's page on a topic already picked. Everything else stays searchable as vectors.
4. **Read the picked pages.** The LLM sorts pages the rules could not, writes concepts and extracts facts. Each claim needs an exact quote from its source and a second check. A fact that fails goes to the held list, not the graph.
5. **Compare domains.** Two pages in one domain on one term become one concept. Two domains that define a term differently keep both, and the difference is recorded as a conflict.
6. **Review.** New concepts are drafts. A person with the `steward` role for that domain approves them. OKF export marks a concept as human-reviewed only if a named person reviewed the current text.

A later build reads only what changed. If a call fails, the budget runs out or the process dies, the next build continues the unfinished pages. A page that fails five times waits for its next edit.

### Permissions

A concept can be seen only by people who can see **all** of its sources. If two pages have no group in common, they are never merged. A page without permission data is not ingested. When a source is deleted or restricted, its text leaves the concept at once, and the concept stays restricted until it is rewritten. `kg-fabric repair-acls` lists stored rows that break this rule; it changes nothing without `--apply`.

### Reading

1. Keep only what the caller may see.
2. Does the question name a concept? Then use its cited claims. If domains disagree, return every side and say so.
3. Questions about relationships use the graph, starting from the named concept.
4. Is there enough evidence? If not, search all chunks, including pages the LLM never read.
5. If that is not enough either, answer that nothing was found. The question is logged, without the caller's name. When three different callers needed the same page, the next build picks it.

`answerable`, `evidence`, `conflicts` and `fallback_reason` in the response show which of these happened.

### Limits

- The evidence threshold was set on generated questions. Set it again on about 30 real ones (`examples/scale/calibrate_threshold.py`, `policies/retrieval.yaml`).
- In tables in reference mode, the words of a question count only among the 40 nearest passages of each searched KB. There is no keyword index over the whole table.
- A build keeps about 5 KB for each page of the tenant, and the full text of the picked ones. See [`scale_results.md`](./scale_results.md#memory-with-200000-pages) for the largest size tested.

---

## 5. Minimal End-to-End Quickstart (Local Docker + Ollama)

```bash
# 1. Start PostgreSQL 16 (pgvector) + Neo4j 5 and pull local Ollama models
docker compose up -d --wait
ollama pull qwen3:8b
ollama pull nomic-embed-text

# 2. Configure local Ollama + optional secondary legacy KB encoders + NOBYPASSRLS database role
export OLLAMA_BASE_URL=http://127.0.0.1:11434
export KG_FABRIC_USE_LIVE_LLM=true
export KG_FABRIC_LLM_PROVIDER=ollama
export KG_FABRIC_LLM_MODEL=qwen3:8b
export KG_FABRIC_EMBEDDING_PROVIDER=ollama
export KG_FABRIC_EMBEDDING_MODEL=nomic-embed-text
export KG_FABRIC_EXTRA_EMBEDDING_MODELS="all-MiniLM-L6-v2=sentence_transformers:all-MiniLM-L6-v2:384,bge-small-en-v1.5=sentence_transformers:BAAI/bge-small-en-v1.5:384"

kg-fabric migrate-db --app-role kg_app_user
kg-fabric serve --host 127.0.0.1 --port 8080
```

Once running:
1. **Seed a hierarchical domain/subdomain bundle**: `POST /v1/okf/ingest` with `{"builtin_bundle": "enterprise_finance", "stage_as_proposal": true}`, review/merge at `GET /ui` or `POST /v1/ontology/proposals/{id}/merge`.
2. **Ingest documents or register existing `pgvector` tables**: `POST /v1/documents/ingest` or `POST /v1/kbs/register`.
3. **Build topic clusters & knowledge graph**: `POST /v1/clusters/rebuild` (fast corpus-wide topics) and `POST /v1/graph/build` (or async `POST /v1/jobs/build`).
4. **Query & export**: `POST /v1/discover`, `POST /v1/rag/query`, `GET /v1/quality/report`, and `GET /v1/ontology/export.okf.zip?domain_prefix=finance&include_evidence_passages=true`.

---

## 6. Measured Multi-GB Enterprise Proof (`10.24 GB` / `2.12M` Passages / `251` KBs / `3` Models)

To verify how the full system behaves when driven **100% externally through its CLI, REST API, and MCP surfaces** (zero internal Python SDK calls), [`../examples/live_docker_multigb_hotpotqa_federated_benchmark.py`](../examples/live_docker_multigb_hotpotqa_federated_benchmark.py) boots a standalone JWT-authenticated `kg-fabric serve` subprocess under `kg_app_user` (`NOBYPASSRLS`) over:
- **`2,119,445` real public passages (`10.238 GB` indexed in PostgreSQL 16)** across **`251` KBs** and **`3` incompatible neural embedding models** (`nomic-embed-text` Managed KBs + `all-MiniLM-L6-v2` 384d HNSW Reference KBs + `bge-small-en-v1.5` 384d HNSW Reference KBs), `4` hierarchical OKF domain/subdomain bundles (`T_MGB` + `__shared__`), and a `6`-table SQLite warehouse.
- **`21,201` Neo4j `:ChunkCluster` centroids** built in `476.4 s` via `POST /v1/clusters/rebuild` after zero-copy MCP pointer federation at **`9,018 rows/s`**.
- **`n = 60` unmodified public `HotpotQA` validation questions (`30 bridge + 30 comparison`)** where all `591` candidate Wikipedia articles (both gold and 8-per-question hard BM25 distractors) underwent uniform live `qwen3:8b` KG extraction (`3,586` entities, `4,108` edges):
  - **Supporting-Article Recall@5**: `24.2%` (MCP `search_vector_chunks`) → **`59.2%`** (MCP `query_hybrid_graph_rag`, **`+35` wins / `0` losses**, $p = 5.82 \times 10^{-11}$).
  - **Both Gold Articles Retrieved (`SupEM@5`)**: `6.7%` (`4/60`) → **`31.7%` (`19/60`, `4.75x`, McNemar $p = 0.000061$)**; when the two hops lived in **different neural embedding models (`n = 40`)**, pure Vector+BM25 scored **`0 / 40` (`0.0%`)** while Hybrid GraphRAG + HippoRAG-2 PPR bridged **`14 / 40` (`35.0%`, $p = 0.000122$)**.
  - **Live `qwen3:8b` End-to-End Answer Quality**: Exact Match **`26.7%` → `43.3%`** (`+13W / 3L`, McNemar $p = 0.0213$) and Token `F1` **`33.1%` → `56.4%`** (`+21W / 5L`, sign $p = 0.0025$) at identical warm `p50` latency (`1.80 s` vs `1.86 s`), while domain-scoped `GET /v1/ontology/export.okf.zip?domain_prefix=finance` exported and round-tripped in **`1.54 s` with `0` broken links**.

---

## 7. Known Operational Trade-Offs & Practical Limits

- **Per-Chunk Local 8B Extraction vs. Reference Mode + Topic Clusters**: Local `nomic-embed-text` embeds at `63–80 chunks/s`, zero-copy Reference Mode federates existing `pgvector` tables at `9,018 rows/s` (`92.8%` storage reduction), and `POST /v1/clusters/rebuild` clusters `2.12M` vectors in `476 s` (`4,449 vectors/s`). By contrast, per-chunk triple extraction on a single local `qwen3:8b` GPU runs at `~6.4 s` per dense Wikipedia paragraph (`~0.43` CoNLL04 F1 vs `0.60–0.63` on Claude Haiku). In multi-GB estates, keep million-row archival KBs in Reference Mode with `:ChunkCluster` routing, and run KG extraction selectively on active domain KBs (`kb_ids`, `max_chunks_per_kb`) or higher-throughput vLLM/hosted endpoints.
- **Warmup, Readiness (`GET /readyz`) & Per-Route Latency Budgets on `20k+`-Cluster Tenants**: Rebuilding `21,201` clusters now primes `_cluster_cache` immediately in memory, and starting pods with `kg-fabric serve --role query --warmup` (`KG_FABRIC_WARMUP_TENANTS=...`) pre-warms neural encoders and Neo4j `:ChunkCluster` centroids before `GET /readyz` returns `HTTP 200` (eliminating the `40.3 s` cold first-query penalty seen on unwarmed pods). Per-route `p50`/`p95` latencies and budget breaches are exported continuously to `/v1/metrics` and Prometheus `/metrics`.
- **Scoped vs. Full-Tenant Exports**: Domain- or KB-scoped OKF exports (`domain_prefix` / `kb_ids`) push filters down to `list_chunk_clusters` and chunk fetches (`1.54 s` inside a `2.12M`-chunk tenant), whereas unscoped full-tenant exports (`export.osi.yaml`, unscoped `export.okf.*`) and `audit_kg_quality` load all active entities and edges of the tenant.
- **Storage Backend Parity**: PostgreSQL 16 (`pgvector` + `NOBYPASSRLS`) and Neo4j 5 are continuously verified against live Docker containers; Amazon Neptune (`openCypher` SigV4) implements full entity/edge/governance parity and unit tests, except `ChunkCluster` persistence which currently targets Neo4j and the in-memory emulator.

For deeper algorithm internals see [`./architecture_and_explainer_guide.md`](./architecture_and_explainer_guide.md); for the `10.24 GB` / `2.12M`-passage `HotpotQA` report see [`./multigb_hotpotqa_benchmark_results.md`](./multigb_hotpotqa_benchmark_results.md); for the 54-article 18-subdomain Ollama report see [`./ollama_large_corpus_test_setup_and_results.md`](./ollama_large_corpus_test_setup_and_results.md); and for interactive visual exploration open [`./design_and_architecture.html`](./design_and_architecture.html) in a browser.
