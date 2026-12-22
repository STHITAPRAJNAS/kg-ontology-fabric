# Enterprise KG & Ontology Fabric (`enterprise-kg-ontology-fabric`)

**Practical, ACL-aware GraphRAG and quote-verified ontology fabric over existing heterogeneous enterprise knowledge — without copying your vector tables.**

`enterprise-kg-ontology-fabric` connects existing PostgreSQL `pgvector` tables (even across incompatible `384d`–`1536d` embedding models), data warehouses (`Databricks`, `Snowflake`, `Postgres`, `SQLite`, `dbt`), and raw files (Markdown, PDFs/Office via Docling, source code, CSVs, transcripts, and OKF/ODCS/OSI specs) into a governed ontology (W3C OWL 2 / SHACL) and bi-temporal OpenCypher knowledge graph (`Neo4j 5` / `Amazon Neptune`), served via **CLI (`kg-fabric`), FastAPI REST, Python SDK, and 27 MCP tools**.

---

## Start Here (5-Minute Quickstart)

### Option A — Extract Any File or Folder Immediately (Zero Database, Zero API Keys)
Run deterministic zero-model extraction on source code (`.py`, `.ts`, `.js`, `.go`, `.java`, `.rs`), tables (`.csv`, `.tsv`, `.jsonl`), Markdown, or WebVTT/SRT transcripts—or point `--verifier exact` at local Ollama / cloud LLMs for prose:

```bash
pip install -e ".[mcp,auth,graph-analytics]"

# Deterministic zero-LLM extraction into Property Graph JSON, JSON-LD, Turtle, GraphML, Neo4j CSV, or Mermaid:
kg-fabric extract ./src --offline --verifier exact -f property_graph -o graph.json
kg-fabric extract ./architecture.md --offline --verifier exact -f mermaid
```

### Option B — Federate Existing `pgvector` KBs & Run Warmed ACL-Aware GraphRAG
```bash
# 1. Start PostgreSQL 16 (pgvector) + Neo4j 5
docker compose up -d --wait

# 2. Migrate 11 RLS-enforced tables & provision least-privilege NOBYPASSRLS runtime role
export PGVECTOR_DSN="postgresql://kg_admin:local_dev_only@127.0.0.1:5434/enterprise_kg_fabric"
export KG_FABRIC_APP_ROLE_PASSWORD="change_me_rls_password"
kg-fabric migrate-db --app-role kg_app_user

# 3. Start warmed API + MCP server (warms encoders & cluster caches before /readyz returns 200)
export PGVECTOR_DSN="postgresql://kg_app_user:change_me_rls_password@127.0.0.1:5434/enterprise_kg_fabric"
export NEO4J_URI="bolt://127.0.0.1:7688"
export NEO4J_PASSWORD="local_dev_only"
export KG_FABRIC_AUTH_MODE="api_key"
export KG_FABRIC_API_KEYS="local_dev_api_key_change_me"
kg-fabric serve --host 127.0.0.1 --port 8080 --role all --warmup

# 4. Ingest a document (or register an existing pgvector table via POST /v1/kbs/register)
curl -X POST http://127.0.0.1:8080/v1/documents/ingest \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{
    "documents": [{
      "doc_id": "payments_runbook", "kb_id": "kb_sre", "tenant_id": "acme",
      "domain_tag": "finance/payments", "title": "Payments Topology", "acl_groups": ["public"],
      "content": "# Core Topology\npayment-router-01 depends on aurora-ledger-01 in eu-central-1."
    }]
  }'

# 5. Build quote-verified Knowledge Graph (durable Saga) & run an ACL-trimmed multi-hop query
curl -X POST http://127.0.0.1:8080/v1/graph/build \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "verifier_mode": "exact", "idempotency_key": "acme-build-01"}'

curl -X POST http://127.0.0.1:8080/v1/rag/query \
  -H "X-API-Key: local_dev_api_key_change_me" -H "Content-Type: application/json" \
  -d '{"tenant_id": "acme", "query": "What downstream database does payment-router-01 depend on?", "use_adaptive_routing": true}'
```

---

## Highlights

* **Zero-Copy Multi-Model `pgvector` Federation**: Register hundreds of existing `pgvector` tables (`384d` MiniLM/BGE, `768d` Nomic/Gemini, `1024d` Cohere, `1536d` OpenAI) in Reference Mode (`611.5 MB` pointer rows vs `8,440.8 MB` source tables = **`92.8%` storage reduction** at `2.12M` passages, `9,018 rows/s`), routed via Neo4j `:ChunkCluster` centroids and re-scored in a common space.
* **Proof-Before-Output Quote Verifier & `held` Quarantine (`--verifier exact|fuzzy|off`)**: Model-extracted triples require a verifiable supporting quote and grounded endpoints in the source passage. Claims that fail verification never pollute the graph and never drop silently—they route into an RLS- and ABAC-protected `kg_held_facts` quarantine (`GET /v1/graph/held-facts`, `POST /v1/graph/held-facts/{id}/resolve`) with an explicit `hold_reason`.
* **Grounded Sub-Chunk Coordinates (`SourceLocator`)**: Every chunk and verified relation tracks exact document-level `char_start..char_end`, `line_start..line_end`, PDF `page_number` / slide indices, spreadsheet `row_index` & `cell_ref` (`R2C4`), AST `symbol_path`, or audio/video transcript `media_t_start_ms..media_t_end_ms`.
* **Zero-Model Symbolic Preprocessors**: Source code ASTs (`.py`, `.ts`, `.js`, `.go`, `.java`, `.rs`), CSV/TSV/JSONL/Markdown tables, SQL/warehouse catalogs (`Databricks Unity Catalog`, `Snowflake`, `dbt`), ODCS/OSI data contracts, and OKF Markdown bundles compile deterministically into triples with **`0` LLM calls**.
* **Three Bounded-Context Services, Durable Sagas & Warmup Readiness**:
  * Split cleanly into `OntologyGovernanceService`, `GraphIngestionAndBuildService`, and `GraphQueryAndRetrievalService` (`src/enterprise_kg_fabric/services/`), deployable together (`--role all`) or scaled as separate microservice pools (`--role query --warmup`, `--role ingestion`, `--role governance`).
  * Cross-store Postgres + Neo4j/Neptune builds execute as explicit **durable Sagas** (`kg_build_sagas`) with stage checkpoints, `idempotency_key` deduplication, and crash reconciliation (`POST /v1/graph/sagas/reconcile`).
  * Decouples `KBWatermarkState.extraction_version` from `OntologyCompatibilityReport` (`COMPATIBLE_NO_REBUILD` / `ADDITIVE_TARGETED` / `BREAKING_GLOBAL`) so routine vocabulary edits never trigger blanket corpus re-extraction.
  * First-class Kubernetes `GET /readyz`, `--warmup` / `POST /v1/warmup`, and per-route `p50`/`p95` latency budgets exported to `/v1/metrics` and Prometheus `/metrics`.
* **Fail-Closed Multi-Tenant RLS, Shared Reference KBs (`__shared__`) & Hierarchical ABAC**: Enforces PostgreSQL 16 `NOBYPASSRLS` across all 11 tables, read-shared / write-protected corporate reference KBs (`SHARED_TENANT_ID = "__shared__"`), hierarchical `domain_path` prefix pushdown (`finance` → `finance/treasury`), Microsoft Presidio PII scrubbing, and zero-re-extraction ACL grant sync (`POST /v1/acls/sync`).

---

## How It Works

```text
  Inputs (Zero-Copy or Raw)           Verification & Governance             Storage & Retrieval Planes
+----------------------------+     +------------------------------+     +---------------------------------+
| Existing pgvector KBs      |     | Zero-Model AST / CSV / SQL   |     | PostgreSQL 16 (pgvector + RLS)  |
|  (Reference pointers only) | --> |  OR Schema-Guided LLM        | --> |  - Pointers, Chunks, Entities   |
| Warehouses (UC/Snowflake)  |     |  + QuoteProvenanceVerifier   |     |  - Watermarks, Sagas, HeldFacts |
| Docs, Code, CSV, VTT, OKF  |     |    (exact -> Graph | Held)   |     +----------------+----------------+
+----------------------------+     +--------------+---------------+                      |
                                                  |                     +----------------v----------------+
                                   +--------------v---------------+     | Neo4j 5 / AWS Neptune OpenCypher|
                                   | Git-Like Ontology Proposals  |     |  - :Entity & Bi-Temporal Edges  |
                                   |  - 3-Way Merge & Blast Radius|     |  - :ChunkCluster Topic Routing  |
                                   |  - Targeted Watermark Diff   |     +----------------+----------------+
                                   +------------------------------+                      |
                                                                        +----------------v----------------+
                                                                        | Confidence-Gated 5-Route Engine |
                                                                        |  Vector | HippoRAG-2 PPR |      |
                                                                        |  Cypher | Leiden | HYBRID_DRIFT |
                                                                        +---------------------------------+
```

### Bounded-Context Service Roles (`kg-fabric serve --role ...`)

| Service Class | Role Flag | Primary Responsibilities |
| :--- | :---: | :--- |
| **`GraphQueryAndRetrievalService`** | `--role query` | Confidence-gated 5-route GraphRAG (`/v1/rag/query`, `route_explanation`), `:ChunkCluster` routing, `/v1/discover`, `/readyz`, `/v1/warmup`, per-route `p50`/`p95` latency budgets, `/v1/eval/router`. |
| **`GraphIngestionAndBuildService`** | `--role ingestion` | Zero-copy `pgvector` sync, multimodal/AST/CSV/VTT ingestion, warehouse connectors, durable `GraphBuildSaga` execution & reconciliation, `kg_held_facts` quarantine, async jobs/DLQ. |
| **`OntologyGovernanceService`** | `--role governance` | Sub-linear TBox induction, `OntologyProposalRecord` branches & 3-way merge, Cypher blast radius, `OntologyCompatibilityReport`, ODCS/OSI contracts, bidirectional OKF `.zip` bundles, `/v1/graph/export`, `/ui`. |
| **`EnterpriseKGOntologyService`** | `--role all` | Thin ~580-line composition facade wiring all three services via `typing.Protocol` contracts for single-binary deployments and Python SDK callers. |

---

## Swap Anything

Every stage of the pipeline is independently swappable via environment variables, CLI flags, or Python ports:

| Dimension | Swappable Options |
| :--- | :--- |
| **Inputs & Modalities** | Existing `pgvector` tables (`reference` or `copy`), Markdown/plaintext, PDF/DOCX/PPTX/XLSX/Images (`IBM Docling`), Source Code AST (`.py`, `.ts`, `.js`, `.go`, `.java`, `.rs`), Tables (`.csv`, `.tsv`, `.jsonl`), Transcripts (`.vtt`, `.srt`, Whisper `.json`), Warehouses (`Databricks`, `Snowflake`, `Postgres`, `SQLite`, `dbt`), Specs (`OKF v0.2/v0.3`, `ODCS v3`, `OSI v1.0`). |
| **Extraction & Verification** | Zero-model deterministic (`--offline` / AST / CSV / SQL / OKF), Local `Ollama` (`qwen3:8b`), `Anthropic` (`claude-haiku-5-5`), `Google Gemini`, `OpenAI`/vLLM, `AWS Bedrock` — gated by `--verifier exact` (default), `--verifier fuzzy`, or `--verifier off`. |
| **Embedding Spaces** | Federated multi-model native fan-out (`nomic-embed-text`, `all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`, `OpenAI`, `Gemini`, `Bedrock`, or offline `hash`) via `KG_FABRIC_EXTRA_EMBEDDING_MODELS`. |
| **Retrieval Routes & `p95` Budgets** | `FACTUAL_VECTOR` (`1,800 ms`), `STRUCTURED_AGGREGATION` (`2,000 ms`), `GLOBAL_SENSEMAKING` (`2,000 ms`), `LOCAL_MULTIHOP_PPR` (`2,500 ms`), `HYBRID_DRIFT` (`2,800 ms`) — with calibrated confidence & deterministic low-confidence fallback. |
| **Output & Agent Surfaces** | `property_graph` JSON (with `held` + `source_locator`), `jsonld` (W3C JSON-LD + `prov:wasQuotedFrom`), `turtle` (W3C OWL 2 / SHACL), `okf.zip` (Git Markdown bundles), `osi.yaml`, `graphml` (Gephi/yEd), `neo4j_csv` (`neo4j-admin import`), `mermaid`, FastAPI REST, and **27 MCP Tools** (HTTP + `stdio`). |

---

## Comparison with `ontology-anything`

[`gogoymh/ontology-anything`](https://github.com/gogoymh/ontology-anything) (and the *Ontology Trilogy*) pioneered a clean stateless Rust file-to-ontology compiler with proof-before-output quote verification. `enterprise-kg-ontology-fabric` incorporates those verification and provenance guarantees while solving stateful, multi-tenant enterprise federation and retrieval:

| Capability | `ontology-anything` (+ Trilogy) | `enterprise-kg-ontology-fabric` |
| :--- | :---: | :---: |
| **Exact/Fuzzy Quote Verifier + `held` Fact Quarantine** | Yes (`--verifier exact\|fuzzy\|off`) | **Yes** (`QuoteProvenanceVerifier` + RLS/ABAC `kg_held_facts` + steward approve/reject API) |
| **Sub-Chunk Provenance (`char`, `line`, `page`, `cell`, `t_ms`)** | Yes | **Yes** (`SourceLocator` across prose, Docling pages, CSV `R2C4` cells, AST lines, VTT timestamps) |
| **Zero-Model Code AST & Tabular Preprocessors** | Yes (Rust parsers) | **Yes** (`0` LLM calls on Python/TS/JS/Go/Java/Rust ASTs, general CSV/TSV/JSONL, SQL catalogs, OKF) |
| **Universal Graph Exports (`JSON-LD`, `Turtle`, `GraphML`, `Neo4j CSV`, `Mermaid`)** | Yes | **Yes** (`kg-fabric extract -f ...` & ABAC-filtered `GET /v1/graph/export`) |
| **Zero-Copy Federation of Existing Multi-Model `pgvector` KBs** | No | **Yes** (`2.12M` passages / `251` KBs / `3` incompatible neural models, `92.8%` storage reduction) |
| **Multi-Tenant PostgreSQL `NOBYPASSRLS` + `__shared__` + ABAC** | No (single-user local/stateless) | **Yes** (11 RLS tables, Neo4j/Neptune ABAC, zero-re-extraction `POST /v1/acls/sync`) |
| **Live Warehouse Connectors & Bi-Temporal Functional Edges** | Static SQL DDL / local SQLite | **Yes** (`Databricks UC`, `Snowflake`, `Postgres`, `SQLite`, `dbt`, `t_valid`/`t_invalid` time-travel) |
| **5-Route Adaptive GraphRAG (HippoRAG-2 PPR + Leiden + DRIFT)** | SQL/FTS lookup (`auto-ontology-mcp`) | **Yes** (Confidence-gated router, multi-model RRF, HippoRAG-2 Bipartite PPR, Leiden, MMR) |
| **Durable Cross-Store Sagas, Role-Split Pods & `/readyz` Warmup** | Stateless single binary (Rust + gRPC) | **Yes** (`kg_build_sagas` reconciliation, `--role query\|ingestion\|governance`, per-route budgets) |
| **Native Raw Audio/Video Decoding & Lean 4 Theorem Prover** | Yes (Whisper media + `meta-ontology-lean`) | Transcripts (`.vtt`/`.srt`/Whisper JSON) + W3C `pyshacl` & compatibility diffs (no raw audio codec or Lean 4 kernel) |

See **[`docs/ontology_anything_comparison_and_verification.md`](./docs/ontology_anything_comparison_and_verification.md)** for the full technical comparison.

---

## Benchmarks

> **Important Distinction on the `2.12M`-Passage Benchmark**: In the `10.24 GB` (`2,119,445`-passage) `HotpotQA` evaluation below, **`591` shuffled candidate Wikipedia articles (`686` chunks: all gold + adversarial distractor articles for the `60` evaluated questions) underwent live `qwen3:8b` KG extraction**, while the remaining **`2,118,759` Wikipedia and MS MARCO passages served as an unextracted, zero-copy federated multi-model vector haystack** routed via `21,201` Neo4j `:ChunkCluster` centroids. This tests **selective domain KG enrichment over a million-passage federated vector estate**—not LLM KG extraction across all `2.12M` passages. An expanded held-out + unseen-KB (`0%` KG-extracted) + `--role query --warmup` harness is provided in [`examples/live_docker_unseen_kb_and_warmup_benchmark.py`](./examples/live_docker_unseen_kb_and_warmup_benchmark.py).

### 1. Federated Multi-Model GraphRAG over `10.24 GB` / `2.12M` Passages (`251` KBs, `3` Embedding Models, 100% Black-Box CLI + REST + MCP)
*Frozen `src/` SHA-256 `47df320f...` · Unmodified `HotpotQA` validation (`n = 60`: first `30 bridge` + first `30 comparison`) · Standalone `kg-fabric serve` under `kg_app_user` (`NOBYPASSRLS`) + JWT auth · Local Ollama `qwen3:8b` + `nomic-embed-text` + `all-MiniLM-L6-v2` + `bge-small-en-v1.5` · Full report including **all 5 Answer F1 losses**: [`docs/multigb_hotpotqa_benchmark_results.md`](./docs/multigb_hotpotqa_benchmark_results.md)*

| Metric (`n = 60` Unmodified `HotpotQA`) | MCP `search_vector_chunks` (3-Model Routed Vector + BM25) | MCP `query_hybrid_graph_rag` (HippoRAG-2 Bipartite PPR + RRF) | Paired Lift & Exact Two-Sided Test |
| :--- | :---: | :---: | :---: |
| **Supporting-Article Recall@5** | `24.17%` | **`59.17%`** | **`+35.00 pp`** (`+35W / 0L`, sign $p = 5.82 \times 10^{-11}$) |
| **Both Gold Articles in Top-5 (`SupEM@5`)** | `6.67%` (`4/60`) | **`31.67%` (`19/60`)** | **`+25.00 pp` (`4.75x`)**, `+15W / 0L`, **McNemar $p = 0.000061$** |
| **Cross-Model Multi-Hop Subset `SupEM@5` (`n = 40`)** | `0.00%` (`0/40`) | **`35.00%` (`14/40`)** | **`+35.00 pp`**, `+14W / 0L`, **McNemar $p = 0.000122$** |
| **Live `qwen3:8b` End-to-End Answer `EM`** | `26.67%` (`16/60`) | **`43.33%` (`26/60`)** | **`+16.66 pp`**, `+13W / 3L`, **McNemar $p = 0.0213$** |
| **Live `qwen3:8b` End-to-End Answer Token `F1`** | `33.11%` | **`56.43%`** | **`+23.32 pp`**, `+21W / 5L`, **sign $p = 0.0025$** |
| **Warm Steady-State MCP Latency (`p50` / `p95`)** | `1,856 ms` / `2,304 ms` | **`1,802 ms` / `2,264 ms`** | Zero net latency penalty (`--warmup` eliminates cold first-query load) |

### 2. Additional Public & Deterministic Benchmarks

| Benchmark & Dataset | Scope | Measured Result |
| :--- | :--- | :--- |
| **Real Warehouse Schemas (`BIRD` + `Spider` + `Chinook`)** | `19` DBs, `113` tables, `761` columns, `108` FKs, **`502` held-out questions** via Databricks UC, Snowflake & SQLite crawlers | Top-5 gold-table recall: **`70.0%`** (schema text) → **`79.2%`** (+ induced ontology) → **`87.8%`** (GraphRAG); multi-table all-found: **`34.0% → 48.1% → 70.5%`** |
| **`DFKI-SLT/conll04` Fact Extraction** | Full public `288`-sentence test split (`406` human-labelled facts) | `claude-haiku-5-5`: **`0.60–0.63` F1**; local `qwen3:8b` (`think: False` + flat schema): **`0.431` F1** (`1.2%` out-of-ontology predicates vs `17.8%` on `qwen2.5:7b`) |
| **54-Article, 18-Subdomain Live Ollama Corpus** | `2,986` chunks, `24` KBs, `4` OKF bundles, `2` tenants + `__shared__`, `36` paired queries | All-target Recall@5: **`77.8% → 94.4%`** (`+7W / 1L`, McNemar $p = 0.0703$); `135`-file OKF `.zip` round-trip with `0` broken links ([report](./docs/ollama_large_corpus_test_setup_and_results.md)) |
| **Zero-Model Code AST & Quote-Verifier Gate** *(SHA `f00954b2...`)* | `42` Python modules in `src/enterprise_kg_fabric/` + adversarial quote verification suite | **`0` LLM calls**, **`1,074` entities & `2,350` AST triples in `1.75 s`** (`100.0%` exact line-locator match); **`0.00%` unverified hallucinations admitted** (`100.0%` exact `doc[char_start:char_end]` slice match) |
| **50-Query Paraphrase Router Benchmark** *(SHA `f00954b2...`)* | `50` queries (`25` paraphrase pairs across all 5 routes via `POST /v1/eval/router`) | **`100.0%` route accuracy (`1.0000` macro-F1)** and **`100.0%` paraphrase consistency** (`0.97` mean confidence; low-confidence ambiguous queries fall back safely) |

### Reproduce Locally (Workstation-Throttled: 2 CPU Threads, Single-Stream GPU, Below-Normal Priority)
```bash
# 1. Offline lint & 64-test adversarial unit suite (no Docker or GPU needed, ~25s)
ruff check src tests examples
pytest tests/ -q

# 2. Unmodified public Re-DocRED quote-verification + zero-model AST/CSV/VTT benchmark (requires Ollama qwen3:8b)
python examples/benchmark_redocred_and_zero_model_verification.py --num-docs 25 --output-json redocred_report.json

# 3. Black-box 2.12M-passage held-out + unseen-KB (0%-KG) + `--role query --warmup` + Saga benchmark
python examples/live_docker_unseen_kb_and_warmup_benchmark.py --heldout-per-type 15 --unseen-per-type 25
```

---

## Documentation

* **[How the App Works — End-to-End Plain-Spoken Explainer](./docs/how_the_app_works.md)** — Isolation boundaries (`tenant_id` vs `__shared__` vs `domain_path` vs `acl_groups`), 3-service architecture, sagas, quote verification, and operational trade-offs.
* **[`ontology-anything` Comparison, Quote Verification & Universal Exports](./docs/ontology_anything_comparison_and_verification.md)** — Deep dive into `QuoteProvenanceVerifier`, `kg_held_facts`, `SourceLocator`, zero-model preprocessors, `kg-fabric extract`, and side-by-side comparison.
* **[Usage, Readiness (`/readyz`), Per-Route Latency Budgets & AWS EKS Deployment Guide](./docs/usage_and_eks_deployment_guide.md)** — Role-split EKS deployments (`--role query|ingestion|governance`), `--warmup`, environment variables, Presidio PII, and multi-model federation.
* **[`10.24 GB` / `2.12M`-Passage Black-Box `HotpotQA` Benchmark Report](./docs/multigb_hotpotqa_benchmark_results.md)** — Full methodology, throughput breakdown, statistical tests, and verbatim root-cause accounting of every answer loss.
* **[Local Ollama (`qwen3:8b` + `nomic-embed-text`) Multi-Domain Report](./docs/ollama_large_corpus_test_setup_and_results.md)** — `CoNLL04` extraction scoring, 18-subdomain topology, and OKF round-trip verification.
* **[Architecture & Algorithms Guide](./docs/architecture_and_explainer_guide.md)** & **[Interactive HTML Architecture Explorer](./docs/design_and_architecture.html)**.

---

## License

Apache License 2.0 — see [LICENSE](./LICENSE).
