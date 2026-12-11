# Local Ollama (`qwen3:8b` + `nomic-embed-text`) E2E Usability & Large-Corpus Benchmark Report

This document records the exact test setup, corpus topology, reproduction commands, empirical measurements (including confidence intervals, exact McNemar $p$-values, losses, and quality-auditor warnings), and production fixes from testing `enterprise-kg-ontology-fabric` end-to-end with **100% local Ollama models** (`qwen3:8b` + `nomic-embed-text`) against **live Docker PostgreSQL 16 (`pgvector` + `NOBYPASSRLS`)** and **Neo4j 5**.

---

## 1. Executive Summary & Runtime Environment

All three evaluation suites ran locally with **zero cloud API keys** and **zero mock stubs** on:

| Component | Configuration Verified |
| :--- | :--- |
| **Vector, TBox & Governance Store** | PostgreSQL 16 + `pgvector` HNSW + `GIN(tsv)` + **9 fail-closed RLS tables** accessed exclusively as least-privilege role `kg_app_user` (`NOSUPERUSER NOBYPASSRLS`) |
| **Bi-Temporal Property Graph** | Neo4j 5 (`bolt://`, `:Entity` `TEXT INDEX`, `:OntologyClass`, `:OntologyRelation`, `:ChunkCluster`, bi-temporal `:KG_RELATION`) |
| **Local Neural Embeddings** | Ollama `nomic-embed-text:latest` (`137M` F16, `336 MB` VRAM, `2,048`-token context window, `768d` native KB vectors + `256d` canonical vectors via `/api/embed` with `fallback_on_error=False`) |
| **Local Generative & Structured LLM** | Ollama `qwen3:8b` (`8.2B` Q4_K_M, `6.3 GB` VRAM, `8,192` context window via `/api/chat` with `think: False`, `temperature: 0.0`, `repeat_penalty: 1.05`, and JSON Schema `format` enforcement) |
| **Frozen Source Tree SHA-256** | `f64920fcb8b173250f3dea69134bf1807e67d4bb34506d8987bf54dd815f3a52` (`src/enterprise_kg_fabric/**/*.py` prior to final 2,986-chunk run; follow-up Path-4 latency & induction cap hardened in PR #21) |

### Summary Across All Three Live Suites

| Suite | Script | Corpus Scale | Headline Outcome | Key Honest Trade-Off / Limit Observed |
| :--- | :--- | :--- | :--- | :--- |
| **1. Functional & Kernel RLS E2E** | [`../examples/live_docker_ollama_qwen_full_usability_e2e.py`](../examples/live_docker_ollama_qwen_full_usability_e2e.py) | `9` docs, `4` KBs, `2` domains / `4` subdomains, `2` tenants + `__shared__` | **`18 / 18` checks passed in `79.54 s`**; Quality Scorecard **`93.58 (Grade A)`**, LLM-judge faithfulness **`1.00`** | Re-importing an 8-file OKF bundle with `KG_FABRIC_USE_LIVE_LLM=true` took `30.5 s` (`~1.47 s` per local 8B LLM call) |
| **2. Public Labelled Fact Extraction (`DFKI-SLT/conll04`)** | [`../examples/score_llm_extraction_on_labelled_data.py`](../examples/score_llm_extraction_on_labelled_data.py) | `288` unmodified news sentences, `406` human-labelled facts, `5` relations | Relaxed F1 improved **`0.229 → 0.431`** (`0.515` recall, `0.370` precision, `0` failed calls, **`1.2%` out-of-ontology predicates** vs `17.8%` on `qwen2.5:7b`) | Local 8B (`0.431` F1 at `0.68 sentences/s`) matches `qwen2.5:7b`/`14b` (`0.44–0.46`) and trails `claude-haiku-5-5` (`0.60–0.63`) by ~18–20 F1 points |
| **3. Large Multi-Domain / 18-Subdomain Corpus & 36-Query Paired Ablation** | [`../examples/live_docker_ollama_large_corpus_usability.py`](../examples/live_docker_ollama_large_corpus_usability.py) | **`54` full Wikipedia articles** (`1.23M` chars → `2,935` chunks) + `4` OKF bundles + `6`-table SQLite = **`24` KBs / `2,986` chunks** across `6` domains & `18` subdomains (up to 3 levels deep) | `nomic-embed-text` **`79.8 chunks/s`**; `47` `qwen3:8b` topic summaries in `46.2 s`; `135`-file `finance` OKF `.zip` round-trip with `0` broken links; 36-query Recall@5 **`77.8% → 94.4%`** (`7` wins vs `1` loss, McNemar $p = 0.0703$) | Open-domain 8B extraction ran at `0.30 chunks/s` (`642 s` for `195` chunks); Quality Scorecard **`75.66 (Grade B)`** flagged `66.7%` sampled faithfulness & `52.5%` strict domain/range compliance on open-domain edges |

---

## 2. Reproducing the Tests Locally

### Prerequisites
1. Start Docker PostgreSQL 16 (`pgvector`) and Neo4j 5 from the repository root:
   ```bash
   docker compose up -d --wait
   ```
2. Pull the two local Ollama models:
   ```bash
   ollama pull qwen3:8b
   ollama pull nomic-embed-text
   ```
3. Configure environment variables:
   ```bash
   # Linux / macOS
   export OLLAMA_BASE_URL=http://127.0.0.1:11434
   export KG_FABRIC_USE_LIVE_LLM=true
   export KG_FABRIC_LLM_PROVIDER=ollama
   export KG_FABRIC_LLM_MODEL=qwen3:8b
   export KG_FABRIC_EMBEDDING_PROVIDER=ollama
   export KG_FABRIC_EMBEDDING_MODEL=nomic-embed-text
   export KG_FABRIC_PG_PASS="<your-postgres-password>"
   export KG_FABRIC_NEO4J_PASS="<your-neo4j-password>"
   export PYTHONUNBUFFERED=1
   ```
   ```powershell
   # Windows PowerShell
   $env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
   $env:KG_FABRIC_USE_LIVE_LLM = "true"
   $env:KG_FABRIC_LLM_PROVIDER = "ollama"
   $env:KG_FABRIC_LLM_MODEL = "qwen3:8b"
   $env:KG_FABRIC_EMBEDDING_PROVIDER = "ollama"
   $env:KG_FABRIC_EMBEDDING_MODEL = "nomic-embed-text"
   $env:KG_FABRIC_PG_PASS = "<your-postgres-password>"
   $env:KG_FABRIC_NEO4J_PASS = "<your-neo4j-password>"
   $env:PYTHONUNBUFFERED = "1"
   ```

### Running Each Suite
```bash
# Suite 1: 8-stage functional, OKF hierarchy & Postgres NOBYPASSRLS audit (~80s)
python examples/live_docker_ollama_qwen_full_usability_e2e.py

# Suite 2: Unmodified public CoNLL04 fact-extraction benchmark (288 sentences, ~7m)
python examples/score_llm_extraction_on_labelled_data.py --download /tmp/conll04_test.json
python examples/score_llm_extraction_on_labelled_data.py /tmp/conll04_test.json ollama qwen3:8b

# Suite 3: 54-Wikipedia-article, 6-domain, 18-subdomain (2,986-chunk, 24-KB) benchmark
# Default extracts 8 chunks/KB across all 18 Wikipedia KBs + all OKF & SQLite KBs (~13-18m on one 8B GPU).
# Adjust KG_FABRIC_LARGE_BENCH_CHUNKS_PER_KB (e.g. 4 or 16) to trade extraction depth vs GPU runtime.
python examples/live_docker_ollama_large_corpus_usability.py
```

---

## 3. Multi-Tenant, Shared-KB & 3-Level Domain/Subdomain Architecture Tested

A recurring enterprise question is how **database tenancy (`tenant_id`)**, **shared corporate/regulatory KBs (`__shared__`)**, **business domain hierarchies (`domain_path`)**, and **document/entity ABAC (`acl_groups`)** relate to one another. Suite 3 exercises all four boundaries simultaneously:

```text
PostgreSQL 16 (NOBYPASSRLS) + Neo4j 5 Cluster
├── SHARED_TENANT_ID = "__shared__"  (Platform-admin write-only; FOR SELECT readable by all tenants under ABAC)
│   └── Domain: compliance
│       ├── compliance/privacy             [ACL: public]   (GDPR, HIPAA, CCPA)
│       ├── compliance/financial_audit     [ACL: public]   (Sarbanes-Oxley, PCI DSS, Basel III)
│       └── compliance/security_standards  [ACL: secops]   (ISO/IEC 27001, NIST CSF, SOC)
│
├── Tenant A: T_ENT  (Isolated enterprise tenant — invisible to T_PARTNER)
│   ├── Domain: cloud
│   │   ├── cloud/containers               [ACL: public]   (Kubernetes, Docker, Containerd)
│   │   ├── cloud/containers/service_mesh  [ACL: public]   (Envoy, Service mesh, Linkerd)  <-- 3 levels deep
│   │   └── cloud/observability            [ACL: public]   (Prometheus, Grafana, OpenTelemetry)
│   ├── Domain: data
│   │   ├── data/relational                [ACL: public]   (PostgreSQL, SQLite, ACID)
│   │   ├── data/graph                     [ACL: public]   (Neo4j, Graph database, RDF)
│   │   └── data/streaming                 [ACL: public]   (Apache Kafka, Apache Flink, Apache Spark)
│   ├── Domain: security
│   │   ├── security/cryptography          [ACL: public]   (TLS, OpenSSL, Public-key cryptography)
│   │   ├── security/vulnerabilities       [ACL: secops]   (Log4Shell, Heartbleed, CVE)
│   │   └── security/access_control        [ACL: public]   (Zero trust, RBAC, OAuth)
│   ├── Domain: finance  (+ `enterprise_finance` & `financial_risk` OKF + 6-table SQLite warehouse)
│   │   ├── finance                        [ACL: public]   (Customer, SettlementAccount, euroclear-main-account)
│   │   ├── finance/billing                [ACL: public]   (CommercialInvoice, acme-emea-corp, inv-2026-8840)
│   │   ├── finance/payments               [ACL: public]   (SWIFT, ACH, SEPA + `payments_sre` OKF)
│   │   ├── finance/treasury               [ACL: treasury] (Repurchase agreement, Sovereign wealth fund, Central bank)
│   │   └── finance/treasury/derivatives   [ACL: treasury] (Interest rate swap, CVA, Credit default swap) <-- 3 levels deep
│   └── Domain: healthcare  (+ `healthcare_clinical` OKF)
│       ├── healthcare/clinical_trials     [ACL: clinical] (Clinical trial, Randomized controlled trial, FDA)
│       ├── healthcare/informatics         [ACL: public]   (FHIR, HL7, Electronic health record)
│       └── healthcare/pharmacology        [ACL: clinical] (Pharmacokinetics, Monoclonal antibody, Adverse drug reaction)
│
└── Tenant B: T_PARTNER  (Isolated partner tenant with `secops` ACL)
    └── Sees `__shared__` public + secops compliance KBs; sees ZERO rows/entities from `T_ENT`
```

---

## 4. Suite 1 Detailed Results — 8-Stage Functional & Kernel RLS Audit

[`../examples/live_docker_ollama_qwen_full_usability_e2e.py`](../examples/live_docker_ollama_qwen_full_usability_e2e.py) verifies every write/read security boundary and governance workflow end-to-end:

| Stage | Workflow Verified | Latency | Result |
| :--- | :--- | :---: | :--- |
| **Stage 1** | `platform_admin` ingests & extracts `__shared__` KB (`compliance/pci` public + `compliance/secops` embargoed); tenant admin write attempt rejected (`403`); direct `asyncpg` raw SQL as `kg_app_user` (`NOBYPASSRLS`) verifies unscoped `SELECT = 0`, tenant `SELECT = 2`, `UPDATE 0`, `DELETE 0`, and `INSERT` blocked with `InsufficientPrivilegeError` | `10.49 s` | **5 / 5 PASS** |
| **Stage 2** | Stage hierarchical `enterprise_finance` OKF bundle (`finance`, `finance/billing`, `finance/treasury` with `SovereignCounterparty` `extends: Customer`) as proposal + embed raw billing/treasury prose KBs via `nomic-embed-text` | `0.14 s` | **2 / 2 PASS** |
| **Stage 3** | Live `qwen3:8b` bottom-up ontology induction onto isolated proposal (`4.94 s`) + live `qwen3:8b` natural-language steward comment revision adding synonym `CentralBankCounterparty` (`1.59 s`, `revision_mode=live_llm`) + 3-way rebase merge (`17` classes, `18` relations) | `6.53 s` | **3 / 3 PASS** |
| **Stage 4** | Live `qwen3:8b` KG extraction (`12` entities, `17` active edges, W3C SHACL `true`) + Neo4j round-trip persistence check on `nordic-sovereign-fund` (`domain_path="finance/treasury"`, `legal_country="NO"`, `sovereign_rating="AAA"`) | `18.65 s` | **1 / 1 PASS** |
| **Stage 5** | Spherical k-means topic clustering (`7` clusters) with live `qwen3:8b` cluster summaries + `/v1/discover` spanning tenant + `__shared__` KBs | `4.23 s` | **1 / 1 PASS** |
| **Stage 6** | Live `qwen3:8b` 4-path Hybrid GraphRAG synthesis across tenant billing + `__shared__` PCI-DSS (`6.76 s`) with zero treasury/secops leakage; Postgres & Neo4j prefix `domain_filter` (`["finance"]` = `12` entities vs `["finance/treasury"]` = `4` entities); `T_B` (`secops`) reads `__shared__` embargo while seeing `0` `T_A` data | `6.76 s` | **3 / 3 PASS** |
| **Stage 7** | `KGQualityAuditor` with live `llm_judge:ollama:qwen3:8b` (`93.58` Grade `A`, triple faithfulness `1.00`) | `1.18 s` | **1 / 1 PASS** |
| **Stage 8** | Scoped `KB → OKF` `.zip` export (`domain_prefix="finance/billing"`, `include_evidence_passages=true` → `12` files, zero treasury leakage) + lossless re-import into clean tenant (`8` concepts, `15` relations, `0` unresolved links) | `30.50 s` | **2 / 2 PASS** |
| **Total** | **`54` live `qwen3:8b` calls (`37,704` input tokens, `6,847` output tokens)** | **`79.54 s`** | **`18 / 18` PASS** |

---

## 5. Suite 2 Detailed Results — Unmodified Public `CoNLL04` Fact Extraction (`288` Sentences)

To measure `qwen3:8b`'s factual triple-extraction accuracy against human ground truth rather than self-authored text, we ran [`../examples/score_llm_extraction_on_labelled_data.py`](../examples/score_llm_extraction_on_labelled_data.py) unmodified over the entire `DFKI-SLT/conll04` test split (`288` news sentences, `406` labelled facts across `4` classes and `5` relations).

### Model & Prompt Ablation on Full `CoNLL04` Test Split (`n = 288` Sentences, `406` Gold Facts)

| Model & Adapter Configuration | Throughput | Failed Calls | Out-of-Ontology Predicates | Strict P / R / F1 | Relaxed P / R / F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen3:8b` (Initial: system-turn brief + Pydantic `$defs` + `"Return empty triples"`) | `3.21 sent/s` | `0` | `0 / 166` (`0.0%`) | `0.277 / 0.113 / 0.161` | `0.434 / 0.155 / 0.229` |
| **`qwen3:8b` (Final: user-turn `_build_extraction_prompt` + flat `additionalProperties: False` schema)** | **`0.68 sent/s`** | **`0`** | **`7 / 566` (`1.2%`)** | **`0.297 / 0.409 / 0.344`** | **`0.370 / 0.515 / 0.431`** |
| `qwen2.5:7b` (OpenAI-compat baseline from `CHANGELOG.md`) | `0.60 sent/s` | `0` | `112 / 629` (`17.8%`) | — | `0.370 / 0.560 / 0.440` |
| `qwen2.5:14b` (OpenAI-compat baseline from `CHANGELOG.md`) | `0.17 sent/s` | `0` | — | — | `0.470 / 0.440 / 0.460` |
| `claude-haiku-5-5` (Anthropic hosted baseline from `CHANGELOG.md`) | `~4.0 sent/s` | `0` | — | — | `0.730 / 0.530 / 0.615` |

### Per-Relation Breakdown for Final `qwen3:8b` (`288` Sentences)

| Relation | Gold Facts | Predicted Facts | Relaxed Precision | Relaxed Recall | Relaxed F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Kill` (`KILLED`) | `47` | `65` | `0.569` | `0.787` | **`0.661`** |
| `Live_In` (`LIVES_IN`) | `97` | `171` | `0.415` | `0.742` | **`0.533`** |
| `Work_For` (`WORKS_FOR`) | `76` | `139` | `0.324` | `0.592` | **`0.419`** |
| `Located_In` (`LOCATED_IN`) | `90` | `146` | `0.281` | `0.456` | **`0.347`** *(was `0.000` initially)* |
| `OrgBased_In` (`ORG_BASED_IN`) | `96` | `38` | `0.342` | `0.146` | **`0.204`** *(often misclassified as `LOCATED_IN`)* |

**Key Takeaway**: Moving the ontology brief into the `user` message and replacing Pydantic's `$defs` / `additionalProperties: true` schema with a flat `additionalProperties: False` JSON schema nearly doubled `qwen3:8b`'s relaxed F1 (`0.229 → 0.431`) and kept invalid predicate drift at `1.2%` (15x cleaner than `qwen2.5:7b`'s `17.8%`). However, like other 7B–14B models, `qwen3:8b` frequently confuses `ORG_BASED_IN` with `LOCATED_IN` and over-extracts secondary mentions (`0.370` precision vs Claude Haiku's `0.730`).

---

## 6. Suite 3 Detailed Results — `2,986`-Chunk, `54`-Wikipedia-Article, `18`-Subdomain Corpus

### 6.1 Stage-by-Stage Timings & Resource Usage
- **Total Wall-Clock Runtime**: `1,200.28 s` (`20.0 min` — including `405 s` in Stage 5 prior to gating off the redundant Path-4 live LLM call on non-synthesizing queries; see Section 7 #8)
- **Ollama `qwen3:8b` Token Usage**: `288` live calls, `387,384` input tokens, `60,698` output tokens (`0` DLQ failures)

| Stage | Operation | Wall Time | Measured Output |
| :--- | :--- | :---: | :--- |
| **1a** | Concurrent Wikimedia API fetch (`54` full-text articles) | `0.79 s` | `1,233,981` characters across `6` domains & `18` subdomains |
| **1b** | Hierarchical chunking + Ollama `nomic-embed-text` (`768d` + `256d`) + Postgres RLS upsert | `36.76 s` | **`2,935` chunks (`560` in `__shared__`) at `79.8 chunks/s`** |
| **2** | Stage & merge `4` OKF bundles + `6`-table SQLite connector + `qwen3:8b` induction & steward comment revision | `49.26 s` | `24` KBs registered; `T_ENT` TBox `v1.5.0` (`32` classes, `34` relations); `__shared__` TBox (`23` classes, `26` relations) |
| **3** | Balanced live `qwen3:8b` KG extraction (`8` chunks/KB across `18` Wikipedia KBs + all OKF & SQLite chunks) + ER + SHACL + Leiden | `642.12 s` | `195` chunks extracted (`0.30 chunks/s`), **`0` DLQ**, **SHACL `true`**, **`535` canonical entities**, **`653` active edges**, **`21` Neo4j `domain_path`s** |
| **4** | Spherical k-means clustering across **all `2,986` chunks** + live `qwen3:8b` cluster summaries + `/v1/discover` | `46.23 s` | **`47` topic clusters** (`47` live `qwen3:8b` summaries) |
| **5** | 36-query paired retrieval evaluation (`Vector+BM25` vs `4-Path GraphRAG`) + `3` live `qwen3:8b` synthesized answers | `404.98 s`* | `Vector+BM25` `77.8%` (`p50=179.7 ms`) vs **`GraphRAG` `94.4%`**; live `qwen3:8b` synthesis `p50=3,275.3 ms` |
| **6** | 3-level `domain_filter` (`cloud` → `cloud/containers` → `cloud/containers/service_mesh`) on Postgres & Neo4j + 4-group ABAC & `T_PARTNER` isolation | `0.42 s` | **100% PASS (`0` cross-domain, ABAC, or cross-tenant leaks)** |
| **7** | Multi-subdomain `finance` `KB → OKF` `.zip` export (`include_evidence_passages=true`) + clean-tenant re-import | `11.23 s` | **`135` OKF files (`109,329` bytes `.zip`)** across `5` finance subdomains → **`128` concepts, `151` edges, `0` unresolved links** |
| **8** | 4-Dimension `KGQualityAuditor` with live `llm_judge:ollama:qwen3:8b` | `5.72 s` | **`75.66` (Grade `B`)** — all 6 findings reported verbatim below |

*\*Note on Stage 5 latency: During the frozen-hash run, `rag_engine.query` invoked a live LLM Path-4 Cypher-intent call even when `synthesize_with_llm=False`, adding `~11.5 s` p50 latency for `admin`/`writer` callers (compared to `113.4 ms` p50 when LLM calls were disabled). PR #21 gated live LLM Path-4 planning strictly to `synthesize_with_llm=True` or `STRUCTURED_AGGREGATION`, restoring `~120–180 ms` p50 retrieval latency for all callers.*

---

### 6.2 Paired 36-Query Retrieval Ablation — Before & After RRF Calibration

Running `36` multi-concept queries at `top_k=5` on a **partially extracted large corpus** (`195` chunks in Neo4j vs `2,986` chunks in `pgvector` — the standard enterprise steady state where vector stores hold 10–100x more narrative passages than the extracted graph) exposed a critical RRF calibration bug on the first run and validated the fix on the frozen rerun:

| Configuration (`n = 36` Queries, `top_k = 5`, Empty = `0`) | All-Target Recall@5 | Wilson 95% CI | Mean Concept Recall | Wins vs Vector+BM25 | Losses vs Vector+BM25 | Two-Sided Exact McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Hybrid Vector + BM25 (`nomic-embed-text` + GIN)** | `28 / 36` (`77.8%`) | `[61.9%, 88.3%]` | `90.3%` | — | — | — |
| **4-Path GraphRAG (Pre-Fix: uncalibrated PPR `0.022 + 0.45*psc + 0.06`)** | `15 / 36` (`41.7%`) | `[27.1%, 57.8%]` | `58.3%` | `0` | **`12`** *(severe regression)* | `0.000488` |
| **4-Path GraphRAG (Post-Fix Frozen Run: `1 / (60 + rank)` RRF fusion)** | **`34 / 36` (`94.4%`)** | **`[81.9%, 98.5%]`** | **`97.7%`** | **`7`** | **`1`** | **`0.070312`** |

#### Per-Category Breakdown (Post-Fix Frozen Run `569466`)

| Query Category | Queries | Vector+BM25 All-Target@5 | 4-Path GraphRAG All-Target@5 | Vector+BM25 Mean Concept Recall | 4-Path GraphRAG Mean Concept Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Direct Multi-Entity Technical (`Q01–Q12`)** | `12` | `83.3%` (`10/12`) | **`100.0%` (`12/12`)** | `91.7%` | **`100.0%`** |
| **2. Cross-Domain & Shared `__shared__` Compliance (`Q13–Q24`)** | `12` | `66.7%` (`8/12`) | **`91.7%` (`11/12`)** | `86.1%` | **`95.8%`** |
| **3. Hybrid OKF + SQLite Warehouse + Wikipedia (`Q25–Q36`)** | `12` | `83.3%` (`10/12`) | **`91.7%` (`11/12`)** | `93.1%` | **`97.2%`** |

#### All Discordant Pairs (7 Wins and 1 Loss)
- **7 GraphRAG Wins** (Vector+BM25 missed at least one required target concept in top-5; 4-Path GraphRAG recovered all targets via multi-seed coverage, MMR diversification, and PPR bridge passages):
  1. `Q05 (direct)`: *How do Neo4j property graphs differ from Resource Description Framework RDF triples?*
  2. `Q10 (direct)`: *How do SWIFT messaging and Single Euro Payments Area SEPA clear cross-border euro transfers?*
  3. `Q14 (cross_domain)`: *How do Payment Card Industry Data Security Standard PCI DSS (`__shared__`) and Transport Layer Security (`T_ENT`) protect payment networks?*
  4. `Q21 (cross_domain)`: *Compare Apache Spark batch analytics and Apache Flink stream processing over Apache Kafka topics.*
  5. `Q23 (cross_domain)`: *How does pharmacokinetics guide dosing of monoclonal antibody therapies in clinical trials?*
  6. `Q30 (hybrid_okf)`: *What public-key cryptography mechanisms underpin OpenSSL and Transport Layer Security handshakes?*
  7. `Q32 (hybrid_okf)`: *How do graph databases represent connected entities compared to relational SQLite and PostgreSQL tables?*
- **1 GraphRAG Loss** (Vector+BM25 hit all 3 targets in top-5; GraphRAG hit 2 of 3):
  1. `Q36 (hybrid_okf)`: *How are monoclonal antibody adverse drug reactions monitored in randomized controlled trials?* — MMR lexical diversification ($\lambda = 0.78$) promoted a distinct clinical-trial methodology passage into slot #5, displacing the `Adverse drug reaction` chunk to rank #6.

---

### 6.3 Verbatim `KGQualityAuditor` Findings on the Open-Domain 8B Graph (`75.66 Grade B`)

Unlike the small curated 9-document graph (`93.58 Grade A`), running `KGQualityAuditor` (`llm_judge:ollama:qwen3:8b`) on `522` entities and `645` edges extracted by an 8B local model from dense Wikipedia prose surfaced six concrete governance findings:

1. **`[HIGH | TBOX]`**: *"269/566 active edge(s) violate TBox domain/range constraints (compliance=52.5%)."* — Open-domain Wikipedia entities were linked using predicates declared with narrow OKF/SQLite domain/range classes (e.g., `Customer -> SettlementAccount`).
2. **`[HIGH | EXTRACTION]`**: *"2284/2426 ingested chunk(s) (94%) yielded 0 extracted entities or edges."* — Expected because the benchmark extracted a bounded `max_chunks_per_kb=8` slice (`195` chunks) while leaving the remaining `2,284` Wikipedia chunks in the vector/cluster layer.
3. **`[HIGH | EXTRACTION]`**: *"Sampled triple faithfulness score is 66.7% across 12 edge(s) (`llm_judge:ollama:qwen3:8b`)."* — Consistent with `qwen3:8b`'s `0.370` precision on CoNLL04: roughly one-third of open-domain 8B triples over-generalize or invert relations when judged strictly against source snippets.
4. **`[HIGH | ENTITY_RESOLUTION]`**: *"Found 16 suspected unmerged duplicate entity pair(s)."* — Open-domain surface variations (e.g., abbreviated vs expanded institutional names across Wikipedia articles) remained separate below the `0.80` ER cosine threshold.
5. **`[MEDIUM | TOPOLOGY]`**: *"Only 48% of registered KBs are linked across silos (11 isolated KB(s))."* — Specialized subdomains (e.g., `healthcare/pharmacology` vs `cloud/containers`) naturally form separate connected components.
6. **`[LOW | TBOX]`**: *"0 approved class(es) and 2 approved predicate(s) have 0 ABox instances (utilization=97%)."*

---

## 7. Ten Real Bugs & Scale Bottlenecks Caught and Fixed via Live Ollama Testing

| # | Defect Uncovered | Root Cause | Fix Applied |
| :--- | :--- | :--- | :--- |
| **1** | W3C OWL/SHACL Turtle crash on live `qwen3:8b` induction | `qwen3:8b` proposed spaced class names (`"TLS Terminator"`), crashing `rdflib` URI serialization | Added `normalize_ontology_class_name` / `normalize_ontology_predicate` in [`../src/enterprise_kg_fabric/models.py`](../src/enterprise_kg_fabric/models.py) + `_safe_iri_local` in [`../src/enterprise_kg_fabric/ontology_inducer.py`](../src/enterprise_kg_fabric/ontology_inducer.py) |
| **2** | Low `qwen3:8b` CoNLL04 recall (`0.155`, F1 `0.229`) | System-turn `"Return empty triples"` + Pydantic `$defs` (`additionalProperties: true`) biased GBNF decoding toward `[]` | Switched `_call_ollama_structured` in [`../src/enterprise_kg_fabric/llm_extractor.py`](../src/enterprise_kg_fabric/llm_extractor.py) to user-turn `_build_extraction_prompt` + flat `additionalProperties: False` schema (`F1 0.229 → 0.431`) |
| **3** | `41.7%` GraphRAG Recall@5 regression (`12` losses) on `2,986`-chunk partial graph | PPR passages got `0.022 + 0.45*psc + 0.06 ≈ 0.15` and hyphenated English words (`"cross-border"`) got `+0.08`, swamping dual-channel `pgvector+BM25` Rank #1 (`0.0328`); `GLOBAL_SENSEMAKING` returned `chunk_contexts=[]` | Calibrated PPR fusion to `1 / (60 + rank)` RRF scale, restricted `id_bonus` to digit-bearing IDs, and attached vector RRF chunks to `GLOBAL_SENSEMAKING` in [`../src/enterprise_kg_fabric/rag_engine.py`](../src/enterprise_kg_fabric/rag_engine.py) & [`../src/enterprise_kg_fabric/adaptive_router.py`](../src/enterprise_kg_fabric/adaptive_router.py) (`41.7% → 94.4%`) |
| **4** | `sync_warehouse_connector` ran for `8+ min` on a 6-table SQLite DB | `auto_build_graph=True` across connector/OKF/contract/proposal syncs called `build_or_update_knowledge_graph` without scoping `kb_ids`, extracting all `2,375` unrelated Wikipedia chunks | Added `kb_ids` + `max_chunks_per_kb` to `build_or_update_knowledge_graph` and scoped all 7 `auto_build_graph` paths in [`../src/enterprise_kg_fabric/service.py`](../src/enterprise_kg_fabric/service.py) |
| **5** | `11.7 s` p50 query latency on `query_graph_rag(synthesize_with_llm=False)` | Path-4 Cypher planner fired a live LLM call for `writer`/`admin` callers even on non-synthesizing, non-aggregation queries | Gated live LLM Path-4 planning strictly to `synthesize_with_llm=True` or `STRUCTURED_AGGREGATION` in [`../src/enterprise_kg_fabric/rag_engine.py`](../src/enterprise_kg_fabric/rag_engine.py) + `repeat_penalty=1.05` |
| **6** | Oversized single-newline Wikipedia sections risking 2,048-token embed overflow | Chunker only split `#` headers and `\n\n` double newlines | Added MediaWiki `== Section ==` & oversized single-newline splitting in [`../src/enterprise_kg_fabric/llama_index_bridge.py`](../src/enterprise_kg_fabric/llama_index_bridge.py) + `truncate: True` in [`../src/enterprise_kg_fabric/vector_clustering.py`](../src/enterprise_kg_fabric/vector_clustering.py) |
| **7** | `180`/`220`-char snippet slice cutting off chunk text after `~130`-char headers | Contextual `[Domain \| KB \| Section]` prefix consumed most of the `180`-char preview passed to LLM synthesis | Expanded passage evidence window to `700` chars in [`../src/enterprise_kg_fabric/rag_engine.py`](../src/enterprise_kg_fabric/rag_engine.py) |
| **8** | YAML 1.1 `"Norway problem"` on `legal_country: NO` | Unquoted `NO` parsed as boolean `False` in `enterprise_finance` | Quoted ISO country codes in [`../src/enterprise_kg_fabric/okf_bundles.py`](../src/enterprise_kg_fabric/okf_bundles.py) and tightened restricted-to-public property merge guard in [`../src/enterprise_kg_fabric/entity_resolution.py`](../src/enterprise_kg_fabric/entity_resolution.py) |
| **9** | Broken relative `.md` links when re-importing `include_evidence_passages=true` OKF exports | Quoted raw chunks inside `## Source Evidence Passages` retained original relative Markdown links | Flattened inline `[label](href)` links inside quoted evidence passages in [`../src/enterprise_kg_fabric/okf_bundles.py`](../src/enterprise_kg_fabric/okf_bundles.py) |
| **10** | Inflated `llm_summary_calls` & 15-KB induction JSON truncation at `2,048` tokens | `llm_summary_calls` incremented even when circuit breaker returned `None`; 15-KB induction generated >270 lines of JSON | Counted `llm_summary_calls` only on non-empty LLM output in [`../src/enterprise_kg_fabric/service.py`](../src/enterprise_kg_fabric/service.py) and bounded single-pass induction to 10 core classes/relations in [`../src/enterprise_kg_fabric/ontology_inducer.py`](../src/enterprise_kg_fabric/ontology_inducer.py) |

---

## 8. Practical Sizing & Architecture Recommendations for Local Ollama Deployments

1. **Use `nomic-embed-text` + `POST /v1/clusters/rebuild` for Immediate Corpus-Wide Coverage**:
   - `nomic-embed-text` embeds at **`~80 chunks/s`** (`~21 minutes` per `100,000` chunks on one GPU), and spherical k-means topic clustering + `qwen3:8b` cluster summaries summarize `3,000` chunks in **`~46 seconds`** (`1` LLM call per cluster instead of `1` per chunk).
2. **Hydrate the Typed Graph Incrementally with `max_chunks_per_kb` + Structured Sources First**:
   - Ingest deterministic **OKF bundles** (`/v1/okf/ingest`), **ODCS/OSI data contracts** (`/v1/contracts/ingest`), and **warehouse schemas** (`/v1/catalog/connectors/{id}/sync`) first — they compile `0.98`-confidence domain ontologies and cross-plane bridges in seconds.
   - Layer in unstructured prose extraction across large KBs using `POST /v1/graph/build` with `max_chunks_per_kb` (or background `POST /v1/jobs/build` batches) so every subdomain gets balanced graph coverage without starving downstream KBs.
3. **Keep Steward Proposal Review Active When Extracting with 8B Local Models**:
   - `qwen3:8b` is fast and reliable for **query synthesis, topic cluster summarization, steward comment JSON patches, and LLM faithfulness auditing**, while open-domain triple extraction (`0.431` CoNLL04 F1, `66.7%` Wikipedia faithfulness) benefits from staging novel concepts via `/v1/ontology/proposals` + `QUARANTINED_CANDIDATE` gating (or pairing `nomic-embed-text` locally with a higher-precision vLLM/hosted 32B–70B/Haiku/Flash model for ABox fact extraction).
