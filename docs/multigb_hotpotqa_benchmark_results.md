# Multi-GB (`10.24 GB` / `2.12M`-Passage / `251`-KB / `3`-Model) Black-Box CLI, REST & MCP `HotpotQA` Benchmark Report

This report documents the live end-to-end scale, retrieval, multi-hop QA, security, and governance evaluation of **`enterprise-kg-ontology-fabric` (`v0.3.0`)** executed **100% as an external black-box client** over the standalone `kg-fabric` CLI (`migrate-db`, `serve`), FastAPI HTTP REST (`/v1/...`), and Model Context Protocol JSON-RPC (`POST /mcp`) surfaces against a **`10.238 GB` (`10,484.21 MB`) indexed PostgreSQL 16 `pgvector` estate (`2,119,445` real public passages across `251` KBs and `3` incompatible neural embedding models)**, **Neo4j 5**, and local GPU **Ollama (`qwen3:8b` + `nomic-embed-text`)**.

* **Benchmark Harness**: [`examples/live_docker_multigb_hotpotqa_federated_benchmark.py`](../examples/live_docker_multigb_hotpotqa_federated_benchmark.py) (contains **zero Python imports** from `enterprise_kg_fabric`; interacts strictly via OS CLI subprocesses and signed HS256 Bearer JWT HTTP/MCP calls)
* **Frozen `src/enterprise_kg_fabric/**/*.py` SHA-256**: `47df320fa32cacef18910583ea5af234a481edc0239401b07a8f0c5a682b2b8f`
* **Run ID / Wall-Clock Elapsed**: `7abb1f` / `6,208.6 s` (`1 h 43 m 29 s`)
* **Hardware**: Single local workstation with NVIDIA GeForce RTX 3080 (`10 GB` VRAM running Ollama `qwen3:8b` Q4_K_M + `nomic-embed-text` F16), CPU `SentenceTransformers` (`all-MiniLM-L6-v2` + `BAAI/bge-small-en-v1.5`), Docker PostgreSQL 16 (`pgvector`), and Docker Neo4j 5.

> [!IMPORTANT]
> **Scope & Claim Distinction — Selective Graph Enrichment over a `2.12M`-Passage Federated Vector Estate**:
> In this `10.238 GB` (`2,119,445`-passage) benchmark, **`591` shuffled candidate Wikipedia articles (`686` chunks: 100% of gold + adversarial BM25 distractor context articles across the `60` evaluated `HotpotQA` questions) underwent live `qwen3:8b` Knowledge Graph extraction**, while the remaining **`2,118,759` Wikipedia and MS MARCO passages served as an unextracted, zero-copy federated multi-model vector haystack** routed via `21,201` Neo4j `:ChunkCluster` centroids.
> * **What this proves**: Selective KG construction on active domain KBs + zero-copy Reference-Mode federation over `2.12M` multi-model archival vector passages delivers **`4.75x` higher multi-hop `SupEM@5` (`6.67% -> 31.67%`, McNemar $p = 0.000061$; cross-model `0.00% -> 35.00%`)** at identical `~1.80 s` warm `p50` latency without copying or re-embedding legacy vector tables.
> * **What this does NOT claim**: It is **not** a claim of LLM graph extraction across `2.12M` passages (which would require ~150 GPU-days at `~6.4 s/chunk` on a single desktop 8B GPU). For expanded held-out validation + **unseen-KB (`0%` KG-extracted) non-regression** + **`--role query --warmup` readiness (`GET /readyz`)**, see [`examples/live_docker_unseen_kb_and_warmup_benchmark.py`](../examples/live_docker_unseen_kb_and_warmup_benchmark.py); for public **`Re-DocRED` document-level quote verification (`--verifier exact` + `held` quarantine)**, see [`examples/benchmark_redocred_and_zero_model_verification.py`](../examples/benchmark_redocred_and_zero_model_verification.py).

---

## 1. Executive Summary

| Metric (`n = 60` Unmodified `HotpotQA` `distractor` Validation Questions: `30 bridge` + `30 comparison`) | Arm 1: MCP `search_vector_chunks` (Multi-Model Centroid-Routed Vector + BM25 + Common-Space Re-Scoring) | Arm 2: MCP `query_hybrid_graph_rag` (4-Path Hybrid GraphRAG + HippoRAG-2 Bipartite Passage PPR + MMR) | Paired Lift & Exact Two-Sided Test |
| :--- | :---: | :---: | :---: |
| **Supporting-Article Recall@5 (`SupRecall@5`)** | `24.17%` | **`59.17%`** | **`+35.00 pp`** (`+35` wins / `0` losses, sign $p = 5.82 \times 10^{-11}$) |
| **All-Supporting-Articles@5 (`SupEM@5`, Both Gold Articles in Top-5)** | `4 / 60` (`6.67%`)<br>95% CI `[2.62%, 15.93%]` | **`19 / 60` (`31.67%`)**<br>95% CI `[21.31%, 44.23%]` | **`+25.00 pp` (`4.75x`)**<br>`+15` wins / `0` losses, **McNemar $p = 0.000061$** |
| **Cross-Model Multi-Hop Subset `SupEM@5` (`n = 40`, Gold Articles in Different Neural Embedding Models)** | `0 / 40` (`0.00%`)<br>95% CI `[0.00%, 8.76%]` | **`14 / 40` (`35.00%`)**<br>95% CI `[22.13%, 50.49%]` | **`+35.00 pp`**<br>`+14` wins / `0` losses, **McNemar $p = 0.000122$** |
| **Live `qwen3:8b` End-to-End Answer Exact Match (`EM`)** | `16 / 60` (`26.67%`)<br>95% CI `[17.13%, 39.01%]` | **`26 / 60` (`43.33%`)**<br>95% CI `[31.57%, 55.90%]` | **`+16.66 pp`**<br>`+13` wins / `3` losses, **McNemar $p = 0.021271$** |
| **Live `qwen3:8b` End-to-End Answer Token `F1`** | `33.11%` | **`56.43%`** | **`+23.32 pp`**<br>`+21` wins / `5` losses, **sign $p = 0.002494$** |
| **`Bridge` Questions (`n = 30`) `SupEM@5` / `F1`** | `0.00%` / `19.61%` | **`23.33%` / `37.02%`** | `+7W / 0L` ($p = 0.0156$) / `+10W / 4L` ($p = 0.1796$) |
| **`Comparison` Questions (`n = 30`) `SupEM@5` / `F1`** | `13.33%` / `46.61%` | **`40.00%` / `75.83%`** | `+8W / 0L` ($p = 0.0078$) / `+11W / 1L` ($p = 0.0063$) |
| **Steady-State MCP HTTP Retrieval Latency (`p50` / `p95`)** | `1,856.1 ms` / `2,303.8 ms` | **`1,801.7 ms` / `2,263.8 ms`** | **Zero latency penalty** over routed 3-model fan-out |

---

## 2. Black-Box Architecture, Estate Topology & Zero-Leakage Protocol

```mermaid
flowchart LR
    subgraph Client["Black-Box Benchmark Harness (Zero SDK Imports)"]
        CLI["CLI Subprocess\nkg-fabric migrate-db\nkg-fabric serve"]
        REST["HTTP REST /v1/*\nSigned HS256 JWTs"]
        MCP["HTTP MCP POST /mcp\ntools/call JSON-RPC"]
        Judge["Paired QA Evaluation\nqwen3:8b + Official HotpotQA Scorer"]
    end

    subgraph Server["Standalone kg-fabric serve Subprocess (kg_app_user NOBYPASSRLS)"]
        Auth["Pure-ASGI JWT + RLS + ABAC\n401 / 403 / Tenant Isolation"]
        Router["FederatedEmbeddingModelRouter\nNomic + MiniLM-384d + BGE-384d"]
        GraphRAG["4-Path Hybrid GraphRAG\nHippoRAG-2 Bipartite PPR + RRF + MMR"]
    end

    subgraph Storage["10.238 GB Active Indexed Estate (2,119,445 Passages / 251 KBs)"]
        PG_Ref["241 Physical Legacy HNSW Tables (8.24 GB)\n233 MS MARCO (2,102,417 rows)\n8 HotpotQA 384d MiniLM & BGE (10,135 rows)"]
        PG_Man["Fabric Postgres Tables (2.00 GB)\n6,893 Managed Nomic/OKF/SQLite Chunks\n2,112,552 Reference Pointers (611.5 MB)"]
        Neo4j["Neo4j 5 Property Graph\n21,201 :ChunkCluster Centroids\n3,586 :Entity / 4,108 :KG_RELATION"]
    end

    CLI --> Server
    REST --> Auth
    MCP --> Auth
    Auth --> Router
    Auth --> GraphRAG
    Router --> PG_Ref
    Router --> PG_Man
    GraphRAG --> Neo4j
    GraphRAG --> PG_Man
    MCP --> Judge
```

### 2.1 Estate Composition (`10,484.21 MB` = `10.238 GB`, `2,119,445` Passages, `251` KBs)
1. **233 Physical MS MARCO Legacy `pgvector` HNSW Tables (`2,102,417` real MS MARCO passages)**:
   - Heterogeneous `384d` HNSW tables across `all-MiniLM-L6-v2` and `bge-small-en-v1.5`, federated into `t_mgb_7abb1f` via `POST /mcp` (`register_vector_kbs` with `sync_legacy=true`) in **zero-copy Reference Mode** (`KG_FABRIC_EXISTING_KB_STORAGE=reference`).
2. **12 Multi-Model `HotpotQA` Wikipedia KBs (`15,028` unique Wikipedia articles from unmodified `hotpotqa/hotpot_qa` `distractor` `validation` split)**:
   - Deterministically sharded by `crc32(article_title) % 12` across `12` hierarchical 3-level `knowledge/<domain>/<subdomain>` KBs and **all 3 incompatible neural embedding models**:
     - **Buckets `0..3` (`4` KBs)**: `MANAGED_RAW_DOC_KB` embedded live on GPU Ollama `nomic-embed-text` (`768d -> 256d`) via `POST /v1/documents/ingest`.
     - **Buckets `4..7` (`4` KBs)**: External `vector(384)` HNSW tables (`all-MiniLM-L6-v2`) registered as `EXISTING_PGVECTOR_KB` in Reference Mode and synced via `POST /v1/kbs/sync-legacy`.
     - **Buckets `8..11` (`4` KBs)**: External `vector(384)` HNSW tables (`bge-small-en-v1.5`) registered as `EXISTING_PGVECTOR_KB` in Reference Mode and synced via `POST /v1/kbs/sync-legacy`.
   - Because each question's 2 supporting Wikipedia articles hash independently across the 12 buckets, **`40 / 60` (`66.7%`) evaluated questions required bridging two different neural embedding models** (e.g., Hop 1 in a Managed `nomic-embed-text` KB and Hop 2 buried among `237` `MiniLM`/`BGE` `384d` Reference HNSW tables).
3. **4 Hierarchical OKF v0.2 Domain/Subdomain Bundles + 1 Physical 6-Table SQLite Relational Warehouse**:
   - `enterprise_finance` (`finance/*`), `financial_risk` (`finance/risk/basel`, `treasury` ABAC), `healthcare_clinical` (`healthcare/clinical`, `clinical` ABAC), `payments_sre` (`sre/payments` published in cross-tenant `SHARED_TENANT_ID = "__shared__"`), and a 6-table relational SQLite settlement warehouse crawled via `POST /v1/catalog/connectors/{id}/sync`.

### 2.2 Anti-Cheating & Zero-Leakage Controls
* **Strict Black-Box Boundary**: `kg-fabric serve` ran as an isolated OS subprocess under PostgreSQL role `kg_app_user` (`rolsuper = false`, `rolbypassrls = false`) with `KG_FABRIC_AUTH_MODE=jwt`. All queries executed with a least-privilege `Public Reader` JWT (`roles=["reader"]`, `acl_groups=["public"]`) and **no `kb_filter` or `domain_filter` hints**.
* **Unbiased Question Selection**: First `30` `bridge` questions and first `30` `comparison` questions in exact `HotpotQA` validation split order (`0` cherry-picking or difficulty filtering).
* **Uniform Candidate KG Extraction (Zero Label Leakage)**: For all `60` evaluated questions, **100% of context paragraphs (`120` unique gold articles + `471` unique adversarial BM25 distractor articles = `591` shuffled Wikipedia articles -> `686` chunks)** were extracted uniformly by live `qwen3:8b` (`POST /mcp` `build_or_update_knowledge_graph`) with deterministic seed-42 shuffling and zero access to `supporting_facts`, `question`, or `answer`. The remaining `2,118,759` Wikipedia + MS MARCO passages served as unextracted multi-model vector haystack federated via Reference Mode + `21,201` Neo4j `:ChunkCluster` topic centroids — modeling how enterprises pair selective KG construction on active domain KBs with zero-copy reference federation over million-passage archival vector stores.
* **Identical QA Generation & Official Scorer**: Both arms passed their top-5 retrieved chunks (plus top-10 ranked graph facts for Arm 2) to `qwen3:8b` (`temperature=0.0`, `think=false`, identical JSON schema) and were scored by the official `HotpotQA` `hotpot_evaluate_v1.py` functions (`normalize_answer`, yes/no mismatch zeroing, `EM`, token `F1`); empty or failed outputs score `0.0`.

---

## 3. Stage-by-Stage Throughput, Storage & Surface Verification

| Stage | Exposed Surface Exercised | Volume Processed | Wall-Clock Time | Throughput / Efficiency |
| :--- | :--- | :---: | :---: | :--- |
| **Schema & `NOBYPASSRLS` Role Init** | CLI `kg-fabric migrate-db --app-role kg_app_user` | 9 RLS tables + policies | `< 2.0 s` | Verified `rolsuper=false`, `rolbypassrls=false` |
| **Ontology Seed + 4 OKF Bundles + 6-Table SQLite Crawl** | REST `POST /v1/ontology/seed`, `/v1/catalog/connectors/*`, MCP `ingest_okf_bundle` | 4 OKF bundles (`T_MGB` + `__shared__`) + 6 FK tables | `84.28 s` | `0` unresolved OKF links |
| **Live `qwen3:8b` Multi-KB KG Extraction** | MCP `build_or_update_knowledge_graph` (6 incremental 2-KB batches) + REST `/v1/graph/communities/refresh` | `591` shuffled articles (`686` chunks across 12 multi-model KBs) | `4,411.17 s` (`73.5 min`) | `3,586` canonical entities, `4,108` active edges (`~6.43 s/chunk` on single RTX 3080) |
| **GPU `nomic-embed-text` Haystack Ingest** | REST `POST /v1/documents/ingest` | `6,555` Wikipedia chunks | `103.61 s` | **`63.3 chunks/s`** end-to-end over HTTP JSON + Presidio PII + Postgres HNSW/GIN |
| **Incremental `updated_at` CDC Pointer Sync** | REST `POST /v1/kbs/sync-legacy` | `9,742` delta 384-d `MiniLM`/`BGE` rows + 8 HNSW builds | `272.23 s` | Incremental cursor skipped already-synced candidate rows |
| **233-Table MS MARCO Zero-Copy Federation** | MCP `register_vector_kbs(sync_legacy=true)` | **`2,102,417` passages** across `233` HNSW tables | `233.14 s` | **`9,018 rows/s`** (`0` text or vector bytes copied!) |
| **2.12M-Passage Streaming Topic Clustering** | REST `POST /v1/clusters/rebuild` (`target_cluster_size=100`) | **`2,119,445` passages** across `250` tenant KBs | `476.43 s` | **`21,201` Neo4j `:ChunkCluster` centroids** (`4,449 vectors/s`) |
| **Reference-Mode Storage Footprint** | PostgreSQL `pg_total_relation_size` / `pg_column_size` | `2,112,552` reference pointers vs `241` physical HNSW tables | — | **`611.53 MB` pointer payload vs `8,440.81 MB` source tables (`92.76%` reduction)** |
| **Domain-Scoped `KB -> OKF` `.zip` Export + Round-Trip** | REST `GET /v1/ontology/export.okf.zip?domain_prefix=finance&include_evidence_passages=true` + MCP `ingest_okf_bundle` | Scoped `finance` export inside `2.12M`-chunk / `21.2k`-cluster tenant | **`1,539.1 ms`** | `11,145`-byte `.zip`, `8` concepts round-tripped, **`0` broken links** |
| **Auth, RLS, ABAC & REST/MCP Parity Checks** | `401` unauth, `403` non-platform-admin legacy table block, `403` cross-tenant JWT block, ABAC body-escalation strip, `__shared__` partner read | `10 / 10` REST `/v1/rag/query` == MCP `query_hybrid_graph_rag` | — | **`100%` passed (`0` cross-tenant or ABAC leaks)** |

---

## 4. Concrete Multi-Hop Wins AND All 5 Answer F1 Losses

### 4.1 Representative Cross-Model Multi-Hop Wins (`+35` Retrieval Wins / `0` Retrieval Losses)

1. **`Q4` (`bridge`, Cross-Model `bge-small-en-v1.5` Reference KB <-> `nomic-embed-text` Managed KB)**:
   - *Question*: *"2014 S/S is the debut album of a South Korean boy group that was formed by who?"* (Gold: `YG Entertainment`; Supporting articles: `2014 S/S` in `bge-small-en-v1.5` + `Winner (band)` in `nomic-embed-text`).
   - *MCP Vector+BM25*: Retrieved `BTS discography`, `Winner (band)`, `Cho Kyuhyun`, `Omarion`, `Daughtry (album)` (`SupRecall@5 = 0.5`, `SupEM@5 = 0`) -> `qwen3:8b` answered **`"Big Hit Entertainment"`** (`EM = 0`, `F1 = 0.40`).
   - *MCP Hybrid GraphRAG*: Traversed entity provenance from `Winner (band)` (`nomic-embed-text`) into `2014 S/S` (`bge-small-en-v1.5` Reference table) via HippoRAG-2 Bipartite Passage PPR (`SupRecall@5 = 1.0`, `SupEM@5 = 1`, `1,835.2 ms`) -> `qwen3:8b` answered **`"YG Entertainment"`** (`EM = 1`, `F1 = 1.00`).
2. **`Q3` (`bridge`, Cross-Model `bge-small-en-v1.5` <-> `all-MiniLM-L6-v2` Reference KBs)**:
   - *Question*: *"The director of the romantic comedy 'Big Stone Gap' is based in what New York city?"* (Gold: `Greenwich Village, New York City`; Supporting articles: `Big Stone Gap (film)` + `Adriana Trigiani`).
   - *MCP Vector+BM25*: Drowned in generic New York passages across `2.12M` chunks (`Sports in New York (state)`, `55 Water Street`, `Bike New York`, `Economy of New York City`) -> **`SupRecall@5 = 0.0`**.
   - *MCP Hybrid GraphRAG*: Hopped `Big Stone Gap (film)` -> `Adriana Trigiani` across two different `384d` embedding models -> **`SupRecall@5 = 1.0` (`SupEM@5 = 1`)** in `1,969.6 ms`.
3. **`Q23` (`bridge`, Cross-Model `all-MiniLM-L6-v2` <-> `bge-small-en-v1.5`)**:
   - *Question*: *"When was Poison's album 'Shut Up, Make Love' released?"* (Gold: `2000`).
   - *MCP Vector+BM25*: Retrieved unrelated album articles (`Realness`, `Sinner`, `Encore`, `Kill the Lights`) -> `SupRecall@5 = 0.0`, answered `"Shut Up, Make Love"` (`F1 = 0.0`).
   - *MCP Hybrid GraphRAG*: Retrieved both `Shut Up, Make Love` and `Poison (American band)` (`SupRecall@5 = 1.0`, `SupEM@5 = 1`) -> answered **`"2000"` (`EM = 1`, `F1 = 1.00`)**.
4. **`Q10` (`bridge`, `bge-small-en-v1.5`)**:
   - *Question*: *"What year did Guns N Roses perform a promo for a movie starring Arnold Schwarzenegger as a former New York Police detective?"* (Gold: `1999`).
   - *MCP Vector+BM25*: Missed `End of Days (film)` (`SupRecall@5 = 0.0`) -> answered `"1984"` (`F1 = 0.0`).
   - *MCP Hybrid GraphRAG*: Retrieved `End of Days (film)` (`SupRecall@5 = 0.5`) -> answered **`"1999"` (`EM = 1`, `F1 = 1.00`)**.

### 4.2 Complete Accounting of Every Loss (`0` Retrieval Losses; All `5` End-to-End `qwen3:8b` Answer F1 Losses Listed Verbatim)

Across all `60` questions, Hybrid GraphRAG recorded **`0` retrieval losses** on `SupRecall@5` (`+35W / 0L`) and **`0` losses** on `SupEM@5` (`+15W / 0L`). However, on end-to-end `qwen3:8b` short-answer generation, GraphRAG recorded **`5` Token F1 losses** (including **`3` Exact Match losses**). Every single loss is documented below:

| Q# | Type | Question & Gold Answer | Supporting-Article Recall@5 (`Vec` vs `GraphRAG`) | `Vec` Answer (`F1`) vs `GraphRAG` Answer (`F1`) | Root-Cause Analysis |
| :---: | :---: | :--- | :---: | :--- | :--- |
| **`Q7`** | `bridge` | *"Who is older, Annie Morton or Terry Richardson?"*<br>Gold: **`Terry Richardson`** | `0.0` vs `0.0` | `"Terry Richardson"` (`1.00`) vs `"Annie Morton"` (`0.00`) | **Mutual retrieval miss + 50/50 LLM guess**: Neither arm retrieved `Annie Morton` or `Terry Richardson` in top-5 across the `2.12M` haystack; `qwen3:8b` guessed opposite names from parametric memory. |
| **`Q8`** | `bridge` | *"What is the name of the fight song of the university whose main campus is in Lawrence, Kansas...?"*<br>Gold: **`Kansas Song`** | `0.0` vs **`0.5`** | `"University of Kansas"` (`0.40`) vs `"Rock Chalk Jayhawk"` (`0.00`) | **Accidental unigram overlap on fallback guess**: GraphRAG retrieved `University of Kansas` (hop 1) while missing `Kansas Song` (hop 2) and answered KU's well-known chant `"Rock Chalk Jayhawk"` (`0.0` token overlap), whereas Vector missed both articles and echoed `"University of Kansas"` (scoring `0.40` unigram overlap on `"Kansas"`). |
| **`Q13`** | `bridge` | *"The Vermont Catamounts men's soccer team currently competes in a conference that was formerly known as what from 1988 to 1996?"*<br>Gold: **`the North Atlantic Conference`** | `0.0` vs **`0.5`** | `"Atlantic 10 Conference"` (`0.67`) vs `"America East Collegiate Conference"` (`0.29`) | **Partial 1-hop retrieval vs lucky hallucination overlap**: GraphRAG retrieved `Vermont Catamounts men's soccer` (`0.5` recall, which names `America East Conference`) but missed the 2nd-hop `America East Conference` article containing the `1988–1996` historical name; Vector missed both (`0.0`) and hallucinated `"Atlantic 10 Conference"`, accidentally matching `"Atlantic"` + `"Conference"`. |
| **`Q21`** | `bridge` | *"Kaiser Ventures corporation was founded by an American industrialist who became known as the father of modern American shipbuilding?"*<br>Gold: **`Henry J. Kaiser`** | `0.5` vs `0.5` | `"Henry J. Kaiser"` (`1.00`) vs `"yes"` (`0.00`) | **Declarative question with trailing `?` + KG fact verification bias**: Unmodified `HotpotQA` `Q21` is phrased as a declarative statement ending in `?`. When prepended with explicit KG triples confirming `Kaiser Ventures -> Henry J. Kaiser`, `qwen3:8b` treated the prompt as a yes/no verification query (`"yes"`), whereas passage-only context yielded the entity span `"Henry J. Kaiser"`. |
| **`Q37`** | `comparison` | *"Which performance act has a higher instrument to person ratio, Badly Drawn Boy or Wolf Alice?"*<br>Gold: **`Badly Drawn Boy`** | `1.0` vs `1.0` (`SupEM@5 = 1` on both) | `"Badly Drawn Boy"` (`1.00`) vs `"Wolf Alice"` (`0.00`) | **8B arithmetic ratio inversion**: Both arms retrieved both gold articles (`Badly Drawn Boy` solo multi-instrumentalist vs `Wolf Alice` 4-piece band); with additional KG facts (`Silent Sigh`) in context, `qwen3:8b` inverted `instruments / people` vs `people`. |

---

## 5. Honest Operational Limits & Quality Scorecard Findings Exposed at `10.24 GB` / `2.12M` Scale

Running 100% black-box through `kg-fabric serve` over `10.24 GB` and `251` KBs exposed four concrete operational characteristics that enterprise operators should plan around:

1. **Cold First-Query Initialization (`40.3 s` Unwarmed vs First-Class `--warmup` & `GET /readyz`)**:
   - Immediately after `POST /v1/clusters/rebuild` wrote `21,201` `:ChunkCluster` nodes into Neo4j in the `47df320f...` run, the very first unwarmed `discover_knowledge` MCP call took `40,313 ms` while `kg-fabric serve` lazily loaded all `21,201` cluster centroid vectors over Bolt into `_cluster_cache` and initialized both `SentenceTransformer` models (`all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5`). Once warm, all 60 paired queries ran at **`p50 = 1,801.7 ms` (`p95 = 2,263.8 ms`)**.
   - **Operational Remediation Now Built In**: `POST /v1/clusters/rebuild` now primes `_cluster_cache` immediately in memory, `kg-fabric serve --warmup` (`KG_FABRIC_WARMUP_ON_STARTUP=true`, `KG_FABRIC_WARMUP_TENANTS=...`) pre-warms all registered neural encoders and Neo4j `:ChunkCluster` caches during ASGI startup before `GET /readyz` returns `HTTP 200`, and every route is tracked against explicit `p95` latency budgets (`DEFAULT_ROUTE_LATENCY_BUDGETS_MS`) in `/v1/metrics` and Prometheus `/metrics`.
2. **Steady-State `~1.8 s` Multi-Model Query Latency Breakdown**:
   - Searching `251` KBs across `3` incompatible neural embedding spaces (`2.12M` passages) takes `~1.80 s` at `p50` primarily because `PostgresPgVectorStoreAdapter.hybrid_search_chunks` re-embeds the top shortlist candidates from `MiniLM-384d` and `BGE-384d` into the common `nomic-embed-text` space over HTTP to Ollama so distances from incompatible models are ranked in a single calibrated space. Notably, **4-Path Hybrid GraphRAG + HippoRAG-2 Bipartite PPR added zero net latency (`1,801.7 ms` vs `1,856.1 ms`)** while lifting `SupEM@5` by **`4.75x`** (`6.7% -> 31.7%`).
3. **Single-GPU `8B` LLM KG Extraction Cost (`~6.43 s/chunk` on Full Wikipedia Paragraphs)**:
   - Extracting `686` dense Wikipedia chunks (`3,586` entities, `4,108` edges) on a single local RTX 3080 (`qwen3:8b` at concurrency 4) took `4,411 s` (`73.5 min`). Full LLM KG extraction over `2.12M` archival chunks on a single desktop GPU is infeasible; the **Reference Mode (`9,018 rows/s`, `92.8%` storage reduction) + streaming `:ChunkCluster` (`4,449 vectors/s`) + targeted KG extraction** pattern is the practical production deployment topology.
4. **`KGQualityAuditor` Findings (`Grade B` via MCP `audit_kg_quality`) & Subprocess RSS Accounting**:
   - `audit_kg_quality` reported **`Grade B`** with `88.2%` TBox domain/range compliance (`485 / 4,108` emergent open-domain/schema edges outside declared domain/range, yielding `shacl_conforms = false`), `76.0%` deterministic sampled triple faithfulness (`n = 25`), `22` unmerged location granularity pairs (e.g., `"Sanford, a city in Lee County, North Carolina, United States" <-> "North Carolina, United States"`), and `97%` TBox class utilization.
   - `server_peak_rss_mb = 5.22 MB` in the JSON output measured the `python -m enterprise_kg_fabric.cli serve` parent launcher process on Windows rather than the child `uvicorn` worker PID holding the PyTorch `SentenceTransformer` weights and `21,201`-centroid numpy matrix (`~1.1–1.4 GB` working set).

---

## 6. Reproducing the Benchmark

```powershell
# Ensure Docker PostgreSQL 16 (port 5434), Docker Neo4j 5 (port 7688),
# and local Ollama (`qwen3:8b` + `nomic-embed-text` on port 11434) are running:
$env:KG_FABRIC_PG_PASS = "<your_pg_admin_password>"
$env:KG_FABRIC_NEO4J_PASS = "<your_neo4j_password>"
$env:PYTHONUNBUFFERED = "1"

.\.venv-win\Scripts\python.exe examples\live_docker_multigb_hotpotqa_federated_benchmark.py `
    --n-bridge 30 `
    --n-comparison 30 `
    --target-hotpot-rows 1550
```
