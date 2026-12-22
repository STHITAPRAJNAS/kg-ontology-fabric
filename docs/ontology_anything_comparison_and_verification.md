# Comparison with `ontology-anything`, Proof-Before-Output Quote Verification & Universal Graph Exports

This document compares `enterprise-kg-ontology-fabric` with Minhyeong Yu's ([`gogoymh/ontology-anything`](https://github.com/gogoymh/ontology-anything)) and the broader *Ontology Trilogy* (`ontology-anything`, `meta-ontology-lean`, `auto-ontology-mcp`), details the verification and zero-model capabilities implemented in `enterprise-kg-ontology-fabric`, and candidly lists remaining architectural differences.

---

## 1. Architectural Design Centers: Stateless File Compiler vs. Federated Multi-Tenant GraphRAG Fabric

The two projects started from complementary ends of the enterprise knowledge stack:

* **`ontology-anything` (Chapter I of the Ontology Trilogy)** is a **stateless Rust file-to-graph compiler** (`CLI`, `HTTP`, `gRPC`). Given a file or directory, it runs deterministic preprocessors (for tables/code) or model extraction (for prose/media), enforces a strict verbatim-quote verification gate (`--verifier exact`) that quarantines unverified triples into a `held` array with fine-grained source coordinates, and serializes output into Property Graph JSON, JSON-LD, Turtle, GraphML, Neo4j CSV, or `auto-ontology-mcp` SQLite records.
* **`enterprise-kg-ontology-fabric`** is a **stateful, multi-tenant federated knowledge & GraphRAG platform** (`PostgreSQL 16 pgvector NOBYPASSRLS` + `Neo4j 5 / Amazon Neptune`). It federates hundreds of *already-deployed* `pgvector` tables in place without copying data (even across incompatible `384d`–`1536d` embedding models), crawls live enterprise data warehouses (`Databricks Unity Catalog`, `Snowflake`, `Postgres`, `SQLite`, `dbt`), governs schema evolution via Git-like `OntologyProposalRecord` branches + Cypher blast-radius checks + targeted watermark invalidation, coordinates cross-store updates via durable `GraphBuildSaga` checkpoints, and serves low-latency 5-route Adaptive GraphRAG (`HippoRAG-2 Bipartite PPR`, `Leiden`, `HYBRID_DRIFT`) under kernel Row-Level Security and ABAC.

By adopting `ontology-anything`'s **proof-before-output verification gate, `held` quarantine, sub-chunk `SourceLocator` coordinates, zero-model AST/table preprocessors, universal graph serializers, and stateless `kg-fabric extract` CLI**, `enterprise-kg-ontology-fabric` now bridges single-command local file extraction and multi-GB federated enterprise deployments in one codebase.

---

## 2. How Proof-Before-Output Verification & `held` Quarantine Work

*Modules*: [`../src/enterprise_kg_fabric/provenance_verifier.py`](../src/enterprise_kg_fabric/provenance_verifier.py), [`../src/enterprise_kg_fabric/llm_extractor.py`](../src/enterprise_kg_fabric/llm_extractor.py), [`../src/enterprise_kg_fabric/services/ingestion_build_service.py`](../src/enterprise_kg_fabric/services/ingestion_build_service.py)

Small local LLMs (e.g., 7B–8B parameter models) frequently invent plausible relations between unmentioned entities or misattribute facts across sentences. To prevent ungrounded triples from entering Neo4j/Neptune:

1. **Explicit Quote Extraction**: Structured extraction prompts and grammar-constrained JSON schemas (`_OLLAMA_EXTRACTION_SCHEMA`, `_LLMStructuredTriple`) require `evidence_quote`—the exact supporting sentence or clause copied from the source passage.
2. **Deterministic Verification Gate (`QuoteProvenanceVerifier`)**:
   * **`--verifier exact` (default)**: Locates `evidence_quote` inside the stripped document body (allowing whitespace/smart-quote normalization), computes exact document-level character (`char_start..char_end`) and 1-based line (`line_start..line_end`) offsets, and verifies that **both** `subject` and `object` are grounded in the verified quote (including all digit-bearing technical ID tokens such as `payment-router-01` vs `-02`).
   * **`--verifier fuzzy`**: Uses sentence and sliding-window `SequenceMatcher` alignment (`>= 0.82` default threshold) plus endpoint grounding for lightly paraphrased quotes.
   * **`--verifier off`**: Falls back to passage-level token grounding for high-recall exploratory runs.
3. **Durable, RLS- & ABAC-Protected `kg_held_facts` Quarantine**:
   * Triples that fail verification are **not merged into the graph** and **not silently discarded**. Each rejected triple becomes a `HeldFactRecord` stored in PostgreSQL `kg_held_facts` (under `NOBYPASSRLS` tenant isolation and `caller_acl_groups` ABAC filtering) with a machine-readable `hold_reason`:
     * `QUOTE_NOT_IN_SOURCE` / `QUOTE_BELOW_FUZZY_THRESHOLD`
     * `MISSING_EVIDENCE_QUOTE`
     * `SUBJECT_NOT_IN_SOURCE` / `SUBJECT_NOT_GROUNDED_IN_QUOTE`
     * `OBJECT_NOT_IN_SOURCE` / `OBJECT_NOT_GROUNDED_IN_QUOTE`
     * `PLACEHOLDER_ENDPOINT` / `SELF_LOOP_TRIPLE`
     * `UNAPPROVED_PREDICATE:*` / `DOMAIN_CLASS_MISMATCH:*` / `RANGE_CLASS_MISMATCH:*`
   * **Zero-Copy Reference Hygiene**: For Reference-Mode legacy `pgvector` KBs (`storage == "reference"`), `HeldFactRecord` keeps `SourceLocator` coordinates while clearing `evidence_quote` text so source data is never copied into fabric tables.
   * **Steward Review Workflow**: Stewards inspect quarantined claims via `GET /v1/graph/held-facts` and promote or reject them via `POST /v1/graph/held-facts/{held_id}/resolve` (`{"action": "approve" | "reject", "review_note": "..."}`). ACL revocations (`POST /v1/acls/sync`) and document/KB/tenant deletions cascade automatically to `kg_held_facts`.

---

## 3. Sub-Chunk `SourceLocator` Coordinates & Zero-Model Preprocessors

*Modules*: [`../src/enterprise_kg_fabric/multimodal_ingestor.py`](../src/enterprise_kg_fabric/multimodal_ingestor.py), [`../src/enterprise_kg_fabric/llama_index_bridge.py`](../src/enterprise_kg_fabric/llama_index_bridge.py)

Structured and semi-structured inputs bypass LLM calls completely (`zero_model_parsed = True` → **`0` AI model calls** even when `KG_FABRIC_USE_LIVE_LLM=true`):

| Input Modality | Preprocessor | Zero LLM Calls? | Exact `SourceLocator` Fields Populated |
| :--- | :--- | :---: | :--- |
| **Python Source Code (`.py`)** | `ast.parse` symbol/import/inheritance/call walker | **Yes (`0` calls)** | `char_start`, `char_end`, `line_start`, `line_end`, `symbol_path` (`module:Class.method`) |
| **TS / JS / Go / Java / Rust** | Structural `import`, `class/struct extends`, `function/fn` parser | **Yes (`0` calls)** | `char_start`, `char_end`, `line_start`, `line_end`, `symbol_path` |
| **Tables (`.csv`, `.tsv`, `.jsonl`, Markdown)** | General primary-key + header-driven & SRE column compiler | **Yes (`0` calls on CSV/TSV/JSONL)** | `sheet_name`, `row_index`, `cell_ref` (`R2C4`), `line_start`, `line_end` |
| **Audio/Video Transcripts (`.vtt`, `.srt`, Whisper `.json`)** | WebVTT / SubRip / Whisper timestamp & speaker parser | Speaker triples: **Yes**; prose: configurable | `media_t_start_ms`, `media_t_end_ms`, `char_start`, `char_end` |
| **PDF / DOCX / PPTX / XLSX** | IBM `Docling` `iterate_items` + `prov.page_no` markers | Tables: **Yes**; prose: configurable | `page_number` / `slide_number`, `char_start`, `char_end`, `line_start`, `line_end` |
| **Warehouses, Contracts & OKF** | Databricks/Snowflake/Postgres/SQLite crawlers, ODCS/OSI, OKF | **Yes (`0` calls)** | `doc_id`, `chunk_id`, `domain_path`, FQN table/column lineage |

---

## 4. Universal Graph Export Serializers & Stateless `kg-fabric extract` CLI

*Module*: [`../src/enterprise_kg_fabric/graph_serializers.py`](../src/enterprise_kg_fabric/graph_serializers.py)

Both the stateless CLI (`kg-fabric extract <path> -f <format>`) and the multi-tenant REST API (`GET /v1/graph/export?tenant_id=...&format=<format>&domain_prefix=...`) serialize ABAC-filtered subgraphs into 6 standard formats:

1. **`property_graph` (`application/json`)**: `schema`, `nodes`, `edges` (with `source_locator` & `evidence_snippets`), `held` quarantine array, and `stats`.
2. **`jsonld` (`application/ld+json`)**: W3C JSON-LD `@context` (`owl`, `rdf`, `rdfs`, `prov`, `kg`) + `@graph` reifying edges with `prov:wasQuotedFrom` and `kg:sourceLocator`.
3. **`turtle` (`text/turtle`)**: W3C OWL 2 / RDFS / SHACL TBox shapes + ABAC-filtered ABox individuals and triples.
4. **`graphml` (`application/graphml+xml`)**: Directed XML GraphML with typed `<key>` attributes for **Gephi**, **yEd**, and **Cytoscape**.
5. **`neo4j_csv` (`application/zip`)**: Archive containing `nodes.csv` (`:ID`, `:LABEL`) and `relationships.csv` (`:START_ID`, `:END_ID`, `:TYPE`) ready for `neo4j-admin database import`.
6. **`mermaid` (`text/plain`)**: Ready-to-embed `flowchart LR` Markdown diagram.

_(Alongside bidirectional **`export.okf.zip`** Git Markdown bundles and **`export.osi.yaml`** semantic models.)_

---

## 5. Measured Verification & Zero-Model Results (Frozen `src/` SHA-256 `f00954b2...`)

* **Self-Repository Zero-Model AST Benchmark (`42` Python modules in `src/enterprise_kg_fabric/`)**:
  * **`0` LLM calls**, **`1,074` entities** and **`2,350` structural triples** extracted in **`1,753.7 ms`** (`1,340 triples/s`).
  * **`2,350 / 2,350` (`100.0%`)** triples verified at their exact 1-based `line_start` in the source file.
* **Adversarial Quote-Verification Gate (`--verifier exact`)**:
  * **`100.0%` exact `doc[char_start:char_end]` character-offset slice match** on grounded claims, even across multi-section contextual-prefixed chunks.
  * **`0.00%` unsupported/hallucinated triples admitted** across fabricated quotes (`QUOTE_NOT_IN_SOURCE`), hallucinated endpoints (`OBJECT_NOT_IN_SOURCE`), cross-sentence conflations (`OBJECT_NOT_GROUNDED_IN_QUOTE`), missing quotes (`MISSING_EVIDENCE_QUOTE`), placeholders (`PLACEHOLDER_ENDPOINT`), and self-loops (`SELF_LOOP_TRIPLE`).
* **Unmodified Public `Re-DocRED` + Zero-Model Harness**:
  * Reproduce end-to-end against local Ollama (`qwen3:8b`, throttled to single-stream `concurrency=1` and `2` CPU threads) via:
    ```bash
    python examples/benchmark_redocred_and_zero_model_verification.py --num-docs 25 --output-json redocred_report.json
    ```

---

## 6. Honest Remaining Differences (Non-Goals vs. Future Extensions)

1. **Runtime Language & Wire Protocol**: `ontology-anything` is compiled in Rust with a gRPC streaming interface (`cargo install`), making it lighter as a standalone desktop CLI binary; `enterprise-kg-ontology-fabric` is Python 3.11+ (`FastAPI` HTTP + `MCP` HTTP/`stdio` + `asyncpg` + `neo4j`) optimized around the Python AI/data ecosystem (`Docling`, `Presidio`, `SentenceTransformers`, `pyshacl`, `sqlglot`).
2. **Raw Audio/Video Codec Decoding**: `enterprise-kg-ontology-fabric` ingests time-coded `.vtt`, `.srt`, and Whisper `.json` transcripts with exact millisecond locators, whereas `ontology-anything` invokes audio transcription / video keyframe pipelines directly on raw `.mp3`/`.mp4` binaries.
3. **Formal Theorem-Proving (`meta-ontology-lean`)**: `enterprise-kg-ontology-fabric` validates structural & data constraints via W3C SHACL (`pyshacl`), Cypher blast-radius subgraphs, and `OntologyCompatibilityReport` (`COMPATIBLE_NO_REBUILD` / `ADDITIVE_TARGETED` / `BREAKING_GLOBAL`), rather than compiling TBox axioms into the Lean 4 theorem prover for formal logical satisfiability certificates.
