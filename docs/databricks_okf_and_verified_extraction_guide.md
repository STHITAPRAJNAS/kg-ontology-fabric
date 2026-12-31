# Enterprise Data Warehouses, Bidirectional OKF Bundles & Verified Extraction Guide

This guide documents three core enterprise capabilities of `enterprise-kg-ontology-fabric`:
1. **Hexagonal Warehouse Catalog Adapters (`WarehouseCatalogAdapterPort`)** for Databricks Unity Catalog, Snowflake, PostgreSQL, SQLite, and `dbt`—including local/CI benchmark warehouse emulation without cloud credentials.
2. **Bidirectional Open Knowledge Format (`OKF v0.2 / v0.3`) Bundles** as first-class **inputs and outputs** across raw `pgvector` KBs, unstructured documents, source code, and data warehouse tables.
3. **Proof-Before-Output Quote Verification (`QuoteProvenanceVerifier`)**, RLS/ABAC `kg_held_facts` quarantine, sub-chunk `SourceLocator` provenance, and zero-model deterministic preprocessors.

---

## 1. Hexagonal Data Warehouse Integration & Benchmark Emulation (`WarehouseCatalogAdapterPort`)

### Production Warehouse Connectors
All data warehouse crawlers implement [`WarehouseCatalogAdapterPort`](../src/enterprise_kg_fabric/adapters/warehouse_adapters.py) (`async def crawl_tables(connector: WarehouseConnectorConfig) -> list[CatalogTableSpec]`) and are wired into `GraphIngestionAndBuildService` via `svc.warehouse_adapters`:

| Platform | Adapter Class | Authentication & Metadata Crawled |
| :--- | :--- | :--- |
| **`databricks`** | `DatabricksUnityCatalogAdapter` | OAuth 2.0 M2M (`POST {host}/oidc/v1/token`, `client_credentials`) or PAT; paginated `/api/2.1/unity-catalog/schemas` & `/tables` (`DELTA` columns, PK/FK `table_constraints`, Unity Catalog `properties`, `updated_at` watermarks, and `upstream_tables` lineage). |
| **`snowflake`** | `SnowflakeCatalogAdapter` | RSA Key-Pair (`PKCS#8` PEM), SSO `authenticator`, or password; `INFORMATION_SCHEMA.{TABLES,COLUMNS}` + `SHOW PRIMARY KEYS` / `SHOW IMPORTED KEYS` + `LAST_ALTERED` incremental watermarks. |
| **`postgres`** | `PostgresCatalogAdapter` | Read-only `information_schema` tables, columns, comments, primary keys, and foreign keys (automatically skipping internal `kg_*` fabric tables). |
| **`sqlite`** | `SqliteCatalogAdapter` | Read-only `?mode=ro` `sqlite_master`, `PRAGMA table_info`, and `PRAGMA foreign_key_list` introspection. |

**Example values and joins that nobody declared.** An agent that writes SQL must know how a value is written (`'SME'` or `'small'`, `'201203'` or `'2012-03'`). Set `read_example_values: true` on a `postgres` or `sqlite` connector. Then `get_context` gives, for each table that fits, the type, the comment and a few values of its columns, and all values if there are at most 12.

- It is off by default, because it reads data and not only names. Columns with a tag that contains `pii` are skipped. Card numbers, social security numbers and the like are masked in every answer, as always.
- Postgres: the values come from the statistics that `ANALYZE` keeps. SQLite: from the first 100,000 rows.
- A column that is named like the primary key of another table becomes a join only if at least 95% of up to 1,000 checked values stand in that table. The answer says "not declared" and the share.
| **`dbt` & SQL Logs** | `DataPlatformCatalogIngestor` | `POST /v1/catalog/dbt-manifest` (`manifest.json` models, sources, tests, MetricFlow `semantic_models`) and `POST /v1/catalog/mine-sql-history` (`sqlglot` AST join & `CREATE TABLE AS SELECT` lineage discovery). |

All connector credentials are referenced strictly by `KG_FABRIC_CONN_*` environment variable names (`validate_connector_secret_refs`), never persisted in plaintext inside PostgreSQL, and non-loopback warehouse hosts enforce `https://`.

### Relational-to-Domain Auto-Ontology Induction
When `induce_domain_ontology=True` on a connector (`POST /v1/catalog/connectors` -> `POST /v1/catalog/connectors/{id}/sync`), [`RelationalSchemaOntologyInducer`](../src/enterprise_kg_fabric/schema_ontology_inducer.py):
1. Filters out staging/scratch tables (`stg_*`, `tmp_*`, `bronze.*`) unless `include_staging_tables=True`.
2. Classifies physical tables into `DOMAIN_ENTITY`, `FACT_EVENT`, `SCD_ENTITY` (bi-temporal Type-2 tables), or `ASSOCIATIVE_JOIN_RELATION` (promoting M:N bridge tables directly into OWL ObjectProperties).
3. Normalizes table/column identifiers into Layer-0-anchored domain classes (`Loan`, `Account`, `Customer`, `Invoice`), promotes declared and inferred foreign keys into functional semantic relations (`HAS_ACCOUNT`, `BILLED_TO_CUSTOMER`), and detects shared-PK subtype hierarchies (`SUBCLASS_OF`).
4. Stamps every `DataTable` and schema-induced domain entity with a canonical physical `resource` URI (`databricks://<catalog>.<schema>.<table>`, `snowflake://...`, `postgresql://...`, `sqlite://...`) and tracks `last_schema_snapshot` so dropped warehouse tables are automatically retracted on subsequent syncs.

### Local & CI Databricks Emulation from Public Benchmark Datasets
Because local developer workstations and CI runners typically cannot reach a live cloud Databricks workspace, `enterprise-kg-ontology-fabric` ships a spec-faithful **Databricks Unity Catalog REST v2.1 Emulator** powered by unmodified public relational benchmarks (**BIRD** `bird_finance`, **BIRD** `bird_schools`, **Chinook**, **Spider**):

* **In-Process Zero-Socket Adapter Injection (`httpx.ASGITransport`)**:
  ```python
  from enterprise_kg_fabric import (
      DatabricksUnityCatalogBenchmarkAdapter,
      EnterpriseKGOntologyService,
      WarehouseConnectorConfig,
  )

  svc = EnterpriseKGOntologyService()
  svc.register_warehouse_adapter(
      "databricks",
      DatabricksUnityCatalogBenchmarkAdapter(
          catalog_name="lakehouse_prod",
          sqlite_schema_paths={
              "bird_finance": "path/to/bird_finance.sqlite",   # optional; falls back to BIRD/Chinook DDL
          },
          page_size=3,  # exercises cursor pagination across /schemas and /tables
      ),
  )
  ```
* **Out-of-Process Subprocess / Docker Testing (`build_unity_catalog_benchmark_asgi_app`)**:
  Host `build_unity_catalog_benchmark_asgi_app(...)` on `http://127.0.0.1:<port>` and start `kg-fabric serve` with `KG_FABRIC_ALLOW_LOOPBACK_WAREHOUSE_HTTP=true` (which permits plain HTTP *only* to `127.0.0.1` / `localhost` / `::1` while still rejecting any non-loopback `http://` URL). Use `POST /test-control/tables` and `DELETE /test-control/tables/{schema}/{table}` on the emulator to verify live schema-drift detection across consecutive connector syncs.

---

## 2. Bidirectional Open Knowledge Format (`OKF`) Bundles (`Inputs <-> Outputs`)

`enterprise-kg-ontology-fabric` treats **Open Knowledge Format (`OKF v0.2 / v0.3`)** bundles—Git-native folders or `.zip` archives containing `index.md`, `log.md`, nested `domains/<domain>/<subdomain>/index.md` knowledge maps, and YAML-frontmatter Markdown concept pages—as a **symmetric input and output format**:

```text
  Raw Inputs                                      Governed Fabric                                Portable Outputs
+-------------------------------+               +----------------------------------+           +-------------------------------+
| - Existing pgvector KBs       |               | - Auto-Ontology Induction (TBox) |           | - Hierarchical OKF Bundle     |
| - Docs, PDFs, Code, SQL, CSV  |  ---------->  | - Quote-Verified KG Build (ABox) |  ------>  |   (.okf.zip or Git folder)    |
| - Databricks / Snowflake / dbt|               | - Entity Resolution & ABAC/RLS   |  <------  | - W3C OWL 2 / SHACL Turtle    |
| - Starter / Team OKF Bundles  |               | - Neo4j :ChunkCluster Topics     |           | - JSON-LD / GraphML / CSV     |
+-------------------------------+               +----------------------------------+           +-------------------------------+
```

### Ingesting OKF Bundles (`OKF -> Ontology + Vector KB + Graph`)
* **REST API**: `POST /v1/okf/ingest` (accepts `files` map, `zip_base64`, or `builtin_bundle` starter packs: `enterprise_finance`, `cloud_sre_platform`, `healthcare_clinical`, `data_governance_dama`; set `stage_as_proposal=true` to stage new types on a reviewable `OntologyProposalRecord` branch).
* **Stateless CLI**:
  ```bash
  # Convert an OKF folder or .okf.zip archive into RDF/Turtle, JSON-LD, Neo4j CSV, or Property Graph JSON:
  kg-fabric extract ./my_domain_bundle --offline -f turtle -o domain.ttl
  kg-fabric extract ./exported_estate.okf.zip --offline -f property_graph -o graph.json
  ```
* **Cross-Plane Warehouse Bridges**: Any OKF concept page declaring `resource: databricks://lakehouse_prod.bird_finance.loan` (or `snowflake://...`, `postgresql://...`, `sqlite://...`) automatically links to the physical `DataTable` node via `DESCRIBES_ASSET`, enabling multi-hop GraphRAG traversal between business policies, operational microservices, and physical warehouse columns.

### Generating OKF Bundles from Raw KBs, Documents & Warehouses (`KBs / Docs / Databricks -> OKF`)
* **REST API**:
  * `GET /v1/ontology/export.okf.zip?tenant_id=...&domain_prefix=finance&include_evidence_passages=true`
  * `GET /v1/ontology/export.okf.json?tenant_id=...&kb_ids=kb_dbx,kb_policies&include_evidence_passages=true`
  * `GET /v1/graph/export?tenant_id=...&format=okf_zip` (or `format=okf`)
* **Stateless CLI**:
  ```bash
  # Induce an ontology + quote-verified KG from raw docs, Python/TS code, SQL DDL, CSVs, or HTML
  # and emit an unpacked Git-ready OKF directory or .okf.zip archive:
  kg-fabric extract ./raw_corpus --domain finance/credit --verifier exact -f okf -o ./credit_okf_bundle
  kg-fabric extract ./raw_corpus --domain finance/credit --verifier exact -f okf_zip -o credit.okf.zip
  ```
* **ABAC & Zero-Leakage Guarantees**: Every OKF export filters entities, edges, `TopicCluster` pages, `audit_trail` entries, and `Source Evidence Passages` by the caller's `acl_groups`, scrubbing restricted entity names from descriptions so exported bundles round-trip into `POST /v1/okf/ingest` with **`0` unresolved links**.

---

## 3. Proof-Before-Output Quote Verification, Zero-Model Preprocessors & Universal Exports

### `QuoteProvenanceVerifier` & `kg_held_facts` Quarantine
Every LLM-extracted triple passes through [`QuoteProvenanceVerifier`](../src/enterprise_kg_fabric/provenance_verifier.py) (`--verifier exact` default, `fuzzy`, or `off`):
1. **Quote Grounding**: The model's `evidence_quote` must appear verbatim (or whitespace-normalized in `exact` mode; `SequenceMatcher >= 0.86` window match in `fuzzy` mode) inside the chunk body (after stripping the `[Domain: ... | KB: ... | Section: ...]` prefix).
2. **Endpoint & TBox Grounding**: Both subject and object surface forms (or registered TBox synonyms) must appear in the source passage, and novel predicates/classes obey `allow_dynamic_emergent`.
3. **Explicit `kg_held_facts` Quarantine**: Unverified claims are never silently dropped and never admitted to Neo4j/Neptune—they are persisted in PostgreSQL `kg_held_facts` (under `NOBYPASSRLS` + `acl_groups` ABAC) with a machine-readable `hold_reason` (`QUOTE_NOT_IN_SOURCE`, `SUBJECT_NOT_IN_SOURCE`, `OBJECT_NOT_IN_SOURCE`, `UNDECLARED_PREDICATE`, etc.) for steward review via `GET /v1/graph/held-facts` and `POST /v1/graph/held-facts/{held_id}/resolve`.

### Sub-Chunk `SourceLocator` Coordinates & Zero-Model Preprocessors
[`MultimodalDocumentIngestor`](../src/enterprise_kg_fabric/multimodal_ingestor.py) attaches exact sub-chunk `SourceLocator` coordinates across modalities while bypassing LLM calls (`zero_model_parsed=True`, **`0` LLM tokens**) whenever structure is deterministic:

| Input Modality | Preprocessor | LLM Calls | `SourceLocator` Fields Populated |
| :--- | :--- | :---: | :--- |
| **Source Code** (`.py`, `.ts`, `.tsx`, `.js`, `.jsx`, `.go`, `.java`, `.rs`) | Python `ast.parse` & structural declaration parsers | **`0`** | `line_start`, `line_end`, `char_start`, `char_end`, `symbol_path` |
| **SQL DDL** (`.sql`) | Ephemeral DDL compiler + `RelationalSchemaOntologyInducer` | **`0`** | `line_start`, `line_end`, `char_start`, `char_end`, `symbol_path` |
| **Tabular Data** (`.csv`, `.tsv`, `.jsonl`, Markdown tables, `.html` `<table>`) | Header-driven entity/column compiler | **`0`** (CSV/TSV/JSONL) | `row_index`, `cell_ref` (`R2C4`), `sheet_name`, `line_start` |
| **Warehouse Catalogs & SQL Logs** (`Databricks`, `Snowflake`, `Postgres`, `SQLite`, `dbt`) | `WarehouseCatalogAdapterPort` + `sqlglot` AST | **`0`** | `resource` URI (`databricks://...`) + join/lineage qualifiers |
| **Media Transcripts** (`.vtt`, `.srt`, Whisper `.json`) | Cue timestamp & speaker parser | **`0`** (speaker links) + verified LLM prose | `media_t_start_ms`, `media_t_end_ms`, `char_start`, `char_end` |
| **PDF / DOCX / PPTX / XLSX** | IBM Docling page-marker & table extractor | Verified LLM prose + `0`-LLM tables | `page_number` / `slide_number`, `char_start`, `char_end` |

### Supported Export Formats (`GET /v1/graph/export` & `kg-fabric extract -f ...`)
* `property_graph` — Canonical Property Graph JSON (`schema`, `nodes`, `edges` with `source_locator`, and `held` quarantine items)
* `okf` / `okf_zip` — Hierarchical Open Knowledge Format v0.2 Markdown bundle (JSON map, unpacked directory, or `.zip` archive)
* `jsonld` — W3C JSON-LD 1.1 (`@context` + `@graph` with `prov:wasQuotedFrom` reified statements)
* `turtle` — W3C OWL 2 + SHACL `sh:NodeShape` TBox + ABAC-filtered ABox RDF triples (`.ttl`)
* `graphml` — Standard XML GraphML (`<graphml>`) for Gephi, yEd, and Cytoscape
* `neo4j_csv` — Bulk-import `.zip` (`nodes.csv` + `relationships.csv`) for `neo4j-admin database import`
* `mermaid` — Deterministic `flowchart LR` diagram

---

## 4. Measured Live Docker + Simulated Databricks Unity Catalog + GPU Ollama E2E Verification

Reproducible via [`../examples/live_docker_databricks_okf_and_verified_kg_e2e.py`](../examples/live_docker_databricks_okf_and_verified_kg_e2e.py) (frozen `src/` SHA-256 `018b24fd282f48703849f072e180ffcac5d0aa855ebd6bfb301313cb68437f77`, standalone `kg-fabric serve --role all --warmup` subprocess running under least-privilege PostgreSQL 16 `kg_app_user` `NOBYPASSRLS` + Neo4j 5 + HS256 JWT auth + GPU Ollama `qwen3:8b` `5.58 GB` VRAM & `nomic-embed-text` `323.7 MB` VRAM, throttled to `OMP_NUM_THREADS=2` and `KG_FABRIC_LLM_CONCURRENCY=1`, total wall time **`136.37 s`**):

| Verification Dimension | Measured Result |
| :--- | :--- |
| **Simulated Databricks Unity Catalog v2.1 (`BIRD` + `Chinook`)** | `2` OAuth 2.0 M2M `/oidc/v1/token` exchanges, `2` paginated `/schemas` calls, `13` paginated `/tables` calls; crawled **`22` unmodified public benchmark `DELTA` tables** (`bird_finance`, `bird_schools`, `chinook_erp`) -> induced **`21` domain classes & `15` semantic relations**; detected **`+1` schema-drift Delta table (`credit_risk_limits`)** on re-sync; mined **`7` implicit joins & `5` CTAS lineage edges** from Spark SQL query logs. |
| **Zero-Copy Reference `pgvector` + Multimodal Ingestion** | Synced `768d` legacy `pgvector` table in Reference Mode alongside `256d` canonical tables, `enterprise_finance` starter OKF bundle, Python `ast.parse` underwriting module, CSV service matrix, and architecture/enclave prose docs (`113` total chunks across `5` KBs -> `9` Neo4j `:ChunkCluster` nodes in `0.37 s`). |
| **Auto-Ontology + Quote-Verified `GraphBuildSaga` (`--verifier exact`)** | Sub-linear centroid sampling (`82.3%` compression) merged synonyms (`HOSTED_IN_REGION -> DEPLOYED_IN_PRIMARY`); Saga `saga_ce631a68d225` built **`141` canonical entities** (`29` cross-KB merges, `1` sibling collision prevented) and **`207` W3C SHACL-valid edges** in **`34.22 s`**; **`258` verified facts accepted** (`24` with `SourceLocator` spans) and **`9` unverified/self-loop LLM triples quarantined in `kg_held_facts`** (`QUOTE_NOT_IN_SOURCE`, `SELF_LOOP_TRIPLE`); duplicate `idempotency_key` replay hit cache (`idempotent_replay_hit: true`). |
| **Paired Cross-Plane MCP Retrieval (`n = 12` Queries) & ABAC** | MCP `search_vector_chunks`: **`75.0%` (`9/12`, Wilson 95% CI `[46.8%, 91.1%]`, target recall `91.67%`, warm `p50 = 73.0 ms`)** vs. MCP `query_hybrid_graph_rag`: **`100.0%` (`12/12`, Wilson 95% CI `[75.8%, 100.0%]`, target recall `100.0%`, warm `p50 = 105.7 ms`)** — **`+3` wins / `0` losses / `9` ties** (`p = 0.25` at `n = 12`); **`0` restricted `treasury_secret` leaks** across `/mcp`, `/v1/rag/query`, and `/v1/graph/export`. |
| **Bidirectional OKF `.zip` Generation & Lossless Round-Trip** | Exported **`160` Markdown files (`130,176`-byte `.okf.zip`)** with **`8` nested `domains/.../index.md` maps** and **`45` `databricks://lakehouse_prod.*` physical table URIs**; re-imported all **`150` concept files** into an isolated tenant with **`0` unresolved links** and **`22` `DESCRIBES_ASSET` cross-plane bridges**; converted offline via `kg-fabric extract -f turtle` into **`103,355` bytes of OWL 2 / SHACL RDF Turtle**. |
