# Session Handoff — `enterprise-kg-ontology-fabric`

1. **Last Updated**: 2026-12-22 14:55 EST (`Windows`)
2. **Current Goal & Status**:
   - **Completed Two-Round Systems Architecture Refactor + `ontology-anything` Verification/Export Parity + Crisp Documentation Overhaul on `main`** (unreleased `0.3.0` — **no PyPI tag pushed**):
     - **`64 / 64` domain-split offline `pytest` tests passing**, **`ruff check` 0 errors**, frozen `src/` SHA-256 `f00954b227d8ca495ac400f28ecb3247bcb4c5b5515a032bc4241beb52c6bb04`.
     - **Architecture & Systems Hardening Shipped**:
       1. **Three Bounded-Context Services + Role-Scoped Microservice Mounts**: Decomposed `EnterpriseKGOntologyService` into `OntologyGovernanceService`, `GraphIngestionAndBuildService`, and `GraphQueryAndRetrievalService` (`src/enterprise_kg_fabric/services/*`) communicating via `typing.Protocol` contracts (`services/contracts.py`), with role-isolated FastAPI routing (`kg-fabric serve --role all|query|ingestion|governance`).
       2. **Explicit Cross-Store `GraphBuildSaga` & Decoupled Watermarks**: Added PostgreSQL `kg_build_sagas` (under `NOBYPASSRLS`) with stage checkpoints, `idempotency_key` deduplication, forward/compensating reconciliation (`POST /v1/graph/sagas/reconcile`), and decoupled `KBWatermarkState.extraction_version` vs `OntologyCompatibilityReport` (`COMPATIBLE_NO_REBUILD` / `ADDITIVE_TARGETED` / `BREAKING_GLOBAL`, `POST /v1/graph/watermarks/invalidate`).
       3. **Confidence-Gated `AdaptiveQueryRouter`, `GET /readyz` Warmup & Per-Route Latency Budgets**: Added `QueryRouteExplanation`, low-confidence safe fallback, 50-query (25-paraphrase-pair) evaluation (`POST /v1/eval/router`: `100.0%` accuracy & paraphrase consistency), `--warmup` / `POST /v1/warmup`, `GET /readyz`, in-memory `_cluster_cache` priming on `rebuild_chunk_clusters`, and per-route `p50`/`p95` budget tracking (`DEFAULT_ROUTE_LATENCY_BUDGETS_MS`).
       4. **`ontology-anything` Feature Parity**: Added `QuoteProvenanceVerifier` (`--verifier exact|fuzzy|off`), RLS/ABAC-protected `kg_held_facts` quarantine (`GET /v1/graph/held-facts`, `POST /v1/graph/held-facts/{id}/resolve`, `0.00%` unverified hallucinations admitted), sub-chunk `SourceLocator` (`char`, `line`, `page`, `cell_ref = R2C4`, `symbol_path`, `media_t_start_ms`), zero-model Python/TS/JS/Go/Java/Rust AST (`42` repo Python modules -> `1,074` entities & `2,350` triples in `1.75 s`, `0` LLM calls, `100.0%` exact line locators), general CSV/TSV/JSONL & WebVTT/SRT parsers, universal ABAC-filtered graph serializers (`property_graph`, `jsonld`, `turtle`, `graphml`, `neo4j_csv`, `mermaid`), and stateless `kg-fabric extract` CLI.
3. **Recent Changes**:
   - `src/enterprise_kg_fabric/services/{contracts,governance_service,ingestion_build_service,query_service}.py` & `src/enterprise_kg_fabric/service.py`
   - `src/enterprise_kg_fabric/{api,api_models,api_ui,cli,adaptive_router,rag_engine,models,llm_extractor,llama_index_bridge,multimodal_ingestor,provenance_verifier,graph_serializers}.py` & `src/enterprise_kg_fabric/api_routes/*`
   - `src/enterprise_kg_fabric/adapters/pgvector_store.py` (`kg_build_sagas`, `kg_held_facts`, `extraction_version`, targeted watermark invalidation)
   - `tests/test_{security_auth_jobs_and_quality,ingestion_warehouses_and_cdc,governance_contracts_and_okf,query_clusters_and_multimodel,sagas_router_readiness_and_service_boundaries,provenance_verifier_multimodal_and_exports}.py`
   - `examples/{benchmark_redocred_and_zero_model_verification,live_docker_unseen_kb_and_warmup_benchmark}.py` (throttled to `OMP_NUM_THREADS=2`, `KG_FABRIC_LLM_CONCURRENCY=1`, `BELOW_NORMAL_PRIORITY_CLASS`)
   - `README.md`, `CHANGELOG.md`, `docs/{ontology_anything_comparison_and_verification,how_the_app_works,usage_and_eks_deployment_guide,multigb_hotpotqa_benchmark_results}.md`
4. **Next Steps / Blockers**:
   - **Local Ollama Note**: On Windows, `ollama ps` showed `qwen2.5:14b` (`10 GB`, `23%/77% CPU/GPU`) wedged in `Stopping...` inside the Ollama daemon, which blocks live Ollama HTTP calls until the Ollama tray app/service is restarted. After restarting Ollama (so only `qwen3:8b` + `nomic-embed-text` load on `100% GPU`), run the throttled public `Re-DocRED` and unseen-KB benchmarks:
     - `python examples/benchmark_redocred_and_zero_model_verification.py --num-docs 25 --output-json redocred_report.json`
     - `python examples/live_docker_unseen_kb_and_warmup_benchmark.py --heldout-per-type 15 --unseen-per-type 25`
   - Do **not** tag or publish `v0.3.0` to PyPI until explicitly requested.
