from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import random
import re
import time
import uuid
from collections import Counter
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Any, Sequence

from .adapters.graph_stores import (
    InMemoryOpenCypherGraphEmulator,
    Neo4jOpenCypherGraphAdapter,
    NeptuneOpenCypherGraphAdapter,
    PropertyGraphStorePort,
)
from .adapters.pgvector_store import (
    InMemoryPgVectorStoreEmulator,
    PgVectorStorePort,
    PostgresPgVectorStoreAdapter,
    is_job_heartbeat_stale,
    validate_legacy_table_access,
)
from .adaptive_router import PluggableCrossEncoderReranker
from .auth import AuthEnforcer, get_current_principal
from .chunk_clusters import (
    ChunkClusterBuildReport,
    ChunkClusterRecord,
    _np,
    assign_to_centroids,
    choose_k,
    nearest_neighbors,
    normalize_rows,
    top_terms,
    train_centroids,
)
from .catalog_ingestor import (
    CatalogIngestionReport,
    CatalogIngestionRequest,
    ConnectorSyncReport,
    DataPlatformCatalogIngestor,
    SqlQueryMiningReport,
    SqlQueryMiningRequest,
    WarehouseConnectorConfig,
    validate_connector_secret_refs,
)
from .schema_ontology_inducer import (
    RelationalSchemaOntologyInducer,
    SchemaOntologyInductionRequest,
    SchemaOntologyInductionResult,
)
from .ontology_governance import (
    CommentOntologyProposalRequest,
    CreateOntologyProposalRequest,
    DataContractIngestionReport,
    DataContractIngestionRequest,
    MergeOntologyProposalRequest,
    OntologyBlastRadiusReport,
    OntologyBlastRadiusRequest,
    OntologyProposalRecord,
    OntologyProposalStatus,
    OntologyTBoxDiff,
    apply_comment_and_revise_proposal,
    apply_edits_to_draft_tbox,
    build_contract_draft_tbox,
    compute_blast_radius_from_graph,
    compute_tbox_diff,
    detect_contract_format,
    export_osi_semantic_model_yaml,
    load_contract_dict,
    parse_odcs_contract,
    parse_osi_semantic_model,
    rebase_proposal_onto_live,
    snapshot_base_tbox,
)
from .okf_bundles import (
    OKFBundleExportResponse,
    OKFBundleIngestionReport,
    OKFBundleIngestionRequest,
    compile_okf_bundle,
    export_okf_bundle_files,
    list_builtin_okf_bundles,
    load_okf_bundle_files,
    pack_okf_bundle_zip_bytes,
)
from .domain_packs import DomainRulePack, resolve_domain_pack
from .entity_resolution import CrossKBEntityResolver
from .eval_harness import GraphRAGEvaluationHarness
from .graph_analytics import GraphAnalyticsEngine, _is_acl_allowed
from .llama_index_bridge import LlamaIndexHierarchicalNodeParser, LlamaIndexSchemaAndDynamicExtractor
from .llm_extractor import StructuredLLMExtractorAdapter
from .models import (
    SHARED_TENANT_ID,
    AnswerabilityCheckRequest,
    AnswerabilityCheckResponse,
    ChunkExtractionResult,
    ChunkSearchRequest,
    DLQFailedChunkRecord,
    EnterpriseCompiledTBox,
    EntitySearchMatch,
    EntitySearchRequest,
    EvalSuiteReport,
    EvalTestCase,
    GlobalCommunitySearchRequest,
    GlobalCommunitySearchResponse,
    GraphRAGQueryRequest,
    GraphRAGQueryResponse,
    KBSourceType,
    KBWatermarkState,
    KGGraphBuildReport,
    KGQualityScorecardReport,
    OntologyAuditEntry,
    OntologyClassDef,
    OntologyConceptReviewRequest,
    OntologyInductionReport,
    OntologyRelationDef,
    OntologyStatus,
    PPRSearchRequest,
    PPRSearchResponse,
    RawDocumentInput,
    ReadOnlyCypherSearchRequest,
    ReadOnlyCypherSearchResponse,
    RetrievedChunkContext,
    SubgraphSearchRequest,
    SubgraphSearchResponse,
    SyncJobRecord,
    SyncJobStatus,
    VectorChunkRecord,
    VectorKBRegistration,
    domain_matches_filter,
    normalize_domain_path,
    utc_now_iso,
)
from .multimodal_ingestor import MultimodalDocumentIngestor
from .ontology_inducer import AutomatedOntologyInducer, OWLSHACLCompiler
from .pii_redaction import PIIRedactionMode, PresidioPIIRedactor
from .quality_auditor import KGQualityAuditor
from .rag_engine import EnterpriseHybridGraphRAGEngine
from .vector_clustering import (
    EmbeddingProvider,
    FederatedEmbeddingModelRouter,
    SemanticFeatureHashEmbeddingProvider,
    cosine_similarity,
    create_embedding_provider_from_env,
    run_blocking,
)

try:
    from opentelemetry import trace as _otel_trace

    _TRACER = _otel_trace.get_tracer("enterprise-kg-ontology-fabric")
except ImportError:
    _TRACER = None


def _otel_span(name: str):
    if _TRACER is not None:
        return _TRACER.start_as_current_span(name)
    return nullcontext()


logger = logging.getLogger(__name__)


class EnterpriseKGOntologyService:
    """
    Enterprise Orchestrator (`v0.2.0`) for Automated Ontology Induction & Knowledge Graph Construction
    across 100s of PostgreSQL `pgvector` Embedding Stores and Multimodal / Raw Document Streams:
      - Structured LLM Extraction (`google-genai` / Bedrock / OpenAI + `AsyncCircuitBreaker` + N-ary Qualifiers)
      - Persistent Multi-Pod TBox Store (`enterprise_tbox_registry`)
      - HippoRAG 2 Personalized PageRank (PPR) Hub-Damped Subgraph Retrieval
      - Microsoft GraphRAG Leiden/Louvain Hierarchical Community Detection & Global Sensemaking
      - Adaptive-RAG Query Routing + Pluggable Cross-Encoder Reranking
      - Document/Entity/Edge-Level ABAC Security Trimming (`acl_groups`)
      - Dead-Letter Queue (DLQ) + Async Sync Job Control Plane + OpenTelemetry Tracing
    """

    def __init__(
        self,
        vector_store: PgVectorStorePort | None = None,
        graph_store: PropertyGraphStorePort | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        model_router: FederatedEmbeddingModelRouter | None = None,
        pii_redactor: PresidioPIIRedactor | None = None,
        llm_extractor: StructuredLLMExtractorAdapter | None = None,
        reranker: PluggableCrossEncoderReranker | None = None,
        canonical_embedding_dim: int = 256,
        centroids_per_kb: int = 3,
        boundary_outliers_per_kb: int = 1,
        min_kb_support_for_approval: int = 2,
        min_chunk_support_for_approval: int = 2,
        use_live_llm: bool = False,
        domain_pack: DomainRulePack | str | None = None,
        llm_concurrency: int = 8,
        answer_synthesizer: Any | None = None,
        max_concurrent_jobs_per_tenant: int = 1,
        job_heartbeat_interval_sec: float = 2.0,
        job_stale_timeout_sec: float = 45.0,
    ):
        self.canonical_dim = canonical_embedding_dim
        self.domain_pack = resolve_domain_pack(domain_pack)
        self.llm_concurrency = max(1, int(llm_concurrency))
        self.max_concurrent_jobs_per_tenant = max(1, int(max_concurrent_jobs_per_tenant))
        # Background builds hydrate the graph in batches: bounded memory, progress saved per batch,
        # and a crash or restart loses at most one batch (0 = one unbounded pass, the old behaviour).
        self.build_batch_chunks = max(0, int(os.getenv("KG_FABRIC_BUILD_BATCH_CHUNKS", "2000")))
        self.induction_sample_pool_per_kb = 2000
        self._cluster_cache: dict[str, tuple[float, list[Any], dict[Any, Any], set[str]]] = {}
        self.job_heartbeat_interval_sec = max(0.2, float(job_heartbeat_interval_sec))
        self.job_stale_timeout_sec = max(2.0, float(job_stale_timeout_sec))
        self._job_submit_lock = asyncio.Lock()
        self._cancelled_job_ids: set[str] = set()
        self.embedding_provider = embedding_provider or SemanticFeatureHashEmbeddingProvider(
            default_dim=canonical_embedding_dim
        )
        self.model_router = model_router or FederatedEmbeddingModelRouter(self.embedding_provider)
        self.pii_redactor = pii_redactor or PresidioPIIRedactor(mode=PIIRedactionMode.REPLACE_TAG)
        self.vector_store = vector_store or InMemoryPgVectorStoreEmulator(
            embedding_provider=self.embedding_provider,
            canonical_dim=canonical_embedding_dim,
            model_router=self.model_router,
        )
        # Above this many existing KBs a query is routed to the best-matching ones instead of all (0 = all).
        self.fanout_max_kbs = int(os.getenv("KG_FABRIC_FANOUT_MAX_KBS", "16"))
        if hasattr(self.vector_store, "kb_router"):
            self.vector_store.kb_router = self._route_existing_kbs
        if hasattr(self.vector_store, "reference_text_scrubber"):
            self.vector_store.reference_text_scrubber = (
                lambda text: self.pii_redactor.analyze_and_redact(text).scrubbed_text
            )
        self.graph_store = graph_store or InMemoryOpenCypherGraphEmulator()

        self.node_parser = LlamaIndexHierarchicalNodeParser(
            embedding_provider=self.embedding_provider,
            canonical_embedding_dim=canonical_embedding_dim,
            pii_redactor=self.pii_redactor,
        )
        self.kg_extractor = llm_extractor or StructuredLLMExtractorAdapter(
            use_live_llm=use_live_llm,
            fallback_extractor=LlamaIndexSchemaAndDynamicExtractor(),
        )
        self.ontology_inducer = AutomatedOntologyInducer(
            embedding_provider=self.embedding_provider,
            centroids_per_kb=centroids_per_kb,
            boundary_outliers_per_kb=boundary_outliers_per_kb,
            min_kb_support_for_approval=min_kb_support_for_approval,
            min_chunk_support_for_approval=min_chunk_support_for_approval,
            domain_pack=self.domain_pack,
            llm_extractor=self.kg_extractor,
        )
        self.entity_resolver = CrossKBEntityResolver(
            embedding_provider=self.embedding_provider,
            canonical_embedding_dim=canonical_embedding_dim,
        )
        self.graph_analytics = GraphAnalyticsEngine(
            embedding_provider=self.embedding_provider,
            canonical_dim=canonical_embedding_dim,
        )
        self.reranker = reranker or PluggableCrossEncoderReranker()
        self.rag_engine = EnterpriseHybridGraphRAGEngine(
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            embedding_provider=self.embedding_provider,
            graph_analytics=self.graph_analytics,
            reranker=self.reranker,
            canonical_dim=canonical_embedding_dim,
            llm_extractor=self.kg_extractor,
            answer_synthesizer=answer_synthesizer,
        )
        self._tboxes: dict[str, EnterpriseCompiledTBox] = {}
        self._cumulative_sibling_collisions_prevented: dict[str, int] = {}
        self._pii_redaction_audit_counts: dict[str, int] = {}
        self._sync_jobs: dict[str, SyncJobRecord] = {}
        self._active_job_tasks: dict[str, asyncio.Task[Any]] = {}
        self._dlq_records: list[DLQFailedChunkRecord] = []
        self._sync_worker_task: asyncio.Task[Any] | None = None
        self._sync_worker_lock = asyncio.Lock()
        self._sync_worker_interval_sec: float = 300.0
        self._sync_worker_last_cycle: dict[str, Any] | None = None
        self._metrics: dict[str, int] = {
            "queries_total": 0,
            "builds_total": 0,
            "dlq_total": 0,
            "ppr_searches_total": 0,
            "global_searches_total": 0,
            "answerability_checks_total": 0,
            "quality_audits_total": 0,
        }
        self._last_quality_scores: dict[str, float] = {}
        # share of a KB's rows one sync may retract; a larger gap looks like a broken source, not deletes
        self.max_source_delete_fraction = float(os.getenv("KG_FABRIC_MAX_SOURCE_DELETE_FRACTION", "0.5"))
        self.cluster_retrain_drift = float(os.getenv("KG_FABRIC_CLUSTER_RETRAIN_DRIFT", "0.3"))
        self.last_source_retractions: dict[str, dict[str, Any]] = {}
        self._principal_enforcer = AuthEnforcer()

    def _enforce_service_principal(
        self,
        tenant_id: str,
        requested_acls: list[str] | None = None,
        required_role: str | None = None,
    ) -> tuple[str, list[str] | None]:
        """Enforces contextvars `AuthPrincipal` inside the service layer (blocks SDK/stdio bypasses)."""
        principal = get_current_principal()
        if principal is None:
            return tenant_id, requested_acls
        if required_role:
            self._principal_enforcer.require_role(principal, required_role)
        safe_tenant = self._principal_enforcer.enforce_tenant(principal, tenant_id)
        safe_acls = self._principal_enforcer.enforce_acl_groups(principal, requested_acls)
        return safe_tenant, safe_acls

    @classmethod
    def from_env(cls) -> EnterpriseKGOntologyService:
        """
        Environment-driven factory for both PyPI CLI (`kg-fabric serve`) and Docker/EKS pods.
        Auto-wires PostgreSQL `pgvector`, Neo4j 5 or Amazon Neptune, Microsoft Presidio PII,
        optional live LLM extraction, and pluggable DomainRulePack from environment variables.
        """
        canonical_dim = int(os.getenv("KG_FABRIC_CANONICAL_DIM", "256"))
        embedding_provider = create_embedding_provider_from_env(default_dim=canonical_dim)
        auto_resolve_models = os.getenv("KG_FABRIC_AUTO_RESOLVE_MODELS", "true").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        model_router = FederatedEmbeddingModelRouter(
            embedding_provider,
            auto_resolve_known_models=auto_resolve_models,
        )
        primary_model_name = getattr(embedding_provider, "model_name", None)
        if isinstance(primary_model_name, str) and primary_model_name.strip():
            model_router.register_model_provider(
                primary_model_name.strip(), embedding_provider, canonical_dim
            )
        extra_models_spec = os.getenv("KG_FABRIC_EXTRA_EMBEDDING_MODELS", "").strip()
        if extra_models_spec:
            model_router.configure_from_env_spec(extra_models_spec)
        llm_concurrency = int(os.getenv("KG_FABRIC_LLM_CONCURRENCY", "8"))
        min_kb_support = int(os.getenv("KG_FABRIC_MIN_KB_SUPPORT", "2"))
        min_chunk_support = int(os.getenv("KG_FABRIC_MIN_CHUNK_SUPPORT", "2"))

        pii_mode_raw = os.getenv("PII_REDACTION_MODE", "replace_tag").strip().lower()
        try:
            pii_mode = PIIRedactionMode(pii_mode_raw)
        except ValueError:
            pii_mode = PIIRedactionMode.REPLACE_TAG
        pii_redactor = PresidioPIIRedactor(
            mode=pii_mode,
            hmac_secret_key=os.getenv("PII_HMAC_SECRET_KEY") or None,
        )

        pg_dsn = (
            os.getenv("PGVECTOR_DSN")
            or os.getenv("KG_FABRIC_PGVECTOR_DSN")
            or os.getenv("DATABASE_URL")
            or ""
        ).strip()
        if not pg_dsn and os.getenv("PGHOST"):
            pg_user = os.getenv("PGUSER", "postgres")
            pg_pass = os.getenv("PGPASSWORD", "")
            pg_host = os.getenv("PGHOST", "127.0.0.1")
            pg_port = os.getenv("PGPORT", "5432")
            pg_db = os.getenv("PGDATABASE", "enterprise_kg_fabric")
            creds = f"{pg_user}:{pg_pass}@" if pg_pass else f"{pg_user}@"
            pg_dsn = f"postgresql://{creds}{pg_host}:{pg_port}/{pg_db}"
        if pg_dsn:
            auto_init_schema = os.getenv("KG_FABRIC_AUTO_INIT_SCHEMA", "true").strip().lower() in {
                "1",
                "true",
                "yes",
            }
            vector_store: PgVectorStorePort = PostgresPgVectorStoreAdapter(
                dsn=pg_dsn,
                embedding_provider=embedding_provider,
                canonical_dim=canonical_dim,
                auto_init_schema=auto_init_schema,
                model_router=model_router,
            )
            fanout_conc = os.getenv("KG_FABRIC_FANOUT_CONCURRENCY", "").strip()
            if fanout_conc.isdigit():
                vector_store.fanout_concurrency = max(1, int(fanout_conc))
        else:
            vector_store = InMemoryPgVectorStoreEmulator(
                embedding_provider=embedding_provider,
                canonical_dim=canonical_dim,
                model_router=model_router,
            )

        graph_backend = os.getenv("GRAPH_BACKEND", "").strip().lower()
        neo4j_uri = os.getenv("NEO4J_URI", "").strip()
        neptune_endpoint = os.getenv("NEPTUNE_ENDPOINT", "").strip()
        if not graph_backend:
            if neptune_endpoint:
                graph_backend = "neptune"
            elif neo4j_uri:
                graph_backend = "neo4j"
            else:
                graph_backend = "memory"

        if graph_backend == "neptune" and neptune_endpoint:
            graph_store: PropertyGraphStorePort = NeptuneOpenCypherGraphAdapter(
                endpoint_url=neptune_endpoint,
                region_name=os.getenv("AWS_REGION", "us-east-1"),
            )
        elif graph_backend == "neo4j" and neo4j_uri:
            graph_store = Neo4jOpenCypherGraphAdapter(
                uri=neo4j_uri,
                username=os.getenv("NEO4J_USER", "neo4j"),
                password=os.getenv("NEO4J_PASSWORD") or os.getenv("KG_FABRIC_NEO4J_PASS", ""),
            )
        else:
            graph_store = InMemoryOpenCypherGraphEmulator()

        use_live_llm = os.getenv("KG_FABRIC_USE_LIVE_LLM", "false").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        llm_provider = os.getenv("KG_FABRIC_LLM_PROVIDER", "gemini").strip().lower()
        # unset -> the adapter picks the provider's own default model
        llm_model = os.getenv("KG_FABRIC_LLM_MODEL", "").strip() or None
        llm_extractor = StructuredLLMExtractorAdapter(
            provider=llm_provider,
            model_name=llm_model,
            use_live_llm=use_live_llm,
            fallback_extractor=LlamaIndexSchemaAndDynamicExtractor(),
        )

        domain_pack_name = os.getenv("KG_FABRIC_DOMAIN_PACK", "cloud_sre").strip().lower()
        return cls(
            vector_store=vector_store,
            graph_store=graph_store,
            embedding_provider=embedding_provider,
            model_router=model_router,
            pii_redactor=pii_redactor,
            llm_extractor=llm_extractor,
            canonical_embedding_dim=canonical_dim,
            min_kb_support_for_approval=min_kb_support,
            min_chunk_support_for_approval=min_chunk_support,
            use_live_llm=use_live_llm,
            domain_pack=domain_pack_name,
            llm_concurrency=llm_concurrency,
        )

    async def close(self) -> None:
        """Gracefully stops background workers, active build tasks, database pools, and graph drivers."""
        await self.stop_sync_worker()
        for task in list(self._active_job_tasks.values()):
            if not task.done():
                task.cancel()
        self._active_job_tasks.clear()
        await self.vector_store.close()
        await self.graph_store.close()

    # -------------------------------------------------------------------------
    # Multi-Replica-Safe Built-In Incremental Sync Worker (pg_try_advisory_lock)
    # -------------------------------------------------------------------------

    @staticmethod
    def _sync_lock_key(tenant_id: str) -> int:
        digest = hashlib.sha256(f"kg_fabric_sync:{tenant_id}".encode("utf-8")).digest()
        return int.from_bytes(digest[:7], byteorder="big", signed=False)

    async def run_scheduled_sync_cycle(
        self, tenant_ids: Sequence[str] | None = None
    ) -> dict[str, Any]:
        """
        Executes one multi-replica-safe incremental CDC sync pass across registered tenants.
        Uses both an in-process `asyncio.Lock` and a PostgreSQL non-blocking advisory lock
        (`pg_try_advisory_lock`) so autoscaled EKS replicas never race on the same batch.
        """
        async with self._sync_worker_lock:
            if tenant_ids is not None:
                target_tenants = list(tenant_ids)
            else:
                kbs = await self.vector_store.list_registered_kbs(tenant_id=None)
                conn_tenants = {c.tenant_id for c in await self.vector_store.list_warehouse_connectors()}
                target_tenants = sorted({kb.tenant_id for kb in kbs} | conn_tenants)

            synced: dict[str, Any] = {}
            skipped_locked: list[str] = []
            for tid in target_tenants:
                lock_key = self._sync_lock_key(tid)
                acquired = await self.vector_store.try_acquire_advisory_lock(lock_key)
                if not acquired:
                    skipped_locked.append(tid)
                    continue
                try:
                    connector_reports: dict[str, Any] = {}
                    for ccfg in await self.vector_store.list_warehouse_connectors(tid):
                        cid = ccfg.connector_id
                        if ccfg.enabled:
                            crep = await self.sync_warehouse_connector(
                                tenant_id=tid, connector_id=cid, auto_build_graph=False
                            )
                            connector_reports[cid] = {
                                "tables_crawled": crep.tables_crawled,
                                "tables_added": crep.tables_added,
                                "tables_dropped": crep.tables_dropped,
                            }
                    tbox = await self.vector_store.load_tbox(tid)
                    if tbox is None and tid not in self._tboxes:
                        await self.induce_and_align_ontology(tenant_id=tid)
                    job = await self.execute_tracked_build_job(
                        tenant_id=tid,
                        incremental=True,
                        validate_shacl=True,
                    )
                    synced[tid] = {
                        "job_id": job.job_id,
                        "status": job.status.value,
                        "delta_chunks": job.report.delta_chunks_extracted if job.report else 0,
                        "dlq_count": job.dlq_count,
                        "connectors_synced": connector_reports,
                    }
                finally:
                    await self.vector_store.release_advisory_lock(lock_key)

            summary = {
                "ran_at": utc_now_iso(),
                "tenants_synced": synced,
                "tenants_skipped_locked": skipped_locked,
            }
            self._sync_worker_last_cycle = summary
            return summary

    def start_sync_worker(
        self,
        interval_sec: float = 300.0,
        tenant_ids: Sequence[str] | None = None,
    ) -> None:
        if self._sync_worker_task is not None and not self._sync_worker_task.done():
            return
        self._sync_worker_interval_sec = max(5.0, float(interval_sec))

        async def _loop() -> None:
            while True:
                try:
                    await self.run_scheduled_sync_cycle(tenant_ids=tenant_ids)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self._sync_worker_last_cycle = {
                        "ran_at": utc_now_iso(),
                        "error": str(exc),
                    }
                await asyncio.sleep(self._sync_worker_interval_sec)

        self._sync_worker_task = asyncio.create_task(_loop())

    async def stop_sync_worker(self) -> None:
        if self._sync_worker_task is not None:
            self._sync_worker_task.cancel()
            try:
                await self._sync_worker_task
            except asyncio.CancelledError:
                pass
            self._sync_worker_task = None

    def sync_worker_status(self) -> dict[str, Any]:
        running = self._sync_worker_task is not None and not self._sync_worker_task.done()
        return {
            "running": running,
            "interval_sec": self._sync_worker_interval_sec,
            "last_cycle": self._sync_worker_last_cycle,
        }

    async def register_vector_kb(self, registration: VectorKBRegistration) -> VectorKBRegistration:
        if registration.shared_across_tenants or registration.tenant_id == SHARED_TENANT_ID:
            if get_current_principal() is not None:
                self._principal_enforcer.require_platform_admin(get_current_principal())
        safe_tenant, _ = self._enforce_service_principal(
            registration.tenant_id, required_role="writer"
        )
        registration.tenant_id = safe_tenant

        # Block PostgreSQL system catalogs, internal KG Fabric tables, and unallowlisted
        # legacy tables at registration time. Also check whether an EXISTING registration
        # with the same `kb_id` is ALREADY an `EXISTING_PGVECTOR_KB` so a tenant writer cannot
        # re-point an existing legacy KB at another allowlisted table by sending a different
        # incoming `source_type`.
        existing_regs = await self.vector_store.list_registered_kbs(
            tenant_id=safe_tenant, include_shared=True
        )
        existing_reg = next((r for r in existing_regs if r.kb_id == registration.kb_id), None)
        is_existing_legacy = (
            existing_reg is not None
            and existing_reg.source_type == KBSourceType.EXISTING_PGVECTOR_KB
        )
        is_incoming_legacy = registration.source_type == KBSourceType.EXISTING_PGVECTOR_KB
        if is_existing_legacy or is_incoming_legacy:
            is_pg = isinstance(self.vector_store, PostgresPgVectorStoreAdapter)
            if get_current_principal() is not None:
                self._principal_enforcer.require_platform_admin(get_current_principal())
            if is_incoming_legacy:
                cm = registration.column_mapping
                validate_legacy_table_access(
                    schema_name=registration.schema_name,
                    table_name=registration.table_name,
                    column_names=[
                        cm.id_column,
                        cm.doc_id_column,
                        cm.text_column,
                        cm.embedding_column,
                        cm.metadata_column,
                    ],
                    allowed_patterns=getattr(self.vector_store, "allowed_legacy_tables", None),
                    enforce_allowlist=bool(is_pg and get_current_principal() is not None),
                )

        await self.vector_store.register_kb(registration)
        return registration

    async def register_vector_kbs_batch(
        self, registrations: Sequence[VectorKBRegistration]
    ) -> int:
        for reg in registrations:
            await self.register_vector_kb(reg)
        return len(registrations)

    async def unregister_kb(self, tenant_id: str, kb_id: str) -> dict[str, Any]:
        if tenant_id == SHARED_TENANT_ID and get_current_principal() is not None:
            self._principal_enforcer.require_platform_admin(get_current_principal())
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="admin")
        deleted_chunk_ids = await self.vector_store.unregister_kb_chunks(safe_tenant, kb_id)
        touched, co_refs = await self.graph_store.get_co_referenced_chunk_ids(
            safe_tenant, deleted_chunk_ids, kb_id=kb_id
        )
        if touched:
            remaining_acls = (
                await self.vector_store.fetch_tenant_chunk_acl_map(safe_tenant, chunk_ids=co_refs)
                if co_refs
                else {}
            )
            deleted_ent_ids, deleted_edges = await self.graph_store.delete_chunks_provenance(
                tenant_id=safe_tenant,
                chunk_ids=deleted_chunk_ids,
                kb_id=kb_id,
                remaining_chunk_acls=remaining_acls,
            )
            if deleted_ent_ids:
                await self.vector_store.delete_canonical_entity_embeddings(safe_tenant, deleted_ent_ids)
        else:
            deleted_ent_ids, deleted_edges = [], 0
        await self.vector_store.save_community_summaries(safe_tenant, [])
        if await self.graph_store.list_chunk_clusters(safe_tenant, kb_ids=[kb_id]):
            await self.graph_store.replace_chunk_clusters(safe_tenant, kb_id, [])
        if safe_tenant == SHARED_TENANT_ID:
            self._cluster_cache.clear()
        else:
            self._cluster_cache.pop(safe_tenant, None)
        return {
            "tenant_id": safe_tenant,
            "kb_id": kb_id,
            "chunks_removed": len(deleted_chunk_ids),
            "graph_entities_removed": len(deleted_ent_ids),
            "graph_edges_removed": deleted_edges,
        }

    async def delete_document(self, tenant_id: str, kb_id: str, doc_id: str) -> dict[str, Any]:
        if tenant_id == SHARED_TENANT_ID and get_current_principal() is not None:
            self._principal_enforcer.require_platform_admin(get_current_principal())
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
        deleted_chunk_ids = await self.vector_store.delete_document_chunks(
            safe_tenant, kb_id, doc_id
        )
        deleted_ent_ids, deleted_edges = await self._retract_chunks_from_graph(safe_tenant, deleted_chunk_ids)
        return {
            "tenant_id": safe_tenant,
            "kb_id": kb_id,
            "doc_id": doc_id,
            "chunks_removed": len(deleted_chunk_ids),
            "graph_entities_removed": len(deleted_ent_ids),
            "graph_edges_removed": deleted_edges,
        }

    async def _retract_chunks_from_graph(
        self, tenant_id: str, chunk_ids: Sequence[str]
    ) -> tuple[list[str], int]:
        """Removes what the graph knew only from `chunk_ids` (already gone from the vector store)."""
        if not chunk_ids:
            return [], 0
        touched, co_refs = await self.graph_store.get_co_referenced_chunk_ids(tenant_id, chunk_ids)
        if not touched:
            return [], 0
        remaining_acls = (
            await self.vector_store.fetch_tenant_chunk_acl_map(tenant_id, chunk_ids=co_refs)
            if co_refs
            else {}
        )
        deleted_ent_ids, deleted_edges = await self.graph_store.delete_chunks_provenance(
            tenant_id=tenant_id,
            chunk_ids=list(chunk_ids),
            remaining_chunk_acls=remaining_acls,
        )
        if deleted_ent_ids:
            await self.vector_store.delete_canonical_entity_embeddings(tenant_id, deleted_ent_ids)
        await self.vector_store.save_community_summaries(tenant_id, [])
        return deleted_ent_ids, deleted_edges

    async def retract_rows_deleted_at_source(
        self, tenant_id: str, kb: VectorKBRegistration, force: bool = False
    ) -> dict[str, Any]:
        """
        Rows deleted from an existing KB's source table are removed from the fabric: pointer rows,
        graph facts that rested only on them, and their cluster memberships (on the next cluster
        update). A sync that would retract more than `max_source_delete_fraction` of the KB is
        refused unless `force`: a half-loaded or truncated source must not wipe the graph.
        """
        missing = await self.vector_store.find_deleted_source_chunk_ids(kb)
        out: dict[str, Any] = {"kb_id": kb.kb_id, "missing_at_source": len(missing), "retracted": 0, "refused": False}
        if missing:
            total = await self.vector_store.count_kb_chunks(kb.kb_id, tenant_id=tenant_id)
            if not force and len(missing) > self.max_source_delete_fraction * max(total, 1):
                out["refused"] = True
                logger.warning(
                    "KB %s: %d of %d rows are missing at the source; over the %.0f%% limit, nothing retracted",
                    kb.kb_id, len(missing), total, 100 * self.max_source_delete_fraction,
                )
            else:
                gone = await self.vector_store.delete_chunks_by_ids(tenant_id, kb.kb_id, missing)
                ents, edges = await self._retract_chunks_from_graph(tenant_id, gone)
                out.update(retracted=len(gone), graph_entities_removed=len(ents), graph_edges_removed=edges)
        self.last_source_retractions[kb.kb_id] = out
        return out

    async def purge_tenant(self, tenant_id: str) -> dict[str, Any]:
        """Complete GDPR / tenant offboarding purge across PostgreSQL/pgvector and Neo4j/Neptune."""
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="admin")
        vec_stats = await self.vector_store.purge_tenant(safe_tenant)
        graph_nodes_removed = await self.graph_store.purge_tenant(safe_tenant)
        self._tboxes.pop(safe_tenant, None)
        self._last_quality_scores.pop(safe_tenant, None)
        self._cluster_cache.pop(safe_tenant, None)
        self._sync_jobs = {
            jid: j for jid, j in self._sync_jobs.items() if j.tenant_id != safe_tenant
        }
        self._dlq_records = [r for r in self._dlq_records if r.tenant_id != safe_tenant]
        return {
            "tenant_id": safe_tenant,
            "graph_nodes_removed": graph_nodes_removed,
            **vec_stats,
        }

    async def hydrate_existing_kb_chunks(
        self,
        kb_id: str,
        chunks: Sequence[VectorChunkRecord],
    ) -> int:
        scrubbed_chunks: list[VectorChunkRecord] = []
        for chk in chunks:
            safe_tenant, _ = self._enforce_service_principal(
                chk.tenant_id, required_role="writer"
            )
            chk.tenant_id = safe_tenant
            res = self.pii_redactor.analyze_and_redact(chk.text)
            chk.text = res.scrubbed_text
            if "acl_groups" not in chk.metadata:
                chk.metadata["acl_groups"] = list(chk.acl_groups)
            for k, v in res.redaction_counts.items():
                self._pii_redaction_audit_counts[k] = self._pii_redaction_audit_counts.get(k, 0) + v
            scrubbed_chunks.append(chk)
        return await self.vector_store.upsert_kb_chunks(kb_id, scrubbed_chunks)

    async def hydrate_from_registered_legacy_kbs(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
    ) -> int:
        """
        Incrementally reads explicitly allowlisted legacy PostgreSQL `pgvector` tables
        registered as `EXISTING_PGVECTOR_KB` via `reverse_hydrate_from_legacy_pgvector_table`,
        skipping rows whose `content_sha256` already matches `unified_rag_chunks`, scrubs PII,
        and upserts only genuinely new/changed delta rows.
        """
        if not isinstance(self.vector_store, PostgresPgVectorStoreAdapter):
            return 0
        if not self.vector_store.allowed_legacy_tables:
            return 0
        registered_kbs = await self.vector_store.list_registered_kbs(tenant_id=tenant_id)
        target_ids = set(kb_ids) if kb_ids else None
        hydrated_total = 0
        reference_mode = getattr(self.vector_store, "existing_kb_storage", "copy") == "reference"
        for kb in registered_kbs:
            if kb.source_type != KBSourceType.EXISTING_PGVECTOR_KB:
                continue
            if target_ids is not None and kb.kb_id not in target_ids:
                continue
            if reference_mode and await self.vector_store.convert_kb_to_reference(tenant_id, kb.kb_id):
                # upgrade from copy mode: copied text, vectors and edge snippets are dropped
                await self.graph_store.clear_kb_evidence_snippets(tenant_id, kb.kb_id)
            try:
                cursor = (
                    await self.vector_store.get_legacy_sync_cursor(kb.kb_id)
                    if kb.column_mapping.updated_at_column
                    else None
                )
                legacy_chunks = await self.vector_store.reverse_hydrate_from_legacy_pgvector_table(
                    kb,
                    enforce_allowlist=True,
                    since_updated_at=cursor,
                    compute_canonical=not reference_mode,
                    include_native_embedding=not reference_mode,
                )
            except (PermissionError, Exception):
                continue
            changed = (await self.retract_rows_deleted_at_source(tenant_id, kb))["retracted"]
            if not legacy_chunks:
                if changed:
                    await self._update_clusters_if_built(tenant_id, kb.kb_id)
                continue
            existing_hashes = await self.vector_store.fetch_kb_chunk_hashes(
                kb.kb_id, tenant_id=tenant_id
            )
            delta_legacy = [
                chk
                for chk in legacy_chunks
                if existing_hashes.get(chk.chunk_id) != chk.content_sha256
            ]
            if reference_mode:
                # Pointer rows only: id, content hash, ACL. Text and vectors stay in the source KB.
                for chk in delta_legacy:
                    chk.metadata = {
                        **chk.metadata,
                        "storage": "reference",
                        "acl_groups": chk.metadata.get("acl_groups", list(chk.acl_groups)),
                    }
                if delta_legacy:
                    hydrated_total += await self.vector_store.upsert_kb_chunks(kb.kb_id, delta_legacy)
            elif delta_legacy:
                hydrated_total += await self.hydrate_existing_kb_chunks(kb.kb_id, delta_legacy)
            if kb.column_mapping.updated_at_column:
                max_ts = max(
                    (c.updated_at for c in legacy_chunks if c.updated_at),
                    default=None,
                )
                if max_ts:
                    await self.vector_store.set_legacy_sync_cursor(kb.kb_id, max_ts)
            if changed or delta_legacy:
                await self._update_clusters_if_built(tenant_id, kb.kb_id)
        return hydrated_total

    async def _update_clusters_if_built(self, tenant_id: str, kb_id: str) -> None:
        """Keeps an existing cluster layer in step with a sync; never builds one unasked."""
        try:
            if await self.graph_store.list_chunk_clusters(tenant_id, kb_ids=[kb_id]):
                await self.update_chunk_clusters(tenant_id, kb_ids=[kb_id])
        except Exception:
            logger.exception("Cluster update after sync failed for KB %s", kb_id)

    async def ingest_raw_documents(
        self,
        documents: Sequence[RawDocumentInput],
        native_kb_dim: int = 768,
    ) -> list[VectorChunkRecord]:
        all_chunks: list[VectorChunkRecord] = []
        by_kb: dict[str, list[VectorChunkRecord]] = {}
        known_kbs_by_tenant: dict[str, set[str]] = {}
        docs_by_kb: dict[str, list[RawDocumentInput]] = {}

        for doc in documents:
            if doc.shared_across_tenants or doc.tenant_id == SHARED_TENANT_ID:
                if get_current_principal() is not None:
                    self._principal_enforcer.require_platform_admin(get_current_principal())
            safe_tenant, _ = self._enforce_service_principal(
                doc.tenant_id, required_role="writer"
            )
            doc.tenant_id = safe_tenant
            if safe_tenant not in known_kbs_by_tenant:
                known_kbs_by_tenant[safe_tenant] = {
                    kb.kb_id for kb in await self.vector_store.list_registered_kbs(safe_tenant)
                }
            if doc.kb_id not in known_kbs_by_tenant[safe_tenant]:
                await self.register_vector_kb(
                    VectorKBRegistration(
                        kb_id=doc.kb_id,
                        tenant_id=doc.tenant_id,
                        domain_tag=doc.domain_tag,
                        source_type=KBSourceType.MANAGED_RAW_DOC_KB,
                        table_name=f"pgvec_raw_{doc.kb_id}",
                        embedding_dim=native_kb_dim,
                    )
                )
                known_kbs_by_tenant[safe_tenant].add(doc.kb_id)
            table_triples = MultimodalDocumentIngestor.extract_triples_from_markdown_tables(doc.content)
            if table_triples:
                doc.metadata = {
                    **doc.metadata,
                    "structured_triples": list(doc.metadata.get("structured_triples", [])) + table_triples,
                }
            docs_by_kb.setdefault(doc.kb_id, []).append(doc)

        for kb_id, kb_docs in docs_by_kb.items():
            parsed = self.node_parser.parse_documents_batch(
                kb_docs,
                native_kb_dim=native_kb_dim,
                audit_counts=self._pii_redaction_audit_counts,
            )
            for chk in parsed:
                chk.metadata["acl_groups"] = list(chk.acl_groups)
            all_chunks.extend(parsed)
            by_kb[kb_id] = parsed

        for kb_id, kb_chunks in by_kb.items():
            await self.vector_store.upsert_kb_chunks(kb_id, kb_chunks)

        return all_chunks

    async def ingest_multimodal_files(
        self,
        file_paths: Sequence[str | Path],
        kb_id: str,
        tenant_id: str = "enterprise_default",
        domain_tag: str = "general",
        acl_groups: list[str] | None = None,
        native_kb_dim: int = 768,
    ) -> list[VectorChunkRecord]:
        """Reuses IBM Docling / CSV / Markdown table parsers to ingest PDFs, DOCX, CSVs, and MD files."""
        docs = [
            MultimodalDocumentIngestor.parse_file_to_raw_document(
                file_path=fp,
                doc_id=f"file_{Path(fp).stem}",
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag=domain_tag,
                acl_groups=acl_groups,
            )
            for fp in file_paths
        ]
        return await self.ingest_raw_documents(docs, native_kb_dim=native_kb_dim)

    async def ingest_data_platform_catalog(
        self,
        request: CatalogIngestionRequest,
    ) -> CatalogIngestionReport:
        """
        Ingests structured data platform metadata (Databricks Unity Catalog, Snowflake
        INFORMATION_SCHEMA / ACCOUNT_USAGE, dbt manifest.json, or generic SQL catalogs)
        directly into the unified enterprise TBox, PostgreSQL pgvector HNSW/GIN + RLS store,
        and Neo4j / Amazon Neptune bi-temporal Knowledge Graph.
        """
        with _otel_span("kg_fabric.ingest_data_platform_catalog"):
            safe_tenant, _ = self._enforce_service_principal(
                request.tenant_id, required_role="writer"
            )
            scoped_req = request.model_copy(update={"tenant_id": safe_tenant})

            # 1. Merge Layer-0 anchored Data Catalog TBox classes & predicates without clobbering steward edits
            tbox = await self.load_or_get_tbox(safe_tenant)
            cat_classes, cat_relations = DataPlatformCatalogIngestor.get_catalog_tbox_definitions()
            tbox_classes_added = 0
            tbox_relations_added = 0
            for cls_name, cls_def in cat_classes.items():
                if cls_name not in tbox.classes:
                    tbox.classes[cls_name] = cls_def
                    tbox_classes_added += 1
            for rel_name, rel_def in cat_relations.items():
                if rel_name not in tbox.relations:
                    tbox.relations[rel_name] = rel_def
                    tbox_relations_added += 1
            if tbox_classes_added or tbox_relations_added:
                self._tboxes[safe_tenant] = tbox
                await self.vector_store.save_tbox(tbox)
                await self.graph_store.persist_ontology_tbox(tbox)

            # 2. Compile catalog metadata into Presidio-scrubbable Contextual Retrieval docs + deterministic triples
            docs, counts = DataPlatformCatalogIngestor.compile_catalog_to_raw_documents(scoped_req)
            created_chunks = await self.ingest_raw_documents(
                docs, native_kb_dim=scoped_req.native_kb_dim
            )

            # 3. Optionally trigger incremental KG build so tables, columns, joins, lineage, and cross-plane links
            #    are immediately queryable via GraphRAG, PPR, Cypher, and MCP
            graph_entities_total = 0
            graph_edges_total = 0
            if scoped_req.auto_build_graph and created_chunks:
                build_rep = await self.build_or_update_knowledge_graph(
                    tenant_id=safe_tenant,
                    incremental=True,
                    kb_ids=sorted({c.kb_id for c in created_chunks}),
                )
                graph_entities_total = build_rep.canonical_entities_after_er
                graph_edges_total = build_rep.active_edges_upserted

            return CatalogIngestionReport(
                tenant_id=safe_tenant,
                kb_id=scoped_req.kb_id,
                platform=scoped_req.platform,
                tables_ingested=counts["tables"],
                columns_indexed=counts["columns"],
                columns_pruned_from_graph=counts.get("columns_pruned", 0),
                foreign_keys_linked=counts["foreign_keys"],
                lineage_edges_linked=counts["lineage_edges"],
                cross_plane_bridges_linked=counts["cross_plane_bridges"],
                documents_created=len(docs),
                chunks_created=len(created_chunks),
                tbox_classes_added=tbox_classes_added,
                tbox_relations_added=tbox_relations_added,
                graph_entities_total=graph_entities_total,
                graph_edges_total=graph_edges_total,
            )

    async def ingest_sql_query_history(
        self,
        request: SqlQueryMiningRequest,
    ) -> SqlQueryMiningReport:
        """
        Mines Databricks/Snowflake SQL query history for undeclared `JOINS_WITH` join paths
        and CTAS/INSERT/MERGE `DERIVED_FROM` lineage and ingests them into the unified KG.
        """
        with _otel_span("kg_fabric.ingest_sql_query_history"):
            safe_tenant, _ = self._enforce_service_principal(
                request.tenant_id, required_role="writer"
            )
            scoped_req = request.model_copy(update={"tenant_id": safe_tenant})

            tbox = await self.load_or_get_tbox(safe_tenant)
            cat_classes, cat_relations = DataPlatformCatalogIngestor.get_catalog_tbox_definitions()
            changed = False
            for cls_name, cls_def in cat_classes.items():
                if cls_name not in tbox.classes:
                    tbox.classes[cls_name] = cls_def
                    changed = True
            for rel_name, rel_def in cat_relations.items():
                if rel_name not in tbox.relations:
                    tbox.relations[rel_name] = rel_def
                    changed = True
            if changed:
                self._tboxes[safe_tenant] = tbox
                await self.vector_store.save_tbox(tbox)
                await self.graph_store.persist_ontology_tbox(tbox)

            docs, stats = DataPlatformCatalogIngestor.mine_sql_query_history(scoped_req)
            created_chunks = await self.ingest_raw_documents(docs) if docs else []
            graph_entities_total = 0
            graph_edges_total = 0
            if scoped_req.auto_build_graph and created_chunks:
                build_rep = await self.build_or_update_knowledge_graph(
                    tenant_id=safe_tenant,
                    incremental=True,
                    kb_ids=sorted({c.kb_id for c in created_chunks}),
                )
                graph_entities_total = build_rep.canonical_entities_after_er
                graph_edges_total = build_rep.active_edges_upserted

            return SqlQueryMiningReport(
                tenant_id=safe_tenant,
                kb_id=scoped_req.kb_id,
                platform=scoped_req.platform,
                queries_analyzed=stats["queries_analyzed"],
                implicit_joins_discovered=stats["implicit_joins_discovered"],
                lineage_edges_discovered=stats["lineage_edges_discovered"],
                parser_engine=stats["parser_engine"],
                documents_created=len(docs),
                chunks_created=len(created_chunks),
                graph_entities_total=graph_entities_total,
                graph_edges_total=graph_edges_total,
            )

    async def ingest_dbt_manifest(
        self,
        tenant_id: str,
        kb_id: str,
        manifest: dict[str, Any],
        default_acl_groups: list[str] | None = None,
        auto_build_graph: bool = True,
        induce_domain_ontology: bool = False,
    ) -> CatalogIngestionReport:
        """Parses a dbt `manifest.json` payload and ingests models, columns, DAG lineage, and optional domain ontology."""
        tables = DataPlatformCatalogIngestor.from_dbt_manifest(
            manifest=manifest,
            default_acl_groups=default_acl_groups,
        )
        req = CatalogIngestionRequest(
            tenant_id=tenant_id,
            kb_id=kb_id,
            platform="dbt",
            tables=tables,
            default_acl_groups=list(default_acl_groups or ["public"]),
            auto_build_graph=auto_build_graph and not induce_domain_ontology,
        )
        rep = await self.ingest_data_platform_catalog(req)
        if induce_domain_ontology and tables:
            sem_models = DataPlatformCatalogIngestor.extract_dbt_semantic_models(manifest)
            onto_res = await self.induce_ontology_from_schema(
                SchemaOntologyInductionRequest(
                    tenant_id=tenant_id,
                    kb_id=f"{kb_id}_domain_onto",
                    platform="dbt",
                    tables=tables,
                    semantic_models=sem_models,
                    default_acl_groups=list(default_acl_groups or ["public"]),
                    auto_build_graph=False,
                )
            )
            if auto_build_graph:
                dbt_build = await self.build_or_update_knowledge_graph(
                    tenant_id=tenant_id,
                    incremental=True,
                    kb_ids=[kb_id, f"{kb_id}_domain_onto"],
                )
                onto_res.graph_entities_total = dbt_build.canonical_entities_after_er
                onto_res.graph_edges_total = dbt_build.active_edges_upserted
            rep.tbox_classes_added += onto_res.domain_classes_induced
            rep.tbox_relations_added += onto_res.domain_relations_induced
            rep.graph_entities_total = onto_res.graph_entities_total or rep.graph_entities_total
            rep.graph_edges_total = onto_res.graph_edges_total or rep.graph_edges_total
        return rep

    async def induce_ontology_from_schema(
        self,
        request: SchemaOntologyInductionRequest,
    ) -> SchemaOntologyInductionResult:
        """
        Bootstraps a business domain ontology (`Customer`, `Invoice`, `HAS_CUSTOMER`,
        `BILLED_TO_CUSTOMER`, M:N associative relations, shared-PK subtypes) directly from
        relational table schemas (Databricks, Snowflake, Postgres, SQLite, dbt) and aligns
        it with existing unstructured document TBox concepts.
        """
        with _otel_span("kg_fabric.induce_ontology_from_schema"):
            safe_tenant, _ = self._enforce_service_principal(
                request.tenant_id, required_role="writer"
            )
            scoped_req = request.model_copy(update={"tenant_id": safe_tenant})

            tbox = await self.load_or_get_tbox(safe_tenant)
            cat_classes, cat_relations = DataPlatformCatalogIngestor.get_catalog_tbox_definitions()
            for cname, cdef in cat_classes.items():
                tbox.classes.setdefault(cname, cdef)
            for rname, rdef in cat_relations.items():
                tbox.relations.setdefault(rname, rdef)

            induced_classes, induced_relations, docs, ind_res = (
                RelationalSchemaOntologyInducer.induce_from_schema(scoped_req, tbox)
            )

            for cname, cdef in induced_classes.items():
                tbox.classes[cname] = cdef
                for syn in [cname] + list(cdef.synonyms):
                    norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
                    if norm:
                        tbox.class_alias_to_canonical[norm] = cname
            for rname, rdef in induced_relations.items():
                tbox.relations[rname] = rdef
                for syn in [rname] + list(rdef.synonyms):
                    norm = syn.strip().upper().replace(" ", "_").replace("-", "_")
                    if norm:
                        tbox.relation_alias_to_canonical[norm] = rname

            tbox.updated_at = utc_now_iso()
            self._tboxes[safe_tenant] = tbox
            await self.vector_store.save_tbox(tbox)
            await self.graph_store.persist_ontology_tbox(tbox)

            created_chunks = await self.ingest_raw_documents(docs) if docs else []
            ind_res.chunks_created = len(created_chunks)

            if scoped_req.auto_build_graph and created_chunks:
                build_rep = await self.build_or_update_knowledge_graph(
                    tenant_id=safe_tenant,
                    incremental=True,
                    kb_ids=sorted({c.kb_id for c in created_chunks}),
                )
                ind_res.graph_entities_total = build_rep.canonical_entities_after_er
                ind_res.graph_edges_total = build_rep.active_edges_upserted

            return ind_res

    # -------------------------------------------------------------------------
    # Saved Warehouse Connectors & Automatic Schema-Drift Sync
    # -------------------------------------------------------------------------

    async def register_warehouse_connector(
        self,
        config: WarehouseConnectorConfig,
    ) -> WarehouseConnectorConfig:
        safe_tenant, _ = self._enforce_service_principal(config.tenant_id, required_role="writer")
        # Connectors reference server-side secrets and server-local files, so (like legacy
        # physical tables) only a platform admin may define them; tenant writers can still sync.
        if get_current_principal() is not None:
            self._principal_enforcer.require_platform_admin(get_current_principal())
        scoped = config.model_copy(update={"tenant_id": safe_tenant})
        validate_connector_secret_refs(scoped)
        if scoped.platform == "sqlite" and scoped.sqlite_path:
            from pathlib import Path as _P

            if ".." in _P(scoped.sqlite_path).parts:
                raise ValueError("Path traversal ('..') is forbidden in sqlite_path.")
        await self.vector_store.save_warehouse_connector(scoped)
        return scoped

    async def list_warehouse_connectors(
        self, tenant_id: str = "enterprise_default"
    ) -> list[WarehouseConnectorConfig]:
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="reader")
        conns = await self.vector_store.list_warehouse_connectors(safe_tenant)
        p = get_current_principal()
        if p is not None and not p.is_platform_admin:
            hidden = ("host_or_dsn_env", "token_or_password_env", "client_id_env", "client_secret_env", "sqlite_path")
            return [c.model_copy(update={f: "redacted" for f in hidden if getattr(c, f)}) for c in conns]
        return conns

    async def delete_warehouse_connector(
        self, tenant_id: str, connector_id: str
    ) -> bool:
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
        if get_current_principal() is not None:  # same rule as registering one
            self._principal_enforcer.require_platform_admin(get_current_principal())
        return await self.vector_store.delete_warehouse_connector(safe_tenant, connector_id)

    async def sync_warehouse_connector(
        self,
        tenant_id: str,
        connector_id: str,
        auto_build_graph: bool = True,
    ) -> ConnectorSyncReport:
        """
        Crawls a registered data platform (`databricks`, `snowflake`, `postgres`, `sqlite`),
        diffs live schema against `last_schema_snapshot` to detect added/dropped tables & columns,
        retracts dropped tables from `pgvector` and Neo4j/Neptune, and auto-hydrates BOTH
        physical catalog metadata AND domain ontology concepts!
        """
        with _otel_span("kg_fabric.sync_warehouse_connector"):
            safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
            conn = next(
                (
                    c
                    for c in await self.vector_store.list_warehouse_connectors(safe_tenant)
                    if c.connector_id == connector_id
                ),
                None,
            )
            if conn is None:
                raise KeyError(f"Warehouse connector '{connector_id}' not found for tenant '{safe_tenant}'.")

            live_tables = await DataPlatformCatalogIngestor.crawl_connector(conn)
            new_snapshot: dict[str, list[str]] = {
                t.fqn: sorted(c.name for c in t.columns) for t in live_tables
            }
            old_snapshot = conn.last_schema_snapshot or {}

            tables_added = sorted(set(new_snapshot.keys()) - set(old_snapshot.keys()))
            tables_dropped = sorted(set(old_snapshot.keys()) - set(new_snapshot.keys()))
            columns_added: dict[str, list[str]] = {}
            columns_dropped: dict[str, list[str]] = {}
            for fqn in sorted(set(new_snapshot.keys()) & set(old_snapshot.keys())):
                added_c = sorted(set(new_snapshot[fqn]) - set(old_snapshot[fqn]))
                dropped_c = sorted(set(old_snapshot[fqn]) - set(new_snapshot[fqn]))
                if added_c:
                    columns_added[fqn] = added_c
                if dropped_c:
                    columns_dropped[fqn] = dropped_c

            # Retract dropped table documents & graph provenance so stale tables/columns vanish cleanly
            retracted_docs = 0
            onto_kb_id = f"{conn.kb_id}_domain_onto"
            for dropped_fqn in tables_dropped:
                slug = dropped_fqn.replace(".", "_")
                cat_doc_id = f"cat_{conn.platform}_{slug}"
                onto_doc_id = f"schema_onto_{conn.platform}_{slug}"
                res_cat = await self.delete_document(safe_tenant, conn.kb_id, cat_doc_id)
                if res_cat.get("chunks_removed", 0) > 0:
                    retracted_docs += 1
                if conn.induce_domain_ontology:
                    res_onto = await self.delete_document(safe_tenant, onto_kb_id, onto_doc_id)
                    if res_onto.get("chunks_removed", 0) > 0:
                        retracted_docs += 1

            # Ingest live physical catalog
            await self.ingest_data_platform_catalog(
                CatalogIngestionRequest(
                    tenant_id=safe_tenant,
                    kb_id=conn.kb_id,
                    platform=conn.platform,
                    tables=live_tables,
                    default_acl_groups=conn.default_acl_groups,
                    column_graph_mode=conn.column_graph_mode,
                    auto_build_graph=auto_build_graph and not conn.induce_domain_ontology,
                )
            )

            domain_classes = 0
            domain_relations = 0
            implicit_fks = 0
            if conn.induce_domain_ontology and live_tables:
                onto_rep = await self.induce_ontology_from_schema(
                    SchemaOntologyInductionRequest(
                        tenant_id=safe_tenant,
                        kb_id=onto_kb_id,
                        platform=conn.platform,
                        tables=live_tables,
                        include_staging_tables=conn.include_staging_tables,
                        default_acl_groups=conn.default_acl_groups,
                        auto_build_graph=False,
                    )
                )
                if auto_build_graph:
                    await self.build_or_update_knowledge_graph(
                        tenant_id=safe_tenant,
                        incremental=True,
                        kb_ids=[conn.kb_id, onto_kb_id],
                    )
                domain_classes = onto_rep.domain_classes_induced
                domain_relations = onto_rep.domain_relations_induced
                implicit_fks = onto_rep.implicit_fks_inferred

            synced_iso = utc_now_iso()
            conn.last_synced_at = synced_iso
            conn.last_schema_snapshot = new_snapshot
            await self.vector_store.save_warehouse_connector(conn)

            return ConnectorSyncReport(
                connector_id=connector_id,
                tenant_id=safe_tenant,
                kb_id=conn.kb_id,
                platform=conn.platform,
                synced_at=synced_iso,
                tables_crawled=len(live_tables),
                tables_added=tables_added,
                tables_dropped=tables_dropped,
                columns_added=columns_added,
                columns_dropped=columns_dropped,
                retracted_dropped_table_docs=retracted_docs,
                domain_classes_induced=domain_classes,
                domain_relations_induced=domain_relations,
                implicit_fks_inferred=implicit_fks,
            )

    async def load_or_get_tbox(self, tenant_id: str = "enterprise_default") -> EnterpriseCompiledTBox:
        """
        Multi-pod safe TBox lookup: checks persistent `enterprise_tbox_registry` first so
        promotions or inductions performed by another worker/replica are visible immediately.
        """
        persisted = await self.vector_store.load_tbox(tenant_id)
        if persisted is not None:
            self._tboxes[tenant_id] = persisted
            return persisted
        if tenant_id in self._tboxes:
            return self._tboxes[tenant_id]
        return EnterpriseCompiledTBox(tenant_id=tenant_id)

    def get_tbox(self, tenant_id: str = "enterprise_default") -> EnterpriseCompiledTBox:
        if tenant_id not in self._tboxes:
            self._tboxes[tenant_id] = EnterpriseCompiledTBox(tenant_id=tenant_id)
        return self._tboxes[tenant_id]

    async def induce_and_align_ontology(
        self,
        tenant_id: str = "enterprise_default",
        tbox_version: str = "1.0.0",
        kb_ids: list[str] | None = None,
    ) -> tuple[EnterpriseCompiledTBox, OntologyInductionReport]:
        with _otel_span("kg_fabric.induce_and_align_ontology"):
            safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
            await self.hydrate_from_registered_legacy_kbs(tenant_id=safe_tenant, kb_ids=kb_ids)
            registered_kbs = await self.vector_store.list_registered_kbs(tenant_id=safe_tenant)
            target_kb_ids = set(kb_ids) if kb_ids else {kb.kb_id for kb in registered_kbs}

            chunks_by_kb: dict[str, list[VectorChunkRecord]] = {}
            for kb in registered_kbs:
                if kb.kb_id not in target_kb_ids:
                    continue
                chks = await self.vector_store.fetch_kb_chunks(
                    kb.kb_id, only_unindexed_or_changed=False, tenant_id=safe_tenant
                )
                # Representatives are picked from a bounded, stable pseudo-random pool (content hashes
                # are uniform), so induction cost no longer grows with KB size.
                if len(chks) > self.induction_sample_pool_per_kb:
                    chks = sorted(chks, key=lambda c: c.content_sha256)[: self.induction_sample_pool_per_kb]
                await self.vector_store.resolve_reference_text(chks, tenant_id=safe_tenant)
                if chks:
                    chunks_by_kb[kb.kb_id] = chks

            tbox, report = await run_blocking(
                self.ontology_inducer.induce_enterprise_tbox,
                chunks_by_kb,
                safe_tenant,
                tbox_version,
            )
            self._carry_over_prior_tbox(tbox, await self.load_or_get_tbox(safe_tenant))
            self._tboxes[safe_tenant] = tbox
            await self.vector_store.save_tbox(tbox)
            await self.graph_store.persist_ontology_tbox(tbox)
            return tbox, report

    @staticmethod
    def _carry_over_prior_tbox(new: EnterpriseCompiledTBox, prior: EnterpriseCompiledTBox | None) -> None:
        """
        Re-induction only ADDS knowledge. Concepts the samples did not reproduce (expert seeds,
        schema/catalog classes) are kept, and every recorded expert decision is re-applied, so a
        scheduled induction can never undo an approve / reject / merge / seed.
        """
        if prior is None:
            return
        for name, cls_def in prior.classes.items():
            new.classes.setdefault(name, cls_def)
        for name, rel_def in prior.relations.items():
            new.relations.setdefault(name, rel_def)
        for alias, canon in prior.class_alias_to_canonical.items():
            new.class_alias_to_canonical.setdefault(alias, canon)
        for alias, canon in prior.relation_alias_to_canonical.items():
            new.relation_alias_to_canonical.setdefault(alias, canon)
        new.audit_trail = list(prior.audit_trail)
        status_for = {
            "APPROVE": OntologyStatus.APPROVED,
            "SEED": OntologyStatus.APPROVED,
            "REJECT": OntologyStatus.DEPRECATED,
            "DEPRECATE": OntologyStatus.DEPRECATED,
        }
        for entry in prior.audit_trail:  # oldest first: the latest decision wins
            concepts: dict[str, Any] = new.classes if entry.concept_kind == "CLASS" else new.relations
            aliases = (
                new.class_alias_to_canonical if entry.concept_kind == "CLASS" else new.relation_alias_to_canonical
            )
            if entry.action in status_for and entry.concept_name in concepts:
                concepts[entry.concept_name].status = status_for[entry.action]
            elif entry.action == "MERGE" and entry.target_name in concepts:
                concepts.pop(entry.concept_name, None)
                for alias, canon in list(aliases.items()):
                    if canon == entry.concept_name:
                        aliases[alias] = entry.target_name

    async def seed_ontology(
        self,
        tenant_id: str,
        classes: Sequence[OntologyClassDef] = (),
        relations: Sequence[OntologyRelationDef] = (),
        reason: str = "",
    ) -> dict[str, Any]:
        """
        Expert (SME) ontology input: adds or overrides classes and relations as APPROVED, with
        their synonyms registered for alignment, an audit entry per concept, and a version bump.
        Seeds survive later automatic induction (see `_carry_over_prior_tbox`).
        """
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="admin")
        if not classes and not relations:
            raise ValueError("Provide at least one class or relation to seed.")
        tbox = await self.load_or_get_tbox(safe_tenant)
        p_cur = get_current_principal()
        actor = p_cur.subject if p_cur is not None else "local_admin"
        parts = tbox.version.split(".")
        if len(parts) == 3 and parts[1].isdigit():
            tbox.version = f"{parts[0]}.{int(parts[1]) + 1}.0"

        def _audit(kind: str, name: str) -> None:
            tbox.audit_trail.append(
                OntologyAuditEntry(
                    entry_id=f"aud_{uuid.uuid4().hex[:10]}",
                    tenant_id=safe_tenant,
                    action="SEED",
                    concept_kind=kind,
                    concept_name=name,
                    actor=actor,
                    reason=reason,
                    tbox_version=tbox.version,
                )
            )

        for cls_def in classes:
            seeded = cls_def.model_copy(update={"status": OntologyStatus.APPROVED, "confidence": 1.0})
            tbox.classes[seeded.class_name] = seeded
            for syn in [seeded.class_name, *seeded.synonyms]:
                norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
                tbox.class_alias_to_canonical[norm] = seeded.class_name
            _audit("CLASS", seeded.class_name)
        for rel_def in relations:
            unknown = [c for c in [*rel_def.domain_classes, *rel_def.range_classes] if c not in tbox.classes]
            if unknown:
                raise ValueError(f"Relation '{rel_def.predicate}' references unknown classes: {unknown}")
            seeded_rel = rel_def.model_copy(update={"status": OntologyStatus.APPROVED, "confidence": 1.0})
            tbox.relations[seeded_rel.predicate] = seeded_rel
            for syn in [seeded_rel.predicate, *seeded_rel.synonyms]:
                norm = syn.strip().upper().replace(" ", "_").replace("-", "_")
                tbox.relation_alias_to_canonical[norm] = seeded_rel.predicate
            _audit("RELATION", seeded_rel.predicate)

        tbox.updated_at = utc_now_iso()
        self._tboxes[safe_tenant] = tbox
        await self.vector_store.save_tbox(tbox)
        await self.graph_store.persist_ontology_tbox(tbox)
        return {
            "tenant_id": safe_tenant,
            "new_tbox_version": tbox.version,
            "classes_seeded": [c.class_name for c in classes],
            "relations_seeded": [r.predicate for r in relations],
        }

    async def _fetch_hnsw_er_candidates(
        self,
        tenant_id: str,
        extractions: Sequence[ChunkExtractionResult],
        top_k_per_mention: int = 6,
    ) -> dict[str, Any]:
        """
        Hyperscale O(delta * K) Entity Resolution candidate hydration:
        Instead of loading all tenant entities into Python RAM via `get_all_entities()`,
        queries `canonical_entity_embeddings` HNSW + indexed lexical lookup ONLY for the
        unique mentions extracted in the current delta batch and hydrates those IDs via
        `get_entities_by_ids()`.
        """
        unique_names: list[str] = []
        seen_low: set[str] = set()
        for ext in extractions:
            for m in ext.entities:
                low = m.surface_name.strip().lower()
                if low and low not in seen_low:
                    seen_low.add(low)
                    unique_names.append(m.surface_name.strip())
            for t in ext.triples:
                for nm in (t.subject_name.strip(), t.object_name.strip()):
                    low = nm.lower()
                    if low and low not in seen_low:
                        seen_low.add(low)
                        unique_names.append(nm)
        if not unique_names:
            return {}

        vecs = self.embedding_provider.embed_batch(unique_names, dim=self.canonical_dim)
        candidate_ids: set[str] = set()
        for name, vec in zip(unique_names, vecs):
            sim_hits = await self.vector_store.search_similar_entities(
                tenant_id=tenant_id,
                query_embedding=vec,
                top_k=top_k_per_mention,
                include_shared=False,
            )
            for ent, _ in sim_hits:
                candidate_ids.add(ent.entity_id)
            lex_hits = await self.graph_store.search_entities_indexed(
                tenant_id=tenant_id,
                query=name,
                limit=4,
                include_quarantined=True,
                caller_acl_groups=None,
                include_shared=False,
            )
            for ent in lex_hits:
                candidate_ids.add(ent.entity_id)

        if not candidate_ids:
            return {}
        return await self.graph_store.get_entities_by_ids(tenant_id, list(candidate_ids))

    async def build_or_update_knowledge_graph(
        self,
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        validate_shacl: bool = True,
        allow_dynamic_emergent: bool = True,
        use_hnsw_er: bool = True,
        refresh_communities: bool = True,
        max_inline_community_entities: int = 25_000,
        max_chunks: int | None = None,
        kb_ids: list[str] | None = None,
        max_chunks_per_kb: int | None = None,
    ) -> KGGraphBuildReport:
        with _otel_span("kg_fabric.build_or_update_knowledge_graph"):
            safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
            await self.hydrate_from_registered_legacy_kbs(tenant_id=safe_tenant, kb_ids=kb_ids)
            tbox = await self.load_or_get_tbox(safe_tenant)
            # Induce once. An induction that found nothing is still an induction: re-running it on
            # every build made a no-op build cost as much as a full pass over every chunk.
            if not tbox.classes and await self.vector_store.load_tbox(safe_tenant) is None:
                tbox, _ = await self.induce_and_align_ontology(tenant_id=safe_tenant, kb_ids=kb_ids)

            registered_kbs = await self.vector_store.list_registered_kbs(tenant_id=safe_tenant)
            target_kb_filter = set(kb_ids) if kb_ids else None
            total_chunks_inspected = 0
            delta_chunks_to_extract: list[VectorChunkRecord] = []
            modified_chunk_ids: list[str] = []

            for kb in registered_kbs:
                if target_kb_filter is not None and kb.kb_id not in target_kb_filter:
                    continue
                if incremental:
                    total_chunks_inspected += await self.vector_store.count_kb_chunks(
                        kb.kb_id, tenant_id=safe_tenant
                    )
                    budget = None if not max_chunks else max_chunks - len(delta_chunks_to_extract)
                    if budget is not None and budget <= 0:
                        continue
                    per_kb_limit = budget
                    if max_chunks_per_kb is not None and max_chunks_per_kb > 0:
                        per_kb_limit = (
                            min(budget, max_chunks_per_kb) if budget is not None else max_chunks_per_kb
                        )
                    delta = await self.vector_store.fetch_kb_chunks(
                        kb.kb_id,
                        only_unindexed_or_changed=True,
                        target_tbox_version=tbox.version,
                        tenant_id=safe_tenant,
                        resolve_reference_text=True,
                        limit=per_kb_limit,
                    )
                    delta_chunks_to_extract.extend(delta)
                    for chk in delta:
                        modified_chunk_ids.append(chk.chunk_id)
                else:
                    all_kb_chunks = await self.vector_store.fetch_kb_chunks(
                        kb.kb_id,
                        only_unindexed_or_changed=False,
                        tenant_id=safe_tenant,
                        resolve_reference_text=True,
                        limit=max_chunks_per_kb if (max_chunks_per_kb and max_chunks_per_kb > 0) else None,
                    )
                    total_chunks_inspected += len(all_kb_chunks)
                    delta_chunks_to_extract.extend(all_kb_chunks)
                    for chk in all_kb_chunks:
                        modified_chunk_ids.append(chk.chunk_id)

            skipped_chunks = total_chunks_inspected - len(delta_chunks_to_extract)

            # Extract entities and relation triples concurrently FIRST (bounded semaphore) with per-chunk DLQ isolation.
            # Only chunks whose extraction SUCCEEDS have their prior graph provenance retracted below — so a transient
            # extraction failure NEVER drops previously valid facts from the graph while sitting in DLQ!
            extractions: list[ChunkExtractionResult] = []
            succeeded_chunks: list[VectorChunkRecord] = []
            raw_entity_mentions = 0
            batch_results = await self.kg_extractor.extract_batch_async(
                chunks=delta_chunks_to_extract,
                tbox=tbox,
                max_concurrency=self.llm_concurrency,
                allow_dynamic_emergent=allow_dynamic_emergent,
            )
            for chk, outcome in batch_results:
                if isinstance(outcome, Exception):
                    dlq_rec = DLQFailedChunkRecord(
                        dlq_id=f"dlq_{uuid.uuid4().hex[:10]}",
                        tenant_id=safe_tenant,
                        kb_id=chk.kb_id,
                        chunk_id=chk.chunk_id,
                        error_message=str(outcome),
                    )
                    self._dlq_records.append(dlq_rec)
                    await self.vector_store.append_dlq_record(dlq_rec)
                else:
                    if chk.metadata.get("storage") == "reference":
                        for triple in outcome.triples:
                            triple.evidence_snippet = ""
                    if chk.domain_tag and chk.domain_tag not in {"general", "okf_bundle"}:
                        for ent_m in outcome.entities:
                            ent_m.attributes.setdefault("domain_path", chk.domain_tag)
                    raw_entity_mentions += len(outcome.entities) + (2 * len(outcome.triples))
                    extractions.append(outcome)
                    succeeded_chunks.append(chk)

            succeeded_retract_ids = [
                chk.chunk_id for chk in succeeded_chunks if chk.chunk_id in set(modified_chunk_ids)
            ]
            if succeeded_retract_ids:
                touched, co_refs = await self.graph_store.get_co_referenced_chunk_ids(
                    safe_tenant, succeeded_retract_ids
                )
                if touched:
                    remaining_acls = (
                        await self.vector_store.fetch_tenant_chunk_acl_map(
                            safe_tenant, chunk_ids=co_refs
                        )
                        if co_refs
                        else {}
                    )
                    retracted_ent_ids, _ = await self.graph_store.delete_chunks_provenance(
                        tenant_id=safe_tenant,
                        chunk_ids=succeeded_retract_ids,
                        remaining_chunk_acls=remaining_acls,
                    )
                    if retracted_ent_ids:
                        await self.vector_store.delete_canonical_entity_embeddings(
                            safe_tenant, retracted_ent_ids
                        )

            if not extractions:
                existing_entities = {}
            elif incremental and use_hnsw_er:
                existing_entities = await self._fetch_hnsw_er_candidates(
                    safe_tenant, extractions
                )
            else:
                existing_entities = await self.graph_store.get_all_entities(safe_tenant)

            (
                canonical_entities,
                resolved_edges,
                cross_kb_merged_count,
                sibling_collisions_prevented,
            ) = self.entity_resolver.resolve_extractions(
                extractions=extractions,
                tbox=tbox,
                existing_entities=existing_entities,
            )

            self._cumulative_sibling_collisions_prevented[safe_tenant] = (
                self._cumulative_sibling_collisions_prevented.get(safe_tenant, 0)
                + sibling_collisions_prevented
            )

            shacl_ok = True
            if validate_shacl and canonical_entities:
                # Above 2,000 edges, validate bounded active sample so rdflib/pyshacl stays O(1) sub-second at 10K+ chunks
                edges_for_shacl = resolved_edges[:2000] if len(resolved_edges) > 2000 else resolved_edges
                if len(resolved_edges) > 2000:
                    needed_eids = {e.source_entity_id for e in edges_for_shacl} | {
                        e.target_entity_id for e in edges_for_shacl
                    }
                    ents_for_shacl = [
                        ent for eid, ent in canonical_entities.items() if eid in needed_eids
                    ]
                else:
                    ents_for_shacl = list(canonical_entities.values())
                shacl_ok, _ = OWLSHACLCompiler.validate_abox_with_shacl(
                    tbox=tbox,
                    entities=ents_for_shacl,
                    edges=edges_for_shacl,
                )

            superseded_closed = 0
            if canonical_entities or resolved_edges:
                superseded_closed = await self.graph_store.upsert_entities_and_bitemporal_edges(
                    tenant_id=safe_tenant,
                    entities=list(canonical_entities.values()),
                    edges=resolved_edges,
                )
            if canonical_entities:
                await self.vector_store.upsert_canonical_entity_embeddings(
                    list(canonical_entities.values())
                )

            watermarks = [
                KBWatermarkState(
                    kb_id=chk.kb_id,
                    chunk_id=chk.chunk_id,
                    content_sha256=chk.content_sha256,
                    tbox_version=tbox.version,
                )
                for chk in succeeded_chunks
            ]
            if watermarks:
                await self.vector_store.mark_chunks_watermarked(watermarks)

            total_ent_count = await self.graph_store.count_entities(safe_tenant)

            # Materialize & persist Leiden/Louvain community summaries only when enabled AND
            # within the inline pod memory ceiling (`max_inline_community_entities`).
            # Above that ceiling, schedule `refresh_tenant_communities()` (or Neo4j GDS / Spark) out-of-band!
            edges_reported = len(resolved_edges)
            should_refresh_comms = (
                refresh_communities
                and total_ent_count <= max_inline_community_entities
                and (
                    bool(succeeded_chunks)
                    or not (await self.vector_store.load_community_summaries(safe_tenant))
                )
            )
            if should_refresh_comms:
                active_edges = await self.graph_store.get_all_edges(safe_tenant, active_only=True)
                edges_reported = len(active_edges)
                full_ents_after = await self.graph_store.get_all_entities(safe_tenant)
                built_comms, _ = self.graph_analytics.detect_communities_and_summarize(
                    tenant_id=safe_tenant,
                    entities=full_ents_after,
                    edges=active_edges,
                    caller_acl_groups=None,
                )
                await self.vector_store.save_community_summaries(safe_tenant, built_comms)

            return KGGraphBuildReport(
                tenant_id=safe_tenant,
                tbox_version=tbox.version,
                kbs_processed=len(registered_kbs),
                total_chunks_inspected=total_chunks_inspected,
                delta_chunks_extracted=len(succeeded_chunks),
                delta_chunks_attempted=len(delta_chunks_to_extract),
                skipped_unchanged_chunks_via_watermark=skipped_chunks,
                raw_entity_mentions=raw_entity_mentions,
                canonical_entities_after_er=total_ent_count,
                cross_kb_merged_entities=cross_kb_merged_count,
                sibling_collisions_prevented=self._cumulative_sibling_collisions_prevented.get(
                    safe_tenant, 0
                ),
                active_edges_upserted=edges_reported,
                superseded_bitemporal_edges_closed=superseded_closed,
                shacl_conformance_passed=shacl_ok,
            )

    async def refresh_tenant_communities(
        self,
        tenant_id: str = "enterprise_default",
    ) -> dict[str, Any]:
        """
        Decoupled out-of-band Leiden/Louvain community materialization endpoint.
        Allows incremental ingestion pods to run with `refresh_communities=False` (zero full-graph
        RAM load) while a dedicated batch worker refreshes `kg_community_summaries` on a schedule.
        """
        with _otel_span("kg_fabric.refresh_tenant_communities"):
            safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
            entities = await self.graph_store.get_all_entities(safe_tenant)
            active_edges = await self.graph_store.get_all_edges(safe_tenant, active_only=True)
            built_comms, engine_name = self.graph_analytics.detect_communities_and_summarize(
                tenant_id=safe_tenant,
                entities=entities,
                edges=active_edges,
                caller_acl_groups=None,
            )
            await self.vector_store.save_community_summaries(safe_tenant, built_comms)
            return {
                "tenant_id": safe_tenant,
                "communities_materialized": len(built_comms),
                "entities_clustered": len(entities),
                "active_edges_scanned": len(active_edges),
                "engine": engine_name,
                "refreshed_at": utc_now_iso(),
            }

    async def sync_acl_grants(
        self,
        tenant_id: str,
        grants: Sequence[dict[str, Any]],
        refresh_communities: bool = False,
    ) -> dict[str, Any]:
        """
        Live zero-re-extraction ACL / IAM Grant Sync (Okta, Entra ID, Unity Catalog GRANTs,
        Snowflake ROW ACCESS POLICY): updates `acl_groups` in-place on `unified_rag_chunks`,
        `:Entity` vertices, and `:KG_RELATION` edges without re-embedding or re-extracting!

        Each grant dict supports: `kb_id` (required), `acl_groups` (list[str], required),
        and optional `doc_id` or `table_fqn` scope.
        """
        with _otel_span("kg_fabric.sync_acl_grants"):
            safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="admin")
            all_affected_chunks: list[str] = []
            for g in grants:
                kb_id = str(g.get("kb_id") or "").strip()
                acl_groups = g.get("acl_groups") or []
                if not kb_id or not isinstance(acl_groups, list):
                    continue
                affected = await self.vector_store.update_chunks_acls(
                    tenant_id=safe_tenant,
                    kb_id=kb_id,
                    acl_groups=[str(x) for x in acl_groups],
                    doc_id=str(g["doc_id"]).strip() if g.get("doc_id") else None,
                    table_fqn=str(g["table_fqn"]).strip() if g.get("table_fqn") else None,
                )
                all_affected_chunks.extend(affected)

            unique_chunks = list(dict.fromkeys(all_affected_chunks))
            ent_updated = 0
            edge_updated = 0
            if unique_chunks:
                chunk_acl_map = await self.vector_store.fetch_tenant_chunk_acl_map(safe_tenant)
                ent_updated, edge_updated = await self.graph_store.update_provenance_acls(
                    tenant_id=safe_tenant,
                    chunk_ids=unique_chunks,
                    chunk_acl_map=chunk_acl_map,
                )
                await self._resync_cluster_acls(safe_tenant, set(unique_chunks), chunk_acl_map)
                if refresh_communities:
                    await self.refresh_tenant_communities(safe_tenant)

            return {
                "tenant_id": safe_tenant,
                "grants_applied": len(grants),
                "chunks_updated": len(unique_chunks),
                "entities_updated": ent_updated,
                "edges_updated": edge_updated,
                "synced_at": utc_now_iso(),
            }

    async def _resync_cluster_acls(
        self, tenant_id: str, changed: set[str], chunk_acl_map: dict[str, list[str]]
    ) -> None:
        """
        A cluster stays visible only to groups that can see every member: its label, summary and
        member ids describe all of them. A cluster whose members no longer share a group is hidden
        until the next cluster update splits it.
        """
        by_kb: dict[str, list[ChunkClusterRecord]] = {}
        for rec in await self.graph_store.list_chunk_clusters(tenant_id):
            by_kb.setdefault(rec.kb_id, []).append(rec)
        for kb_id, recs in by_kb.items():
            touched = False
            for rec in recs:
                if changed.isdisjoint(rec.member_chunk_ids):
                    continue
                shared: set[str] | None = None
                for cid in rec.member_chunk_ids:
                    groups = set(chunk_acl_map.get(cid, rec.acl_groups))
                    shared = groups if shared is None else shared & groups
                rec.acl_groups = sorted(shared or set()) or ["__no_shared_acl__"]
                touched = True
            if touched:
                await self.graph_store.replace_chunk_clusters(tenant_id, kb_id, recs)
        self._cluster_cache.pop(tenant_id, None)

    # -------------------------------------------------------------------------
    # Async Sync Job Control Plane & Dead-Letter Queue (DLQ)
    # -------------------------------------------------------------------------

    async def execute_tracked_build_job(
        self,
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        validate_shacl: bool = True,
    ) -> SyncJobRecord:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job = SyncJobRecord(
            job_id=job_id,
            tenant_id=tenant_id,
            status=SyncJobStatus.RUNNING,
            incremental=incremental,
        )
        self._sync_jobs[job_id] = job
        await self.vector_store.save_sync_job(job)
        dlq_before = len(self._dlq_records)
        try:
            report = await self.build_or_update_knowledge_graph(
                tenant_id=tenant_id,
                incremental=incremental,
                validate_shacl=validate_shacl,
            )
            job.report = report
            job.dlq_count = len(self._dlq_records) - dlq_before
            job.status = SyncJobStatus.COMPLETED
            job.completed_at = utc_now_iso()
        except Exception as exc:
            job.status = SyncJobStatus.FAILED
            job.error = str(exc)
            job.completed_at = utc_now_iso()
        await self.vector_store.save_sync_job(job)
        return job

    async def submit_async_build_job(
        self,
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        validate_shacl: bool = True,
        work: Any = None,
    ) -> SyncJobRecord:
        """
        `work`, when given, is an async callable run in place of the graph build under the same
        lease, heartbeat and cancellation; it returns the number of chunks it processed.

        Atomically enqueues at most ONE active background graph build job per tenant
        (across concurrent requests AND multiple replicas via PostgreSQL partial unique index
        + heartbeat leases), returning `SyncJobRecord(status=QUEUED)` immediately.
        """
        from .auth import reset_current_principal, set_current_principal

        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
        caller_principal = get_current_principal()

        async with self._job_submit_lock:
            now_iso = utc_now_iso()
            job_id = f"job_{uuid.uuid4().hex[:12]}"
            job = SyncJobRecord(
                job_id=job_id,
                tenant_id=safe_tenant,
                status=SyncJobStatus.QUEUED,
                incremental=incremental,
                created_at=now_iso,
                heartbeat_at=now_iso,
            )
            enqueued = await self.vector_store.try_enqueue_sync_job(
                job, stale_timeout_sec=self.job_stale_timeout_sec
            )
            if not enqueued:
                raise RuntimeError(
                    f"An active build job is already queued or running for tenant '{safe_tenant}'."
                )
            self._sync_jobs[job_id] = job

            async def _worker() -> None:
                if job_id in self._cancelled_job_ids or job.status == SyncJobStatus.CANCELLED:
                    return
                tok = set_current_principal(caller_principal)
                dlq_before = len(self._dlq_records)
                hb_stop = asyncio.Event()

                async def _heartbeat_loop() -> None:
                    while not hb_stop.is_set():
                        try:
                            await asyncio.wait_for(
                                hb_stop.wait(), timeout=self.job_heartbeat_interval_sec
                            )
                            break
                        except asyncio.TimeoutError:
                            if job_id in self._cancelled_job_ids:
                                break
                            latest = await self.vector_store.get_sync_job(job_id)
                            if latest is not None and latest.status == SyncJobStatus.CANCELLED:
                                self._cancelled_job_ids.add(job_id)
                                t_self = self._active_job_tasks.get(job_id)
                                if t_self is not None and not t_self.done():
                                    t_self.cancel()
                                break
                            job.heartbeat_at = utc_now_iso()
                            await self.vector_store.save_sync_job(job)

                hb_task = asyncio.create_task(_heartbeat_loop())
                try:
                    if job_id in self._cancelled_job_ids:
                        return
                    job.status = SyncJobStatus.RUNNING
                    job.heartbeat_at = utc_now_iso()
                    await self.vector_store.save_sync_job(job)
                    if work is not None:
                        report = None
                        job.chunks_done = int(await work() or 0)
                    elif incremental and self.build_batch_chunks:
                        while True:
                            report = await self.build_or_update_knowledge_graph(
                                tenant_id=safe_tenant,
                                incremental=True,
                                validate_shacl=validate_shacl,
                                refresh_communities=False,
                                max_chunks=self.build_batch_chunks,
                            )
                            job.chunks_done += report.delta_chunks_extracted
                            job.batches_done += 1
                            job.heartbeat_at = utc_now_iso()
                            await self.vector_store.save_sync_job(job)
                            # stop on a short batch (nothing left) or one with no progress (only failing chunks)
                            if (
                                report.delta_chunks_attempted < self.build_batch_chunks
                                or not report.delta_chunks_extracted
                                or job_id in self._cancelled_job_ids
                            ):
                                break
                        report = report.model_copy(update={"delta_chunks_extracted": job.chunks_done})
                        if job.chunks_done and await self.graph_store.count_entities(safe_tenant) <= 25_000:
                            await self.refresh_tenant_communities(safe_tenant)
                    else:
                        report = await self.build_or_update_knowledge_graph(
                            tenant_id=safe_tenant,
                            incremental=incremental,
                            validate_shacl=validate_shacl,
                        )
                    if job_id in self._cancelled_job_ids:
                        job.status = SyncJobStatus.CANCELLED
                        job.error = "Cancelled by user"
                        job.completed_at = utc_now_iso()
                    else:
                        job.report = report
                        job.dlq_count = len(self._dlq_records) - dlq_before
                        job.status = SyncJobStatus.COMPLETED
                        job.heartbeat_at = utc_now_iso()
                        job.completed_at = job.heartbeat_at
                except asyncio.CancelledError:
                    job.status = SyncJobStatus.CANCELLED
                    job.error = "Cancelled by user"
                    job.completed_at = utc_now_iso()
                    await self.vector_store.save_sync_job(job)
                    raise
                except Exception as exc:
                    job.status = SyncJobStatus.FAILED
                    job.error = str(exc)
                    job.completed_at = utc_now_iso()
                finally:
                    hb_stop.set()
                    hb_task.cancel()
                    try:
                        await hb_task
                    except asyncio.CancelledError:
                        pass
                    reset_current_principal(tok)
                    self._active_job_tasks.pop(job_id, None)
                await self.vector_store.save_sync_job(job)

            self._active_job_tasks[job_id] = asyncio.create_task(_worker())
            return job

    async def _reconcile_orphaned_job(self, job: SyncJobRecord) -> SyncJobRecord:
        """
        Multi-replica safe orphan recovery: ONLY marks a QUEUED/RUNNING job as FAILED when its
        `heartbeat_at` lease has genuinely expired (`> job_stale_timeout_sec`), so a second
        replica never mislabels a healthy job actively running on another replica!
        """
        if (
            job.status in (SyncJobStatus.QUEUED, SyncJobStatus.RUNNING)
            and job.job_id not in self._active_job_tasks
            and is_job_heartbeat_stale(job, self.job_stale_timeout_sec)
        ):
            job.status = SyncJobStatus.FAILED
            job.error = "Worker heartbeat expired / interrupted by process restart"
            job.completed_at = utc_now_iso()
            self._sync_jobs[job.job_id] = job
            await self.vector_store.save_sync_job(job)
        return job

    async def list_sync_jobs_async(
        self,
        tenant_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[SyncJobRecord]:
        p = get_current_principal()
        if p is not None and not p.is_platform_admin:
            tenant_id = self._principal_enforcer.enforce_tenant(p, tenant_id or p.tenant_id or "")
        persisted = await self.vector_store.list_sync_jobs(
            tenant_id=tenant_id, limit=limit, offset=offset
        )
        if persisted:
            return [await self._reconcile_orphaned_job(j) for j in persisted]
        jobs = list(self._sync_jobs.values())
        if tenant_id is not None:
            jobs = [j for j in jobs if j.tenant_id == tenant_id]
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return [await self._reconcile_orphaned_job(j) for j in jobs[offset : offset + limit]]

    async def cancel_sync_job(self, job_id: str) -> SyncJobRecord | None:
        job = await self.get_sync_job_async(job_id)
        if job is None:
            return None
        self._enforce_service_principal(job.tenant_id, required_role="writer")
        if job.status in (SyncJobStatus.COMPLETED, SyncJobStatus.FAILED, SyncJobStatus.CANCELLED):
            return job

        self._cancelled_job_ids.add(job_id)
        task = self._active_job_tasks.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        # Unconditionally transition QUEUED/RUNNING -> CANCELLED (even if task was cancelled
        # before entering its coroutine body, or if cancellation arrived on another replica!)
        latest = await self.vector_store.get_sync_job(job_id) or job
        if latest.status not in (SyncJobStatus.COMPLETED, SyncJobStatus.FAILED):
            latest.status = SyncJobStatus.CANCELLED
            latest.error = "Cancelled by user"
            latest.completed_at = utc_now_iso()
            self._sync_jobs[job_id] = latest
            await self.vector_store.save_sync_job(latest)
        return latest

    async def list_registered_kbs_paginated(
        self,
        tenant_id: str = "enterprise_default",
        limit: int = 50,
        offset: int = 0,
        include_shared: bool = True,
    ) -> list[VectorKBRegistration]:
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="reader")
        kbs = await self.vector_store.list_registered_kbs(
            tenant_id=safe_tenant, include_shared=include_shared
        )
        sliced = kbs[offset : offset + limit]
        p = get_current_principal()
        if p is not None and not p.is_platform_admin:
            return [
                kb.model_copy(
                    update={
                        "postgres_dsn_alias": "redacted",
                        "schema_name": "redacted",
                        "table_name": "redacted",
                    }
                )
                for kb in sliced
            ]
        return sliced

    async def list_kb_documents(
        self,
        tenant_id: str,
        kb_id: str,
        limit: int = 50,
        offset: int = 0,
        caller_acl_groups: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        safe_tenant, safe_acls = self._enforce_service_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        return await self.vector_store.list_kb_documents(
            tenant_id=safe_tenant,
            kb_id=kb_id,
            limit=limit,
            offset=offset,
            caller_acl_groups=safe_acls,
        )

    async def get_entity_details(
        self,
        tenant_id: str,
        entity_id: str,
        caller_acl_groups: list[str] | None = None,
    ) -> dict[str, Any] | None:
        safe_tenant, safe_acls = self._enforce_service_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        ent = await self.graph_store.get_entity_by_id(safe_tenant, entity_id)
        if ent is None or not _is_acl_allowed(ent.acl_groups, safe_acls):
            return None
        facts, bridges = await self.graph_store.expand_k_hop_subgraph(
            tenant_id=safe_tenant,
            seed_entity_ids=[ent.entity_id],
            max_hops=1,
            include_quarantined=True,
            caller_acl_groups=safe_acls,
        )
        return {
            "entity": ent.model_dump(exclude={"embedding"}),
            "is_cross_kb_bridge": len(ent.source_kb_ids) >= 2,
            "connected_facts": [f.model_dump() for f in facts],
            "cross_kb_bridge_entities": bridges,
        }

    def get_sync_job(self, job_id: str) -> SyncJobRecord | None:
        return self._sync_jobs.get(job_id)

    async def get_sync_job_async(self, job_id: str) -> SyncJobRecord | None:
        persisted = await self.vector_store.get_sync_job(job_id)
        if persisted is not None:
            persisted = await self._reconcile_orphaned_job(persisted)
            self._sync_jobs[job_id] = persisted
            return persisted
        if job_id in self._sync_jobs:
            return await self._reconcile_orphaned_job(self._sync_jobs[job_id])
        return None

    def list_dlq_records(self, tenant_id: str | None = None) -> list[DLQFailedChunkRecord]:
        if tenant_id is None:
            return list(self._dlq_records)
        return [r for r in self._dlq_records if r.tenant_id == tenant_id]

    async def list_dlq_records_async(
        self, tenant_id: str | None = None
    ) -> list[DLQFailedChunkRecord]:
        persisted = await self.vector_store.list_dlq_records(tenant_id=tenant_id)
        if persisted:
            return persisted
        return self.list_dlq_records(tenant_id=tenant_id)

    async def promote_quarantined_ontology_concepts(
        self,
        tenant_id: str = "enterprise_default",
        min_confidence: float = 0.80,
    ) -> dict[str, Any]:
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="admin")
        tbox = await self.load_or_get_tbox(safe_tenant)
        promoted_classes: list[str] = []
        promoted_relations: list[str] = []

        for cls_name, cls_def in tbox.classes.items():
            if (
                cls_def.status == OntologyStatus.QUARANTINED_CANDIDATE
                and cls_def.confidence >= min_confidence
            ):
                cls_def.status = OntologyStatus.APPROVED
                promoted_classes.append(cls_name)

        for pred_name, rel_def in tbox.relations.items():
            if (
                rel_def.status == OntologyStatus.QUARANTINED_CANDIDATE
                and rel_def.confidence >= min_confidence
            ):
                rel_def.status = OntologyStatus.APPROVED
                promoted_relations.append(pred_name)

        if promoted_classes or promoted_relations:
            parts = tbox.version.split(".")
            if len(parts) == 3 and parts[1].isdigit():
                tbox.version = f"{parts[0]}.{int(parts[1]) + 1}.0"
            p_cur = get_current_principal()
            actor = p_cur.subject if p_cur is not None else "local_admin"
            for cname in promoted_classes:
                tbox.audit_trail.append(
                    OntologyAuditEntry(
                        entry_id=f"aud_{uuid.uuid4().hex[:10]}",
                        tenant_id=safe_tenant,
                        action="APPROVE",
                        concept_kind="CLASS",
                        concept_name=cname,
                        actor=actor,
                        reason=f"Bulk confidence promotion (>= {min_confidence})",
                        tbox_version=tbox.version,
                    )
                )
            for pname in promoted_relations:
                tbox.audit_trail.append(
                    OntologyAuditEntry(
                        entry_id=f"aud_{uuid.uuid4().hex[:10]}",
                        tenant_id=safe_tenant,
                        action="APPROVE",
                        concept_kind="RELATION",
                        concept_name=pname,
                        actor=actor,
                        reason=f"Bulk confidence promotion (>= {min_confidence})",
                        tbox_version=tbox.version,
                    )
                )
            self._tboxes[safe_tenant] = tbox
            await self.vector_store.save_tbox(tbox)
            await self.graph_store.persist_ontology_tbox(tbox)

        entities = await self.graph_store.get_all_entities(safe_tenant)
        edges = await self.graph_store.get_all_edges(safe_tenant, active_only=False)
        promoted_entities_list = []
        promoted_edges_list = []

        for ent in entities.values():
            cls_def = tbox.classes.get(ent.ontology_class)
            if cls_def and cls_def.status == OntologyStatus.APPROVED:
                if ent.governance_bucket != OntologyStatus.APPROVED:
                    ent.governance_bucket = OntologyStatus.APPROVED
                    promoted_entities_list.append(ent)

        for edge in edges:
            rel_def = tbox.relations.get(edge.predicate)
            s_ent = entities.get(edge.source_entity_id)
            t_ent = entities.get(edge.target_entity_id)
            if (
                rel_def
                and rel_def.status == OntologyStatus.APPROVED
                and s_ent
                and s_ent.governance_bucket == OntologyStatus.APPROVED
                and t_ent
                and t_ent.governance_bucket == OntologyStatus.APPROVED
            ):
                if edge.governance_bucket != OntologyStatus.APPROVED:
                    edge.governance_bucket = OntologyStatus.APPROVED
                    promoted_edges_list.append(edge)

        # Persist promoted entity/edge governance buckets back to Neo4j / Neptune!
        if promoted_entities_list or promoted_edges_list:
            await self.graph_store.upsert_entities_and_bitemporal_edges(
                tenant_id=safe_tenant,
                entities=promoted_entities_list,
                edges=promoted_edges_list,
            )

        return {
            "tenant_id": safe_tenant,
            "new_tbox_version": tbox.version,
            "promoted_classes": promoted_classes,
            "promoted_relations": promoted_relations,
            "promoted_entities": len(promoted_entities_list),
            "promoted_edges": len(promoted_edges_list),
        }

    def export_ontology_turtle(self, tenant_id: str = "enterprise_default") -> str:
        tbox = self.get_tbox(tenant_id)
        return OWLSHACLCompiler.export_turtle(tbox)

    async def review_ontology_concept(
        self, req: OntologyConceptReviewRequest
    ) -> dict[str, Any]:
        """
        Per-concept ontology governance review: approve, reject, or merge a specific
        TBox class or relation, propagate changes to Neo4j/Neptune, bump the TBox version,
        and append an immutable `OntologyAuditEntry`.
        """
        safe_tenant, _ = self._enforce_service_principal(req.tenant_id, required_role="admin")
        tbox = await self.load_or_get_tbox(safe_tenant)
        kind = req.concept_kind.strip().upper()
        action = req.action.strip().lower()
        if kind not in {"CLASS", "RELATION"}:
            raise ValueError("concept_kind must be 'CLASS' or 'RELATION'.")
        if action not in {"approve", "reject", "merge"}:
            raise ValueError("action must be 'approve', 'reject', or 'merge'.")

        p_cur = get_current_principal()
        actor = p_cur.subject if p_cur is not None else "local_admin"
        graph_items_updated = 0

        if kind == "CLASS":
            if req.concept_name not in tbox.classes:
                raise KeyError(f"Ontology class not found: {req.concept_name}")
            src_cls = tbox.classes[req.concept_name]
            if action == "approve":
                src_cls.status = OntologyStatus.APPROVED
                graph_items_updated = await self.graph_store.update_concept_governance_bucket(
                    safe_tenant, "CLASS", req.concept_name, OntologyStatus.APPROVED
                )
            elif action == "reject":
                if req.enforce_blast_radius and not req.relink_to:
                    if await self._in_use(safe_tenant, "CLASS", req.concept_name):
                        raise ValueError(
                            f"'{req.concept_name}' is in use; pass relink_to, or check "
                            "/v1/ontology/blast-radius for what uses it."
                        )
                if req.relink_to:
                    if (
                        req.relink_to not in tbox.classes
                        or req.relink_to == req.concept_name
                        or tbox.classes[req.relink_to].status == OntologyStatus.DEPRECATED
                    ):
                        raise ValueError(f"Valid target class required for relink_to: {req.relink_to}")
                    tgt_cls = tbox.classes[req.relink_to]
                    for syn in [req.concept_name, *src_cls.synonyms]:
                        if syn != req.relink_to and syn not in tgt_cls.synonyms:
                            tgt_cls.synonyms.append(syn)
                        norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
                        if norm:
                            tbox.class_alias_to_canonical[norm] = req.relink_to
                    src_cls.status = OntologyStatus.DEPRECATED
                    graph_items_updated = await self.graph_store.rename_concept_in_graph(
                        safe_tenant, "CLASS", req.concept_name, req.relink_to
                    )
                    await self.vector_store.rename_entity_ontology_class(
                        safe_tenant, req.concept_name, req.relink_to
                    )
                else:
                    src_cls.status = OntologyStatus.DEPRECATED
                    graph_items_updated = await self.graph_store.update_concept_governance_bucket(
                        safe_tenant, "CLASS", req.concept_name, OntologyStatus.DEPRECATED
                    )
            elif action == "merge":
                if not req.target_name or req.target_name not in tbox.classes:
                    raise ValueError(f"Valid target_name class required for merge: {req.target_name}")
                if req.target_name == req.concept_name:
                    raise ValueError("Cannot merge a class into itself.")
                tgt_cls = tbox.classes[req.target_name]
                for syn in [req.concept_name] + list(src_cls.synonyms):
                    if syn != req.target_name and syn not in tgt_cls.synonyms:
                        tgt_cls.synonyms.append(syn)
                    norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
                    tbox.class_alias_to_canonical[norm] = req.target_name
                for kb in src_cls.source_kb_ids:
                    if kb not in tgt_cls.source_kb_ids:
                        tgt_cls.source_kb_ids.append(kb)
                tgt_cls.support_chunk_count += src_cls.support_chunk_count
                del tbox.classes[req.concept_name]
                graph_items_updated = await self.graph_store.rename_concept_in_graph(
                    safe_tenant, "CLASS", req.concept_name, req.target_name
                )
                await self.vector_store.rename_entity_ontology_class(
                    safe_tenant, req.concept_name, req.target_name
                )
        else:
            if req.concept_name not in tbox.relations:
                raise KeyError(f"Ontology relation not found: {req.concept_name}")
            src_rel = tbox.relations[req.concept_name]
            if action == "approve":
                src_rel.status = OntologyStatus.APPROVED
                graph_items_updated = await self.graph_store.update_concept_governance_bucket(
                    safe_tenant, "RELATION", req.concept_name, OntologyStatus.APPROVED
                )
            elif action == "reject":
                if req.enforce_blast_radius and not req.relink_to:
                    if await self._in_use(safe_tenant, "RELATION", req.concept_name):
                        raise ValueError(
                            f"'{req.concept_name}' is in use; pass relink_to, or check "
                            "/v1/ontology/blast-radius for what uses it."
                        )
                if req.relink_to:
                    if (
                        req.relink_to not in tbox.relations
                        or req.relink_to == req.concept_name
                        or tbox.relations[req.relink_to].status == OntologyStatus.DEPRECATED
                    ):
                        raise ValueError(f"Valid target relation required for relink_to: {req.relink_to}")
                    tgt_rel = tbox.relations[req.relink_to]
                    for syn in [req.concept_name, *src_rel.synonyms]:
                        if syn != req.relink_to and syn not in tgt_rel.synonyms:
                            tgt_rel.synonyms.append(syn)
                        norm = syn.strip().upper().replace(" ", "_").replace("-", "_")
                        if norm:
                            tbox.relation_alias_to_canonical[norm] = req.relink_to
                    src_rel.status = OntologyStatus.DEPRECATED
                    graph_items_updated = await self.graph_store.rename_concept_in_graph(
                        safe_tenant, "RELATION", req.concept_name, req.relink_to
                    )
                else:
                    src_rel.status = OntologyStatus.DEPRECATED
                    graph_items_updated = await self.graph_store.update_concept_governance_bucket(
                        safe_tenant, "RELATION", req.concept_name, OntologyStatus.DEPRECATED
                    )
            elif action == "merge":
                if not req.target_name or req.target_name not in tbox.relations:
                    raise ValueError(f"Valid target_name relation required for merge: {req.target_name}")
                if req.target_name == req.concept_name:
                    raise ValueError("Cannot merge a relation into itself.")
                tgt_rel = tbox.relations[req.target_name]
                for syn in [req.concept_name] + list(src_rel.synonyms):
                    if syn != req.target_name and syn not in tgt_rel.synonyms:
                        tgt_rel.synonyms.append(syn)
                    norm = syn.strip().upper().replace(" ", "_").replace("-", "_")
                    tbox.relation_alias_to_canonical[norm] = req.target_name
                for kb in src_rel.source_kb_ids:
                    if kb not in tgt_rel.source_kb_ids:
                        tgt_rel.source_kb_ids.append(kb)
                tgt_rel.support_chunk_count += src_rel.support_chunk_count
                del tbox.relations[req.concept_name]
                graph_items_updated = await self.graph_store.rename_concept_in_graph(
                    safe_tenant, "RELATION", req.concept_name, req.target_name
                )

        parts = tbox.version.split(".")
        if len(parts) == 3 and parts[1].isdigit():
            tbox.version = f"{parts[0]}.{int(parts[1]) + 1}.0"
        tbox.updated_at = utc_now_iso()
        entry = OntologyAuditEntry(
            entry_id=f"aud_{uuid.uuid4().hex[:10]}",
            tenant_id=safe_tenant,
            action=action.upper(),
            concept_kind=kind,
            concept_name=req.concept_name,
            target_name=req.target_name,
            actor=actor,
            reason=req.reason,
            tbox_version=tbox.version,
        )
        tbox.audit_trail.append(entry)
        self._tboxes[safe_tenant] = tbox
        await self.vector_store.save_tbox(tbox)
        await self.graph_store.persist_ontology_tbox(tbox)
        return {
            "tenant_id": safe_tenant,
            "new_tbox_version": tbox.version,
            "graph_items_updated": graph_items_updated,
            "audit_entry": entry.model_dump(),
        }

    async def get_ontology_audit_trail(
        self, tenant_id: str = "enterprise_default", limit: int = 100
    ) -> list[OntologyAuditEntry]:
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="reader")
        tbox = await self.load_or_get_tbox(safe_tenant)
        return list(reversed(tbox.audit_trail))[:limit]

    # -------------------------------------------------------------------------
    # Ontology Draft Proposals, Visual Diffs, Blast Radius & Data Contracts
    # -------------------------------------------------------------------------

    async def compute_ontology_blast_radius(
        self, request: OntologyBlastRadiusRequest
    ) -> OntologyBlastRadiusReport:
        """
        Pre-merge blast-radius check for deprecating, merging, or modifying a TBox class or
        predicate. Traces affected physical DataTables, DataColumns, DataContracts, OwnerTeams,
        dependent TBox predicates, and ABox entities/edges within the caller's ABAC scope.
        """
        safe_tenant, safe_acls = self._enforce_service_principal(
            request.tenant_id, request.caller_acl_groups, required_role="reader"
        )
        scoped_req = request.model_copy(
            update={"tenant_id": safe_tenant, "caller_acl_groups": safe_acls}
        )
        tbox = await self.load_or_get_tbox(safe_tenant)
        entities, active_edges = await self._concept_usage(safe_tenant, tbox, request.concept_kind, request.concept_name)
        shown = compute_blast_radius_from_graph(
            request=scoped_req, tbox=tbox, entities=entities, active_edges=active_edges
        )
        if safe_acls is None or not shown.safe_to_remove_without_relink:
            return shown
        # A concept used only by assets the caller cannot see is still unsafe to remove; say so
        # without naming those assets.
        full = compute_blast_radius_from_graph(
            request=scoped_req.model_copy(update={"caller_acl_groups": None}),
            tbox=tbox, entities=entities, active_edges=active_edges,
        )
        if full.safe_to_remove_without_relink:
            return shown
        return shown.model_copy(update={
            "safe_to_remove_without_relink": False,
            "recommended_action": "Relink to another concept before removing it.",
            "warning": f"'{shown.concept_name}' is used by assets outside your access; removing it needs a relink.",
        })

    async def _concept_usage(
        self, tenant_id: str, tbox: EnterpriseCompiledTBox, concept_kind: str, concept_name: str
    ) -> tuple[dict[str, Any], list[Any]]:
        """Only the entities and edges a blast-radius report for this concept reads (no full-graph load)."""
        cls_def = tbox.classes.get(concept_name) if concept_kind.upper() == "CLASS" else None
        return await self.graph_store.fetch_concept_usage_subgraph(
            tenant_id, concept_kind, concept_name, list(cls_def.synonyms) if cls_def else []
        )

    async def _in_use(self, tenant_id: str, concept_kind: str, concept_name: str) -> bool:
        """Unfiltered usage check for governance decisions (never returned to the caller)."""
        tbox = await self.load_or_get_tbox(tenant_id)
        entities, active_edges = await self._concept_usage(tenant_id, tbox, concept_kind, concept_name)
        report = compute_blast_radius_from_graph(
            request=OntologyBlastRadiusRequest(
                tenant_id=tenant_id, concept_kind=concept_kind, concept_name=concept_name,
                caller_acl_groups=None,
            ),
            tbox=tbox,
            entities=entities,
            active_edges=active_edges,
        )
        return not report.safe_to_remove_without_relink

    async def create_ontology_proposal(
        self, request: CreateOntologyProposalRequest
    ) -> OntologyProposalRecord:
        """
        Creates an isolated draft ontology proposal branch (`kg_ontology_proposals`) from
        explicit SME/agent edits and/or non-destructive KB induction without mutating the live TBox.
        """
        safe_tenant, _ = self._enforce_service_principal(request.tenant_id, required_role="writer")
        p_cur = get_current_principal()
        actor = p_cur.subject if p_cur is not None else "local_writer"

        base_tbox = await self.load_or_get_tbox(safe_tenant)
        draft_tbox = base_tbox.model_copy(deep=True)
        source = request.source

        if request.induce_from_kbs:
            await self.hydrate_from_registered_legacy_kbs(tenant_id=safe_tenant, kb_ids=request.kb_ids)
            registered_kbs = await self.vector_store.list_registered_kbs(tenant_id=safe_tenant)
            target_kb_ids = (
                set(request.kb_ids) if request.kb_ids else {kb.kb_id for kb in registered_kbs}
            )
            chunks_by_kb: dict[str, list[Any]] = {}
            for kb in registered_kbs:
                if kb.kb_id not in target_kb_ids:
                    continue
                chks = await self.vector_store.fetch_kb_chunks(
                    kb.kb_id, only_unindexed_or_changed=False, tenant_id=safe_tenant
                )
                if len(chks) > self.induction_sample_pool_per_kb:
                    chks = sorted(chks, key=lambda c: c.content_sha256)[: self.induction_sample_pool_per_kb]
                await self.vector_store.resolve_reference_text(chks, tenant_id=safe_tenant)
                if chks:
                    chunks_by_kb[kb.kb_id] = chks
            induced_tbox, _ = await run_blocking(
                self.ontology_inducer.induce_enterprise_tbox,
                chunks_by_kb,
                safe_tenant,
                base_tbox.version,
            )
            self._carry_over_prior_tbox(induced_tbox, base_tbox)
            draft_tbox = induced_tbox
            if source == "manual":
                source = "document_induction"

        pending_c_merges: dict[str, str] = {}
        pending_r_merges: dict[str, str] = {}
        apply_edits_to_draft_tbox(
            draft_tbox=draft_tbox,
            edits=request.edits,
            pending_class_merges=pending_c_merges,
            pending_relation_merges=pending_r_merges,
        )

        proposal = OntologyProposalRecord(
            tenant_id=safe_tenant,
            title=request.title.strip() or "Ontology Draft Proposal",
            description=request.description.strip(),
            source=source,
            status=OntologyProposalStatus.OPEN,
            base_tbox_version=base_tbox.version,
            base_tbox=snapshot_base_tbox(base_tbox),
            draft_tbox=draft_tbox,
            pending_class_merges=pending_c_merges,
            pending_relation_merges=pending_r_merges,
            created_by=actor,
        )
        await self.vector_store.save_ontology_proposal(proposal)
        return proposal

    @staticmethod
    def _proposal_hidden(proposal: OntologyProposalRecord, safe_acls: list[str] | None) -> bool:
        """
        Its title, description and draft ontology describe a contract the caller may not see.
        Checked against every staged document too, so rows saved before `acl_groups` existed
        (which load as public) stay hidden when their contract was restricted.
        """
        if safe_acls is None:
            return False
        return not _is_acl_allowed(proposal.acl_groups, safe_acls) or any(
            not _is_acl_allowed(d.acl_groups, safe_acls) for d in proposal.staged_documents
        )

    @staticmethod
    def _filter_proposal_staged_docs(
        proposal: OntologyProposalRecord, safe_acls: list[str] | None
    ) -> OntologyProposalRecord:
        # callers check _proposal_hidden first; this trims what is left
        if safe_acls is None or not proposal.staged_documents:
            return proposal
        visible_docs = [
            d for d in proposal.staged_documents if _is_acl_allowed(d.acl_groups, safe_acls)
        ]
        if len(visible_docs) == len(proposal.staged_documents):
            return proposal
        return proposal.model_copy(update={"staged_documents": visible_docs})

    async def list_ontology_proposals(
        self,
        tenant_id: str = "enterprise_default",
        status: str | None = None,
        caller_acl_groups: list[str] | None = None,
    ) -> list[OntologyProposalRecord]:
        safe_tenant, safe_acls = self._enforce_service_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        raw_list = await self.vector_store.list_ontology_proposals(safe_tenant, status=status)
        return [self._filter_proposal_staged_docs(p, safe_acls) for p in raw_list if not self._proposal_hidden(p, safe_acls)]

    async def get_ontology_proposal(
        self,
        tenant_id: str,
        proposal_id: str,
        caller_acl_groups: list[str] | None = None,
    ) -> OntologyProposalRecord | None:
        safe_tenant, safe_acls = self._enforce_service_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None or self._proposal_hidden(prop, safe_acls):
            return None
        return self._filter_proposal_staged_docs(prop, safe_acls)

    async def get_ontology_proposal_diff(
        self, tenant_id: str, proposal_id: str, caller_acl_groups: list[str] | None = None
    ) -> OntologyTBoxDiff:
        safe_tenant, safe_acls = self._enforce_service_principal(tenant_id, caller_acl_groups, required_role="reader")
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None or self._proposal_hidden(prop, safe_acls):
            raise KeyError(f"Ontology proposal '{proposal_id}' not found for tenant '{safe_tenant}'.")
        base_tbox = await self.load_or_get_tbox(safe_tenant)
        return compute_tbox_diff(base_tbox, prop)

    @asynccontextmanager
    async def _proposal_lock(self, tenant_id: str):  # type: ignore[no-untyped-def]
        digest = hashlib.sha256(f"kg_fabric_proposals:{tenant_id}".encode("utf-8")).digest()
        key = int.from_bytes(digest[:7], byteorder="big", signed=False)
        for _ in range(50):
            if await self.vector_store.try_acquire_advisory_lock(key):
                break
            await asyncio.sleep(0.1)
        else:
            raise RuntimeError(f"Another ontology proposal change for '{tenant_id}' is in progress; retry.")
        try:
            yield
        finally:
            await self.vector_store.release_advisory_lock(key)

    async def comment_on_ontology_proposal(
        self, proposal_id: str, request: CommentOntologyProposalRequest
    ) -> dict[str, Any]:
        safe_tenant, _ = self._enforce_service_principal(request.tenant_id, required_role="writer")
        async with self._proposal_lock(safe_tenant):
            return await self._comment_on_ontology_proposal(proposal_id, request)

    async def _comment_on_ontology_proposal(
        self, proposal_id: str, request: CommentOntologyProposalRequest
    ) -> dict[str, Any]:
        safe_tenant, safe_acls = self._enforce_service_principal(
            request.tenant_id, required_role="writer"
        )
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None or self._proposal_hidden(prop, safe_acls):
            raise KeyError(f"Ontology proposal '{proposal_id}' not found for tenant '{safe_tenant}'.")
        if prop.status != OntologyProposalStatus.OPEN:
            raise ValueError(f"Proposal '{proposal_id}' is '{prop.status.value}' and can no longer be revised.")
        p_cur = get_current_principal()
        actor = p_cur.subject if p_cur is not None else "local_steward"

        use_llm = bool(
            request.auto_apply_comment
            and request.edits is None
            and getattr(self.kg_extractor, "use_live_llm", False)
            and getattr(self.kg_extractor, "generate_text_sync", None) is not None
        )
        llm_fn = getattr(self.kg_extractor, "generate_text_sync", None) if use_llm else None
        cmt = await run_blocking(
            apply_comment_and_revise_proposal,
            prop,
            request,
            actor,
            llm_fn,
        )
        await self.vector_store.save_ontology_proposal(prop)
        base_tbox = await self.load_or_get_tbox(safe_tenant)
        diff = compute_tbox_diff(base_tbox, prop)
        return {
            "proposal": self._filter_proposal_staged_docs(prop, safe_acls).model_dump(),
            "comment": cmt.model_dump(),
            "diff": diff.model_dump(),
        }

    async def close_ontology_proposal(
        self, tenant_id: str, proposal_id: str, reason: str = ""
    ) -> OntologyProposalRecord:
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
        async with self._proposal_lock(safe_tenant):
            return await self._close_ontology_proposal(safe_tenant, proposal_id, reason)

    async def _close_ontology_proposal(
        self, tenant_id: str, proposal_id: str, reason: str = ""
    ) -> OntologyProposalRecord:
        safe_tenant, safe_acls = self._enforce_service_principal(tenant_id, required_role="writer")
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None or self._proposal_hidden(prop, safe_acls):
            raise KeyError(f"Ontology proposal '{proposal_id}' not found for tenant '{safe_tenant}'.")
        if prop.status != OntologyProposalStatus.OPEN:
            raise ValueError(f"Proposal '{proposal_id}' is already '{prop.status.value}'.")
        p_cur = get_current_principal()
        actor = p_cur.subject if p_cur is not None else "local_writer"
        if reason.strip():
            apply_comment_and_revise_proposal(
                prop,
                CommentOntologyProposalRequest(
                    tenant_id=safe_tenant,
                    comment=f"[CLOSED] {reason.strip()}",
                    auto_apply_comment=False,
                ),
                author=actor,
            )
        prop.status = OntologyProposalStatus.CLOSED
        prop.updated_at = utc_now_iso()
        await self.vector_store.save_ontology_proposal(prop)
        return self._filter_proposal_staged_docs(prop, safe_acls)

    async def merge_ontology_proposal(
        self, proposal_id: str, request: MergeOntologyProposalRequest
    ) -> dict[str, Any]:
        safe_tenant, _ = self._enforce_service_principal(request.tenant_id, required_role="admin")
        async with self._proposal_lock(safe_tenant):
            return await self._merge_ontology_proposal(proposal_id, request)

    async def _merge_ontology_proposal(
        self, proposal_id: str, request: MergeOntologyProposalRequest
    ) -> dict[str, Any]:
        """
        Admin-gated merge of an OPEN ontology proposal branch into the tenant's live TBox:
          1. Computes live diff & tenant-wide blast radius on every deprecated/removed concept.
          2. Blocks destructive removal of in-use concepts unless `relink_classes`/`relink_relations`
             (or `force=True`) is supplied.
          3. Relinks existing Neo4j/Neptune nodes/edges + PostgreSQL `canonical_entity_embeddings`,
             bumps TBox version, records audit trail entries, and ingests any staged contract docs.
        """
        safe_tenant, safe_acls = self._enforce_service_principal(request.tenant_id, required_role="admin")
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None:
            raise KeyError(f"Ontology proposal '{proposal_id}' not found for tenant '{safe_tenant}'.")
        if prop.status == OntologyProposalStatus.MERGED and prop.staged_ingest_pending:
            return await self._ingest_merged_proposal_documents(prop, request)
        if prop.status != OntologyProposalStatus.OPEN:
            raise ValueError(
                f"Proposal '{proposal_id}' has status '{prop.status.value}' and cannot be merged."
            )
        # Ingesting staged documents needs the writer role too; check before mutating anything so a
        # missing role can never leave a merged TBox with un-ingested contract documents.
        if request.ingest_staged_documents and prop.staged_documents:
            self._principal_enforcer.require_role(get_current_principal(), "writer")

        base_tbox = await self.load_or_get_tbox(safe_tenant)
        diff = compute_tbox_diff(base_tbox, prop)

        class_relinks = {**prop.pending_class_merges, **request.relink_classes}
        rel_relinks = {**prop.pending_relation_merges, **request.relink_relations}

        # Three-way rebase: only concepts this branch changed are applied on top of the live TBox
        merged_tbox, conflicts = rebase_proposal_onto_live(base_tbox, prop)
        if conflicts and not request.force:
            raise ValueError(
                f"Proposal '{proposal_id}' conflicts with live ontology changes made since it was "
                f"created: {conflicts}. Revise the proposal or merge with force=True."
            )

        for relinks in (class_relinks, rel_relinks):
            if chained := sorted(set(relinks) & set(relinks.values())):
                raise ValueError(f"Relink targets must not themselves be relinked: {chained}")
        for old_c, tgt_c in class_relinks.items():
            if old_c == tgt_c:
                raise ValueError(f"Cannot relink class '{old_c}' to itself.")
            tgt_def = merged_tbox.classes.get(tgt_c)
            if tgt_def is None or tgt_def.status == OntologyStatus.DEPRECATED:
                raise ValueError(
                    f"Relink target class '{tgt_c}' for '{old_c}' must exist and not be DEPRECATED."
                )
        for old_r, tgt_r in rel_relinks.items():
            if old_r == tgt_r:
                raise ValueError(f"Cannot relink relation '{old_r}' to itself.")
            tgt_rdef = merged_tbox.relations.get(tgt_r)
            if tgt_rdef is None or tgt_rdef.status == OntologyStatus.DEPRECATED:
                raise ValueError(
                    f"Relink target relation '{tgt_r}' for '{old_r}' must exist and not be DEPRECATED."
                )

        blast_reports: list[dict[str, Any]] = []

        for dep_cls in diff.deprecated_classes:
            tgt = class_relinks.get(dep_cls)
            entities, active_edges = await self._concept_usage(safe_tenant, base_tbox, "CLASS", dep_cls)
            br_req = OntologyBlastRadiusRequest(
                    tenant_id=safe_tenant,
                    concept_kind="CLASS",
                    concept_name=dep_cls,
                    proposed_action="merge" if tgt else "deprecate",
                    target_name=tgt,
                    caller_acl_groups=None,
            )
            br = compute_blast_radius_from_graph(
                br_req,
                tbox=base_tbox,
                entities=entities,
                active_edges=active_edges,
            )
            shown = br if safe_acls is None else compute_blast_radius_from_graph(
                br_req.model_copy(update={"caller_acl_groups": safe_acls}),
                tbox=base_tbox, entities=entities, active_edges=active_edges,
            )
            blast_reports.append(shown.model_dump())
            if not br.safe_to_remove_without_relink and not tgt and not request.force:
                raise ValueError(
                    f"Destructive deprecate blocked: '{dep_cls}' is in use. {shown.warning} Provide `relink_classes={{'{dep_cls}': '<TargetClass>'}}` or `force=True`."
                )

        for dep_rel in diff.deprecated_relations:
            tgt_r = rel_relinks.get(dep_rel)
            entities, active_edges = await self._concept_usage(safe_tenant, base_tbox, "RELATION", dep_rel)
            br_req = OntologyBlastRadiusRequest(
                    tenant_id=safe_tenant,
                    concept_kind="RELATION",
                    concept_name=dep_rel,
                    proposed_action="merge" if tgt_r else "deprecate",
                    target_name=tgt_r,
                    caller_acl_groups=None,
            )
            br = compute_blast_radius_from_graph(
                br_req,
                tbox=base_tbox,
                entities=entities,
                active_edges=active_edges,
            )
            shown = br if safe_acls is None else compute_blast_radius_from_graph(
                br_req.model_copy(update={"caller_acl_groups": safe_acls}),
                tbox=base_tbox, entities=entities, active_edges=active_edges,
            )
            blast_reports.append(shown.model_dump())
            if not br.safe_to_remove_without_relink and not tgt_r and not request.force:
                raise ValueError(
                    f"Destructive deprecate blocked: '{dep_rel}' is in use. {shown.warning} Provide `relink_relations={{'{dep_rel}': '<TargetPredicate>'}}` or `force=True`."
                )

        # Apply relinks & deprecations to Neo4j/Neptune + Postgres entity embeddings + merged_tbox
        relinked_graph_items = 0
        for old_c, tgt_c in class_relinks.items():
            old_obj = merged_tbox.classes.pop(old_c, None) or base_tbox.classes.get(old_c)
            tgt_obj = merged_tbox.classes[tgt_c]
            for syn in [old_c, *(old_obj.synonyms if old_obj else [])]:
                if syn != tgt_c and syn not in tgt_obj.synonyms:
                    tgt_obj.synonyms.append(syn)
                norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
                if norm:
                    merged_tbox.class_alias_to_canonical[norm] = tgt_c
            for rel in merged_tbox.relations.values():
                rel.domain_classes = list(
                    dict.fromkeys(tgt_c if c == old_c else c for c in rel.domain_classes)
                )
                rel.range_classes = list(
                    dict.fromkeys(tgt_c if c == old_c else c for c in rel.range_classes)
                )
            relinked_graph_items += await self.graph_store.rename_concept_in_graph(
                safe_tenant, "CLASS", old_c, tgt_c
            )
            await self.vector_store.rename_entity_ontology_class(safe_tenant, old_c, tgt_c)

        for dep_c in diff.deprecated_classes:
            if dep_c in class_relinks:
                continue
            if dep_c in merged_tbox.classes:
                merged_tbox.classes[dep_c].status = OntologyStatus.DEPRECATED
            await self.graph_store.update_concept_governance_bucket(
                safe_tenant, "CLASS", dep_c, OntologyStatus.DEPRECATED
            )

        for old_r, tgt_r in rel_relinks.items():
            old_robj = merged_tbox.relations.pop(old_r, None) or base_tbox.relations.get(old_r)
            tgt_robj = merged_tbox.relations[tgt_r]
            for syn in [old_r, *(old_robj.synonyms if old_robj else [])]:
                if syn != tgt_r and syn not in tgt_robj.synonyms:
                    tgt_robj.synonyms.append(syn)
                norm = syn.strip().upper().replace(" ", "_").replace("-", "_")
                if norm:
                    merged_tbox.relation_alias_to_canonical[norm] = tgt_r
            relinked_graph_items += await self.graph_store.rename_concept_in_graph(
                safe_tenant, "RELATION", old_r, tgt_r
            )

        for dep_r in diff.deprecated_relations:
            if dep_r in rel_relinks:
                continue
            if dep_r in merged_tbox.relations:
                merged_tbox.relations[dep_r].status = OntologyStatus.DEPRECATED
            await self.graph_store.update_concept_governance_bucket(
                safe_tenant, "RELATION", dep_r, OntologyStatus.DEPRECATED
            )

        # Bump TBox version & record audit entries
        parts = merged_tbox.version.split(".")
        if len(parts) == 3 and parts[1].isdigit():
            merged_tbox.version = f"{parts[0]}.{int(parts[1]) + 1}.0"
        merged_tbox.updated_at = utc_now_iso()

        p_cur = get_current_principal()
        actor = p_cur.subject if p_cur is not None else "local_admin"
        audit_reason = request.reason.strip() or f"Merged proposal {proposal_id} ({prop.title})"

        for item in diff.items:
            if item.concept_kind == "CLASS" and item.name in class_relinks:
                act, tgt_n = "MERGE", class_relinks[item.name]
            elif item.concept_kind == "RELATION" and item.name in rel_relinks:
                act, tgt_n = "MERGE", rel_relinks[item.name]
            elif item.change_type == "MERGED":
                act, tgt_n = "MERGE", item.target_name
            elif item.change_type == "DEPRECATED":
                act, tgt_n = "REJECT", None
            else:
                cnt_map = merged_tbox.classes if item.concept_kind == "CLASS" else merged_tbox.relations
                c_obj = cnt_map.get(item.name)
                act = (
                    "APPROVE"
                    if (c_obj is not None and c_obj.status == OntologyStatus.APPROVED)
                    else "CANDIDATE"
                )
                tgt_n = None
            merged_tbox.audit_trail.append(
                OntologyAuditEntry(
                    entry_id=f"aud_{uuid.uuid4().hex[:10]}",
                    tenant_id=safe_tenant,
                    action=act,
                    concept_kind=item.concept_kind,
                    concept_name=item.name,
                    target_name=tgt_n,
                    actor=actor,
                    reason=audit_reason,
                    tbox_version=merged_tbox.version,
                )
            )

        self._tboxes[safe_tenant] = merged_tbox
        await self.vector_store.save_tbox(merged_tbox)
        await self.graph_store.persist_ontology_tbox(merged_tbox)

        prop.status = OntologyProposalStatus.MERGED
        prop.merged_by = actor
        prop.merged_tbox_version = merged_tbox.version
        prop.updated_at = utc_now_iso()
        # Saved as pending first, so a failed ingest below can be retried by merging again.
        prop.staged_ingest_pending = bool(request.ingest_staged_documents and prop.staged_documents)
        await self.vector_store.save_ontology_proposal(prop)

        result = await self._ingest_merged_proposal_documents(prop, request)
        result.update(
            changes_applied=diff.total_changes,
            relinked_graph_items=relinked_graph_items,
            blast_radius_checks=blast_reports,
        )
        return result

    async def _ingest_merged_proposal_documents(
        self, prop: OntologyProposalRecord, request: MergeOntologyProposalRequest
    ) -> dict[str, Any]:
        """Ingest a merged proposal's staged documents, then clear its pending flag."""
        docs = prop.staged_documents if prop.staged_ingest_pending else []
        if docs:
            self._principal_enforcer.require_role(get_current_principal(), "writer")
        created = await self.ingest_raw_documents(docs) if docs else []
        if request.auto_build_graph and created:
            await self.build_or_update_knowledge_graph(
                tenant_id=prop.tenant_id,
                incremental=True,
                kb_ids=sorted({c.kb_id for c in created}),
            )
        if prop.staged_ingest_pending:
            prop.staged_ingest_pending = False
            prop.updated_at = utc_now_iso()
            await self.vector_store.save_ontology_proposal(prop)
        return {
            "proposal_id": prop.proposal_id,
            "tenant_id": prop.tenant_id,
            "status": prop.status.value,
            "new_tbox_version": prop.merged_tbox_version,
            "changes_applied": 0,
            "relinked_graph_items": 0,
            "staged_documents_ingested": len(docs),
            "staged_chunks_created": len(created),
            "blast_radius_checks": [],
        }

    @staticmethod
    def _parse_contract(
        raw: dict[str, Any], fmt: str, safe_tenant: str, request: DataContractIngestionRequest
    ) -> tuple[Any, ...]:
        """(contract_id, title, owner_team, tables, classes, docs, terms, slas, metrics)."""
        kw = {"raw": raw, "tenant_id": safe_tenant, "kb_id": request.kb_id,
              "default_acl_groups": request.default_acl_groups}
        if fmt == "odcs":
            cid, title, owner, tables, classes, docs, terms, slas = parse_odcs_contract(**kw)
            return cid, title, owner, tables, classes, docs, terms, slas, 0
        cid, title, tables, classes, docs, terms, metrics = parse_osi_semantic_model(**kw)
        return cid, title, "", tables, classes, docs, terms, 0, metrics

    async def ingest_data_contract(
        self, request: DataContractIngestionRequest
    ) -> DataContractIngestionReport:
        """
        Ingests an Open Data Contract Standard (ODCS v3 / Data Contract Specification) or
        Open Semantic Interchange (OSI v1.0) YAML/JSON contract.
        When `stage_as_proposal=True` (default), stages all induced TBox classes/predicates
        and physical catalog/contract documents on a draft `OntologyProposalRecord` branch.
        """
        safe_tenant, _ = self._enforce_service_principal(
            request.tenant_id, required_role="writer" if request.stage_as_proposal else "admin"
        )
        p_cur = get_current_principal()
        actor = p_cur.subject if p_cur is not None else "local_writer"

        raw = load_contract_dict(request.payload, request.yaml_text)
        fmt = detect_contract_format(raw, request.contract_format)
        try:
            parsed = self._parse_contract(raw, fmt, safe_tenant, request)
        except (TypeError, AttributeError, RecursionError) as exc:
            raise ValueError(f"Malformed {fmt.upper()} contract: {str(exc)[:200]}") from exc
        (contract_id, title, owner_team, tables, semantic_classes, contract_docs,
         terms_count, sla_count, metrics_count) = parsed

        base_tbox = await self.load_or_get_tbox(safe_tenant)
        cat_classes, cat_relations = DataPlatformCatalogIngestor.get_catalog_tbox_definitions()
        draft_tbox, schema_docs, induced_cls_cnt, induced_rel_cnt = build_contract_draft_tbox(
            base_tbox=base_tbox,
            tenant_id=safe_tenant,
            kb_id=request.kb_id,
            platform_label=fmt,
            tables=tables,
            semantic_classes=semantic_classes,
            catalog_classes=cat_classes,
            catalog_relations=cat_relations,
            default_acl_groups=request.default_acl_groups,
        )

        catalog_docs, _ = (
            DataPlatformCatalogIngestor.compile_catalog_to_raw_documents(
                CatalogIngestionRequest(
                    tenant_id=safe_tenant,
                    kb_id=request.kb_id,
                    platform=fmt,
                    tables=tables,
                    default_acl_groups=request.default_acl_groups,
                    auto_build_graph=False,
                )
            )
            if tables
            else ([], {})
        )
        all_docs = [*catalog_docs, *contract_docs, *schema_docs]
        cols_total = sum(len(t.columns) for t in tables)
        fks_total = sum(len(t.foreign_keys) for t in tables)

        if request.stage_as_proposal:
            prop_title = (
                request.proposal_title.strip()
                or f"{fmt.upper()} Contract Proposal: {title} ({contract_id})"
            )
            proposal = OntologyProposalRecord(
                tenant_id=safe_tenant,
                title=prop_title,
                description=f"Staged from {fmt.upper()} contract '{contract_id}' ({len(tables)} tables).",
                source="odcs_contract" if fmt == "odcs" else "osi_yaml",
                status=OntologyProposalStatus.OPEN,
                base_tbox_version=base_tbox.version,
                base_tbox=snapshot_base_tbox(base_tbox),
                draft_tbox=draft_tbox,
                staged_documents=all_docs,
                acl_groups=list(request.default_acl_groups or ["public"]),
                created_by=actor,
            )
            await self.vector_store.save_ontology_proposal(proposal)
            return DataContractIngestionReport(
                tenant_id=safe_tenant,
                kb_id=request.kb_id,
                detected_format=fmt,
                contract_id=contract_id,
                contract_title=title,
                owner_team=owner_team,
                staged_as_proposal=True,
                proposal_id=proposal.proposal_id,
                tables_parsed=len(tables),
                columns_parsed=cols_total,
                foreign_keys_parsed=fks_total,
                business_terms_parsed=terms_count,
                metrics_parsed=metrics_count,
                sla_rules_parsed=sla_count,
                domain_classes_induced=induced_cls_cnt,
                domain_relations_induced=induced_rel_cnt,
                documents_ingested=0,
                chunks_created=0,
            )

        # Direct ingestion path (`stage_as_proposal=False`)
        parts = draft_tbox.version.split(".")
        if len(parts) == 3 and parts[1].isdigit():
            draft_tbox.version = f"{parts[0]}.{int(parts[1]) + 1}.0"
        self._tboxes[safe_tenant] = draft_tbox
        await self.vector_store.save_tbox(draft_tbox)
        await self.graph_store.persist_ontology_tbox(draft_tbox)

        created_chunks = await self.ingest_raw_documents(all_docs) if all_docs else []
        if request.auto_build_graph and created_chunks:
            await self.build_or_update_knowledge_graph(
                tenant_id=safe_tenant,
                incremental=True,
                kb_ids=sorted({c.kb_id for c in created_chunks}),
            )

        return DataContractIngestionReport(
            tenant_id=safe_tenant,
            kb_id=request.kb_id,
            detected_format=fmt,
            contract_id=contract_id,
            contract_title=title,
            owner_team=owner_team,
            staged_as_proposal=False,
            proposal_id=None,
            tables_parsed=len(tables),
            columns_parsed=cols_total,
            foreign_keys_parsed=fks_total,
            business_terms_parsed=terms_count,
            metrics_parsed=metrics_count,
            sla_rules_parsed=sla_count,
            domain_classes_induced=induced_cls_cnt,
            domain_relations_induced=induced_rel_cnt,
            documents_ingested=len(all_docs),
            chunks_created=len(created_chunks),
        )

    async def export_ontology_osi_yaml(
        self,
        tenant_id: str = "enterprise_default",
        caller_acl_groups: list[str] | None = None,
    ) -> str:
        """
        Exports the tenant's live ontology, mapped warehouse tables, columns, metrics,
        and semantic FK relationships in Open Semantic Interchange (`osi_semantic_interchange` v1.0)
        YAML format, filtered by `caller_acl_groups`.
        """
        safe_tenant, safe_acls = self._enforce_service_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        tbox = await self.load_or_get_tbox(safe_tenant)
        entities = await self.graph_store.get_all_entities(safe_tenant)
        active_edges = await self.graph_store.get_all_edges(safe_tenant, active_only=True)
        return export_osi_semantic_model_yaml(
            tenant_id=safe_tenant,
            tbox=tbox,
            entities=entities,
            active_edges=active_edges,
            caller_acl_groups=safe_acls,
        )

    @staticmethod
    def list_builtin_okf_bundles() -> list[dict[str, Any]]:
        return list_builtin_okf_bundles()

    async def ingest_okf_bundle(
        self, request: OKFBundleIngestionRequest
    ) -> OKFBundleIngestionReport:
        """
        Ingests an Open Knowledge Format (OKF v0.2 / v0.3) Markdown bundle (`files`, `zip_base64`,
        or `builtin_bundle`). Stages domain classes, predicates, and entity documents on an
        `OntologyProposalRecord` branch by default (`stage_as_proposal=True`); writing straight
        into the live TBox (`stage_as_proposal=False`) requires both `admin` and `writer`.
        """
        if request.shared_across_tenants or request.tenant_id == SHARED_TENANT_ID:
            if get_current_principal() is not None:
                self._principal_enforcer.require_platform_admin(get_current_principal())
        safe_tenant, _ = self._enforce_service_principal(
            request.tenant_id, required_role="writer" if request.stage_as_proposal else "admin"
        )
        p_cur = get_current_principal()
        actor = p_cur.subject if p_cur is not None else "local_writer"

        files = load_okf_bundle_files(request)
        base_tbox = await self.load_or_get_tbox(safe_tenant)
        existing_entities = dict(await self.graph_store.get_all_entities(safe_tenant))
        if safe_tenant != SHARED_TENANT_ID:
            for s_eid, s_ent in (await self.graph_store.get_all_entities(SHARED_TENANT_ID)).items():
                existing_entities.setdefault(s_eid, s_ent)
        draft_tbox, docs, stats = compile_okf_bundle(
            files=files,
            base_tbox=base_tbox,
            tenant_id=safe_tenant,
            kb_id=request.kb_id,
            bundle_id_override=request.bundle_id,
            domain_path_override=request.domain_path,
            default_acl_groups=request.default_acl_groups,
            quarantine_unverified_generated=request.quarantine_unverified_generated,
            existing_entities=existing_entities,
        )

        if request.stage_as_proposal:
            prop_title = (
                request.proposal_title.strip()
                or f"OKF Bundle Proposal: {stats['bundle_title']} ({stats['bundle_id']})"
            )
            proposal = OntologyProposalRecord(
                tenant_id=safe_tenant,
                title=prop_title,
                description=(
                    f"Staged from OKF v{stats['okf_version']} bundle '{stats['bundle_id']}' "
                    f"({stats['concept_files_parsed']} concepts, {stats['relationships_resolved']} relationships)."
                ),
                source="okf_bundle",
                status=OntologyProposalStatus.OPEN,
                base_tbox_version=base_tbox.version,
                base_tbox=snapshot_base_tbox(base_tbox),
                draft_tbox=draft_tbox,
                staged_documents=docs,
                acl_groups=list(request.default_acl_groups or ["public"]),
                created_by=actor,
            )
            await self.vector_store.save_ontology_proposal(proposal)
            return OKFBundleIngestionReport(
                tenant_id=safe_tenant,
                kb_id=request.kb_id,
                bundle_id=stats["bundle_id"],
                bundle_title=stats["bundle_title"],
                okf_version=stats["okf_version"],
                staged_as_proposal=True,
                proposal_id=proposal.proposal_id,
                domain_paths_discovered=stats["domain_paths_discovered"],
                concept_files_parsed=stats["concept_files_parsed"],
                ignored_non_okf_files=stats["ignored_non_okf_files"],
                log_entries_parsed=stats["log_entries_parsed"],
                domain_classes_induced=stats["domain_classes_induced"],
                domain_relations_induced=stats["domain_relations_induced"],
                subclass_relations_induced=stats["subclass_relations_induced"],
                entities_staged=stats["entities_staged"],
                relationships_resolved=stats["relationships_resolved"],
                cross_bundle_links_resolved=stats["cross_bundle_links_resolved"],
                cross_plane_resource_bridges=stats["cross_plane_resource_bridges"],
                unresolved_links=stats["unresolved_links"],
                documents_ingested=0,
                chunks_created=0,
            )

        if docs:
            self._principal_enforcer.require_role(p_cur, "writer")

        parts = draft_tbox.version.split(".")
        if len(parts) == 3 and parts[1].isdigit():
            draft_tbox.version = f"{parts[0]}.{int(parts[1]) + 1}.0"
        for cname in sorted(set(draft_tbox.classes) - set(base_tbox.classes)):
            draft_tbox.audit_trail.append(
                OntologyAuditEntry(
                    entry_id=f"aud_{uuid.uuid4().hex[:10]}",
                    tenant_id=safe_tenant,
                    action="SEED",
                    concept_kind="CLASS",
                    concept_name=cname,
                    actor=actor,
                    reason=f"OKF bundle {stats['bundle_id']}",
                    tbox_version=draft_tbox.version,
                )
            )
        for rname in sorted(set(draft_tbox.relations) - set(base_tbox.relations)):
            draft_tbox.audit_trail.append(
                OntologyAuditEntry(
                    entry_id=f"aud_{uuid.uuid4().hex[:10]}",
                    tenant_id=safe_tenant,
                    action="SEED",
                    concept_kind="RELATION",
                    concept_name=rname,
                    actor=actor,
                    reason=f"OKF bundle {stats['bundle_id']}",
                    tbox_version=draft_tbox.version,
                )
            )
        self._tboxes[safe_tenant] = draft_tbox
        await self.vector_store.save_tbox(draft_tbox)
        await self.graph_store.persist_ontology_tbox(draft_tbox)

        created_chunks = await self.ingest_raw_documents(docs) if docs else []
        if request.auto_build_graph and created_chunks:
            await self.build_or_update_knowledge_graph(
                tenant_id=safe_tenant,
                incremental=True,
                kb_ids=sorted({c.kb_id for c in created_chunks}),
            )

        return OKFBundleIngestionReport(
            tenant_id=safe_tenant,
            kb_id=request.kb_id,
            bundle_id=stats["bundle_id"],
            bundle_title=stats["bundle_title"],
            okf_version=stats["okf_version"],
            staged_as_proposal=False,
            proposal_id=None,
            domain_paths_discovered=stats["domain_paths_discovered"],
            concept_files_parsed=stats["concept_files_parsed"],
            ignored_non_okf_files=stats["ignored_non_okf_files"],
            log_entries_parsed=stats["log_entries_parsed"],
            domain_classes_induced=stats["domain_classes_induced"],
            domain_relations_induced=stats["domain_relations_induced"],
            subclass_relations_induced=stats["subclass_relations_induced"],
            entities_staged=stats["entities_staged"],
            relationships_resolved=stats["relationships_resolved"],
            cross_bundle_links_resolved=stats["cross_bundle_links_resolved"],
            cross_plane_resource_bridges=stats["cross_plane_resource_bridges"],
            unresolved_links=stats["unresolved_links"],
            documents_ingested=len(docs),
            chunks_created=len(created_chunks),
        )

    async def export_ontology_okf_bundle(
        self,
        tenant_id: str = "enterprise_default",
        caller_acl_groups: list[str] | None = None,
        *,
        kb_ids: list[str] | None = None,
        domain_prefix: str | None = None,
        include_evidence_passages: bool = False,
        include_shared: bool = False,
    ) -> OKFBundleExportResponse:
        """
        Exports the tenant's ABAC-visible ontology, entities, active edges, optional `pgvector`
        source passages + topic clusters, and governance log as an Open Knowledge Format (OKF v0.2)
        Markdown bundle (`index.md`, `domains/<domain>/<subdomain>/index.md`, `log.md`, concept `.md`).
        """
        safe_tenant, safe_acls = self._enforce_service_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        tbox = await self.load_or_get_tbox(safe_tenant)
        entities = dict(await self.graph_store.get_all_entities(safe_tenant))
        active_edges = list(await self.graph_store.get_all_edges(safe_tenant, active_only=True))
        if include_shared and safe_tenant != SHARED_TENANT_ID:
            shared_ents = await self.graph_store.get_all_entities(SHARED_TENANT_ID)
            for s_eid, s_ent in shared_ents.items():
                entities.setdefault(s_eid, s_ent)
            active_edges.extend(await self.graph_store.get_all_edges(SHARED_TENANT_ID, active_only=True))
            shared_tbox = await self.load_or_get_tbox(SHARED_TENANT_ID)
            if shared_tbox.classes or shared_tbox.relations:
                tbox = tbox.model_copy(deep=True)
                for cname, cdef in shared_tbox.classes.items():
                    tbox.classes.setdefault(cname, cdef)
                for rname, rdef in shared_tbox.relations.items():
                    tbox.relations.setdefault(rname, rdef)

        kbs = await self.vector_store.list_registered_kbs(
            tenant_id=safe_tenant, include_shared=include_shared
        )
        kb_domain_by_id = {kb.kb_id: kb.domain_tag for kb in kbs}
        norm_prefix = normalize_domain_path(domain_prefix) if domain_prefix else ""
        kb_allow = {str(k).strip() for k in kb_ids if str(k).strip()} if kb_ids else None

        evidence_chunks_by_id: dict[str, RetrievedChunkContext] | None = None
        topic_clusters: list[Any] | None = None
        if include_evidence_passages:
            def _eff_dom(ent: Any) -> str:
                if ent.domain_path and ent.domain_path not in {"general", "okf_bundle"}:
                    return ent.domain_path
                cdef = tbox.classes.get(ent.ontology_class)
                if cdef and cdef.domain_path and cdef.domain_path not in {"general", "okf_bundle"}:
                    return cdef.domain_path
                for kid in ent.source_kb_ids:
                    k_dom = normalize_domain_path(kb_domain_by_id.get(kid, ""))
                    if k_dom and k_dom not in {"general", "okf_bundle"}:
                        return k_dom
                return ""

            wanted_cids: list[str] = []
            seen_cids: set[str] = set()
            for ent in entities.values():
                if ent.governance_bucket == OntologyStatus.DEPRECATED:
                    continue
                if not _is_acl_allowed(ent.acl_groups, safe_acls):
                    continue
                if kb_allow is not None and not (set(ent.source_kb_ids) & kb_allow):
                    continue
                if norm_prefix and not domain_matches_filter(_eff_dom(ent), [norm_prefix]):
                    continue
                for cid in ent.source_chunk_ids[:4]:
                    if cid not in seen_cids:
                        seen_cids.add(cid)
                        wanted_cids.append(cid)
            if wanted_cids:
                fetched_chunks = await self.vector_store.fetch_chunks_by_ids(
                    tenant_id=safe_tenant,
                    chunk_ids=wanted_cids[:2000],
                    kb_filter=kb_ids,
                    caller_acl_groups=safe_acls,
                    include_shared=include_shared,
                )
                evidence_chunks_by_id = {c.chunk_id: c for c in fetched_chunks}
            scoped_cluster_kbs: list[str] | None = None
            if kb_allow is not None or norm_prefix:
                scoped_cluster_kbs = [
                    kb.kb_id
                    for kb in kbs
                    if (kb_allow is None or kb.kb_id in kb_allow)
                    and (not norm_prefix or domain_matches_filter(kb.domain_tag, [norm_prefix]))
                ]
            topic_clusters = await self.graph_store.list_chunk_clusters(
                safe_tenant,
                include_shared=include_shared,
                kb_ids=scoped_cluster_kbs,
            )

        files = export_okf_bundle_files(
            tenant_id=safe_tenant,
            tbox=tbox,
            entities=entities,
            active_edges=active_edges,
            caller_acl_groups=safe_acls,
            kb_ids=kb_ids,
            domain_prefix=norm_prefix or None,
            kb_domain_by_id=kb_domain_by_id,
            evidence_chunks_by_id=evidence_chunks_by_id,
            topic_clusters=topic_clusters,
        )
        domain_paths = sorted(
            p[len("domains/") : -len("/index.md")]
            for p in files
            if p.startswith("domains/") and p.endswith("/index.md")
        )
        return OKFBundleExportResponse(
            okf_version="0.2",
            tenant_id=safe_tenant,
            tbox_version=tbox.version,
            domain_prefix=norm_prefix,
            kb_ids=list(kb_ids or []),
            domain_paths=domain_paths,
            file_count=len(files),
            files=files,
        )

    async def export_ontology_okf_zip(
        self,
        tenant_id: str = "enterprise_default",
        caller_acl_groups: list[str] | None = None,
        *,
        kb_ids: list[str] | None = None,
        domain_prefix: str | None = None,
        include_evidence_passages: bool = False,
        include_shared: bool = False,
    ) -> bytes:
        bundle = await self.export_ontology_okf_bundle(
            tenant_id=tenant_id,
            caller_acl_groups=caller_acl_groups,
            kb_ids=kb_ids,
            domain_prefix=domain_prefix,
            include_evidence_passages=include_evidence_passages,
            include_shared=include_shared,
        )
        return pack_okf_bundle_zip_bytes(bundle.files)

    async def query_graph_rag(self, request: GraphRAGQueryRequest) -> GraphRAGQueryResponse:
        with _otel_span("kg_fabric.query_graph_rag"):
            req_role = "writer" if request.synthesize_with_llm else "reader"
            safe_tenant, safe_acls = self._enforce_service_principal(
                request.tenant_id, request.caller_acl_groups, required_role=req_role
            )
            p = get_current_principal()
            allow_llm_calls = (p is None) or p.is_admin or ("writer" in p.roles)
            scoped_req = request.model_copy(
                update={"tenant_id": safe_tenant, "caller_acl_groups": safe_acls}
            )
            self._metrics["queries_total"] += 1
            tbox = await self.load_or_get_tbox(safe_tenant)
            return await self.rag_engine.query(
                request=scoped_req, tbox=tbox, allow_llm_calls=allow_llm_calls
            )

    async def check_answerable(
        self, request: AnswerabilityCheckRequest
    ) -> AnswerabilityCheckResponse:
        """
        Pre-flight Ontology & Multi-KB Graph Coverage Check (`ANSWERABLE` | `PARTIAL` | `UNANSWERABLE`).
        Prevents hallucinated answers when requested concepts or entities are missing or
        outside the caller's ABAC `acl_groups` scope.
        """
        safe_tenant, safe_acls = self._enforce_service_principal(
            request.tenant_id, request.caller_acl_groups
        )
        self._metrics["answerability_checks_total"] += 1
        tbox = await self.load_or_get_tbox(safe_tenant)
        indexed_entities = await self.graph_store.search_entities_indexed(
            tenant_id=safe_tenant,
            query=request.query,
            limit=25,
            include_quarantined=False,
            caller_acl_groups=safe_acls,
        )

        q_lower = request.query.lower()
        stop_words = {
            "what", "which", "where", "when", "who", "how", "does", "are", "the",
            "and", "for", "with", "from", "that", "this", "into", "about", "across",
            "depend", "depends", "connected", "impact", "blast", "radius", "show",
            "list", "find", "tell", "give", "have", "been", "being", "their",
        }
        tokens = [
            tok for tok in re.findall(r"[a-z0-9][a-z0-9_\-\.]{2,}", q_lower)
            if tok not in stop_words
        ]

        matched_classes: list[str] = []
        for cls_name, cls_def in tbox.classes.items():
            terms = [cls_name.lower()] + [s.lower() for s in cls_def.synonyms]
            if any(t in q_lower for t in terms if len(t) >= 3):
                matched_classes.append(cls_name)

        matched_entities: list[str] = []
        covered_tokens: set[str] = set()
        for ent in indexed_entities:
            names = [ent.canonical_name.lower()] + [a.lower() for a in ent.aliases]
            if any(n in q_lower for n in names if len(n) >= 3):
                matched_entities.append(ent.canonical_name)
                for tok in tokens:
                    if any(tok in n or n in tok for n in names):
                        covered_tokens.add(tok)

        q_vec = await run_blocking(self.embedding_provider.embed_text, request.query, self.canonical_dim)
        chunk_hits = await self.vector_store.hybrid_search_chunks(
            tenant_id=safe_tenant,
            query_text=request.query,
            query_embedding=q_vec,
            top_k=5,
            caller_acl_groups=safe_acls,
        )
        for chk in chunk_hits:
            chk_l = chk.text.lower()
            for tok in tokens:
                if tok in chk_l:
                    covered_tokens.add(tok)

        for cls_name in matched_classes:
            cls_l = cls_name.lower()
            for tok in tokens:
                if tok in cls_l or cls_l in tok:
                    covered_tokens.add(tok)

        unmatched = [t for t in dict.fromkeys(tokens) if t not in covered_tokens]
        if tokens:
            coverage = round(len(covered_tokens) / len(set(tokens)), 3)
        else:
            coverage = 1.0 if (matched_entities or chunk_hits) else 0.0

        if (matched_entities or covered_tokens) and coverage >= 0.60:
            status = "ANSWERABLE"
            answerable = True
            hint = None
        elif matched_entities or matched_classes or covered_tokens:
            status = "PARTIAL"
            answerable = False
            hint = (
                f"Partial graph/KB coverage ({coverage:.0%}). Missing or restricted concepts: "
                f"{', '.join(unmatched[:5]) or 'none'}."
            )
        else:
            status = "UNANSWERABLE"
            answerable = False
            hint = (
                "No authorized KB chunks, entities, or ontology classes cover this query. "
                "Verify KB ingestion, ontology induction, or caller ACL groups."
            )

        return AnswerabilityCheckResponse(
            query=request.query,
            tenant_id=safe_tenant,
            answerable=answerable,
            status=status,
            coverage_score=coverage,
            matched_tbox_classes=sorted(set(matched_classes)),
            matched_entities=sorted(set(matched_entities)),
            unmatched_terms=unmatched[:10],
            evidence_counts={
                "matched_entities": len(set(matched_entities)),
                "matched_tbox_classes": len(set(matched_classes)),
                "accessible_chunks": len(chunk_hits),
            },
            clarification_hint=hint,
        )

    # -------------------------------------------------------------------------
    # Granular Agentic Search Primitives + HippoRAG PPR + Leiden Global Search
    # -------------------------------------------------------------------------

    async def rebuild_chunk_clusters(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
        target_cluster_size: int = 50,
        summarize_with_llm: bool = False,
        sample_size: int = 100_000,
    ) -> ChunkClusterBuildReport:
        """
        Groups similar chunks of each KB using the vectors the KB already holds, and stores each
        cluster in the graph as references: centroid, most central chunk id, member chunk ids,
        label, summary. No chunk text or chunk vectors are copied. CPU only; no LLM unless
        `summarize_with_llm` (then one call per cluster, never one per chunk).

        Two streaming passes per KB keep memory bounded: a reservoir sample to train centroids,
        then nearest-centroid assignment. Chunks with different ACLs never share a cluster.
        """
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
        t_all = time.perf_counter()
        await self.hydrate_from_registered_legacy_kbs(tenant_id=safe_tenant, kb_ids=kb_ids)
        report = ChunkClusterBuildReport(tenant_id=safe_tenant)
        kbs = [
            kb
            for kb in await self.vector_store.list_registered_kbs(tenant_id=safe_tenant)
            if not kb_ids or kb.kb_id in kb_ids
        ]
        built: dict[str, list[ChunkClusterRecord]] = {}
        chunk_to_cluster: dict[str, str] = {}
        for kb in kbs:
            t0 = time.perf_counter()
            rng = random.Random(7)
            sample: list[list[float]] = []
            seen = 0
            async for _ids, vecs, _acls in self.vector_store.iter_kb_vectors(kb):
                for vec in vecs:
                    seen += 1
                    if len(sample) < sample_size:
                        sample.append(vec)
                    elif (j := rng.randrange(seen)) < sample_size:
                        sample[j] = vec
            if not seen:
                continue
            centroids = train_centroids(normalize_rows(sample), choose_k(seen, target_cluster_size))
            del sample
            report.seconds_training += time.perf_counter() - t0

            t0 = time.perf_counter()
            members: dict[tuple[str, int], list[tuple[float, str]]] = {}
            async for ids, vecs, acls in self.vector_store.iter_kb_vectors(kb):
                idx, sim = assign_to_centroids(normalize_rows(vecs), centroids)
                for cid, i, s, acl in zip(ids, idx.tolist(), sim.tolist(), acls):
                    sig = ",".join(sorted({str(g).lower() for g in acl})) or "public"
                    members.setdefault((sig, i), []).append((s, cid))
            near = nearest_neighbors(centroids)

            def _cid(sig: str, i: int, kb_id: str = kb.kb_id) -> str:
                return f"cl::{kb_id}::{i}::{hashlib.sha1(sig.encode()).hexdigest()[:6]}"

            records: list[ChunkClusterRecord] = []
            for (sig, i), rows in members.items():
                rows.sort(reverse=True)
                rec = ChunkClusterRecord(
                    cluster_id=_cid(sig, i),
                    tenant_id=safe_tenant,
                    kb_id=kb.kb_id,
                    embedding_model_id=kb.embedding_model_id,
                    embedding_dim=int(centroids.shape[1]),
                    size=len(rows),
                    medoid_chunk_id=rows[0][1],
                    member_chunk_ids=[cid for _, cid in rows],
                    centroid=[round(float(x), 5) for x in centroids[i]],
                    acl_groups=sig.split(","),
                    neighbor_cluster_ids=[_cid(sig, j) for j in near[i] if (sig, j) in members],
                )
                records.append(rec)
                for _, cid in rows:
                    chunk_to_cluster[cid] = rec.cluster_id
            report.seconds_assigning += time.perf_counter() - t0
            built[kb.kb_id] = records
            report.per_kb[kb.kb_id] = {"chunks": seen, "clusters": len(records)}
            report.chunks_clustered += seen
            report.clusters_built += len(records)

        # Labels (and optional summaries) from the few most central chunks of each cluster.
        t0 = time.perf_counter()
        llm_gen = getattr(self.kg_extractor, "generate_text_sync", None)
        use_llm = bool(summarize_with_llm and llm_gen and getattr(self.kg_extractor, "use_live_llm", False))
        sem = asyncio.Semaphore(self.llm_concurrency)

        async def _summarize(rec: ChunkClusterRecord, texts: list[str]) -> None:
            rec.label = ", ".join(top_terms(texts, 5))
            rec.summary = f"{rec.size} similar passages about: {rec.label}"
            if use_llm and texts:
                async with sem:
                    out = await asyncio.to_thread(
                        llm_gen,
                        "In at most two sentences, say what these passages have in common. "
                        "Describe the topic; do not quote the passages.\n"
                        + "\n".join(f"- {t[:400]}" for t in texts),
                        "You label clusters of related enterprise knowledge-base passages.",
                    )
                if out:
                    report.llm_summary_calls += 1
                    rec.summary = out.strip()[:600]

        all_records = [r for recs in built.values() for r in recs]
        for start in range(0, len(all_records), 50):
            batch = all_records[start : start + 50]
            wanted = [cid for r in batch for cid in r.member_chunk_ids[:6]]
            texts_by_id = {
                c.chunk_id: c.text
                for c in await self.vector_store.fetch_chunks_by_ids(safe_tenant, wanted)
            }
            await asyncio.gather(
                *[
                    _summarize(r, [texts_by_id[c] for c in r.member_chunk_ids[:6] if texts_by_id.get(c)])
                    for r in batch
                ]
            )
        report.seconds_labeling = time.perf_counter() - t0

        # Tie clusters to the typed graph where one exists.
        if chunk_to_cluster and await self.graph_store.count_entities(safe_tenant):
            counts: dict[str, Counter[str]] = {}
            for ent in (await self.graph_store.get_all_entities(safe_tenant)).values():
                for cid in ent.source_chunk_ids:
                    if (cl := chunk_to_cluster.get(cid)) is not None:
                        counts.setdefault(cl, Counter())[ent.entity_id] += 1
            for rec in all_records:
                rec.top_entity_ids = [e for e, _ in counts.get(rec.cluster_id, Counter()).most_common(10)]

        for kb_id, records in built.items():
            await self.graph_store.replace_chunk_clusters(safe_tenant, kb_id, records)
        if safe_tenant == SHARED_TENANT_ID:
            self._cluster_cache.clear()
        else:
            self._cluster_cache.pop(safe_tenant, None)
        report.kbs_clustered = len(built)
        report.seconds_total = round(time.perf_counter() - t_all, 2)
        return report

    async def update_chunk_clusters(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
    ) -> ChunkClusterBuildReport:
        """
        Brings existing clusters in step with their KBs without retraining: chunks not yet in a
        cluster join the nearest one with the same ACLs, chunks that no longer exist leave, and
        centroids move accordingly. A KB whose clusters have changed by more than
        `cluster_retrain_drift` since training is rebuilt in full. KBs never clustered are skipped.
        """
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role="writer")
        t_all = time.perf_counter()
        await self.hydrate_from_registered_legacy_kbs(tenant_id=safe_tenant, kb_ids=kb_ids)
        report = ChunkClusterBuildReport(tenant_id=safe_tenant)
        by_kb: dict[str, list[ChunkClusterRecord]] = {}
        for rec in await self.graph_store.list_chunk_clusters(safe_tenant, kb_ids=kb_ids):
            by_kb.setdefault(rec.kb_id, []).append(rec)
        np = _np()
        for kb in await self.vector_store.list_registered_kbs(tenant_id=safe_tenant):
            recs = by_kb.get(kb.kb_id)
            if not recs or (kb_ids and kb.kb_id not in kb_ids):
                continue
            sig_of = {r.cluster_id: ",".join(sorted(g.lower() for g in r.acl_groups)) for r in recs}
            known = {m for r in recs for m in r.member_chunk_ids}
            centroids = normalize_rows([r.centroid for r in recs])
            sums = centroids * np.array([[max(r.size, 1)] for r in recs], dtype=np.float32)
            joined: dict[int, list[str]] = {}
            homeless: dict[str, list[tuple[str, list[float]]]] = {}
            seen: set[str] = set()
            async for ids, vecs, acls in self.vector_store.iter_kb_vectors(kb):
                seen.update(ids)
                fresh = [j for j, cid in enumerate(ids) if cid not in known]
                if not fresh:
                    continue
                unit = normalize_rows([vecs[j] for j in fresh])
                scores = unit @ centroids.T
                for row, j in enumerate(fresh):
                    sig = ",".join(sorted({str(g).lower() for g in acls[j]})) or "public"
                    allowed = [i for i, r in enumerate(recs) if sig_of[r.cluster_id] == sig]
                    if not allowed:  # an ACL combination this KB has not had before
                        homeless.setdefault(sig, []).append((ids[j], vecs[j]))
                        continue
                    best = allowed[int(scores[row, allowed].argmax())]
                    joined.setdefault(best, []).append(ids[j])
                    sums[best] += unit[row]
            added = sum(len(v) for v in joined.values()) + sum(len(v) for v in homeless.values())
            removed = len(known - seen)
            if not added and not removed:
                continue
            moved = normalize_rows(sums)
            kept: list[ChunkClusterRecord] = []
            for i, rec in enumerate(recs):
                members = [m for m in rec.member_chunk_ids if m in seen] + joined.get(i, [])
                if not members:
                    continue
                rec.changes_since_training += len(joined.get(i, [])) + (rec.size - (len(members) - len(joined.get(i, []))))
                rec.member_chunk_ids = members
                rec.size = len(members)
                if rec.medoid_chunk_id not in seen:
                    rec.medoid_chunk_id = members[0]
                if i in joined:
                    rec.centroid = [round(float(x), 5) for x in moved[i]]
                rec.updated_at = utc_now_iso()
                kept.append(rec)
            for sig, rows in homeless.items():
                ids_new = [cid for cid, _ in rows]
                texts = [c.text for c in await self.vector_store.fetch_chunks_by_ids(safe_tenant, ids_new[:6])]
                label = ", ".join(top_terms([t for t in texts if t], 5))
                kept.append(
                    ChunkClusterRecord(
                        cluster_id=f"cl::{kb.kb_id}::n{hashlib.sha1(ids_new[0].encode()).hexdigest()[:8]}::"
                        f"{hashlib.sha1(sig.encode()).hexdigest()[:6]}",
                        tenant_id=safe_tenant,
                        kb_id=kb.kb_id,
                        embedding_model_id=kb.embedding_model_id,
                        embedding_dim=len(rows[0][1]),
                        size=len(rows),
                        medoid_chunk_id=ids_new[0],
                        member_chunk_ids=ids_new,
                        centroid=[round(float(x), 5) for x in normalize_rows([np.mean(normalize_rows([v for _, v in rows]), axis=0)])[0]],
                        label=label,
                        summary=f"{len(rows)} similar passages about: {label}",
                        acl_groups=sig.split(","),
                        changes_since_training=len(rows),
                    )
                )
            report.chunks_added += added
            report.chunks_removed += removed
            total = sum(r.size for r in kept)
            if sum(r.changes_since_training for r in kept) > self.cluster_retrain_drift * max(total, 1):
                sub = await self.rebuild_chunk_clusters(
                    safe_tenant, kb_ids=[kb.kb_id], target_cluster_size=max(5, round(total / max(len(kept), 1)))
                )
                report.kbs_retrained.append(kb.kb_id)
                report.clusters_built += sub.clusters_built
            else:
                live_ids = {r.cluster_id for r in kept}
                for r in kept:
                    r.neighbor_cluster_ids = [n for n in r.neighbor_cluster_ids if n in live_ids]
                await self.graph_store.replace_chunk_clusters(safe_tenant, kb.kb_id, kept)
                report.clusters_built += len(kept)
            report.kbs_clustered += 1
            report.chunks_clustered += total
            report.per_kb[kb.kb_id] = {"chunks": total, "added": added, "removed": removed}
        if safe_tenant == SHARED_TENANT_ID:
            self._cluster_cache.clear()
        else:
            self._cluster_cache.pop(safe_tenant, None)
        report.seconds_total = round(time.perf_counter() - t_all, 2)
        return report

    async def submit_chunk_cluster_job(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
        target_cluster_size: int = 50,
        summarize_with_llm: bool = False,
        incremental: bool = False,
    ) -> SyncJobRecord:
        """Runs a cluster rebuild (or incremental update) as a tracked, cancellable background job."""

        async def _work() -> int:
            rep = await (
                self.update_chunk_clusters(tenant_id, kb_ids)
                if incremental
                else self.rebuild_chunk_clusters(tenant_id, kb_ids, target_cluster_size, summarize_with_llm)
            )
            return rep.chunks_clustered

        return await self.submit_async_build_job(tenant_id, incremental=incremental, work=_work)

    async def _route_existing_kbs(self, tenant_id: str, query: str, kbs: list[Any]) -> list[Any]:
        """
        Picks the existing KBs worth searching for a query, from the cluster centroids: the query is
        embedded once per embedding model, KBs are ranked by their closest cluster within each
        model, and each model gets a share of the `fanout_max_kbs` places in proportion to the
        clusters it holds (similarities from different models are not comparable). A KB without clusters is always searched,
        so a KB can never become invisible just because it has not been clustered yet.
        """
        limit = self.fanout_max_kbs
        if limit <= 0 or len(kbs) <= limit:
            return kbs
        clusters, groups = await self._load_chunk_clusters(tenant_id)
        clustered = self._cluster_cache[tenant_id][3]
        candidates = {kb.kb_id for kb in kbs if kb.kb_id in clustered}
        np = _np()
        ranked: list[list[str]] = []
        for (model_id, dim), (idxs, matrix) in groups.items():
            q = normalize_rows([await run_blocking(self.model_router.embed_query_for_model, query, model_id, dim)])[0]
            order: list[str] = []
            for j in np.argsort(-(matrix @ q)):
                kb_id = clusters[idxs[int(j)]].kb_id
                if kb_id in candidates and kb_id not in order:
                    order.append(kb_id)
                    if len(order) >= limit:
                        break
            ranked.append(order)
        # places are shared out by how much each model holds (at least one each): equal turns gave
        # a model with a tenth of the KBs half of the places
        sizes = [len(idxs) for idxs, _ in groups.values()]
        keep: set[str] = set()
        for order, size in zip(ranked, sizes):
            keep.update(order[: max(1, round(limit * size / max(1, sum(sizes))))])
        return [kb for kb in kbs if kb.kb_id in keep or kb.kb_id not in clustered]

    async def _load_chunk_clusters(self, tenant_id: str) -> tuple[list[ChunkClusterRecord], dict[Any, Any]]:
        cached = self._cluster_cache.get(tenant_id)
        if cached and (time.monotonic() - cached[0]) < 300:
            return cached[1], cached[2]
        clusters = await self.graph_store.list_chunk_clusters(tenant_id, include_shared=True)
        groups: dict[Any, Any] = {}
        by_space: dict[tuple[str, int], list[int]] = {}
        for i, c in enumerate(clusters):
            by_space.setdefault((c.embedding_model_id, c.embedding_dim), []).append(i)
        for space, idxs in by_space.items():
            groups[space] = (idxs, normalize_rows([clusters[i].centroid for i in idxs]))
        self._cluster_cache[tenant_id] = (time.monotonic(), clusters, groups, {c.kb_id for c in clusters})
        return clusters, groups

    async def search_chunk_clusters(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        kb_filter: list[str] | None = None,
        caller_acl_groups: list[str] | None = None,
        include_chunks: int = 0,
    ) -> list[dict[str, Any]]:
        """
        Finds the clusters whose centroid is closest to the query and returns their label, summary
        and chunk references; `include_chunks` also returns the text of that many of each cluster's
        most central chunks (read from the source KB, under the caller's ACLs).
        """
        safe_tenant, safe_acls = self._enforce_service_principal(tenant_id, caller_acl_groups)
        clusters, groups = await self._load_chunk_clusters(safe_tenant)
        # raw cosine is not comparable across models (bge scores run higher than MiniLM), so each
        # model's clusters are interleaved by rank, in proportion to how many clusters it has
        scored: list[tuple[float, float, int]] = []
        for (model_id, dim), (idxs, matrix) in groups.items():
            q = normalize_rows([await run_blocking(self.model_router.embed_query_for_model, query, model_id, dim)])[0]
            sims = (matrix @ q).tolist()
            order = sorted(range(len(idxs)), key=lambda j: -sims[j])
            scored.extend((rank / len(idxs), sims[j], idxs[j]) for rank, j in enumerate(order))
        scored.sort(key=lambda t: (t[0], -t[1]))
        out: list[dict[str, Any]] = []
        for _, score, i in scored:
            c = clusters[i]
            if (kb_filter and c.kb_id not in kb_filter) or not _is_acl_allowed(c.acl_groups, safe_acls):
                continue
            item = c.model_dump(exclude={"centroid", "member_chunk_ids"})
            item["score"] = round(float(score), 4)
            item["member_chunk_ids"] = c.member_chunk_ids[:20]
            if include_chunks > 0:
                item["chunks"] = [
                    {"chunk_id": ch.chunk_id, "kb_id": ch.kb_id, "doc_id": ch.doc_id, "text": ch.text}
                    for ch in await self.vector_store.fetch_chunks_by_ids(
                        safe_tenant, c.member_chunk_ids[:include_chunks], caller_acl_groups=safe_acls
                    )
                ]
            out.append(item)
            if len(out) >= top_k:
                break
        return out

    async def discover_knowledge(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        caller_acl_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        One call that answers "what does the organisation know about this?": the matching topics
        (chunk clusters), graph entities, and passages, plus the knowledge bases they live in, so
        an agent can pick its next, narrower call. Each part is searched under the caller's ACLs;
        a part that is not built yet comes back empty rather than failing the call.
        """
        safe_tenant, safe_acls = self._enforce_service_principal(tenant_id, caller_acl_groups)
        topics, entities, passages = await asyncio.gather(
            self.search_chunk_clusters(safe_tenant, query, top_k, caller_acl_groups=safe_acls),
            self.search_kg_entities(
                EntitySearchRequest(tenant_id=safe_tenant, query=query, top_k=top_k, caller_acl_groups=safe_acls)
            ),
            self.search_vector_chunks(
                ChunkSearchRequest(tenant_id=safe_tenant, query=query, top_k=top_k, caller_acl_groups=safe_acls)
            ),
            return_exceptions=True,
        )
        unavailable: dict[str, str] = {}
        parts: dict[str, list[Any]] = {}
        for name, res in (("topics", topics), ("entities", entities), ("passages", passages)):
            if isinstance(res, PermissionError):
                raise res
            if isinstance(res, BaseException):
                unavailable[name] = f"{type(res).__name__}: {res}"
                res = []
            parts[name] = res
        hits: Counter[str] = Counter()
        hits.update(t["kb_id"] for t in parts["topics"])
        hits.update(kb for e in parts["entities"] for kb in e.source_kb_ids)
        hits.update(p.kb_id for p in parts["passages"])
        regs = {
            kb.kb_id: kb
            for kb in await self.vector_store.list_registered_kbs(
                tenant_id=safe_tenant, include_shared=True
            )
        }
        return {
            "tenant_id": safe_tenant,
            "query": query,
            "topics": [
                {k: t[k] for k in ("cluster_id", "kb_id", "label", "summary", "size", "score", "medoid_chunk_id")}
                for t in parts["topics"]
            ],
            "entities": [e.model_dump(exclude={"acl_groups"}) for e in parts["entities"]],
            "passages": [
                p.model_dump(include={"chunk_id", "kb_id", "doc_id", "text", "rrf_score"}) for p in parts["passages"]
            ],
            "knowledge_bases": [
                {
                    "kb_id": kb_id,
                    "hits": n,
                    "domain_tag": regs[kb_id].domain_tag,
                    "shared_across_tenants": regs[kb_id].shared_across_tenants,
                    "source_type": regs[kb_id].source_type.value,
                    "embedding_model_id": regs[kb_id].embedding_model_id,
                }
                for kb_id, n in hits.most_common()
                if kb_id in regs
            ],
            "unavailable": unavailable,
        }

    async def search_vector_chunks(
        self, request: ChunkSearchRequest
    ) -> list[RetrievedChunkContext]:
        safe_tenant, safe_acls = self._enforce_service_principal(
            request.tenant_id, request.caller_acl_groups
        )
        q_vec = await run_blocking(self.embedding_provider.embed_text, request.query, self.canonical_dim)
        chunks = await self.vector_store.hybrid_search_chunks(
            tenant_id=safe_tenant,
            query_text=request.query,
            query_embedding=q_vec,
            top_k=request.top_k,
            kb_filter=request.kb_filter,
            domain_filter=request.domain_filter,
            caller_acl_groups=safe_acls,
        )
        return self.reranker.rerank_chunks(request.query, chunks, top_k=request.top_k)

    async def _resolve_seed_names_indexed(
        self,
        tenant_id: str,
        seed_entities: Sequence[str],
        include_quarantined: bool = True,
        caller_acl_groups: Sequence[str] | None = None,
    ) -> list[str]:
        resolved_ids: list[str] = []
        for seed in seed_entities:
            s_clean = seed.strip()
            if not s_clean:
                continue
            direct = await self.graph_store.get_entity_by_id(tenant_id, s_clean)
            if direct is not None:
                if direct.entity_id not in resolved_ids:
                    resolved_ids.append(direct.entity_id)
                continue
            found = await self.graph_store.search_entities_indexed(
                tenant_id=tenant_id,
                query=s_clean,
                limit=5,
                include_quarantined=include_quarantined,
                caller_acl_groups=caller_acl_groups,
            )
            for ent in found:
                if ent.entity_id not in resolved_ids:
                    resolved_ids.append(ent.entity_id)
        return resolved_ids

    async def search_kg_entities(
        self, request: EntitySearchRequest
    ) -> list[EntitySearchMatch]:
        safe_tenant, safe_acls = self._enforce_service_principal(
            request.tenant_id, request.caller_acl_groups
        )
        q_lower = request.query.strip().lower()
        q_vec = await run_blocking(self.embedding_provider.embed_text, request.query, self.canonical_dim)

        # Combine indexed lexical graph lookup + pgvector HNSW canonical entity similarity (no full scan!)
        candidates_by_id: dict[str, Any] = {}
        search_kw: dict[str, Any] = {}
        if request.domain_filter is not None:
            search_kw["domain_filter"] = request.domain_filter
        lexical_hits = await self.graph_store.search_entities_indexed(
            tenant_id=safe_tenant,
            query=request.query,
            ontology_class=request.ontology_class_filter,
            limit=max(request.top_k * 2, 20),
            include_quarantined=request.include_quarantined,
            caller_acl_groups=safe_acls,
            **search_kw,
        )
        for ent in lexical_hits:
            candidates_by_id[ent.entity_id] = ent

        vec_hits = await self.vector_store.search_similar_entities(
            tenant_id=safe_tenant,
            query_embedding=q_vec,
            top_k=max(request.top_k * 2, 16),
        )
        for sim_ent, _ in vec_hits:
            if sim_ent.entity_id not in candidates_by_id:
                full_ent = await self.graph_store.get_entity_by_id(safe_tenant, sim_ent.entity_id)
                ent = full_ent or sim_ent
                if not request.include_quarantined and ent.governance_bucket != OntologyStatus.APPROVED:
                    continue
                if not _is_acl_allowed(ent.acl_groups, safe_acls):
                    continue
                if (
                    request.ontology_class_filter
                    and ent.ontology_class.lower() != request.ontology_class_filter.lower()
                ):
                    continue
                if request.domain_filter and not domain_matches_filter(ent.domain_path, request.domain_filter):
                    continue
                candidates_by_id[ent.entity_id] = ent

        matches: list[EntitySearchMatch] = []
        for ent in candidates_by_id.values():
            names = [ent.canonical_name] + list(ent.aliases)
            lexical_boost = 0.0
            for n in names:
                nl = n.lower()
                if nl == q_lower:
                    lexical_boost = max(lexical_boost, 1.0)
                elif q_lower and (q_lower in nl or nl in q_lower):
                    lexical_boost = max(lexical_boost, 0.75)

            ent_vec = ent.embedding or await run_blocking(
                self.embedding_provider.embed_text, f"{ent.ontology_class} {ent.canonical_name}", self.canonical_dim
            )
            vec_sim = max(0.0, cosine_similarity(q_vec, ent_vec))
            score = round(0.65 * lexical_boost + 0.35 * vec_sim, 4) if lexical_boost > 0 else round(vec_sim, 4)

            if score >= 0.15 or lexical_boost > 0:
                matches.append(
                    EntitySearchMatch(
                        entity_id=ent.entity_id,
                        canonical_name=ent.canonical_name,
                        ontology_class=ent.ontology_class,
                        upper_category=ent.upper_category,
                        domain_path=ent.domain_path,
                        aliases=ent.aliases,
                        source_kb_ids=ent.source_kb_ids,
                        acl_groups=ent.acl_groups,
                        is_cross_kb_bridge=(len(ent.source_kb_ids) >= 2),
                        match_score=score,
                    )
                )

        matches.sort(key=lambda m: (-m.match_score, -len(m.source_kb_ids)))
        return matches[: request.top_k]

    async def traverse_entity_subgraph(
        self, request: SubgraphSearchRequest
    ) -> SubgraphSearchResponse:
        safe_tenant, safe_acls = self._enforce_service_principal(
            request.tenant_id, request.caller_acl_groups
        )
        resolved_ids = await self._resolve_seed_names_indexed(
            tenant_id=safe_tenant,
            seed_entities=request.seed_entities,
            include_quarantined=request.include_quarantined,
            caller_acl_groups=safe_acls,
        )

        facts, bridges = await self.graph_store.expand_k_hop_subgraph(
            tenant_id=safe_tenant,
            seed_entity_ids=resolved_ids,
            max_hops=request.max_hops,
            include_quarantined=request.include_quarantined,
            as_of_iso=request.as_of_iso,
            caller_acl_groups=safe_acls,
        )
        if request.predicate_filter:
            allowed_preds = {p.upper() for p in request.predicate_filter}
            facts = [f for f in facts if f.predicate.upper() in allowed_preds]

        return SubgraphSearchResponse(
            tenant_id=safe_tenant,
            resolved_seed_entity_ids=resolved_ids,
            cross_kb_bridge_entities=bridges,
            facts=facts,
        )

    async def search_ppr_subgraph(self, request: PPRSearchRequest) -> PPRSearchResponse:
        """HippoRAG 2 Personalized PageRank hub-damped retrieval over a bounded ego-subgraph (zero full-graph load)."""
        safe_tenant, safe_acls = self._enforce_service_principal(
            request.tenant_id, request.caller_acl_groups
        )
        self._metrics["ppr_searches_total"] += 1
        resolved_ids = await self._resolve_seed_names_indexed(
            tenant_id=safe_tenant,
            seed_entities=request.seed_entities,
            include_quarantined=False,
            caller_acl_groups=safe_acls,
        )
        ego_entities, ego_edges = await self.graph_store.fetch_ego_subgraph(
            tenant_id=safe_tenant,
            seed_entity_ids=resolved_ids,
            max_hops=3,
            include_quarantined=False,
            as_of_iso=request.as_of_iso,
            caller_acl_groups=safe_acls,
        )
        return self.graph_analytics.search_ppr_subgraph(
            tenant_id=safe_tenant,
            entities=ego_entities,
            edges=ego_edges,
            seed_entity_ids=resolved_ids,
            top_k_facts=request.top_k_facts,
            alpha=request.alpha,
            as_of_iso=request.as_of_iso,
            caller_acl_groups=safe_acls,
        )

    async def query_global_communities(
        self, request: GlobalCommunitySearchRequest
    ) -> GlobalCommunitySearchResponse:
        """Microsoft GraphRAG Leiden/Louvain Global Sensemaking backed by build-time persisted communities."""
        safe_tenant, safe_acls = self._enforce_service_principal(
            request.tenant_id, request.caller_acl_groups
        )
        self._metrics["global_searches_total"] += 1
        persisted = await self.vector_store.load_community_summaries(
            safe_tenant, include_shared=True
        )
        if persisted:
            return await run_blocking(lambda: self.graph_analytics.query_persisted_communities(
                tenant_id=safe_tenant,
                query=request.query,
                persisted_communities=persisted,
                top_k_communities=request.top_k_communities,
                caller_acl_groups=safe_acls,
            ))
        all_entities = await self.graph_store.get_all_entities(safe_tenant)
        all_edges = await self.graph_store.get_all_edges(safe_tenant, active_only=True)
        built_comms, eng = self.graph_analytics.detect_communities_and_summarize(
            tenant_id=safe_tenant,
            entities=all_entities,
            edges=all_edges,
            caller_acl_groups=None,
        )
        if built_comms:
            await self.vector_store.save_community_summaries(safe_tenant, built_comms)
        return await run_blocking(lambda: self.graph_analytics.query_persisted_communities(
            tenant_id=safe_tenant,
            query=request.query,
            persisted_communities=built_comms,
            top_k_communities=request.top_k_communities,
            caller_acl_groups=safe_acls,
            engine_used=eng,
        ))

    async def run_eval_suite(
        self, tenant_id: str, cases: Sequence[EvalTestCase]
    ) -> EvalSuiteReport:
        safe_tenant, _ = self._enforce_service_principal(tenant_id)
        return await GraphRAGEvaluationHarness.evaluate_suite(
            service=self, tenant_id=safe_tenant, cases=cases
        )

    async def audit_kg_quality(
        self,
        tenant_id: str = "enterprise_default",
        sample_size_faithfulness: int = 25,
        use_llm_judge: bool = False,
    ) -> KGQualityScorecardReport:
        """
        Runs the automated 4-dimension Ontology (TBox) & Knowledge Graph (ABox) Quality Scorecard
        (`0-100` grade + actionable findings across SHACL, utilization, extraction faithfulness,
        entity resolution duplicates/over-merges, orphan nodes, GCC, cross-KB linkage, modularity).
        """
        required_role = "writer" if use_llm_judge else "reader"
        safe_tenant, _ = self._enforce_service_principal(tenant_id, required_role=required_role)
        self._metrics["quality_audits_total"] += 1
        report = await KGQualityAuditor.audit_tenant(
            service=self,
            tenant_id=safe_tenant,
            sample_size_faithfulness=sample_size_faithfulness,
            use_llm_judge=use_llm_judge,
        )
        self._last_quality_scores[safe_tenant] = report.overall_score
        return report

    @staticmethod
    def _resolve_seed_names_to_ids(
        all_entities: dict[str, Any], seed_entities: Sequence[str]
    ) -> list[str]:
        resolved_ids: list[str] = []
        for seed in seed_entities:
            s_clean = seed.strip()
            if s_clean in all_entities:
                if s_clean not in resolved_ids:
                    resolved_ids.append(s_clean)
                continue
            s_lower = s_clean.lower()
            for eid, ent in all_entities.items():
                names = [ent.canonical_name.lower()] + [a.lower() for a in ent.aliases]
                if s_lower in names or any(s_lower in n for n in names):
                    if eid not in resolved_ids:
                        resolved_ids.append(eid)
        return resolved_ids

    @staticmethod
    def validate_readonly_opencypher(cypher_query: str) -> None:
        import re

        forbidden = re.compile(
            r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL)\b",
            re.I,
        )
        m = forbidden.search(cypher_query)
        if m:
            raise ValueError(
                f"Mutating OpenCypher keyword '{m.group(1)}' is forbidden on read-only search endpoint."
            )

    def get_metrics_snapshot(self, tenant_id: str | None = None) -> dict[str, Any]:
        if tenant_id is not None:
            scores = (
                {tenant_id: self._last_quality_scores[tenant_id]}
                if tenant_id in self._last_quality_scores
                else {}
            )
        else:
            scores = dict(self._last_quality_scores)
        return {
            **self._metrics,
            "sync_jobs_cached": len(self._sync_jobs),
            "dlq_records_cached": len(self._dlq_records),
            "sync_worker": self.sync_worker_status(),
            "last_quality_scores": scores,
            "pii_redaction_audit_counts": dict(self._pii_redaction_audit_counts),
        }

    def get_prometheus_metrics_text(self, tenant_id: str | None = None) -> str:
        snap = self.get_metrics_snapshot(tenant_id=tenant_id)
        lines = [
            "# HELP kg_fabric_queries_total Total GraphRAG queries processed",
            "# TYPE kg_fabric_queries_total counter",
            f"kg_fabric_queries_total {snap['queries_total']}",
            "# HELP kg_fabric_ppr_searches_total Total HippoRAG PPR subgraph searches",
            "# TYPE kg_fabric_ppr_searches_total counter",
            f"kg_fabric_ppr_searches_total {snap['ppr_searches_total']}",
            "# HELP kg_fabric_global_searches_total Total Leiden global community searches",
            "# TYPE kg_fabric_global_searches_total counter",
            f"kg_fabric_global_searches_total {snap['global_searches_total']}",
            "# HELP kg_fabric_answerability_checks_total Total pre-flight answerability checks",
            "# TYPE kg_fabric_answerability_checks_total counter",
            f"kg_fabric_answerability_checks_total {snap['answerability_checks_total']}",
            "# HELP kg_fabric_quality_audits_total Total KG quality scorecard audits run",
            "# TYPE kg_fabric_quality_audits_total counter",
            f"kg_fabric_quality_audits_total {snap['quality_audits_total']}",
            "# HELP kg_fabric_dlq_records_cached Current DLQ failed chunk count",
            "# TYPE kg_fabric_dlq_records_cached gauge",
            f"kg_fabric_dlq_records_cached {snap['dlq_records_cached']}",
            "# HELP kg_fabric_sync_worker_running Whether background incremental sync worker is active",
            "# TYPE kg_fabric_sync_worker_running gauge",
            f"kg_fabric_sync_worker_running {1 if snap['sync_worker']['running'] else 0}",
        ]
        if snap["last_quality_scores"]:
            lines.append("# HELP kg_fabric_quality_score Latest 0-100 KG & Ontology quality scorecard by tenant")
            lines.append("# TYPE kg_fabric_quality_score gauge")
            for tid, score in sorted(snap["last_quality_scores"].items()):
                safe_tid = tid.replace('"', '\\"')
                lines.append(f'kg_fabric_quality_score{{tenant_id="{safe_tid}"}} {score}')
        return "\n".join(lines) + "\n"

    async def execute_readonly_opencypher(
        self, request: ReadOnlyCypherSearchRequest
    ) -> ReadOnlyCypherSearchResponse:
        # High #2: Raw Cypher over a shared graph DB can omit `$tenant_id` or read other tenants'
        # nodes. Require global `platform_admin` when authenticated (blocks tenant-bound admins too!),
        # reject literal tenant_id overrides, and run inside Neo4j READ_ACCESS sessions.
        self._principal_enforcer.require_platform_admin(get_current_principal())
        safe_tenant, _ = self._enforce_service_principal(
            request.tenant_id, required_role="admin"
        )
        self.validate_readonly_opencypher(request.cypher_query)
        if re.search(r"tenant_id\s*[:=]\s*['\"]", request.cypher_query, re.I):
            raise ValueError(
                "Hardcoded literal tenant_id is forbidden in OpenCypher; bind $tenant_id parameter instead."
            )
        params = {**request.params, "tenant_id": safe_tenant}
        rows = await self.graph_store.execute_opencypher(
            tenant_id=safe_tenant,
            cypher_query=request.cypher_query,
            params=params,
        )
        return ReadOnlyCypherSearchResponse(
            tenant_id=safe_tenant,
            cypher_query=request.cypher_query,
            rows=rows,
            row_count=len(rows),
        )

    async def get_enterprise_telemetry(
        self, tenant_id: str = "enterprise_default"
    ) -> dict[str, Any]:
        kbs = await self.vector_store.list_registered_kbs(tenant_id=tenant_id)
        entities = await self.graph_store.get_all_entities(tenant_id)
        active_edges = await self.graph_store.get_all_edges(tenant_id, active_only=True)
        all_edges = await self.graph_store.get_all_edges(tenant_id, active_only=False)
        tbox = await self.load_or_get_tbox(tenant_id)

        domains: dict[str, int] = {}
        dims: set[int] = set()
        for kb in kbs:
            domains[kb.domain_tag] = domains.get(kb.domain_tag, 0) + 1
            dims.add(kb.embedding_dim)

        cross_kb_entities = [
            e.canonical_name for e in entities.values() if len(e.source_kb_ids) >= 2
        ]

        return {
            "tenant_id": tenant_id,
            "registered_kbs_count": len(kbs),
            "kb_domains_distribution": domains,
            "heterogeneous_embedding_dims_supported": sorted(dims),
            "tbox_version": tbox.version,
            "approved_classes_count": sum(
                1 for c in tbox.classes.values() if c.status == OntologyStatus.APPROVED
            ),
            "quarantined_classes_count": sum(
                1 for c in tbox.classes.values() if c.status == OntologyStatus.QUARANTINED_CANDIDATE
            ),
            "approved_relations_count": sum(
                1 for r in tbox.relations.values() if r.status == OntologyStatus.APPROVED
            ),
            "canonical_entities_count": len(entities),
            "cross_kb_bridge_entities_count": len(cross_kb_entities),
            "active_graph_edges_count": len(active_edges),
            "historical_superseded_edges_count": len(all_edges) - len(active_edges),
            "pii_engine_used": self.pii_redactor.engine_name,
            "pii_redaction_audit_counts": dict(self._pii_redaction_audit_counts),
            "llm_extractor_backend": self.kg_extractor.active_backend,
            "llm_circuit_breaker_state": self.kg_extractor.circuit_breaker.state,
            "reranker_engine": self.reranker.engine_name,
            "docling_multimodal_available": MultimodalDocumentIngestor.docling_available(),
            "dlq_failed_chunks_count": len(self.list_dlq_records(tenant_id)),
            "sync_jobs_tracked": len(self._sync_jobs),
        }
