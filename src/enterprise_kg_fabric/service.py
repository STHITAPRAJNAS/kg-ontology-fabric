from __future__ import annotations

import asyncio
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
)
from .adapters.warehouse_adapters import WarehouseCatalogAdapterPort
from .adaptive_router import PluggableCrossEncoderReranker
from .catalog_ingestor import (
    CatalogIngestionReport,
    CatalogIngestionRequest,
    ConnectorSyncReport,
    SqlQueryMiningReport,
    SqlQueryMiningRequest,
    WarehouseConnectorConfig,
)
from .chunk_clusters import ChunkClusterBuildReport
from .domain_packs import DomainRulePack, resolve_domain_pack
from .entity_resolution import CrossKBEntityResolver
from .graph_analytics import GraphAnalyticsEngine
from .llama_index_bridge import LlamaIndexHierarchicalNodeParser, LlamaIndexSchemaAndDynamicExtractor
from .llm_extractor import StructuredLLMExtractorAdapter
from .models import (
    AnswerabilityCheckRequest,
    AnswerabilityCheckResponse,
    ChunkSearchRequest,
    DLQFailedChunkRecord,
    EnterpriseCompiledTBox,
    EntitySearchMatch,
    EntitySearchRequest,
    EvalSuiteReport,
    EvalTestCase,
    GlobalCommunitySearchRequest,
    GlobalCommunitySearchResponse,
    GraphBuildSagaRecord,
    GraphRAGQueryRequest,
    GraphRAGQueryResponse,
    KGGraphBuildReport,
    KGQualityScorecardReport,
    OntologyAuditEntry,
    OntologyClassDef,
    OntologyCompatibilityReport,
    OntologyConceptReviewRequest,
    OntologyInductionReport,
    OntologyRelationDef,
    PPRSearchRequest,
    PPRSearchResponse,
    RawDocumentInput,
    ReadOnlyCypherSearchRequest,
    ReadOnlyCypherSearchResponse,
    RetrievedChunkContext,
    SubgraphSearchRequest,
    SubgraphSearchResponse,
    SyncJobRecord,
    VectorChunkRecord,
    VectorKBRegistration,
)
from .okf_bundles import (
    OKFBundleExportResponse,
    OKFBundleIngestionReport,
    OKFBundleIngestionRequest,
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
    OntologyTBoxDiff,
)
from .ontology_anything import OntologyAnythingClient
from .ontology_inducer import AutomatedOntologyInducer
from .pii_redaction import PIIRedactionMode, PresidioPIIRedactor
from .rag_engine import EnterpriseHybridGraphRAGEngine
from .schema_ontology_inducer import (
    SchemaOntologyInductionRequest,
    SchemaOntologyInductionResult,
)
from .services import (
    DEFAULT_ROUTE_LATENCY_BUDGETS_MS,
    GraphIngestionAndBuildService,
    GraphQueryAndRetrievalService,
    OntologyGovernanceService,
    ServiceSecurityGuard,
)
from .services.source_service import SourceService
from .services.context_service import ContextFeedback, ContextGap, ContextPack, ContextRequest, ContextService
from .vector_clustering import (
    EmbeddingProvider,
    FederatedEmbeddingModelRouter,
    HostedEmbeddingProvider,
    SemanticFeatureHashEmbeddingProvider,
    create_embedding_provider_from_env,
)


class _FacadeIngestionBridge:
    """Routes cross-service calls through the outer facade so test overrides on `svc.*` remain honored."""

    def __init__(self, facade: EnterpriseKGOntologyService) -> None:
        self._facade = facade

    async def hydrate_from_registered_legacy_kbs(
        self, tenant_id: str = "enterprise_default", kb_ids: list[str] | None = None
    ) -> Any:
        return await self._facade.hydrate_from_registered_legacy_kbs(
            tenant_id=tenant_id, kb_ids=kb_ids
        )

    async def ingest_raw_documents(
        self, documents: Sequence[RawDocumentInput], native_kb_dim: int = 768
    ) -> list[VectorChunkRecord]:
        return await self._facade.ingest_raw_documents(documents, native_kb_dim=native_kb_dim)

    async def delete_document(self, tenant_id: str, kb_id: str, doc_id: str) -> dict[str, Any]:
        return await self._facade.delete_document(tenant_id, kb_id, doc_id)

    async def build_or_update_knowledge_graph(
        self, tenant_id: str = "enterprise_default", incremental: bool = True, **kwargs: Any
    ) -> KGGraphBuildReport:
        return await self._facade.build_or_update_knowledge_graph(
            tenant_id=tenant_id, incremental=incremental, **kwargs
        )

    async def submit_async_build_job(
        self,
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        validate_shacl: bool = True,
        **params: Any,
    ) -> SyncJobRecord:
        return await self._facade.submit_async_build_job(
            tenant_id=tenant_id, incremental=incremental, validate_shacl=validate_shacl, **params
        )

    @property
    def jobs(self) -> Any:
        return self._facade.ingestion.jobs

    def list_dlq_records(self, tenant_id: str | None = None) -> list[DLQFailedChunkRecord]:
        return self._facade.list_dlq_records(tenant_id=tenant_id)

    async def list_dlq_records_async(
        self, tenant_id: str | None = None
    ) -> list[DLQFailedChunkRecord]:
        return await self._facade.list_dlq_records_async(tenant_id=tenant_id)

    def sync_worker_status(self) -> dict[str, Any]:
        return self._facade.sync_worker_status()

    def get_operational_counts(self) -> dict[str, Any]:
        return self._facade.ingestion.get_operational_counts()


class EnterpriseKGOntologyService:
    """
    Backwards-compatible composition facade wiring the three bounded-context domain services:
      1. `self.governance`: `OntologyGovernanceService` (TBox induction, governance, proposals, ODCS/OSI, OKF, compatibility)
      2. `self.ingestion`:  `GraphIngestionAndBuildService` (KB federation, catalog/warehouse ETL, durable build sagas, jobs, DLQ)
      3. `self.query`:      `GraphQueryAndRetrievalService` (Adaptive Hybrid GraphRAG, `:ChunkCluster`, warmup/readiness, latency budgets)

    Each bounded-context service can also be instantiated and scaled independently via its explicit Protocol contracts.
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
        extraction_version: str | None = None,
        warehouse_adapters: dict[str, WarehouseCatalogAdapterPort] | None = None,
    ) -> None:
        self.canonical_dim = canonical_embedding_dim
        self.domain_pack = resolve_domain_pack(domain_pack)
        self.llm_concurrency = max(1, int(llm_concurrency))
        self.security = ServiceSecurityGuard()
        self._principal_enforcer = self.security.enforcer

        self.embedding_provider = embedding_provider or SemanticFeatureHashEmbeddingProvider(
            default_dim=canonical_embedding_dim
        )
        self.model_router = model_router or FederatedEmbeddingModelRouter(self.embedding_provider)
        self.pii_redactor = pii_redactor or PresidioPIIRedactor(mode=PIIRedactionMode.REPLACE_TAG)
        # Questions and notes that are kept for the gap list come from users, not from a source. They are
        # stored without contact data too.
        self.question_redactor = PresidioPIIRedactor(
            entities=[*PresidioPIIRedactor.DEFAULT_ENTITIES, "EMAIL_ADDRESS", "PHONE_NUMBER"]
        )
        self.vector_store = vector_store or InMemoryPgVectorStoreEmulator(
            embedding_provider=self.embedding_provider,
            canonical_dim=canonical_embedding_dim,
            model_router=self.model_router,
        )
        self.graph_store = graph_store or InMemoryOpenCypherGraphEmulator()

        self.node_parser = LlamaIndexHierarchicalNodeParser(
            embedding_provider=self.embedding_provider,
            canonical_embedding_dim=canonical_embedding_dim,
        )
        self.kg_extractor = llm_extractor or StructuredLLMExtractorAdapter(
            use_live_llm=use_live_llm,
            fallback_extractor=LlamaIndexSchemaAndDynamicExtractor(),
            masker=self.pii_redactor,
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

        # Instantiate the three bounded-context domain services & bind explicit contracts
        self.governance = OntologyGovernanceService(
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            embedding_provider=self.embedding_provider,
            ontology_inducer=self.ontology_inducer,
            security=self.security,
            canonical_embedding_dim=canonical_embedding_dim,
            domain_pack=self.domain_pack,
        )
        self.query = GraphQueryAndRetrievalService(
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            embedding_provider=self.embedding_provider,
            model_router=self.model_router,
            pii_redactor=self.pii_redactor,
            question_redactor=self.question_redactor,
            kg_extractor=self.kg_extractor,
            graph_analytics=self.graph_analytics,
            reranker=self.reranker,
            rag_engine=self.rag_engine,
            security=self.security,
            governance_contract=self.governance,
            canonical_embedding_dim=canonical_embedding_dim,
            llm_concurrency=llm_concurrency,
            answer_synthesizer=answer_synthesizer,
        )
        self.ingestion = GraphIngestionAndBuildService(
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            embedding_provider=self.embedding_provider,
            node_parser=self.node_parser,
            kg_extractor=self.kg_extractor,
            entity_resolver=self.entity_resolver,
            graph_analytics=self.graph_analytics,
            security=self.security,
            governance_contract=self.governance,
            cluster_contract=self.query,
            schema_induce_fn=self.induce_ontology_from_schema,
            build_dispatch_fn=lambda *a, **kw: self.build_or_update_knowledge_graph(*a, **kw),
            canonical_embedding_dim=canonical_embedding_dim,
            use_live_llm=use_live_llm,
            llm_concurrency=llm_concurrency,
            max_concurrent_jobs_per_tenant=max_concurrent_jobs_per_tenant,
            job_heartbeat_interval_sec=job_heartbeat_interval_sec,
            job_stale_timeout_sec=job_stale_timeout_sec,
            extraction_version=extraction_version,
            warehouse_adapters=warehouse_adapters,
        )
        bridge = _FacadeIngestionBridge(self)
        self.governance.bind_ingestion_contract(bridge)
        self.query.bind_ingestion_contract(bridge)
        from .services.concept_service import ConceptService

        self.concepts = ConceptService(
            vector_store=self.vector_store,
            embedding_provider=self.embedding_provider,
            governance=self.governance,
            security=self.security,
            llm_extractor=self.kg_extractor,
            promotion_policy=self.ingestion.promotion_policy,
            llm_concurrency=self.llm_concurrency,
        )
        self.ingestion.bind_concept_service(self.concepts)
        self.ingestion.jobs.handlers["clusters"] = self.query.run_cluster_job

    @property
    def warehouse_adapters(self) -> dict[str, WarehouseCatalogAdapterPort]:
        return self.ingestion.warehouse_adapters

    def register_warehouse_adapter(
        self, platform: str, adapter: WarehouseCatalogAdapterPort
    ) -> None:
        self.ingestion.register_warehouse_adapter(platform, adapter)

    # -------------------------------------------------------------------------
    # Backwards-Compatible Tunable Properties & Internal Hooks
    # -------------------------------------------------------------------------

    @property
    def build_batch_chunks(self) -> int:
        return self.ingestion.build_batch_chunks

    @build_batch_chunks.setter
    def build_batch_chunks(self, val: int) -> None:
        self.ingestion.build_batch_chunks = int(val)

    @property
    def max_source_delete_fraction(self) -> float:
        return self.ingestion.max_source_delete_fraction

    @max_source_delete_fraction.setter
    def max_source_delete_fraction(self, val: float) -> None:
        self.ingestion.max_source_delete_fraction = float(val)

    @property
    def last_source_retractions(self) -> dict[str, dict[str, Any]]:
        return self.ingestion.last_source_retractions

    @property
    def fanout_max_kbs(self) -> int:
        return self.query.fanout_max_kbs

    @fanout_max_kbs.setter
    def fanout_max_kbs(self, val: int) -> None:
        self.query.fanout_max_kbs = int(val)

    @property
    def cluster_retrain_drift(self) -> float:
        return self.query.cluster_retrain_drift

    @cluster_retrain_drift.setter
    def cluster_retrain_drift(self, val: float) -> None:
        self.query.cluster_retrain_drift = float(val)

    @property
    def route_latency_budgets_ms(self) -> dict[str, float]:
        return self.query.route_latency_budgets_ms

    @property
    def _active_job_tasks(self) -> dict[str, asyncio.Task[Any]]:
        return self.ingestion.active_job_tasks

    def _enforce_service_principal(
        self,
        tenant_id: str,
        requested_acls: list[str] | None = None,
        required_role: str | None = None,
    ) -> tuple[str, list[str] | None]:
        return self.security.enforce_principal(tenant_id, requested_acls, required_role)

    @classmethod
    def from_env(cls) -> EnterpriseKGOntologyService:
        canonical_dim = int(os.getenv("KG_FABRIC_CANONICAL_DIM", "256"))
        embedding_provider = create_embedding_provider_from_env(default_dim=canonical_dim)
        pii_mode_raw = os.getenv("PII_REDACTION_MODE", "replace_tag").strip().lower()
        try:
            pii_mode = PIIRedactionMode(pii_mode_raw)
        except ValueError:
            pii_mode = PIIRedactionMode.REPLACE_TAG
        pii_redactor = PresidioPIIRedactor(
            mode=pii_mode,
            hmac_secret_key=os.getenv("PII_HMAC_SECRET_KEY") or None,
            entities=[e.strip().upper() for e in os.getenv("PII_ENTITIES", "").split(",") if e.strip()] or None,
        )
        auto_resolve_models = os.getenv("KG_FABRIC_AUTO_RESOLVE_MODELS", "true").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        model_router = FederatedEmbeddingModelRouter(
            embedding_provider,
            auto_resolve_known_models=auto_resolve_models,
            masker=pii_redactor,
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
        llm_model = os.getenv("KG_FABRIC_LLM_MODEL", "").strip() or None
        extraction_service = OntologyAnythingClient.from_env(use_live_llm)
        if extraction_service is not None:
            extraction_service.masker = pii_redactor
        if isinstance(embedding_provider, HostedEmbeddingProvider):
            embedding_provider.masker = pii_redactor
        llm_extractor = StructuredLLMExtractorAdapter(
            provider=llm_provider,
            model_name=llm_model,
            use_live_llm=use_live_llm,
            fallback_extractor=LlamaIndexSchemaAndDynamicExtractor(),
            extraction_service=extraction_service,
            masker=pii_redactor,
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
        await self.ingestion.stop_background_tasks()
        await self.vector_store.close()
        await self.graph_store.close()

    # -------------------------------------------------------------------------
    # 1. Ingestion & Build Service Delegation (`self.ingestion`)
    # -------------------------------------------------------------------------

    @staticmethod
    def _sync_lock_key(tenant_id: str) -> int:
        return GraphIngestionAndBuildService._sync_lock_key(tenant_id)

    async def run_scheduled_sync_cycle(
        self, tenant_ids: Sequence[str] | None = None
    ) -> dict[str, Any]:
        return await self.ingestion.run_scheduled_sync_cycle(tenant_ids=tenant_ids)

    def start_sync_worker(
        self, interval_sec: float = 300.0, tenant_ids: Sequence[str] | None = None
    ) -> None:
        self.ingestion.start_sync_worker(interval_sec=interval_sec, tenant_ids=tenant_ids)

    async def stop_sync_worker(self) -> None:
        await self.ingestion.stop_sync_worker()

    def sync_worker_status(self) -> dict[str, Any]:
        return self.ingestion.sync_worker_status()

    async def register_vector_kb(self, registration: VectorKBRegistration) -> VectorKBRegistration:
        return await self.ingestion.register_vector_kb(registration)

    async def register_vector_kbs_batch(
        self, registrations: Sequence[VectorKBRegistration]
    ) -> int:
        return await self.ingestion.register_vector_kbs_batch(registrations)

    async def unregister_kb(self, tenant_id: str, kb_id: str) -> dict[str, Any]:
        return await self.ingestion.unregister_kb(tenant_id, kb_id)

    async def delete_document(self, tenant_id: str, kb_id: str, doc_id: str) -> dict[str, Any]:
        return await self.ingestion.delete_document(tenant_id, kb_id, doc_id)

    async def retract_rows_deleted_at_source(
        self, tenant_id: str, kb: VectorKBRegistration, force: bool = False
    ) -> dict[str, Any]:
        return await self.ingestion.retract_rows_deleted_at_source(tenant_id, kb, force=force)

    async def purge_tenant(self, tenant_id: str) -> dict[str, Any]:
        return await self.ingestion.purge_tenant(tenant_id)

    async def hydrate_existing_kb_chunks(
        self, kb_id: str, chunks: Sequence[VectorChunkRecord]
    ) -> int:
        return await self.ingestion.hydrate_existing_kb_chunks(kb_id, chunks)

    async def hydrate_from_registered_legacy_kbs(
        self, tenant_id: str = "enterprise_default", kb_ids: list[str] | None = None
    ) -> Any:
        return await self.ingestion.hydrate_from_registered_legacy_kbs(
            tenant_id=tenant_id, kb_ids=kb_ids
        )

    async def repair_legacy_acls(
        self, tenant_id: str, kb_id: str | None = None, apply: bool = False
    ) -> dict[str, Any]:
        return await self.ingestion.repair_legacy_acls(
            tenant_id=tenant_id, kb_id=kb_id, apply=apply
        )

    async def import_page_metadata(
        self, tenant_id: str, kb_id: str, records: Sequence[Any]
    ) -> dict[str, Any]:
        return await self.ingestion.import_page_metadata(
            tenant_id=tenant_id, kb_id=kb_id, records=records
        )

    async def ingest_raw_documents(
        self, documents: Sequence[RawDocumentInput], native_kb_dim: int = 768
    ) -> list[VectorChunkRecord]:
        return await self.ingestion.ingest_raw_documents(documents, native_kb_dim=native_kb_dim)

    async def ingest_multimodal_files(
        self,
        file_paths: Sequence[str | Path],
        kb_id: str,
        tenant_id: str = "enterprise_default",
        domain_tag: str = "general",
        acl_groups: list[str] | None = None,
        native_kb_dim: int = 768,
    ) -> list[VectorChunkRecord]:
        return await self.ingestion.ingest_multimodal_files(
            file_paths=file_paths,
            kb_id=kb_id,
            tenant_id=tenant_id,
            domain_tag=domain_tag,
            acl_groups=acl_groups,
            native_kb_dim=native_kb_dim,
        )

    async def ingest_data_platform_catalog(
        self, request: CatalogIngestionRequest
    ) -> CatalogIngestionReport:
        return await self.ingestion.ingest_data_platform_catalog(request)

    async def ingest_sql_query_history(
        self, request: SqlQueryMiningRequest
    ) -> SqlQueryMiningReport:
        return await self.ingestion.ingest_sql_query_history(request)

    async def ingest_dbt_manifest(
        self,
        tenant_id: str,
        kb_id: str,
        manifest: dict[str, Any],
        default_acl_groups: list[str] | None = None,
        auto_build_graph: bool = True,
        induce_domain_ontology: bool = False,
    ) -> CatalogIngestionReport:
        return await self.ingestion.ingest_dbt_manifest(
            tenant_id=tenant_id,
            kb_id=kb_id,
            manifest=manifest,
            default_acl_groups=default_acl_groups,
            auto_build_graph=auto_build_graph,
            induce_domain_ontology=induce_domain_ontology,
        )

    @property
    def sources(self) -> SourceService:
        return self.ingestion.sources

    async def register_warehouse_connector(
        self, config: WarehouseConnectorConfig
    ) -> WarehouseConnectorConfig:
        return await self.ingestion.register_warehouse_connector(config)

    async def list_warehouse_connectors(
        self, tenant_id: str = "enterprise_default"
    ) -> list[WarehouseConnectorConfig]:
        return await self.ingestion.list_warehouse_connectors(tenant_id=tenant_id)

    async def delete_warehouse_connector(self, tenant_id: str, connector_id: str) -> bool:
        return await self.ingestion.delete_warehouse_connector(tenant_id, connector_id)

    async def sync_warehouse_connector(
        self, tenant_id: str, connector_id: str, auto_build_graph: bool = True
    ) -> ConnectorSyncReport:
        return await self.ingestion.sync_warehouse_connector(
            tenant_id=tenant_id,
            connector_id=connector_id,
            auto_build_graph=auto_build_graph,
        )

    async def build_or_update_knowledge_graph(
        self,
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        validate_shacl: bool = True,
        allow_dynamic_emergent: bool = True,
        refresh_communities: bool = True,
        use_hnsw_er: bool = True,
        max_inline_community_entities: int = 25_000,
        max_chunks: int = 0,
        kb_ids: list[str] | None = None,
        max_chunks_per_kb: int | None = None,
        idempotency_key: str | None = None,
        extraction_version: str | None = None,
        verifier_mode: str | None = None,
        page_selection: Any = None,
        llm_budget: Any = None,
        max_chunks_per_page: int = 12,
        scope: str = "all",
    ) -> KGGraphBuildReport:
        return await self.ingestion.build_or_update_knowledge_graph(
            tenant_id=tenant_id,
            incremental=incremental,
            validate_shacl=validate_shacl,
            allow_dynamic_emergent=allow_dynamic_emergent,
            refresh_communities=refresh_communities,
            use_hnsw_er=use_hnsw_er,
            max_inline_community_entities=max_inline_community_entities,
            max_chunks=max_chunks,
            kb_ids=kb_ids,
            max_chunks_per_kb=max_chunks_per_kb,
            idempotency_key=idempotency_key,
            extraction_version=extraction_version,
            verifier_mode=verifier_mode,
            page_selection=page_selection,
            llm_budget=llm_budget,
            max_chunks_per_page=max_chunks_per_page,
            scope=scope,
        )

    async def list_held_facts(
        self,
        tenant_id: str = "enterprise_default",
        status: str | None = None,
        kb_id: str | None = None,
        caller_acl_groups: list[str] | None = None,
        limit: int = 100,
    ) -> list[Any]:
        return await self.ingestion.list_held_facts(
            tenant_id=tenant_id,
            status=status,
            kb_id=kb_id,
            caller_acl_groups=caller_acl_groups,
            limit=limit,
        )

    async def resolve_held_fact(
        self,
        tenant_id: str,
        held_id: str,
        action: str,
        review_note: str = "",
        caller_acl_groups: list[str] | None = None,
    ) -> Any:
        return await self.ingestion.resolve_held_fact(
            tenant_id=tenant_id,
            held_id=held_id,
            action=action,
            review_note=review_note,
            caller_acl_groups=caller_acl_groups,
        )

    async def export_knowledge_graph(
        self,
        tenant_id: str = "enterprise_default",
        fmt: str = "property_graph",
        caller_acl_groups: list[str] | None = None,
        domain_prefix: str | None = None,
        include_held: bool = True,
    ) -> tuple[str | bytes, str]:
        return await self.ingestion.export_knowledge_graph(
            tenant_id=tenant_id,
            fmt=fmt,
            caller_acl_groups=caller_acl_groups,
            domain_prefix=domain_prefix,
            include_held=include_held,
        )

    async def list_build_sagas(
        self,
        tenant_id: str = "enterprise_default",
        stages: Sequence[str] | None = None,
        limit: int = 50,
    ) -> list[GraphBuildSagaRecord]:
        return await self.ingestion.list_build_sagas(
            tenant_id=tenant_id, stages=stages, limit=limit
        )

    async def reconcile_build_sagas(
        self,
        tenant_id: str = "enterprise_default",
        stale_timeout_sec: float = 60.0,
        include_recent_incomplete: bool = False,
    ) -> dict[str, Any]:
        return await self.ingestion.reconcile_build_sagas(
            tenant_id=tenant_id,
            stale_timeout_sec=stale_timeout_sec,
            include_recent_incomplete=include_recent_incomplete,
        )

    async def invalidate_watermarks(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
        domain_paths: list[str] | None = None,
        lexical_terms: list[str] | None = None,
        chunk_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return await self.ingestion.invalidate_watermarks(
            tenant_id=tenant_id,
            kb_ids=kb_ids,
            domain_paths=domain_paths,
            lexical_terms=lexical_terms,
            chunk_ids=chunk_ids,
        )

    async def refresh_tenant_communities(
        self, tenant_id: str = "enterprise_default"
    ) -> dict[str, Any]:
        return await self.ingestion.refresh_tenant_communities(tenant_id=tenant_id)

    async def sync_acl_grants(
        self,
        tenant_id: str,
        grants: Sequence[dict[str, Any]],
        refresh_communities: bool = False,
    ) -> dict[str, Any]:
        return await self.ingestion.sync_acl_grants(
            tenant_id=tenant_id, grants=grants, refresh_communities=refresh_communities
        )

    async def execute_tracked_build_job(
        self,
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        validate_shacl: bool = True,
        **params: Any,
    ) -> SyncJobRecord:
        return await self.ingestion.execute_tracked_build_job(
            tenant_id=tenant_id, incremental=incremental, validate_shacl=validate_shacl, **params
        )

    async def submit_async_build_job(
        self,
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        validate_shacl: bool = True,
        **params: Any,
    ) -> SyncJobRecord:
        """`params` are the build settings, plus `if_busy` ("refuse" or "queue") and `priority` (0 to 9)."""
        return await self.ingestion.submit_async_build_job(
            tenant_id=tenant_id, incremental=incremental, validate_shacl=validate_shacl, **params
        )

    async def list_sync_jobs_async(
        self, tenant_id: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[SyncJobRecord]:
        return await self.ingestion.list_sync_jobs_async(
            tenant_id=tenant_id, limit=limit, offset=offset
        )

    async def cancel_sync_job(self, job_id: str) -> SyncJobRecord | None:
        return await self.ingestion.cancel_sync_job(job_id)

    def get_sync_job(self, job_id: str) -> SyncJobRecord | None:
        return self.ingestion.get_sync_job(job_id)

    async def get_sync_job_async(self, job_id: str) -> SyncJobRecord | None:
        return await self.ingestion.get_sync_job_async(job_id)

    def list_dlq_records(self, tenant_id: str | None = None) -> list[DLQFailedChunkRecord]:
        return self.ingestion.list_dlq_records(tenant_id=tenant_id)

    async def list_dlq_records_async(
        self, tenant_id: str | None = None
    ) -> list[DLQFailedChunkRecord]:
        return await self.ingestion.list_dlq_records_async(tenant_id=tenant_id)

    async def list_registered_kbs_paginated(
        self,
        tenant_id: str = "enterprise_default",
        limit: int = 50,
        offset: int = 0,
        include_shared: bool = True,
    ) -> list[VectorKBRegistration]:
        return await self.ingestion.list_registered_kbs_paginated(
            tenant_id=tenant_id, limit=limit, offset=offset, include_shared=include_shared
        )

    async def list_kb_documents(
        self,
        tenant_id: str,
        kb_id: str,
        limit: int = 50,
        offset: int = 0,
        caller_acl_groups: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        return await self.ingestion.list_kb_documents(
            tenant_id=tenant_id,
            kb_id=kb_id,
            limit=limit,
            offset=offset,
            caller_acl_groups=caller_acl_groups,
        )

    # -------------------------------------------------------------------------
    # 2. Ontology Governance Service Delegation (`self.governance`)
    # -------------------------------------------------------------------------

    async def load_or_get_tbox(
        self, tenant_id: str = "enterprise_default"
    ) -> EnterpriseCompiledTBox:
        return await self.governance.load_or_get_tbox(tenant_id=tenant_id)

    def get_tbox(self, tenant_id: str = "enterprise_default") -> EnterpriseCompiledTBox:
        return self.governance.get_tbox(tenant_id=tenant_id)

    async def induce_and_align_ontology(
        self,
        tenant_id: str = "enterprise_default",
        tbox_version: str = "1.0.0",
        kb_ids: list[str] | None = None,
    ) -> tuple[EnterpriseCompiledTBox, OntologyInductionReport]:
        return await self.governance.induce_and_align_ontology(
            tenant_id=tenant_id, tbox_version=tbox_version, kb_ids=kb_ids
        )

    async def induce_ontology_from_schema(
        self, request: SchemaOntologyInductionRequest
    ) -> SchemaOntologyInductionResult:
        return await self.governance.induce_ontology_from_schema(request)

    async def seed_ontology(
        self,
        tenant_id: str,
        classes: Sequence[OntologyClassDef] = (),
        relations: Sequence[OntologyRelationDef] = (),
        reason: str = "",
    ) -> dict[str, Any]:
        return await self.governance.seed_ontology(
            tenant_id=tenant_id, classes=classes, relations=relations, reason=reason
        )

    async def promote_quarantined_ontology_concepts(
        self, tenant_id: str = "enterprise_default", min_confidence: float = 0.80
    ) -> dict[str, Any]:
        return await self.governance.promote_quarantined_ontology_concepts(
            tenant_id=tenant_id, min_confidence=min_confidence
        )

    async def visible_tbox(self, tenant_id: str, caller_acl_groups: list[str] | None = None) -> EnterpriseCompiledTBox:
        return await self.governance.visible_tbox(tenant_id, caller_acl_groups)

    def export_ontology_turtle(self, tenant_id: str = "enterprise_default") -> str:
        return self.governance.export_ontology_turtle(tenant_id=tenant_id)

    async def review_ontology_concept(
        self, req: OntologyConceptReviewRequest
    ) -> dict[str, Any]:
        return await self.governance.review_ontology_concept(req)

    async def get_ontology_audit_trail(
        self, tenant_id: str = "enterprise_default", limit: int = 100
    ) -> list[OntologyAuditEntry]:
        return await self.governance.get_ontology_audit_trail(tenant_id=tenant_id, limit=limit)

    async def compute_ontology_blast_radius(
        self, request: OntologyBlastRadiusRequest
    ) -> OntologyBlastRadiusReport:
        return await self.governance.compute_ontology_blast_radius(request)

    async def _concept_usage(
        self,
        tenant_id: str,
        tbox: EnterpriseCompiledTBox,
        concept_kind: str,
        concept_name: str,
    ) -> tuple[dict[str, Any], list[Any]]:
        return await self.governance._concept_usage(
            tenant_id, tbox, concept_kind, concept_name
        )

    async def check_proposal_compatibility(
        self, tenant_id: str, proposal_id: str
    ) -> OntologyCompatibilityReport:
        return await self.governance.check_proposal_compatibility(tenant_id, proposal_id)

    async def create_ontology_proposal(
        self, request: CreateOntologyProposalRequest
    ) -> OntologyProposalRecord:
        return await self.governance.create_ontology_proposal(request)

    async def list_ontology_proposals(
        self,
        tenant_id: str = "enterprise_default",
        status: str | None = None,
        caller_acl_groups: list[str] | None = None,
    ) -> list[OntologyProposalRecord]:
        return await self.governance.list_ontology_proposals(
            tenant_id=tenant_id, status=status, caller_acl_groups=caller_acl_groups
        )

    async def get_ontology_proposal(
        self,
        tenant_id: str,
        proposal_id: str,
        caller_acl_groups: list[str] | None = None,
    ) -> OntologyProposalRecord | None:
        return await self.governance.get_ontology_proposal(
            tenant_id, proposal_id, caller_acl_groups=caller_acl_groups
        )

    async def get_ontology_proposal_diff(
        self,
        tenant_id: str,
        proposal_id: str,
        caller_acl_groups: list[str] | None = None,
    ) -> OntologyTBoxDiff:
        return await self.governance.get_ontology_proposal_diff(
            tenant_id, proposal_id, caller_acl_groups=caller_acl_groups
        )

    async def comment_on_ontology_proposal(
        self, proposal_id: str, request: CommentOntologyProposalRequest
    ) -> dict[str, Any]:
        return await self.governance.comment_on_ontology_proposal(proposal_id, request)

    async def close_ontology_proposal(
        self, tenant_id: str, proposal_id: str, reason: str = ""
    ) -> OntologyProposalRecord:
        return await self.governance.close_ontology_proposal(
            tenant_id, proposal_id, reason=reason
        )

    async def merge_ontology_proposal(
        self, proposal_id: str, request: MergeOntologyProposalRequest
    ) -> dict[str, Any]:
        return await self.governance.merge_ontology_proposal(proposal_id, request)

    async def ingest_data_contract(
        self, request: DataContractIngestionRequest
    ) -> DataContractIngestionReport:
        return await self.governance.ingest_data_contract(request)

    async def export_ontology_osi_yaml(
        self,
        tenant_id: str = "enterprise_default",
        caller_acl_groups: list[str] | None = None,
    ) -> str:
        return await self.governance.export_ontology_osi_yaml(
            tenant_id=tenant_id, caller_acl_groups=caller_acl_groups
        )

    async def export_ossie_model(
        self, tenant_id: str = "enterprise_default", caller_acl_groups: list[str] | None = None
    ) -> dict[str, Any]:
        return await self.governance.export_ossie_model(tenant_id, caller_acl_groups)

    @staticmethod
    def list_builtin_okf_bundles() -> list[dict[str, Any]]:
        return OntologyGovernanceService.list_builtin_okf_bundles()

    async def ingest_okf_bundle(
        self, request: OKFBundleIngestionRequest
    ) -> OKFBundleIngestionReport:
        return await self.governance.ingest_okf_bundle(request)

    async def list_concepts(
        self,
        tenant_id: str = "enterprise_default",
        *,
        domain_prefix: str | None = None,
        status: str | None = None,
        include_drafts: bool = True,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[Any]:
        return await self.concepts.list_concepts(
            tenant_id=tenant_id,
            domain_prefix=domain_prefix,
            status=status,
            include_drafts=include_drafts,
            caller_acl_groups=caller_acl_groups,
            include_shared=include_shared,
        )

    async def get_concept(
        self,
        tenant_id: str,
        concept_id: str,
        *,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> Any | None:
        return await self.concepts.get_concept(
            tenant_id=tenant_id,
            concept_id=concept_id,
            caller_acl_groups=caller_acl_groups,
            include_shared=include_shared,
        )

    async def search_concepts(
        self,
        tenant_id: str,
        query: str,
        *,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        top_k: int = 5,
        include_drafts: bool = False,
        now: Any = None,
        include_shared: bool = True,
    ) -> list[Any]:
        return await self.concepts.search_concepts(
            tenant_id=tenant_id,
            query=query,
            caller_acl_groups=caller_acl_groups,
            domain_filter=domain_filter,
            top_k=top_k,
            include_drafts=include_drafts,
            now=now,
            include_shared=include_shared,
        )

    async def review_concept(
        self,
        tenant_id: str,
        concept_id: str,
        action: Any,
        note: str = "",
        edited_sections: Sequence[Any] | None = None,
    ) -> Any:
        return await self.concepts.review_concept(
            tenant_id=tenant_id,
            concept_id=concept_id,
            action=action,
            note=note,
            edited_sections=edited_sections,
        )

    async def list_concept_conflicts(
        self,
        tenant_id: str = "enterprise_default",
        *,
        status: str | None = None,
        caller_acl_groups: list[str] | None = None,
        include_shared: bool = True,
    ) -> list[Any]:
        return await self.concepts.list_conflicts(
            tenant_id=tenant_id,
            status=status,
            caller_acl_groups=caller_acl_groups,
            include_shared=include_shared,
        )

    async def resolve_concept_conflict(
        self,
        tenant_id: str,
        conflict_id: str,
        *,
        action: Any = "resolve",
        note: str = "",
    ) -> Any:
        return await self.concepts.resolve_conflict(
            tenant_id=tenant_id,
            conflict_id=conflict_id,
            action=action,
            note=note,
        )

    async def get_context(self, request: ContextRequest) -> ContextPack:
        return await ContextService(self).get_context(request)

    async def record_context_feedback(self, feedback: ContextFeedback) -> dict[str, Any]:
        return await ContextService(self).record_feedback(feedback)

    async def list_context_gaps(self, tenant_id: str, limit: int = 50) -> list[ContextGap]:
        return await ContextService(self).gaps(tenant_id, limit)

    async def propose_ontology_files(self, tenant_id: str, files: dict[str, str]) -> dict[str, Any]:
        return await self.governance.propose_ontology_files(tenant_id, files)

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
        return await self.governance.export_ontology_okf_bundle(
            tenant_id=tenant_id,
            caller_acl_groups=caller_acl_groups,
            kb_ids=kb_ids,
            domain_prefix=domain_prefix,
            include_evidence_passages=include_evidence_passages,
            include_shared=include_shared,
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
        return await self.governance.export_ontology_okf_zip(
            tenant_id=tenant_id,
            caller_acl_groups=caller_acl_groups,
            kb_ids=kb_ids,
            domain_prefix=domain_prefix,
            include_evidence_passages=include_evidence_passages,
            include_shared=include_shared,
        )

    # -------------------------------------------------------------------------
    # 3. Query & Retrieval Service Delegation (`self.query`)
    # -------------------------------------------------------------------------

    async def evaluate_query_router(
        self,
        tenant_id: str = "enterprise_default",
        cases: Sequence[dict[str, Any]] | None = None,
        min_confidence: float = 0.60,
    ) -> dict[str, Any]:
        return await self.query.evaluate_query_router(
            tenant_id=tenant_id, cases=cases, min_confidence=min_confidence
        )

    async def query_graph_rag(self, request: GraphRAGQueryRequest, *, llm: bool = True) -> GraphRAGQueryResponse:
        return await self.query.query_graph_rag(request, llm=llm)

    async def check_answerable(
        self, request: AnswerabilityCheckRequest
    ) -> AnswerabilityCheckResponse:
        return await self.query.check_answerable(request)

    async def rebuild_chunk_clusters(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
        target_cluster_size: int = 50,
        summarize_with_llm: bool = False,
        sample_size: int = 100_000,
    ) -> ChunkClusterBuildReport:
        return await self.query.rebuild_chunk_clusters(
            tenant_id=tenant_id,
            kb_ids=kb_ids,
            target_cluster_size=target_cluster_size,
            summarize_with_llm=summarize_with_llm,
            sample_size=sample_size,
        )

    async def update_chunk_clusters(
        self, tenant_id: str = "enterprise_default", kb_ids: list[str] | None = None
    ) -> ChunkClusterBuildReport:
        return await self.query.update_chunk_clusters(tenant_id=tenant_id, kb_ids=kb_ids)

    async def submit_chunk_cluster_job(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
        target_cluster_size: int = 50,
        summarize_with_llm: bool = False,
        incremental: bool = False,
    ) -> SyncJobRecord:
        return await self.query.submit_chunk_cluster_job(
            tenant_id=tenant_id,
            kb_ids=kb_ids,
            target_cluster_size=target_cluster_size,
            summarize_with_llm=summarize_with_llm,
            incremental=incremental,
        )

    async def _route_existing_kbs(self, tenant_id: str, query: str, kbs: list[Any], caller_acl_groups: list[str] | None = None) -> list[Any]:
        return await self.query._route_existing_kbs(tenant_id, query, kbs, caller_acl_groups)

    def get_route_latency_stats(self) -> dict[str, dict[str, Any]]:
        return self.query.get_route_latency_stats()

    async def warmup(
        self, tenant_ids: Sequence[str] | None = None, max_auto_tenants: int = 10
    ) -> dict[str, Any]:
        return await self.query.warmup(
            tenant_ids=tenant_ids, max_auto_tenants=max_auto_tenants
        )

    def get_readiness_status(self) -> dict[str, Any]:
        return self.query.get_readiness_status()

    async def search_chunk_clusters(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        kb_filter: list[str] | None = None,
        caller_acl_groups: list[str] | None = None,
        include_chunks: int = 0,
    ) -> list[dict[str, Any]]:
        return await self.query.search_chunk_clusters(
            tenant_id=tenant_id,
            query=query,
            top_k=top_k,
            kb_filter=kb_filter,
            caller_acl_groups=caller_acl_groups,
            include_chunks=include_chunks,
        )

    async def discover_knowledge(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        caller_acl_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        return await self.query.discover_knowledge(
            tenant_id=tenant_id,
            query=query,
            top_k=top_k,
            caller_acl_groups=caller_acl_groups,
        )

    async def search_vector_chunks(
        self, request: ChunkSearchRequest
    ) -> list[RetrievedChunkContext]:
        return await self.query.search_vector_chunks(request)

    async def search_kg_entities(
        self, request: EntitySearchRequest
    ) -> list[EntitySearchMatch]:
        return await self.query.search_kg_entities(request)

    async def get_entity_details(
        self,
        tenant_id: str,
        entity_id: str,
        caller_acl_groups: list[str] | None = None,
    ) -> dict[str, Any] | None:
        return await self.query.get_entity_details(
            tenant_id=tenant_id, entity_id=entity_id, caller_acl_groups=caller_acl_groups
        )

    async def traverse_entity_subgraph(
        self, request: SubgraphSearchRequest
    ) -> SubgraphSearchResponse:
        return await self.query.traverse_entity_subgraph(request)

    async def search_ppr_subgraph(self, request: PPRSearchRequest) -> PPRSearchResponse:
        return await self.query.search_ppr_subgraph(request)

    async def query_global_communities(
        self, request: GlobalCommunitySearchRequest
    ) -> GlobalCommunitySearchResponse:
        return await self.query.query_global_communities(request)

    async def run_eval_suite(
        self, tenant_id: str, cases: Sequence[EvalTestCase]
    ) -> EvalSuiteReport:
        return await self.query.run_eval_suite(tenant_id, cases, service_handle=self)

    async def audit_kg_quality(
        self,
        tenant_id: str = "enterprise_default",
        sample_size_faithfulness: int = 25,
        use_llm_judge: bool = False,
    ) -> KGQualityScorecardReport:
        return await self.query.audit_kg_quality(
            tenant_id=tenant_id,
            sample_size_faithfulness=sample_size_faithfulness,
            use_llm_judge=use_llm_judge,
            service_handle=self,
        )

    @staticmethod
    def _resolve_seed_names_to_ids(
        all_entities: dict[str, Any], seed_entities: Sequence[str]
    ) -> list[str]:
        return GraphQueryAndRetrievalService._resolve_seed_names_to_ids(
            all_entities, seed_entities
        )

    @staticmethod
    def validate_readonly_opencypher(cypher_query: str) -> None:
        GraphQueryAndRetrievalService.validate_readonly_opencypher(cypher_query)

    async def execute_readonly_opencypher(
        self, request: ReadOnlyCypherSearchRequest
    ) -> ReadOnlyCypherSearchResponse:
        return await self.query.execute_readonly_opencypher(request)

    def get_metrics_snapshot(self, tenant_id: str | None = None) -> dict[str, Any]:
        return self.query.get_metrics_snapshot(tenant_id=tenant_id)

    def get_prometheus_metrics_text(self, tenant_id: str | None = None) -> str:
        return self.query.get_prometheus_metrics_text(tenant_id=tenant_id)

    async def get_enterprise_telemetry(
        self, tenant_id: str = "enterprise_default"
    ) -> dict[str, Any]:
        return await self.query.get_enterprise_telemetry(tenant_id=tenant_id)


__all__ = [
    "DEFAULT_ROUTE_LATENCY_BUDGETS_MS",
    "EnterpriseKGOntologyService",
]
