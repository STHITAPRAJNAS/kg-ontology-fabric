from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..adapters.graph_stores import InMemoryOpenCypherGraphEmulator, PropertyGraphStorePort
from ..adapters.pgvector_store import (
    InMemoryPgVectorStoreEmulator,
    PgVectorStorePort,
    PostgresPgVectorStoreAdapter,
    is_job_heartbeat_stale,
    validate_legacy_table_access,
)
from ..adapters.warehouse_adapters import (
    WarehouseCatalogAdapterPort,
    build_default_warehouse_adapters,
)
from ..auth import get_current_principal
from ..catalog_ingestor import (
    CatalogIngestionReport,
    CatalogIngestionRequest,
    ConnectorSyncReport,
    DataPlatformCatalogIngestor,
    SqlQueryMiningReport,
    SqlQueryMiningRequest,
    WarehouseConnectorConfig,
    validate_connector_secret_refs,
)
from ..entity_resolution import CrossKBEntityResolver
from ..graph_analytics import GraphAnalyticsEngine
from ..graph_serializers import filter_graph_for_export, serialize_knowledge_graph
from ..llama_index_bridge import LlamaIndexHierarchicalNodeParser, LlamaIndexSchemaAndDynamicExtractor
from ..llm_extractor import StructuredLLMExtractorAdapter
from ..models import (
    SHARED_TENANT_ID,
    ChunkExtractionResult,
    DLQFailedChunkRecord,
    EnterpriseCompiledTBox,
    ExtractedEntityMention,
    ExtractedRelationTriple,
    GraphBuildSagaRecord,
    GraphBuildSagaStage,
    HeldFactRecord,
    HeldFactStatus,
    HydrationReport,
    KBSourceType,
    KBWatermarkState,
    KGGraphBuildReport,
    RawDocumentInput,
    SyncJobRecord,
    SyncJobStatus,
    VectorChunkRecord,
    VectorKBRegistration,
    utc_now_iso,
    compute_sha256,
)
from ..multimodal_ingestor import MultimodalDocumentIngestor
from ..ontology_inducer import OWLSHACLCompiler
from ..pii_redaction import PIIRedactionMode, PresidioPIIRedactor
from ..promotion_policy import PromotionPolicy
from ..schema_ontology_inducer import SchemaOntologyInductionRequest
from ..vector_clustering import EmbeddingProvider, SemanticFeatureHashEmbeddingProvider
from .contracts import (
    ClusterIndexSyncContract,
    OntologyGovernanceContract,
    ServiceSecurityGuard,
    otel_span,
)

logger = logging.getLogger(__name__)


def _is_saga_stale(updated_at_iso: str, stale_timeout_sec: float) -> bool:
    if stale_timeout_sec <= 0:
        return True
    try:
        dt = datetime.fromisoformat(updated_at_iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return (datetime.now(timezone.utc) - dt).total_seconds() >= stale_timeout_sec
    except Exception:
        return True


class BuildInProgressError(RuntimeError):
    """Another build of the same tenant did not finish in time."""


BUILD_SCOPES = ("all", "graph", "okf")

# Tenants whose build the current task is part of
_BUILDING: ContextVar[frozenset[str]] = ContextVar("kg_fabric_building", default=frozenset())


class _NoOpGovernanceFallback:
    """Minimal fallback used only when GraphIngestionAndBuildService is instantiated standalone."""

    def __init__(self, vector_store: PgVectorStorePort, graph_store: PropertyGraphStorePort) -> None:
        self._vector_store = vector_store
        self._graph_store = graph_store
        self._cache: dict[str, EnterpriseCompiledTBox] = {}

    async def load_or_get_tbox(self, tenant_id: str = "enterprise_default") -> EnterpriseCompiledTBox:
        persisted = await self._vector_store.load_tbox(tenant_id)
        if persisted is not None:
            self._cache[tenant_id] = persisted
            return persisted
        return self._cache.setdefault(tenant_id, EnterpriseCompiledTBox(tenant_id=tenant_id))

    def get_tbox(self, tenant_id: str = "enterprise_default") -> EnterpriseCompiledTBox:
        return self._cache.setdefault(tenant_id, EnterpriseCompiledTBox(tenant_id=tenant_id))

    async def save_and_publish_tbox(self, tbox: EnterpriseCompiledTBox) -> None:
        self._cache[tbox.tenant_id] = tbox
        await self._vector_store.save_tbox(tbox)
        await self._graph_store.persist_ontology_tbox(tbox)

    async def induce_and_align_ontology(
        self,
        tenant_id: str = "enterprise_default",
        tbox_version: str = "1.0.0",
        kb_ids: list[str] | None = None,
    ) -> tuple[EnterpriseCompiledTBox, Any]:
        tbox = await self.load_or_get_tbox(tenant_id)
        return tbox, None

    def assess_ontology_compatibility(self, *args: Any, **kwargs: Any) -> Any:
        return None

    def evict_tenant_cache(self, tenant_id: str) -> None:
        self._cache.pop(tenant_id, None)


class GraphIngestionAndBuildService:
    """
    Bounded-context service owning KB Federation, Legacy pgvector Reference/Copy Hydration,
    Raw/Multimodal/Catalog/SQL/dbt Ingestion, Warehouse Connectors, Durable Saga-Orchestrated
    Knowledge Graph Construction & Crash Reconciliation, Async Build Jobs, and DLQ Control Plane.
    """

    def __init__(
        self,
        vector_store: PgVectorStorePort | None = None,
        graph_store: PropertyGraphStorePort | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        pii_redactor: PresidioPIIRedactor | None = None,
        node_parser: LlamaIndexHierarchicalNodeParser | None = None,
        kg_extractor: StructuredLLMExtractorAdapter | None = None,
        entity_resolver: CrossKBEntityResolver | None = None,
        graph_analytics: GraphAnalyticsEngine | None = None,
        security: ServiceSecurityGuard | None = None,
        governance_contract: OntologyGovernanceContract | None = None,
        cluster_contract: ClusterIndexSyncContract | None = None,
        schema_induce_fn: Callable[..., Any] | None = None,
        build_dispatch_fn: Callable[..., Any] | None = None,
        canonical_embedding_dim: int = 256,
        use_live_llm: bool = False,
        llm_concurrency: int = 8,
        max_concurrent_jobs_per_tenant: int = 1,
        job_heartbeat_interval_sec: float = 2.0,
        job_stale_timeout_sec: float = 45.0,
        extraction_version: str | None = None,
        warehouse_adapters: dict[str, WarehouseCatalogAdapterPort] | None = None,
    ) -> None:
        self.canonical_dim = canonical_embedding_dim
        self.llm_concurrency = max(1, int(llm_concurrency))
        self.max_concurrent_jobs_per_tenant = max(1, int(max_concurrent_jobs_per_tenant))
        self.build_batch_chunks = max(0, int(os.getenv("KG_FABRIC_BUILD_BATCH_CHUNKS", "2000")))
        self.job_heartbeat_interval_sec = max(0.2, float(job_heartbeat_interval_sec))
        self.job_stale_timeout_sec = max(2.0, float(job_stale_timeout_sec))
        self.extraction_version = (
            extraction_version
            or os.getenv("KG_FABRIC_EXTRACTION_VERSION", "ext-v1").strip()
            or "ext-v1"
        )
        self.max_source_delete_fraction = float(
            os.getenv("KG_FABRIC_MAX_SOURCE_DELETE_FRACTION", "0.5")
        )
        self.last_source_retractions: dict[str, dict[str, Any]] = {}

        self.embedding_provider = embedding_provider or SemanticFeatureHashEmbeddingProvider(
            default_dim=canonical_embedding_dim
        )
        self.pii_redactor = pii_redactor or PresidioPIIRedactor(mode=PIIRedactionMode.REPLACE_TAG)
        self.vector_store = vector_store or InMemoryPgVectorStoreEmulator(
            embedding_provider=self.embedding_provider,
            canonical_dim=canonical_embedding_dim,
        )
        self.graph_store = graph_store or InMemoryOpenCypherGraphEmulator()
        self.node_parser = node_parser or LlamaIndexHierarchicalNodeParser(
            embedding_provider=self.embedding_provider,
            canonical_embedding_dim=canonical_embedding_dim,
            pii_redactor=self.pii_redactor,
        )
        self.kg_extractor = kg_extractor or StructuredLLMExtractorAdapter(
            use_live_llm=use_live_llm,
            fallback_extractor=LlamaIndexSchemaAndDynamicExtractor(),
        )
        self.entity_resolver = entity_resolver or CrossKBEntityResolver(
            embedding_provider=self.embedding_provider,
            canonical_embedding_dim=canonical_embedding_dim,
        )
        self.graph_analytics = graph_analytics or GraphAnalyticsEngine(
            embedding_provider=self.embedding_provider,
            canonical_dim=canonical_embedding_dim,
        )
        self.security = security or ServiceSecurityGuard()
        self.governance: OntologyGovernanceContract = governance_contract or _NoOpGovernanceFallback(
            self.vector_store, self.graph_store
        )
        self._clusters: ClusterIndexSyncContract | None = cluster_contract
        self._schema_induce_fn = schema_induce_fn
        self._build_dispatch_fn = build_dispatch_fn
        self.promotion_policy = PromotionPolicy.load()
        self._concepts_service: Any | None = None
        self.warehouse_adapters: dict[str, WarehouseCatalogAdapterPort] = {
            **build_default_warehouse_adapters(),
            **(warehouse_adapters or {}),
        }

        self._job_submit_lock = asyncio.Lock()
        self._cancelled_job_ids: set[str] = set()
        self._cumulative_sibling_collisions_prevented: dict[str, int] = {}
        self.pii_redaction_audit_counts: dict[str, int] = {}
        self._sync_jobs: dict[str, SyncJobRecord] = {}
        self.active_job_tasks: dict[str, asyncio.Task[Any]] = {}
        self._dlq_records: list[DLQFailedChunkRecord] = []
        self._sync_worker_task: asyncio.Task[Any] | None = None
        self._sync_worker_lock = asyncio.Lock()
        self._sync_worker_interval_sec: float = 300.0
        self._sync_worker_last_cycle: dict[str, Any] | None = None
        self.builds_total: int = 0

    def bind_cluster_contract(self, contract: ClusterIndexSyncContract) -> None:
        self._clusters = contract

    def bind_concept_service(self, concept_service: Any) -> None:
        self._concepts_service = concept_service

    def bind_governance_contract(
        self,
        contract: OntologyGovernanceContract,
        schema_induce_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.governance = contract
        if schema_induce_fn is not None:
            self._schema_induce_fn = schema_induce_fn

    def bind_build_dispatch(self, fn: Callable[..., Any]) -> None:
        self._build_dispatch_fn = fn

    def register_warehouse_adapter(
        self, platform: str, adapter: WarehouseCatalogAdapterPort
    ) -> None:
        """Registers or overrides a `WarehouseCatalogAdapterPort` (e.g. benchmark Databricks Unity Catalog emulator)."""
        key = platform.strip().lower()
        if not key:
            raise ValueError("Warehouse platform key must be non-empty.")
        self.warehouse_adapters[key] = adapter

    async def _invoke_build(self, *args: Any, **kwargs: Any) -> KGGraphBuildReport:
        if self._build_dispatch_fn is not None:
            return await self._build_dispatch_fn(*args, **kwargs)
        return await self.build_or_update_knowledge_graph(*args, **kwargs)

    async def stop_background_tasks(self) -> None:
        await self.stop_sync_worker()
        for task in list(self.active_job_tasks.values()):
            if not task.done():
                task.cancel()
        self.active_job_tasks.clear()

    def get_operational_counts(self) -> dict[str, Any]:
        return {
            "builds_total": self.builds_total,
            "sync_jobs_cached": len(self._sync_jobs),
            "dlq_records_cached": len(self._dlq_records),
            "pii_redaction_audit_counts": dict(self.pii_redaction_audit_counts),
        }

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
        async with self._sync_worker_lock:
            if tenant_ids is not None:
                target_tenants = list(tenant_ids)
            else:
                kbs = await self.vector_store.list_registered_kbs(tenant_id=None)
                conn_tenants = {
                    c.tenant_id for c in await self.vector_store.list_warehouse_connectors()
                }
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
                    reconciled = await self.reconcile_build_sagas(tenant_id=tid)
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
                    persisted_tbox = await self.vector_store.load_tbox(tid)
                    mem_tbox = self.governance.get_tbox(tid)
                    if persisted_tbox is None and not mem_tbox.classes and not mem_tbox.relations:
                        await self.governance.induce_and_align_ontology(tenant_id=tid)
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
                        "sagas_reconciled": reconciled["sagas_reconciled"],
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

    # -------------------------------------------------------------------------
    # KB Lifecycle, Legacy pgvector Hydration & Raw/Catalog/Connector Ingestion
    # -------------------------------------------------------------------------

    async def register_vector_kb(self, registration: VectorKBRegistration) -> VectorKBRegistration:
        if registration.shared_across_tenants or registration.tenant_id == SHARED_TENANT_ID:
            if get_current_principal() is not None:
                self.security.require_platform_admin()
        safe_tenant, _ = self.security.enforce_principal(
            registration.tenant_id, required_role="writer"
        )
        registration.tenant_id = safe_tenant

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
                self.security.require_platform_admin()
            if is_incoming_legacy:
                cm = registration.column_mapping
                req_cols = [
                    cm.id_column,
                    cm.text_column,
                    cm.embedding_column,
                    cm.metadata_column,
                ]
                if cm.doc_id_column:
                    req_cols.append(cm.doc_id_column)
                if cm.updated_at_column:
                    req_cols.append(cm.updated_at_column)
                validate_legacy_table_access(
                    schema_name=registration.schema_name,
                    table_name=registration.table_name,
                    column_names=req_cols,
                    allowed_patterns=getattr(self.vector_store, "allowed_legacy_tables", None),
                    enforce_allowlist=bool(is_pg and get_current_principal() is not None),
                )

        await self.vector_store.register_kb(registration)
        if registration.acknowledge_no_page_restrictions and registration.default_acl_groups:
            from ..models import OntologyAuditEntry

            principal = get_current_principal()
            actor = principal.subject if principal is not None else "system"
            tbox = await self.governance.load_or_get_tbox(safe_tenant)
            tbox.audit_trail.append(
                OntologyAuditEntry(
                    entry_id=f"aud::kb_ack_no_restrictions::{registration.kb_id}::{len(tbox.audit_trail) + 1}",
                    tenant_id=safe_tenant,
                    action="ACKNOWLEDGE_NO_PAGE_RESTRICTIONS",
                    concept_kind="KB",
                    concept_name=registration.kb_id,
                    actor=actor,
                    reason=(
                        f"Acknowledged space-wide default_acl_groups={registration.default_acl_groups} "
                        f"on table '{registration.table_name}' without per-page source restrictions."
                    ),
                    tbox_version=tbox.version,
                )
            )
            await self.vector_store.save_tbox(tbox)
        return registration

    async def register_vector_kbs_batch(
        self, registrations: Sequence[VectorKBRegistration]
    ) -> int:
        for reg in registrations:
            await self.register_vector_kb(reg)
        return len(registrations)

    async def unregister_kb(self, tenant_id: str, kb_id: str) -> dict[str, Any]:
        if tenant_id == SHARED_TENANT_ID and get_current_principal() is not None:
            self.security.require_platform_admin()
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="admin")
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
                await self.vector_store.delete_canonical_entity_embeddings(
                    safe_tenant, deleted_ent_ids
                )
        else:
            deleted_ent_ids, deleted_edges = [], 0
        await self.vector_store.save_community_summaries(safe_tenant, [])
        if await self.graph_store.list_chunk_clusters(safe_tenant, kb_ids=[kb_id]):
            await self.graph_store.replace_chunk_clusters(safe_tenant, kb_id, [])
        if self._clusters is not None:
            self._clusters.invalidate_cluster_cache(safe_tenant)
        if self._concepts_service is not None:
            await self._concepts_service.reconcile_concept_sources_and_acls(safe_tenant)
        return {
            "tenant_id": safe_tenant,
            "kb_id": kb_id,
            "chunks_removed": len(deleted_chunk_ids),
            "graph_entities_removed": len(deleted_ent_ids),
            "graph_edges_removed": deleted_edges,
        }

    async def delete_document(self, tenant_id: str, kb_id: str, doc_id: str) -> dict[str, Any]:
        if tenant_id == SHARED_TENANT_ID and get_current_principal() is not None:
            self.security.require_platform_admin()
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        deleted_chunk_ids = await self.vector_store.delete_document_chunks(
            safe_tenant, kb_id, doc_id
        )
        deleted_ent_ids, deleted_edges = await self._retract_chunks_from_graph(
            safe_tenant, deleted_chunk_ids
        )
        if self._concepts_service is not None:
            await self._concepts_service.reconcile_concept_sources_and_acls(safe_tenant)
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
        missing = await self.vector_store.find_deleted_source_chunk_ids(kb)
        out: dict[str, Any] = {
            "kb_id": kb.kb_id,
            "missing_at_source": len(missing),
            "retracted": 0,
            "refused": False,
        }
        if missing:
            total = await self.vector_store.count_kb_chunks(kb.kb_id, tenant_id=tenant_id)
            if not force and len(missing) > self.max_source_delete_fraction * max(total, 1):
                out["refused"] = True
                logger.warning(
                    "KB %s: %d of %d rows are missing at the source; over the %.0f%% limit, nothing retracted",
                    kb.kb_id,
                    len(missing),
                    total,
                    100 * self.max_source_delete_fraction,
                )
            else:
                gone = await self.vector_store.delete_chunks_by_ids(tenant_id, kb.kb_id, missing)
                ents, edges = await self._retract_chunks_from_graph(tenant_id, gone)
                if self._concepts_service is not None:
                    await self._concepts_service.reconcile_concept_sources_and_acls(tenant_id)
                out.update(
                    retracted=len(gone),
                    graph_entities_removed=len(ents),
                    graph_edges_removed=edges,
                )
        self.last_source_retractions[kb.kb_id] = out
        return out

    async def purge_tenant(self, tenant_id: str) -> dict[str, Any]:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="admin")
        vec_stats = await self.vector_store.purge_tenant(safe_tenant)
        graph_nodes_removed = await self.graph_store.purge_tenant(safe_tenant)
        self.governance.evict_tenant_cache(safe_tenant)
        if self._clusters is not None:
            self._clusters.evict_tenant_telemetry(safe_tenant)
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
            safe_tenant, _ = self.security.enforce_principal(
                chk.tenant_id, required_role="writer"
            )
            chk.tenant_id = safe_tenant
            res = self.pii_redactor.analyze_and_redact(chk.text)
            chk.text = res.scrubbed_text
            if "acl_groups" not in chk.metadata:
                chk.metadata["acl_groups"] = list(chk.acl_groups)
            for k, v in res.redaction_counts.items():
                self.pii_redaction_audit_counts[k] = (
                    self.pii_redaction_audit_counts.get(k, 0) + v
                )
            scrubbed_chunks.append(chk)
        return await self.vector_store.upsert_kb_chunks(kb_id, scrubbed_chunks)

    async def hydrate_from_registered_legacy_kbs(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
    ) -> HydrationReport:
        is_pg = isinstance(self.vector_store, PostgresPgVectorStoreAdapter)
        has_inmem_legacy = bool(getattr(self.vector_store, "_legacy_source_tables", None))
        if not is_pg and not has_inmem_legacy:
            return HydrationReport()
        if is_pg and not self.vector_store.allowed_legacy_tables:
            return HydrationReport()
        registered_kbs = await self.vector_store.list_registered_kbs(tenant_id=tenant_id)
        target_ids = set(kb_ids) if kb_ids else None
        hydrated_total = 0
        failed_kbs: dict[str, str] = {}
        skipped_missing_acl: dict[str, int] = {}
        reference_mode = (
            is_pg and getattr(self.vector_store, "existing_kb_storage", "copy") == "reference"
        )
        for kb in registered_kbs:
            if kb.source_type != KBSourceType.EXISTING_PGVECTOR_KB:
                continue
            if target_ids is not None and kb.kb_id not in target_ids:
                continue
            if reference_mode and await self.vector_store.convert_kb_to_reference(
                tenant_id, kb.kb_id
            ):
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
            except (PermissionError, Exception) as exc:
                failed_kbs[kb.kb_id] = f"{type(exc).__name__}: {exc}"
                logger.warning("Failed syncing legacy KB '%s': %s", kb.kb_id, exc)
                continue
            skipped_cnt = int(
                getattr(self.vector_store, "last_skipped_missing_acl", {}).get(kb.kb_id, 0)
            )
            if skipped_cnt > 0:
                skipped_missing_acl[kb.kb_id] = skipped_cnt

            if legacy_chunks and not kb.column_mapping.updated_at_column:
                missing_cids = set(await self.vector_store.find_deleted_source_chunk_ids(kb))
                if missing_cids:
                    existing_chunks = await self.vector_store.fetch_kb_chunks(
                        kb.kb_id, tenant_id=tenant_id
                    )
                    existing_ids = {c.chunk_id for c in existing_chunks}
                    missing_by_key: dict[tuple[str, str], list[VectorChunkRecord]] = {}
                    for ex_c in existing_chunks:
                        if ex_c.chunk_id in missing_cids:
                            missing_by_key.setdefault(
                                (ex_c.doc_id, ex_c.content_sha256), []
                            ).append(ex_c)
                    old_to_new: dict[str, VectorChunkRecord] = {}
                    for inc_c in legacy_chunks:
                        if inc_c.chunk_id in existing_ids:
                            continue
                        cand_list = missing_by_key.get((inc_c.doc_id, inc_c.content_sha256))
                        if not cand_list:
                            continue
                        matched_old = cand_list.pop(0)
                        rewritten = inc_c.model_copy(deep=True)
                        if not reference_mode:
                            res = self.pii_redactor.analyze_and_redact(rewritten.text)
                            rewritten.text = res.scrubbed_text
                        else:
                            rewritten.metadata = {
                                **rewritten.metadata,
                                "storage": "reference",
                                "acl_groups": list(rewritten.acl_groups),
                            }
                        old_to_new[matched_old.chunk_id] = rewritten
                    if old_to_new:
                        await self.vector_store.rekey_reindexed_chunks(
                            tenant_id, kb.kb_id, old_to_new
                        )
                        await self.graph_store.rekey_chunk_provenance(
                            tenant_id,
                            {old_id: new_c.chunk_id for old_id, new_c in old_to_new.items()},
                        )

            changed = (await self.retract_rows_deleted_at_source(tenant_id, kb))["retracted"]
            if not legacy_chunks:
                if changed and self._clusters is not None:
                    await self._clusters.update_clusters_if_built(tenant_id, kb.kb_id)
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
                for chk in delta_legacy:
                    chk.metadata = {
                        **chk.metadata,
                        "storage": "reference",
                        "acl_groups": list(chk.acl_groups),
                    }
                if delta_legacy:
                    hydrated_total += await self.vector_store.upsert_kb_chunks(
                        kb.kb_id, delta_legacy
                    )
            elif delta_legacy:
                hydrated_total += await self.hydrate_existing_kb_chunks(kb.kb_id, delta_legacy)
            # Never advance the sync cursor past a KB's refused rows silently
            if kb.column_mapping.updated_at_column and skipped_cnt == 0:
                max_ts = max(
                    (c.updated_at for c in legacy_chunks if c.updated_at),
                    default=None,
                )
                if max_ts:
                    await self.vector_store.set_legacy_sync_cursor(kb.kb_id, max_ts)
            if (changed or delta_legacy) and self._clusters is not None:
                await self._clusters.update_clusters_if_built(tenant_id, kb.kb_id)
        return HydrationReport(
            hydrated=hydrated_total,
            failed_kbs=failed_kbs,
            skipped_missing_acl=skipped_missing_acl,
        )

    async def repair_legacy_acls(
        self,
        tenant_id: str,
        kb_id: str | None = None,
        apply: bool = False,
    ) -> dict[str, Any]:
        """
        Re-reads source row metadata across existing KBs (ignoring the sync cursor), refuses rows
        lacking valid `acl_groups` (retracting chunks, watermarks, held facts, and graph provenance
        when `apply=True`), and updates changed permissions through `sync_acl_grants`.
        """
        from ..acl import resolve_row_acl

        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="admin")
        registered = await self.vector_store.list_registered_kbs(tenant_id=safe_tenant)
        target_kbs = [
            kb
            for kb in registered
            if kb.source_type == KBSourceType.EXISTING_PGVECTOR_KB
            and (kb_id is None or kb.kb_id == kb_id)
        ]

        refused_by_kb: dict[str, list[str]] = {}
        changed_grants: list[dict[str, Any]] = []
        changed_by_kb: dict[str, int] = {}
        retracted_total = 0
        graph_entities_removed = 0
        graph_edges_removed = 0

        for kb in target_kbs:
            source_metas = await self.vector_store.inspect_legacy_source_acls(kb)
            if not source_metas:
                continue
            current_acl_map = await self.vector_store.fetch_tenant_chunk_acl_map(
                safe_tenant, list(source_metas.keys())
            )
            to_retract: list[str] = []
            grouped_updates: dict[tuple[str, ...], list[str]] = {}

            page_meta_map = await self.vector_store.fetch_page_metadata_map(
                safe_tenant, kb.kb_id
            )
            existing_by_cid = {
                c.chunk_id: c
                for c in await self.vector_store.fetch_kb_chunks(kb.kb_id, tenant_id=safe_tenant)
            }
            for cid, src_meta in sorted(source_metas.items()):
                ex_chk = existing_by_cid.get(cid)
                page_id_val = ""
                if isinstance(src_meta, dict):
                    page_id_val = str(
                        src_meta.get("page_id")
                        or src_meta.get("file_id")
                        or src_meta.get("ref_doc_id")
                        or src_meta.get("document_id")
                        or src_meta.get("doc_id")
                        or ""
                    ).strip()
                if not page_id_val and ex_chk is not None:
                    page_id_val = ex_chk.doc_id
                imp_meta = page_meta_map.get(page_id_val)
                resolved = resolve_row_acl(
                    src_meta,
                    kb.default_acl_groups,
                    acl_metadata_keys=kb.acl_metadata_keys,
                    page_acl_override=imp_meta.acl_groups if imp_meta is not None else None,
                )
                if resolved is None:
                    to_retract.append(cid)
                    continue
                cur = sorted({str(g).strip().lower() for g in current_acl_map.get(cid, []) if str(g).strip()})
                if cur != resolved:
                    grouped_updates.setdefault(tuple(resolved), []).append(cid)

            if to_retract:
                refused_by_kb[kb.kb_id] = to_retract
                if apply:
                    gone = await self.vector_store.delete_chunks_by_ids(
                        safe_tenant, kb.kb_id, to_retract
                    )
                    ents, edges = await self._retract_chunks_from_graph(safe_tenant, gone)
                    retracted_total += len(gone)
                    graph_entities_removed += len(ents)
                    graph_edges_removed += edges
                    if gone and self._clusters is not None:
                        await self._clusters.update_clusters_if_built(safe_tenant, kb.kb_id)

            if grouped_updates:
                changed_by_kb[kb.kb_id] = sum(len(v) for v in grouped_updates.values())
                for acl_tuple, cids in sorted(grouped_updates.items()):
                    changed_grants.append(
                        {
                            "kb_id": kb.kb_id,
                            "acl_groups": list(acl_tuple),
                            "chunk_ids": cids,
                        }
                    )

        sync_report: dict[str, Any] = {}
        if apply and changed_grants:
            sync_report = await self.sync_acl_grants(
                tenant_id=safe_tenant, grants=changed_grants, refresh_communities=False
            )

        if apply and (refused_by_kb or changed_grants) and self._concepts_service is not None:
            await self._concepts_service.reconcile_concept_sources_and_acls(safe_tenant)

        return {
            "tenant_id": safe_tenant,
            "applied": apply,
            "kbs_inspected": [kb.kb_id for kb in target_kbs],
            "refused_chunks_by_kb": refused_by_kb,
            "refused_total": sum(len(v) for v in refused_by_kb.values()),
            "changed_chunks_by_kb": changed_by_kb,
            "changed_total": sum(changed_by_kb.values()),
            "retracted_chunks": retracted_total,
            "graph_entities_removed": graph_entities_removed,
            "graph_edges_removed": graph_edges_removed,
            "chunks_acl_updated": int(sync_report.get("chunks_updated", 0)),
        }

    async def import_page_metadata(
        self,
        tenant_id: str,
        kb_id: str,
        records: Sequence[Any],
    ) -> dict[str, Any]:
        """
        Stores out-of-band Confluence/SharePoint page metadata & permissions in RLS-protected
        `kg_page_metadata` and updates any already-synced chunks for those pages in place without
        re-embedding.
        """
        from ..adapters.pgvector_store import _overlay_imported_page_metadata
        from ..models import ImportedPageMetadataRecord

        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        normalized_records: list[ImportedPageMetadataRecord] = []
        for item in records:
            rec = (
                item.model_copy(deep=True)
                if isinstance(item, ImportedPageMetadataRecord)
                else ImportedPageMetadataRecord.model_validate(item)
            )
            rec.tenant_id = safe_tenant
            rec.kb_id = kb_id
            normalized_records.append(rec)

        saved = await self.vector_store.upsert_page_metadata(normalized_records)
        by_page = {r.page_id: r for r in normalized_records}

        existing_chunks = await self.vector_store.fetch_kb_chunks(kb_id, tenant_id=safe_tenant)
        chunks_to_upsert: list[VectorChunkRecord] = []
        acl_grants: list[dict[str, Any]] = []
        for chk in existing_chunks:
            pid = str(
                chk.metadata.get("page_id")
                or chk.metadata.get("file_id")
                or chk.metadata.get("ref_doc_id")
                or chk.doc_id
            ).strip()
            imp = by_page.get(pid)
            if imp is None:
                continue
            updated_chk = chk.model_copy(deep=True)
            updated_chk.metadata = _overlay_imported_page_metadata(updated_chk.metadata, imp)
            if imp.updated_at:
                updated_chk.updated_at = imp.updated_at
            if imp.acl_groups is not None and sorted(updated_chk.acl_groups) != list(imp.acl_groups):
                updated_chk.acl_groups = list(imp.acl_groups)
                acl_grants.append(
                    {
                        "kb_id": kb_id,
                        "acl_groups": list(imp.acl_groups),
                        "chunk_ids": [updated_chk.chunk_id],
                    }
                )
            chunks_to_upsert.append(updated_chk)

        if chunks_to_upsert:
            await self.vector_store.upsert_kb_chunks(kb_id, chunks_to_upsert)
        if acl_grants:
            await self.sync_acl_grants(
                tenant_id=safe_tenant, grants=acl_grants, refresh_communities=False
            )
        elif chunks_to_upsert and self._concepts_service is not None:
            await self._concepts_service.reconcile_concept_sources_and_acls(safe_tenant)

        return {
            "tenant_id": safe_tenant,
            "kb_id": kb_id,
            "imported": saved,
            "synced_chunks_updated": len(chunks_to_upsert),
            "acl_grants_updated": len(acl_grants),
        }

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
                    self.security.require_platform_admin()
            safe_tenant, _ = self.security.enforce_principal(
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
            table_triples = MultimodalDocumentIngestor.extract_triples_from_markdown_tables(
                doc.content
            )
            if table_triples:
                doc.metadata = {
                    **doc.metadata,
                    "structured_triples": list(doc.metadata.get("structured_triples", []))
                    + table_triples,
                }
            docs_by_kb.setdefault(doc.kb_id, []).append(doc)

        for kb_id, kb_docs in docs_by_kb.items():
            parsed = self.node_parser.parse_documents_batch(
                kb_docs,
                native_kb_dim=native_kb_dim,
                audit_counts=self.pii_redaction_audit_counts,
            )
            for chk in parsed:
                chk.metadata["acl_groups"] = list(chk.acl_groups)
                # Facts that came with the document count as content: an OKF file can change a
                # relation, or a catalog a key, without changing a word of its text.
                given = [chk.metadata.get(k) for k in ("structured_entities", "structured_triples")]
                if any(given):
                    chk.content_sha256 = compute_sha256(
                        f"{chk.text}\x1f{json.dumps(given, sort_keys=True, default=str)}"
                    )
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
        with otel_span("kg_fabric.ingest_data_platform_catalog"):
            safe_tenant, _ = self.security.enforce_principal(
                request.tenant_id, required_role="writer"
            )
            scoped_req = request.model_copy(update={"tenant_id": safe_tenant})

            tbox = (await self.governance.load_or_get_tbox(safe_tenant)).model_copy(deep=True)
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
                await self.governance.save_and_publish_tbox(tbox)

            docs, counts = DataPlatformCatalogIngestor.compile_catalog_to_raw_documents(scoped_req)
            created_chunks = await self.ingest_raw_documents(
                docs, native_kb_dim=scoped_req.native_kb_dim
            )

            graph_entities_total = 0
            graph_edges_total = 0
            if scoped_req.auto_build_graph and created_chunks:
                build_rep = await self._invoke_build(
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
        with otel_span("kg_fabric.ingest_sql_query_history"):
            safe_tenant, _ = self.security.enforce_principal(
                request.tenant_id, required_role="writer"
            )
            scoped_req = request.model_copy(update={"tenant_id": safe_tenant})

            tbox = (await self.governance.load_or_get_tbox(safe_tenant)).model_copy(deep=True)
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
                await self.governance.save_and_publish_tbox(tbox)

            docs, stats = DataPlatformCatalogIngestor.mine_sql_query_history(scoped_req)
            created_chunks = await self.ingest_raw_documents(docs) if docs else []
            graph_entities_total = 0
            graph_edges_total = 0
            if scoped_req.auto_build_graph and created_chunks:
                build_rep = await self._invoke_build(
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
        if induce_domain_ontology and tables and self._schema_induce_fn is not None:
            sem_models = DataPlatformCatalogIngestor.extract_dbt_semantic_models(manifest)
            onto_res = await self._schema_induce_fn(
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
                dbt_build = await self._invoke_build(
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

    async def register_warehouse_connector(
        self,
        config: WarehouseConnectorConfig,
    ) -> WarehouseConnectorConfig:
        safe_tenant, _ = self.security.enforce_principal(config.tenant_id, required_role="writer")
        if get_current_principal() is not None:
            self.security.require_platform_admin()
        scoped = config.model_copy(update={"tenant_id": safe_tenant})
        validate_connector_secret_refs(scoped)
        if scoped.platform == "sqlite" and scoped.sqlite_path:
            if ".." in Path(scoped.sqlite_path).parts:
                raise ValueError("Path traversal ('..') is forbidden in sqlite_path.")
        await self.vector_store.save_warehouse_connector(scoped)
        return scoped

    async def list_warehouse_connectors(
        self, tenant_id: str = "enterprise_default"
    ) -> list[WarehouseConnectorConfig]:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="reader")
        conns = await self.vector_store.list_warehouse_connectors(safe_tenant)
        p = get_current_principal()
        if p is not None and not p.is_platform_admin:
            hidden = (
                "host_or_dsn_env",
                "token_or_password_env",
                "client_id_env",
                "client_secret_env",
                "sqlite_path",
            )
            return [
                c.model_copy(update={f: "redacted" for f in hidden if getattr(c, f)})
                for c in conns
            ]
        return conns

    async def delete_warehouse_connector(
        self, tenant_id: str, connector_id: str
    ) -> bool:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        if get_current_principal() is not None:
            self.security.require_platform_admin()
        return await self.vector_store.delete_warehouse_connector(safe_tenant, connector_id)

    async def sync_warehouse_connector(
        self,
        tenant_id: str,
        connector_id: str,
        auto_build_graph: bool = True,
    ) -> ConnectorSyncReport:
        with otel_span("kg_fabric.sync_warehouse_connector"):
            safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
            conn = next(
                (
                    c
                    for c in await self.vector_store.list_warehouse_connectors(safe_tenant)
                    if c.connector_id == connector_id
                ),
                None,
            )
            if conn is None:
                raise KeyError(
                    f"Warehouse connector '{connector_id}' not found for tenant '{safe_tenant}'."
                )

            adapter = self.warehouse_adapters.get(conn.platform.lower())
            if adapter is not None:
                live_tables = await adapter.crawl_tables(conn)
            else:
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
            if conn.induce_domain_ontology and live_tables and self._schema_induce_fn is not None:
                onto_rep = await self._schema_induce_fn(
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
                    await self._invoke_build(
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

    # -------------------------------------------------------------------------
    # Saga-Orchestrated Knowledge Graph Build, Idempotency & Reconciliation
    # -------------------------------------------------------------------------

    async def _fetch_hnsw_er_candidates(
        self,
        tenant_id: str,
        extractions: Sequence[ChunkExtractionResult],
        top_k_per_mention: int = 6,
    ) -> dict[str, Any]:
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

    @staticmethod
    def _prioritize_page_chunks(
        page_chunks: Sequence[VectorChunkRecord],
        max_chunks_per_page: int,
    ) -> list[VectorChunkRecord]:
        """
        Within a selected page, prioritizes chunks with Markdown/HTML tables, section headings,
        and named technical/business entities up to `max_chunks_per_page`, returning them in
        original page order.
        """
        if max_chunks_per_page <= 0 or len(page_chunks) <= max_chunks_per_page:
            return list(page_chunks)

        scored_indices: list[tuple[float, int]] = []
        for idx, chk in enumerate(page_chunks):
            txt = chk.text or ""
            priority = 0.0
            if re.search(r"^\s*\|.+\|\s*$", txt, flags=re.M) or "<table" in txt.lower():
                priority += 3.0
            if re.search(r"^\s*#{1,4}\s+\S+", txt, flags=re.M) or bool(chk.section_path.strip()):
                priority += 2.0
            entity_hits = len(
                re.findall(
                    r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|[a-zA-Z0-9]+-[a-zA-Z0-9-]+|[A-Z]{2,}(?:-\d+)?)\b",
                    txt,
                )
            )
            priority += min(3.0, entity_hits * 0.5)
            scored_indices.append((priority, idx))

        scored_indices.sort(key=lambda pair: (-pair[0], pair[1]))
        chosen_set = {idx for _, idx in scored_indices[:max_chunks_per_page]}
        return [chk for idx, chk in enumerate(page_chunks) if idx in chosen_set]

    @staticmethod
    def _compute_batch_idempotency_key(
        tenant_id: str,
        schema_epoch: str,
        extraction_version: str,
        incremental: bool,
        chunks: Sequence[VectorChunkRecord],
        verifier_mode: str = "exact",
        selected_page_signatures: Sequence[str] = (),
    ) -> str:
        payload = "|".join(
            [
                tenant_id,
                schema_epoch,
                extraction_version,
                verifier_mode,
                "inc" if incremental else "full",
                *sorted(selected_page_signatures),
                *(
                    f"{c.kb_id}:{c.chunk_id}:{c.content_sha256}"
                    for c in sorted(chunks, key=lambda x: (x.kb_id, x.chunk_id))
                ),
            ]
        )
        return f"auto_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:24]}"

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
        """
        Builds one tenant's graph and concepts. Builds of the same tenant run one after another, in
        all processes: two at once would each add the same facts. A build that waits longer than
        `KG_FABRIC_BUILD_LOCK_WAIT_SEC` (default 600) raises `BuildInProgressError`.

        `scope` keeps the two products apart: "graph" makes the ontology and the facts, "okf" writes
        the cited concepts, and "all" does both. "okf" never changes the ontology or the graph.
        """
        args = {k: v for k, v in locals().items() if k != "self"}
        if scope not in BUILD_SCOPES:
            raise ValueError(f"scope must be one of {', '.join(BUILD_SCOPES)}")
        # The caller's own tenant can differ from the argument, and the lock is for the real one
        tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        held = _BUILDING.get()
        if tenant in held:  # a step of this build starts another build
            return await self._build_graph(**args)
        key = int.from_bytes(hashlib.sha256(f"build:{tenant}".encode()).digest()[:7], "big")
        deadline = time.monotonic() + float(os.getenv("KG_FABRIC_BUILD_LOCK_WAIT_SEC", "600"))
        while not await self.vector_store.try_acquire_advisory_lock(key):
            if time.monotonic() >= deadline:
                raise BuildInProgressError(f"Another build of tenant '{tenant}' is still running.")
            await asyncio.sleep(0.25)
        token = _BUILDING.set(held | {tenant})
        try:
            return await self._build_graph(**args)
        finally:
            _BUILDING.reset(token)
            await self.vector_store.release_advisory_lock(key)

    async def _build_graph(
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
        with otel_span("kg_fabric.build_or_update_knowledge_graph"):
            if tenant_id == SHARED_TENANT_ID and get_current_principal() is not None:
                self.security.require_platform_admin()
            safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
            eff_ext_ver = (extraction_version or self.extraction_version).strip() or "ext-v1"
            eff_verifier = (
                verifier_mode
                or getattr(self.kg_extractor, "default_verifier_mode", None)
                or os.getenv("KG_FABRIC_VERIFIER_MODE", "exact")
            ).strip().lower() or "exact"

            # Fast path for caller-supplied idempotency key if already completed
            if idempotency_key and idempotency_key.strip():
                existing_saga = await self.vector_store.get_build_saga_by_idempotency_key(
                    safe_tenant, idempotency_key.strip()
                )
                if (
                    existing_saga is not None
                    and existing_saga.stage
                    in (GraphBuildSagaStage.COMPLETED, GraphBuildSagaStage.RECONCILED_FORWARD)
                    and existing_saga.report is not None
                ):
                    return existing_saga.report.model_copy(
                        update={
                            "saga_id": existing_saga.saga_id,
                            "idempotency_hit": True,
                        }
                    )

            self.builds_total += 1
            hyd_rep = await self.hydrate_from_registered_legacy_kbs(
                tenant_id=safe_tenant, kb_ids=kb_ids
            )
            tbox = await self.governance.load_or_get_tbox(safe_tenant)
            registered_kbs = await self.vector_store.list_registered_kbs(tenant_id=safe_tenant)
            target_kb_filter = set(kb_ids) if kb_ids else None
            live_llm_active = bool(getattr(self.kg_extractor, "use_live_llm", False))
            eff_page_selection = (
                page_selection
                if page_selection in ("scored", "all")
                else ("scored" if live_llm_active else "all")
            )
            if scope == "okf":
                eff_page_selection = "scored"  # concepts are only written from picked pages
            if eff_page_selection != "scored":
                if not tbox.classes and not tbox.relations:
                    tbox, _ = await self.governance.induce_and_align_ontology(
                        tenant_id=safe_tenant, kb_ids=kb_ids
                    )
                elif tbox.covered_kb_ids:
                    covered_set = set(tbox.covered_kb_ids)
                    uncovered_candidates = [
                        kb.kb_id
                        for kb in registered_kbs
                        if (target_kb_filter is None or kb.kb_id in target_kb_filter)
                        and kb.kb_id not in covered_set
                    ]
                    uncovered_with_chunks: list[str] = []
                    for kid in uncovered_candidates:
                        if await self.vector_store.count_kb_chunks(kid, tenant_id=safe_tenant) > 0:
                            uncovered_with_chunks.append(kid)
                    if uncovered_with_chunks:
                        tbox, _ = await self.governance.induce_and_align_ontology(
                            tenant_id=safe_tenant,
                            tbox_version=tbox.version or "1.0.0",
                            kb_ids=uncovered_with_chunks,
                        )
            schema_epoch = tbox.extraction_schema_epoch or "1.0.0"

            from ..llm_budget import LLMBudget
            from ..llm_extractor import ExtractionBudgetExhaustedError

            if isinstance(llm_budget, LLMBudget):
                active_budget = llm_budget
            elif isinstance(llm_budget, int):
                active_budget = LLMBudget(max_calls=max(0, llm_budget))
            elif os.getenv("KG_FABRIC_LLM_BUDGET_MAX_CALLS", "").strip():
                active_budget = LLMBudget.from_env()
                llm_budget = active_budget
            else:
                active_budget = LLMBudget(max_calls=10**9)

            total_chunks_inspected = 0
            delta_chunks_to_extract: list[VectorChunkRecord] = []
            modified_chunk_ids: list[str] = []
            stale_unselected_chunk_ids: list[tuple[str, str]] = []
            pages_total = 0
            pages_selected = 0
            pages_deferred = 0
            selected_page_sigs: list[str] = []

            if eff_page_selection == "scored":
                from ..page_assembler import PageRecord, assemble_pages, page_text
                from ..call_watch import MAX_FAILED_TRIES, NO_ANSWER
                from ..page_kind_resolver import ResolvedKind
                from ..page_scorer import PageKind, score_pages
                from ..query_demand import demanded_pages, miss_retention_days
                from ..page_selection import SelectionStatus, select_pages

                regs_by_id = {
                    kb.kb_id: kb
                    for kb in registered_kbs
                    if target_kb_filter is None or kb.kb_id in target_kb_filter
                }
                prose_chunks_by_id: dict[str, VectorChunkRecord] = {}
                zero_model_kb_doc_ids: dict[str, set[str]] = {}
                watermarks_by_kb: dict[str, dict[str, KBWatermarkState]] = {}

                for kb in regs_by_id.values():
                    kb_all = await self.vector_store.fetch_kb_chunks(
                        kb.kb_id,
                        only_unindexed_or_changed=False,
                        tenant_id=safe_tenant,
                        resolve_reference_text=True,
                    )
                    total_chunks_inspected += len(kb_all)
                    watermarks_by_kb[kb.kb_id] = await self.vector_store.fetch_watermarks_for_kb(
                        kb.kb_id
                    )
                    for chk in kb_all:
                        if chk.metadata.get("zero_model_parsed") is True:
                            zero_model_kb_doc_ids.setdefault(kb.kb_id, set()).add(chk.doc_id)
                        else:
                            prose_chunks_by_id[chk.chunk_id] = chk

                pages, _ = assemble_pages(prose_chunks_by_id.values(), regs_by_id)
                pages_by_key: dict[tuple[str, str], PageRecord] = {
                    (p.kb_id, p.page_id): p for p in pages
                }
                texts = {
                    f"{p.kb_id}::{p.page_id}": page_text(p, prose_chunks_by_id) for p in pages
                }
                await self.vector_store.prune_query_misses(
                    safe_tenant, max_age_days=miss_retention_days()
                )
                demand_pages = await demanded_pages(self.vector_store, safe_tenant, pages)
                scores = score_pages(
                    pages,
                    texts,
                    demand_pages=demand_pages,
                    embedding_provider=self.embedding_provider,
                )
                # Bound max_pages by 50% extraction share when an explicit integer/budget ceiling was provided
                explicit_max_pages: int | None = None
                if isinstance(llm_budget, (int, LLMBudget)):
                    ext_quota = active_budget.snapshot()["allocated_by_stage"].get("EXTRACTION", 0)
                    if ext_quota < 10**8:
                        explicit_max_pages = max(1, ext_quota)
                selections = select_pages(
                    scores,
                    pages=pages_by_key,
                    max_pages=explicit_max_pages,
                )

                # Tiny-corpus quickstart guard: if a 1..3 page tenant had 0 selected pages solely
                # because every page was < 40 words (not archived/template/meeting-notes/duplicate),
                # select them rather than silently doing nothing.
                if (
                    selections
                    and len(selections) <= 3
                    and not any(
                        s.status in (SelectionStatus.SELECTED, SelectionStatus.EXPLORATION)
                        for s in selections
                    )
                ):
                    for s in selections:
                        if s.kind == PageKind.SKIP and any(
                            "under 40 words" in r for r in s.reasons
                        ) and not s.score_json.get("duplicate_of"):
                            s.status = SelectionStatus.SELECTED
                            s.reasons.append("selected (small-corpus quickstart)")

                prior_selections = await self.vector_store.list_page_selections(
                    safe_tenant, caller_acl_groups=None
                )
                prior_selected_sigs: dict[tuple[str, str], tuple[str, str]] = {
                    (ps.kb_id, ps.page_id): (ps.page_version, ps.content_sha256)
                    for ps in prior_selections
                    if (
                        ps.status.value if hasattr(ps.status, "value") else str(ps.status)
                    ).upper()
                    in {"SELECTED", "EXPLORATION"}
                }

                # Apply permission changes & deleted sources to concepts BEFORE any LLM call!
                if self._concepts_service is not None:
                    await self._concepts_service.reconcile_concept_sources_and_acls(
                        safe_tenant, current_pages=pages_by_key
                    )

                # Answers about unclear pages stay valid until the page text changes
                known_kinds: dict[tuple[str, str], ResolvedKind] = {}
                prior_by_key = {(ps.kb_id, ps.page_id): ps for ps in prior_selections}
                for sel in selections:
                    before = prior_by_key.get((sel.kb_id, sel.page_id))
                    saved = before.score_json.get("resolved") if before is not None else None
                    if saved and before is not None and before.content_sha256 == sel.content_sha256:
                        sel.score_json["resolved"] = saved
                        known_kinds[(sel.kb_id, sel.page_id)] = ResolvedKind.model_validate(saved)
                # Concept work counts as open until it is done, so a crash or a failed call here
                # cannot make a page look finished. The number counts failed tries.
                open_tries: dict[tuple[str, str], int] = {}
                for sel in selections:
                    if sel.status not in (SelectionStatus.SELECTED, SelectionStatus.EXPLORATION):
                        continue
                    key = (sel.kb_id, sel.page_id)
                    before = prior_by_key.get(key)
                    if prior_selected_sigs.get(key) != (sel.page_version, sel.content_sha256):
                        open_tries[key] = 0
                    elif before is not None and "concept_open" in before.score_json:
                        open_tries[key] = int(before.score_json["concept_open"])
                    if key in open_tries:
                        sel.score_json["concept_open"] = open_tries[key]
                if selections:
                    await self.vector_store.save_page_selections(selections)

                pages_total = len(selections)
                selected_keys: set[tuple[str, str]] = set()
                for sel in selections:
                    if sel.status in (SelectionStatus.SELECTED, SelectionStatus.EXPLORATION):
                        pages_selected += 1
                        selected_keys.add((sel.kb_id, sel.page_id))
                        selected_page_sigs.append(
                            f"{sel.kb_id}:{sel.page_id}:{sel.content_sha256}"
                        )
                    elif sel.status == SelectionStatus.DEFERRED:
                        pages_deferred += 1

                # Induce ontology per cluster for any KB with selected pages not yet in `tbox.covered_kb_ids`
                uncovered_selected_kbs = sorted(
                    {kid for kid, _ in selected_keys if kid not in set(tbox.covered_kb_ids)}
                )
                induce_pages_fn = getattr(self.governance, "induce_ontology_from_pages", None)
                if scope == "okf":
                    pass  # the ontology stays as it is
                elif uncovered_selected_kbs and callable(induce_pages_fn):
                    uncovered_pages = [
                        pages_by_key[(kid, pid)]
                        for kid, pid in sorted(selected_keys)
                        if kid in set(uncovered_selected_kbs)
                    ]
                    tbox, _ = await induce_pages_fn(
                        safe_tenant,
                        uncovered_pages,
                        texts,
                        active_budget,
                        tbox_version=tbox.version or "1.0.0",
                    )
                    schema_epoch = tbox.extraction_schema_epoch or "1.0.0"
                    for r_kid in regs_by_id:
                        watermarks_by_kb[r_kid] = await self.vector_store.fetch_watermarks_for_kb(
                            r_kid
                        )
                elif not tbox.classes and not tbox.relations:
                    tbox, _ = await self.governance.induce_and_align_ontology(
                        tenant_id=safe_tenant, kb_ids=kb_ids
                    )
                    schema_epoch = tbox.extraction_schema_epoch or "1.0.0"

                # Synthesize cited OKF concepts & conflicts from selected pages within `active_budget`
                # Concepts waiting for a rewrite need their pages even if those are no longer selected
                concept_page_keys = set(selected_keys)
                if self._concepts_service is not None:
                    concept_page_keys |= await self._concepts_service.pages_awaiting_rewrite(
                        safe_tenant
                    )
                selected_page_records = [
                    pages_by_key[(kid, pid)]
                    for kid, pid in sorted(concept_page_keys)
                    if (kid, pid) in pages_by_key
                ]
                if selected_page_records and self._concepts_service is not None and scope != "graph":
                    concept_result = await self._concepts_service.build_concepts_from_pages(
                        safe_tenant,
                        selected_page_records,
                        scores,
                        texts,
                        active_budget,
                        prior_page_signatures=prior_selected_sigs,
                        all_tenant_pages=pages_by_key,
                        known_kinds=known_kinds,
                        unfinished_pages=[k for k, n in open_tries.items() if n < MAX_FAILED_TRIES],
                    )
                    newly_resolved = concept_result.get("resolved_kinds") or {}
                    still_open = concept_result.get("open_pages") or {}
                    updated_sels = []
                    for sel in selections:
                        key = (sel.kb_id, sel.page_id)
                        state = dict(sel.score_json)
                        if key in newly_resolved:
                            state["resolved"] = newly_resolved[key].model_dump(mode="json")
                        tries = open_tries.get(key, 0)
                        if key in still_open:
                            state["concept_open"] = tries + (still_open[key] == NO_ANSWER)
                        elif tries < MAX_FAILED_TRIES:
                            state.pop("concept_open", None)
                        if state != sel.score_json:
                            sel.score_json = state
                            updated_sels.append(sel)
                    if still_open:
                        logger.warning(
                            "Concept work is unfinished for %d pages of tenant %s. The next build continues it.",
                            len(still_open),
                            safe_tenant,
                        )
                    if updated_sels:
                        await self.vector_store.save_page_selections(updated_sels)

                # 1. Always process zero-model (code, CSV, SQL, warehouse, OKF) chunks with 0 LLM calls
                for kid, zm_docs in sorted(zero_model_kb_doc_ids.items() if scope != "okf" else ()):
                    zm_chunks = await self.vector_store.fetch_kb_chunks(
                        kid,
                        only_unindexed_or_changed=incremental,
                        target_tbox_version=schema_epoch if incremental else None,
                        tenant_id=safe_tenant,
                        resolve_reference_text=True,
                        target_extraction_version=eff_ext_ver if incremental else None,
                        doc_ids=sorted(zm_docs),
                    )
                    for chk in zm_chunks:
                        if chk.metadata.get("zero_model_parsed") is True:
                            delta_chunks_to_extract.append(chk)
                            modified_chunk_ids.append(chk.chunk_id)

                # 2. Selected prose pages: prioritize headings, tables & named-entity chunks up to `max_chunks_per_page`.
                #    Unselected pages keep existing facts unless their content hash changed since last watermark!
                for (kid, pid), prec in sorted(pages_by_key.items() if scope != "okf" else ()):
                    wm_map = watermarks_by_kb.get(kid, {})
                    ordered_p_chunks = [
                        prose_chunks_by_id[cid]
                        for cid in prec.chunk_ids
                        if cid in prose_chunks_by_id
                    ]
                    if (kid, pid) in selected_keys:
                        prioritized = self._prioritize_page_chunks(
                            ordered_p_chunks, max_chunks_per_page
                        )
                        for chk in prioritized:
                            wm = wm_map.get(chk.chunk_id)
                            needs_extract = (
                                not incremental
                                or wm is None
                                or wm.content_sha256 != chk.content_sha256
                                or wm.tbox_version != schema_epoch
                                or wm.extraction_version != eff_ext_ver
                            )
                            if needs_extract:
                                delta_chunks_to_extract.append(chk)
                                modified_chunk_ids.append(chk.chunk_id)
                    else:
                        for chk in ordered_p_chunks:
                            wm = wm_map.get(chk.chunk_id)
                            if wm is not None and wm.content_sha256 != chk.content_sha256:
                                stale_unselected_chunk_ids.append((kid, chk.chunk_id))

                if max_chunks and max_chunks > 0:
                    delta_chunks_to_extract = delta_chunks_to_extract[:max_chunks]
            else:
                for kb in registered_kbs:
                    if target_kb_filter is not None and kb.kb_id not in target_kb_filter:
                        continue
                    if incremental:
                        total_chunks_inspected += await self.vector_store.count_kb_chunks(
                            kb.kb_id, tenant_id=safe_tenant
                        )
                        budget = (
                            None
                            if not max_chunks
                            else max_chunks - len(delta_chunks_to_extract)
                        )
                        if budget is not None and budget <= 0:
                            continue
                        per_kb_limit = budget
                        if max_chunks_per_kb is not None and max_chunks_per_kb > 0:
                            per_kb_limit = (
                                min(budget, max_chunks_per_kb)
                                if budget is not None
                                else max_chunks_per_kb
                            )
                        delta = await self.vector_store.fetch_kb_chunks(
                            kb.kb_id,
                            only_unindexed_or_changed=True,
                            target_tbox_version=schema_epoch,
                            tenant_id=safe_tenant,
                            resolve_reference_text=True,
                            limit=per_kb_limit,
                            target_extraction_version=eff_ext_ver,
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
                            limit=(
                                max_chunks_per_kb
                                if (max_chunks_per_kb and max_chunks_per_kb > 0)
                                else None
                            ),
                        )
                        total_chunks_inspected += len(all_kb_chunks)
                        delta_chunks_to_extract.extend(all_kb_chunks)
                        for chk in all_kb_chunks:
                            modified_chunk_ids.append(chk.chunk_id)

            if stale_unselected_chunk_ids:
                stale_cids = [cid for _, cid in stale_unselected_chunk_ids]
                await self.vector_store.delete_held_facts_for_chunks(
                    safe_tenant, stale_cids, only_held=True
                )
                await self._retract_chunks_from_graph(safe_tenant, stale_cids)
                await self.vector_store.delete_watermarks_for_chunks(stale_unselected_chunk_ids)

            skipped_chunks = max(0, total_chunks_inspected - len(delta_chunks_to_extract))

            eff_idem_key = (
                idempotency_key.strip()
                if (idempotency_key and idempotency_key.strip())
                else self._compute_batch_idempotency_key(
                    safe_tenant,
                    schema_epoch,
                    eff_ext_ver,
                    incremental,
                    delta_chunks_to_extract,
                    eff_verifier,
                    selected_page_sigs,
                )
            )

            saga: GraphBuildSagaRecord | None = None
            if delta_chunks_to_extract:
                saga = GraphBuildSagaRecord(
                    saga_id=f"saga_{uuid.uuid4().hex[:12]}",
                    tenant_id=safe_tenant,
                    idempotency_key=eff_idem_key,
                    stage=GraphBuildSagaStage.PLANNED,
                    tbox_version=tbox.version,
                    extraction_schema_epoch=schema_epoch,
                    extraction_version=eff_ext_ver,
                    affected_chunks=[
                        {
                            "kb_id": c.kb_id,
                            "chunk_id": c.chunk_id,
                            "content_sha256": c.content_sha256,
                        }
                        for c in delta_chunks_to_extract
                    ],
                )
                await self.vector_store.save_build_saga(saga)

            extractions: list[ChunkExtractionResult] = []
            succeeded_chunks: list[VectorChunkRecord] = []
            held_records_batch: list[HeldFactRecord] = []
            graph_rejected: dict[str, int] = {}
            verified_facts_accepted = 0
            raw_entity_mentions = 0
            try:
                import inspect

                batch_params = inspect.signature(self.kg_extractor.extract_batch_async).parameters
                batch_kwargs: dict[str, Any] = {
                    "chunks": delta_chunks_to_extract,
                    "tbox": tbox,
                    "max_concurrency": self.llm_concurrency,
                    "allow_dynamic_emergent": allow_dynamic_emergent,
                }
                has_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in batch_params.values()
                )
                if "verifier_mode" in batch_params or has_varkw:
                    batch_kwargs["verifier_mode"] = eff_verifier
                if "budget" in batch_params or has_varkw:
                    batch_kwargs["budget"] = active_budget
                batch_results = await self.kg_extractor.extract_batch_async(**batch_kwargs)
                for chk, outcome in batch_results:
                    if isinstance(outcome, ExtractionBudgetExhaustedError):
                        # Running out of budget leaves chunks unwatermarked & deferred, not failed in DLQ
                        continue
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
                        is_ref_storage = chk.metadata.get("storage") == "reference"
                        is_deterministic = chk.metadata.get("zero_model_parsed") is True
                        if not is_deterministic:
                            filtered_triples = []
                            for triple in outcome.triples:
                                g_dec = self.promotion_policy.decide_graph(
                                    triple, tbox, domain=chk.domain_tag
                                )
                                if g_dec.allow:
                                    filtered_triples.append(triple)
                                elif "generic_endpoint" in g_dec.reasons:
                                    graph_rejected["generic_endpoint"] = (
                                        graph_rejected.get("generic_endpoint", 0) + 1
                                    )
                                elif "unapproved_predicate" in g_dec.reasons:
                                    held_id = (
                                        "held_"
                                        + hashlib.sha256(
                                            f"{safe_tenant}|{chk.chunk_id}|{triple.subject_name}|"
                                            f"{triple.predicate}|{triple.object_name}|UNAPPROVED_PREDICATE".encode(
                                                "utf-8"
                                            )
                                        ).hexdigest()[:16]
                                    )
                                    outcome.held_triples.append(
                                        HeldFactRecord(
                                            held_id=held_id,
                                            tenant_id=safe_tenant,
                                            kb_id=chk.kb_id,
                                            doc_id=chk.doc_id,
                                            chunk_id=chk.chunk_id,
                                            subject_name=triple.subject_name,
                                            subject_class=triple.subject_class,
                                            predicate=tbox.resolve_predicate(triple.predicate),
                                            object_name=triple.object_name,
                                            object_class=triple.object_class,
                                            evidence_quote="" if is_ref_storage else triple.evidence_snippet,
                                            confidence=triple.confidence,
                                            verifier_mode=eff_verifier,
                                            hold_reason="UNAPPROVED_PREDICATE",
                                            match_similarity=1.0,
                                            source_locator=triple.source_locator,
                                            acl_groups=list(chk.acl_groups),
                                        )
                                    )
                                else:
                                    for r_key in g_dec.reasons:
                                        graph_rejected[r_key] = graph_rejected.get(r_key, 0) + 1
                            outcome.triples = filtered_triples
                            _, g_rule_cfg = (
                                None,
                                self.promotion_policy._effective_rules(chk.domain_tag)[0],
                            )
                            outcome.entities = [
                                em
                                for em in outcome.entities
                                if not self.promotion_policy._is_generic_endpoint(
                                    em.surface_name, g_rule_cfg
                                )
                            ]
                        if is_ref_storage:
                            for triple in outcome.triples:
                                triple.evidence_snippet = ""
                            for h_rec in outcome.held_triples:
                                h_rec.evidence_quote = ""
                        if chk.domain_tag and chk.domain_tag not in {"general", "okf_bundle"}:
                            for ent_m in outcome.entities:
                                ent_m.attributes.setdefault("domain_path", chk.domain_tag)
                        for h_rec in outcome.held_triples:
                            h_rec.tenant_id = safe_tenant
                        held_records_batch.extend(outcome.held_triples)
                        verified_facts_accepted += len(outcome.triples)
                        raw_entity_mentions += len(outcome.entities) + (2 * len(outcome.triples))
                        extractions.append(outcome)
                        succeeded_chunks.append(chk)

                succeeded_retract_ids = [
                    chk.chunk_id
                    for chk in succeeded_chunks
                    if chk.chunk_id in set(modified_chunk_ids)
                ]
                if saga is not None:
                    saga.succeeded_chunks = [
                        {
                            "kb_id": c.kb_id,
                            "chunk_id": c.chunk_id,
                            "content_sha256": c.content_sha256,
                        }
                        for c in succeeded_chunks
                    ]
                    saga.retracted_chunk_ids = list(succeeded_retract_ids)
                    saga.updated_at = utc_now_iso()
                    await self.vector_store.save_build_saga(saga)

                # Stage 1: Retract superseded chunk provenance in OpenCypher graph & refresh held quarantine
                if succeeded_retract_ids:
                    await self.vector_store.delete_held_facts_for_chunks(
                        safe_tenant, succeeded_retract_ids, only_held=True
                    )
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
                if saga is not None:
                    saga.stage = GraphBuildSagaStage.PROVENANCE_RETRACTED
                    saga.updated_at = utc_now_iso()
                    await self.vector_store.save_build_saga(saga)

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
                    edges_for_shacl = (
                        resolved_edges[:2000] if len(resolved_edges) > 2000 else resolved_edges
                    )
                    if len(resolved_edges) > 2000:
                        needed_eids = {e.source_entity_id for e in edges_for_shacl} | {
                            e.target_entity_id for e in edges_for_shacl
                        }
                        ents_for_shacl = [
                            ent
                            for eid, ent in canonical_entities.items()
                            if eid in needed_eids
                        ]
                    else:
                        ents_for_shacl = list(canonical_entities.values())
                    shacl_ok, _ = OWLSHACLCompiler.validate_abox_with_shacl(
                        tbox=tbox,
                        entities=ents_for_shacl,
                        edges=edges_for_shacl,
                        complete=False,  # a build sees only the pages it changed
                    )

                # Persist planned entity IDs on saga BEFORE graph write so crash reconciliation knows exact touch set
                if saga is not None:
                    saga.pre_existing_entity_ids = sorted(existing_entities.keys())
                    saga.upserted_entity_ids = sorted(canonical_entities.keys())
                    saga.updated_at = utc_now_iso()
                    await self.vector_store.save_build_saga(saga)

                # Stage 2: Upsert canonical entities & bi-temporal edges in OpenCypher graph
                superseded_closed = 0
                if canonical_entities or resolved_edges:
                    superseded_closed = await self.graph_store.upsert_entities_and_bitemporal_edges(
                        tenant_id=safe_tenant,
                        entities=list(canonical_entities.values()),
                        edges=resolved_edges,
                    )
                if saga is not None:
                    saga.stage = GraphBuildSagaStage.GRAPH_UPSERTED
                    saga.updated_at = utc_now_iso()
                    await self.vector_store.save_build_saga(saga)

                # Stage 3: Sync canonical entity embeddings into pgvector HNSW
                if canonical_entities:
                    await self.vector_store.upsert_canonical_entity_embeddings(
                        list(canonical_entities.values())
                    )
                if saga is not None:
                    saga.stage = GraphBuildSagaStage.ENTITY_EMBEDDINGS_SYNCED
                    saga.updated_at = utc_now_iso()
                    await self.vector_store.save_build_saga(saga)

                # Stage 4: Commit CDC chunk watermarks (keyed on schema_epoch + extraction_version)
                watermarks = [
                    KBWatermarkState(
                        kb_id=chk.kb_id,
                        chunk_id=chk.chunk_id,
                        content_sha256=chk.content_sha256,
                        tbox_version=schema_epoch,
                        extraction_version=eff_ext_ver,
                    )
                    for chk in succeeded_chunks
                ]
                if held_records_batch:
                    await self.vector_store.save_held_facts(held_records_batch)
                if watermarks:
                    await self.vector_store.mark_chunks_watermarked(watermarks)
                if saga is not None:
                    saga.stage = GraphBuildSagaStage.WATERMARKS_COMMITTED
                    saga.updated_at = utc_now_iso()
                    await self.vector_store.save_build_saga(saga)

                total_ent_count = await self.graph_store.count_entities(safe_tenant)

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
                    active_edges = await self.graph_store.get_all_edges(
                        safe_tenant, active_only=True
                    )
                    edges_reported = len(active_edges)
                    full_ents_after = await self.graph_store.get_all_entities(safe_tenant)
                    built_comms, _ = self.graph_analytics.detect_communities_and_summarize(
                        tenant_id=safe_tenant,
                        entities=full_ents_after,
                        edges=active_edges,
                        caller_acl_groups=None,
                    )
                    await self.vector_store.save_community_summaries(safe_tenant, built_comms)

                report = KGGraphBuildReport(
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
                    saga_id=saga.saga_id if saga is not None else "",
                    idempotency_hit=False,
                    extraction_version=eff_ext_ver,
                    verifier_mode=eff_verifier,
                    verified_facts_accepted=verified_facts_accepted,
                    held_facts_quarantined=len(held_records_batch),
                    hydration_failures=hyd_rep.failed_kbs,
                    skipped_missing_acl=hyd_rep.skipped_missing_acl,
                    pages_total=pages_total,
                    pages_selected=pages_selected,
                    pages_deferred=pages_deferred,
                    llm_calls_by_stage=active_budget.snapshot()["used_by_stage"],
                    graph_rejected=graph_rejected,
                )
                if saga is not None:
                    saga.stage = GraphBuildSagaStage.COMPLETED
                    saga.report = report
                    saga.updated_at = utc_now_iso()
                    await self.vector_store.save_build_saga(saga)
                return report
            except Exception as exc:
                if saga is not None:
                    saga.failed_at_stage = saga.stage.value
                    saga.stage = GraphBuildSagaStage.FAILED
                    saga.error = f"{type(exc).__name__}: {exc}"
                    saga.updated_at = utc_now_iso()
                    await self.vector_store.save_build_saga(saga)
                raise

    async def list_build_sagas(
        self,
        tenant_id: str = "enterprise_default",
        stages: Sequence[str] | None = None,
        limit: int = 50,
    ) -> list[GraphBuildSagaRecord]:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="reader")
        return await self.vector_store.list_build_sagas(
            tenant_id=safe_tenant, stages=stages, limit=limit
        )

    async def list_held_facts(
        self,
        tenant_id: str = "enterprise_default",
        status: str | None = None,
        kb_id: str | None = None,
        caller_acl_groups: list[str] | None = None,
        limit: int = 100,
    ) -> list[HeldFactRecord]:
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, requested_acls=caller_acl_groups, required_role="reader"
        )
        return await self.vector_store.list_held_facts(
            tenant_id=safe_tenant,
            status=status,
            kb_id=kb_id,
            caller_acl_groups=safe_acls,
            limit=limit,
        )

    async def resolve_held_fact(
        self,
        tenant_id: str,
        held_id: str,
        action: str,
        review_note: str = "",
        caller_acl_groups: list[str] | None = None,
    ) -> HeldFactRecord:
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, requested_acls=caller_acl_groups, required_role="admin"
        )
        norm_act = action.strip().lower()
        if norm_act not in {"approve", "reject"}:
            raise ValueError(f"Invalid held-fact action '{action}'. Expected 'approve' or 'reject'.")
        rec = await self.vector_store.get_held_fact(
            safe_tenant, held_id, caller_acl_groups=safe_acls
        )
        if rec is None:
            raise KeyError(f"Held fact '{held_id}' not found or not accessible.")
        principal = get_current_principal()
        reviewer = principal.subject if principal is not None else "admin"

        if norm_act == "approve":
            tbox = await self.governance.load_or_get_tbox(safe_tenant)
            ver_at = utc_now_iso()
            is_svc = reviewer.startswith(("svc:", "service:", "bot:", "process:"))
            ver_actor = (
                reviewer
                if ":" in reviewer
                else (f"process:{reviewer}" if is_svc else f"human:{reviewer}")
            )
            quals: dict[str, Any] = {
                "promoted_from_held_id": rec.held_id,
                "reviewed_by": reviewer,
                "verification_tier": "steward_verified",
                "steward_verified_by": ver_actor,
                "steward_verified_at": ver_at,
            }
            if review_note.strip():
                quals["review_note"] = review_note.strip()
            if rec.source_locator is not None:
                quals["source_locator"] = rec.source_locator.model_dump(exclude_none=True)
            ext = ChunkExtractionResult(
                chunk_id=rec.chunk_id,
                kb_id=rec.kb_id,
                acl_groups=list(rec.acl_groups or ["public"]),
                entities=[
                    ExtractedEntityMention(
                        surface_name=rec.subject_name,
                        proposed_class=rec.subject_class,
                        confidence=max(rec.confidence, 0.85),
                        source_locator=rec.source_locator,
                    ),
                    ExtractedEntityMention(
                        surface_name=rec.object_name,
                        proposed_class=rec.object_class,
                        confidence=max(rec.confidence, 0.85),
                        source_locator=rec.source_locator,
                    ),
                ],
                triples=[
                    ExtractedRelationTriple(
                        subject_name=rec.subject_name,
                        subject_class=rec.subject_class,
                        predicate=rec.predicate,
                        object_name=rec.object_name,
                        object_class=rec.object_class,
                        evidence_snippet=rec.evidence_quote,
                        confidence=max(rec.confidence, 0.85),
                        source_locator=rec.source_locator,
                        qualifiers=quals,
                    )
                ],
            )
            existing = await self._fetch_hnsw_er_candidates(safe_tenant, [ext])
            canon_ents, res_edges, _, _ = self.entity_resolver.resolve_extractions(
                extractions=[ext], tbox=tbox, existing_entities=existing
            )
            if canon_ents or res_edges:
                await self.graph_store.upsert_entities_and_bitemporal_edges(
                    tenant_id=safe_tenant,
                    entities=list(canon_ents.values()),
                    edges=res_edges,
                )
            if canon_ents:
                await self.vector_store.upsert_canonical_entity_embeddings(
                    list(canon_ents.values())
                )
            rec.status = HeldFactStatus.APPROVED
        else:
            rec.status = HeldFactStatus.REJECTED

        rec.reviewed_by = reviewer
        rec.review_note = review_note.strip()
        rec.updated_at = utc_now_iso()
        await self.vector_store.save_held_facts([rec])
        return rec

    async def export_knowledge_graph(
        self,
        tenant_id: str = "enterprise_default",
        fmt: str = "property_graph",
        caller_acl_groups: list[str] | None = None,
        domain_prefix: str | None = None,
        include_held: bool = True,
    ) -> tuple[str | bytes, str]:
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, requested_acls=caller_acl_groups, required_role="reader"
        )
        tbox = await self.governance.load_or_get_tbox(safe_tenant)
        all_entities = list((await self.graph_store.get_all_entities(safe_tenant)).values())
        all_edges = await self.graph_store.get_all_edges(safe_tenant, active_only=True)
        held_list = (
            await self.vector_store.list_held_facts(
                tenant_id=safe_tenant,
                status="HELD",
                caller_acl_groups=safe_acls,
                limit=1000,
            )
            if include_held
            else []
        )
        norm_fmt = fmt.strip().lower()
        if norm_fmt in {"okf", "okf_zip"}:
            import json as _json

            from ..okf_bundles import export_okf_bundle_files, pack_okf_bundle_zip_bytes

            kbs = await self.vector_store.list_registered_kbs(safe_tenant)
            kb_domain_by_id = {kb.kb_id: kb.domain_tag for kb in kbs}
            all_cids = sorted(
                {cid for ent in all_entities for cid in ent.source_chunk_ids if cid}
            )[:400]
            fetched_chunks = (
                await self.vector_store.fetch_chunks_by_ids(
                    safe_tenant, all_cids, caller_acl_groups=safe_acls
                )
                if all_cids
                else []
            )
            chunks_by_id = (
                dict(fetched_chunks)
                if isinstance(fetched_chunks, dict)
                else {c.chunk_id: c for c in fetched_chunks}
            )
            files = export_okf_bundle_files(
                tbox=tbox,
                entities={e.entity_id: e for e in all_entities},
                active_edges=all_edges,
                tenant_id=safe_tenant,
                caller_acl_groups=safe_acls,
                domain_prefix=domain_prefix,
                kb_domain_by_id=kb_domain_by_id,
                evidence_chunks_by_id=chunks_by_id,
            )
            if norm_fmt == "okf_zip":
                return (pack_okf_bundle_zip_bytes(files), "application/zip")
            return (
                _json.dumps(
                    {
                        "format": "okf",
                        "tenant_id": safe_tenant,
                        "tbox_version": tbox.version,
                        "file_count": len(files),
                        "files": files,
                    },
                    indent=2,
                ),
                "application/json",
            )

        vis_ents, vis_edges, vis_held = filter_graph_for_export(
            entities=all_entities,
            edges=all_edges,
            held_facts=held_list,
            caller_acl_groups=safe_acls,
            domain_prefix=domain_prefix,
        )
        return serialize_knowledge_graph(
            fmt=fmt,
            tbox=tbox,
            entities=vis_ents,
            edges=vis_edges,
            held_facts=vis_held,
        )

    async def reconcile_build_sagas(
        self,
        tenant_id: str = "enterprise_default",
        stale_timeout_sec: float = 60.0,
        include_recent_incomplete: bool = False,
    ) -> dict[str, Any]:
        """
        Reconciles crashed or incomplete cross-store graph build sagas between PostgreSQL/pgvector
        and Neo4j/Neptune:
          - If Neo4j entities/edges committed (`GRAPH_UPSERTED` / `ENTITY_EMBEDDINGS_SYNCED` /
            `WATERMARKS_COMMITTED`) and all `upserted_entity_ids` exist in Neo4j: completes forward
            by syncing canonical entity embeddings and committing chunk watermarks (`RECONCILED_FORWARD`).
          - Otherwise (`PLANNED` / `PROVENANCE_RETRACTED` / partial `GRAPH_UPSERTED`): compensates
            by retracting partial chunk provenance from Neo4j, deleting orphaned entity embeddings,
            and resetting watermarks so affected chunks remain cleanly eligible for next incremental build
            (`COMPENSATED`).
        """
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        candidate_stages = [
            GraphBuildSagaStage.FAILED.value,
            GraphBuildSagaStage.PLANNED.value,
            GraphBuildSagaStage.PROVENANCE_RETRACTED.value,
            GraphBuildSagaStage.GRAPH_UPSERTED.value,
            GraphBuildSagaStage.ENTITY_EMBEDDINGS_SYNCED.value,
            GraphBuildSagaStage.WATERMARKS_COMMITTED.value,
        ]
        sagas = await self.vector_store.list_build_sagas(
            tenant_id=safe_tenant, stages=candidate_stages, limit=100
        )
        actions: list[dict[str, Any]] = []
        for saga in sagas:
            if (
                saga.stage != GraphBuildSagaStage.FAILED
                and not include_recent_incomplete
                and not _is_saga_stale(saga.updated_at, stale_timeout_sec)
            ):
                continue

            last_stage = saga.failed_at_stage or saga.stage.value
            can_complete_forward = False
            found_entities: dict[str, Any] = {}
            if last_stage in (
                GraphBuildSagaStage.GRAPH_UPSERTED.value,
                GraphBuildSagaStage.ENTITY_EMBEDDINGS_SYNCED.value,
                GraphBuildSagaStage.WATERMARKS_COMMITTED.value,
            ):
                if saga.upserted_entity_ids:
                    found_entities = await self.graph_store.get_entities_by_ids(
                        safe_tenant, saga.upserted_entity_ids
                    )
                    can_complete_forward = len(found_entities) == len(saga.upserted_entity_ids)
                else:
                    can_complete_forward = True

            if can_complete_forward:
                if found_entities:
                    await self.vector_store.upsert_canonical_entity_embeddings(
                        list(found_entities.values())
                    )
                target_chunks = saga.succeeded_chunks or saga.affected_chunks
                watermarks = [
                    KBWatermarkState(
                        kb_id=c["kb_id"],
                        chunk_id=c["chunk_id"],
                        content_sha256=c["content_sha256"],
                        tbox_version=saga.extraction_schema_epoch,
                        extraction_version=saga.extraction_version,
                    )
                    for c in target_chunks
                ]
                if watermarks:
                    await self.vector_store.mark_chunks_watermarked(watermarks)
                saga.stage = GraphBuildSagaStage.RECONCILED_FORWARD
                saga.reconciliation_action = "completed_forward_embeddings_and_watermarks"
                saga.updated_at = utc_now_iso()
                await self.vector_store.save_build_saga(saga)
                actions.append(
                    {
                        "saga_id": saga.saga_id,
                        "prior_stage": last_stage,
                        "outcome": saga.stage.value,
                        "entities_synced": len(found_entities),
                        "watermarks_committed": len(watermarks),
                    }
                )
            else:
                affected_cids = [c["chunk_id"] for c in saga.affected_chunks]
                deleted_ents, deleted_edges = await self._retract_chunks_from_graph(
                    safe_tenant, affected_cids
                )
                if saga.upserted_entity_ids:
                    still_live = await self.graph_store.get_entities_by_ids(
                        safe_tenant, saga.upserted_entity_ids
                    )
                    orphaned_eids = [
                        eid for eid in saga.upserted_entity_ids if eid not in still_live
                    ]
                    if orphaned_eids:
                        await self.vector_store.delete_canonical_entity_embeddings(
                            safe_tenant, orphaned_eids
                        )
                    if still_live:
                        await self.vector_store.upsert_canonical_entity_embeddings(
                            list(still_live.values())
                        )
                wm_reset = await self.vector_store.delete_watermarks_for_chunks(
                    [(c["kb_id"], c["chunk_id"]) for c in saga.affected_chunks]
                )
                saga.stage = GraphBuildSagaStage.COMPENSATED
                saga.reconciliation_action = "compensated_partial_graph_and_reset_watermarks"
                saga.updated_at = utc_now_iso()
                await self.vector_store.save_build_saga(saga)
                actions.append(
                    {
                        "saga_id": saga.saga_id,
                        "prior_stage": last_stage,
                        "outcome": saga.stage.value,
                        "graph_entities_retracted": len(deleted_ents),
                        "graph_edges_retracted": deleted_edges,
                        "watermarks_reset": wm_reset,
                    }
                )

        return {
            "tenant_id": safe_tenant,
            "sagas_inspected": len(sagas),
            "sagas_reconciled": len(actions),
            "actions": actions,
            "reconciled_at": utc_now_iso(),
        }

    async def invalidate_watermarks(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
        domain_paths: list[str] | None = None,
        lexical_terms: list[str] | None = None,
        chunk_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        invalidated = await self.vector_store.invalidate_chunk_watermarks(
            tenant_id=safe_tenant,
            kb_ids=kb_ids,
            domain_paths=domain_paths,
            lexical_terms=lexical_terms,
            chunk_ids=chunk_ids,
        )
        return {
            "tenant_id": safe_tenant,
            "watermarks_invalidated": invalidated,
            "kb_ids": kb_ids or [],
            "domain_paths": domain_paths or [],
            "lexical_terms": lexical_terms or [],
            "chunk_ids_count": len(chunk_ids or []),
        }

    async def refresh_tenant_communities(
        self,
        tenant_id: str = "enterprise_default",
    ) -> dict[str, Any]:
        with otel_span("kg_fabric.refresh_tenant_communities"):
            safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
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
        with otel_span("kg_fabric.sync_acl_grants"):
            safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="admin")
            all_affected_chunks: list[str] = []
            for g in grants:
                kb_id = str(g.get("kb_id") or "").strip()
                acl_groups = g.get("acl_groups") or []
                if not kb_id or not isinstance(acl_groups, list):
                    continue
                raw_cids = g.get("chunk_ids")
                affected = await self.vector_store.update_chunks_acls(
                    tenant_id=safe_tenant,
                    kb_id=kb_id,
                    acl_groups=[str(x) for x in acl_groups],
                    doc_id=str(g["doc_id"]).strip() if g.get("doc_id") else None,
                    table_fqn=str(g["table_fqn"]).strip() if g.get("table_fqn") else None,
                    chunk_ids=[str(c) for c in raw_cids] if isinstance(raw_cids, list) else None,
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
                if self._clusters is not None:
                    await self._clusters.resync_cluster_acls(
                        safe_tenant, set(unique_chunks), chunk_acl_map
                    )
                if self._concepts_service is not None:
                    await self._concepts_service.reconcile_concept_sources_and_acls(safe_tenant)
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
            report = await self._invoke_build(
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
        from ..auth import reset_current_principal, set_current_principal

        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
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
                                t_self = self.active_job_tasks.get(job_id)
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
                            report = await self._invoke_build(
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
                            if (
                                report.delta_chunks_attempted < self.build_batch_chunks
                                or not report.delta_chunks_extracted
                                or job_id in self._cancelled_job_ids
                            ):
                                break
                        report = report.model_copy(
                            update={"delta_chunks_extracted": job.chunks_done}
                        )
                        if (
                            job.chunks_done
                            and await self.graph_store.count_entities(safe_tenant) <= 25_000
                        ):
                            await self.refresh_tenant_communities(safe_tenant)
                    else:
                        report = await self._invoke_build(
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
                    self.active_job_tasks.pop(job_id, None)
                await self.vector_store.save_sync_job(job)

            self.active_job_tasks[job_id] = asyncio.create_task(_worker())
            return job

    async def _reconcile_orphaned_job(self, job: SyncJobRecord) -> SyncJobRecord:
        if (
            job.status in (SyncJobStatus.QUEUED, SyncJobStatus.RUNNING)
            and job.job_id not in self.active_job_tasks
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
            tenant_id = self.security.enforcer.enforce_tenant(
                p, tenant_id or p.tenant_id or ""
            )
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
        self.security.enforce_principal(job.tenant_id, required_role="writer")
        if job.status in (
            SyncJobStatus.COMPLETED,
            SyncJobStatus.FAILED,
            SyncJobStatus.CANCELLED,
        ):
            return job

        self._cancelled_job_ids.add(job_id)
        task = self.active_job_tasks.pop(job_id, None)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

        latest = await self.vector_store.get_sync_job(job_id) or job
        if latest.status not in (SyncJobStatus.COMPLETED, SyncJobStatus.FAILED):
            latest.status = SyncJobStatus.CANCELLED
            latest.error = "Cancelled by user"
            latest.completed_at = utc_now_iso()
            self._sync_jobs[job_id] = latest
            await self.vector_store.save_sync_job(latest)
        return latest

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

    async def list_registered_kbs_paginated(
        self,
        tenant_id: str = "enterprise_default",
        limit: int = 50,
        offset: int = 0,
        include_shared: bool = True,
    ) -> list[VectorKBRegistration]:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="reader")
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
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        return await self.vector_store.list_kb_documents(
            tenant_id=safe_tenant,
            kb_id=kb_id,
            limit=limit,
            offset=offset,
            caller_acl_groups=safe_acls,
        )
