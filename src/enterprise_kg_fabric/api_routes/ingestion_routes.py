from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException

from ..api_models import (
    ACLGrantSyncRequest,
    BatchKBRegistrationRequest,
    BatchRawDocumentIngestRequest,
    BuildGraphRequest,
    DbtManifestIngestionRequest,
    HydrateKBChunksRequest,
    InvalidateWatermarksRequest,
    ReconcileBuildSagasRequest,
    RefreshCommunitiesRequest,
    ResolveHeldFactRequest,
    SyncLegacyKBsRequest,
    unwrap_principal,
)
from ..auth import AuthEnforcer, AuthPrincipal
from ..catalog_ingestor import (
    CatalogIngestionReport,
    CatalogIngestionRequest,
    ConnectorSyncReport,
    SqlQueryMiningReport,
    SqlQueryMiningRequest,
    WarehouseConnectorConfig,
)
from ..connectors import ContentSourceConfig, SourceError
from ..models import (
    DLQFailedChunkRecord,
    GraphBuildSagaRecord,
    HeldFactRecord,
    KGGraphBuildReport,
    SyncJobRecord,
    VectorKBRegistration,
)
from ..service import EnterpriseKGOntologyService
from ..services.job_service import JobBusyError

logger = logging.getLogger(__name__)


@contextmanager
def _source_errors() -> Iterator[None]:
    try:
        yield
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except JobBusyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SourceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


def register_ingestion_and_build_routes(
    app: FastAPI,
    svc: EnterpriseKGOntologyService,
    enforcer: AuthEnforcer,
    get_principal: Callable[..., Any],
) -> None:
    @app.post("/v1/kbs/register", response_model=VectorKBRegistration)
    async def register_kb(
        reg: VectorKBRegistration,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> VectorKBRegistration:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        reg.tenant_id = enforcer.enforce_tenant(p, reg.tenant_id)
        return await svc.register_vector_kb(reg)

    @app.post("/v1/kbs/register-batch")
    async def register_kbs_batch(
        req: BatchKBRegistrationRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, int]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        for reg in req.registrations:
            reg.tenant_id = enforcer.enforce_tenant(p, reg.tenant_id)
        count = await svc.register_vector_kbs_batch(req.registrations)
        return {"registered_count": count}

    @app.post("/v1/kbs/sync-legacy")
    async def sync_legacy_kbs(
        req: SyncLegacyKBsRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        rep = await svc.hydrate_from_registered_legacy_kbs(
            tenant_id=tenant, kb_ids=req.kb_ids
        )
        hydrated_cnt = int(rep.hydrated) if hasattr(rep, "hydrated") else int(rep)
        return {
            "tenant_id": tenant,
            "chunks_synced": hydrated_cnt,
            "failed_kbs": dict(getattr(rep, "failed_kbs", {}) or {}),
            "skipped_missing_acl": dict(getattr(rep, "skipped_missing_acl", {}) or {}),
            "slow_sources": dict(getattr(rep, "slow_sources", {}) or {}),
        }

    @app.post("/v1/kbs/{kb_id}/hydrate")
    async def hydrate_kb(
        kb_id: str,
        req: HydrateKBChunksRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        for chk in req.chunks:
            chk.tenant_id = enforcer.enforce_tenant(p, chk.tenant_id)
        count = await svc.hydrate_existing_kb_chunks(kb_id, req.chunks)
        return {"kb_id": kb_id, "hydrated_chunks": count}

    @app.get("/v1/kbs", response_model=list[VectorKBRegistration])
    async def list_kbs(
        tenant_id: str = "enterprise_default",
        limit: int = 50,
        offset: int = 0,
        include_shared: bool = True,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[VectorKBRegistration]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        return await svc.list_registered_kbs_paginated(
            tenant_id=tenant,
            limit=max(1, min(limit, 200)),
            offset=max(0, offset),
            include_shared=include_shared,
        )

    @app.get("/v1/kbs/{kb_id}/documents")
    async def list_kb_docs(
        kb_id: str,
        tenant_id: str = "enterprise_default",
        limit: int = 50,
        offset: int = 0,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[dict[str, Any]]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        return await svc.list_kb_documents(
            tenant_id=tenant,
            kb_id=kb_id,
            limit=max(1, min(limit, 200)),
            offset=max(0, offset),
            caller_acl_groups=acls,
        )

    @app.delete("/v1/kbs/{kb_id}")
    async def delete_kb(
        kb_id: str,
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "admin")
        tenant = enforcer.enforce_tenant(p, tenant_id)
        return await svc.unregister_kb(tenant_id=tenant, kb_id=kb_id)

    @app.post("/v1/documents/ingest")
    async def ingest_documents(
        req: BatchRawDocumentIngestRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        for doc in req.documents:
            doc.tenant_id = enforcer.enforce_tenant(p, doc.tenant_id)
        chunks = await svc.ingest_raw_documents(
            req.documents, native_kb_dim=req.native_kb_dim
        )
        return {
            "documents_ingested": len(req.documents),
            "chunks_created": len(chunks),
            "chunk_ids": [c.chunk_id for c in chunks],
        }

    @app.delete("/v1/documents/{kb_id}/{doc_id}")
    async def delete_document_endpoint(
        kb_id: str,
        doc_id: str,
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, tenant_id)
        return await svc.delete_document(tenant_id=tenant, kb_id=kb_id, doc_id=doc_id)

    @app.delete("/v1/tenants/{tenant_id}")
    async def purge_tenant_endpoint(
        tenant_id: str,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "admin")
        tenant = enforcer.enforce_tenant(p, tenant_id)
        return await svc.purge_tenant(tenant_id=tenant)

    @app.post("/v1/catalog/ingest", response_model=CatalogIngestionReport)
    async def ingest_data_platform_catalog(
        req: CatalogIngestionRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> CatalogIngestionReport:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.ingest_data_platform_catalog(req)

    @app.post("/v1/catalog/dbt-manifest", response_model=CatalogIngestionReport)
    async def ingest_dbt_manifest(
        req: DbtManifestIngestionRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> CatalogIngestionReport:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.ingest_dbt_manifest(
            tenant_id=tenant,
            kb_id=req.kb_id,
            manifest=req.manifest,
            default_acl_groups=req.default_acl_groups,
            auto_build_graph=req.auto_build_graph,
            induce_domain_ontology=req.induce_domain_ontology,
        )

    @app.post("/v1/catalog/connectors", response_model=WarehouseConnectorConfig)
    async def register_connector(
        req: WarehouseConnectorConfig,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> WarehouseConnectorConfig:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.register_warehouse_connector(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/catalog/connectors", response_model=list[WarehouseConnectorConfig])
    async def list_connectors(
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[WarehouseConnectorConfig]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        return await svc.list_warehouse_connectors(tenant)

    @app.post("/v1/catalog/connectors/{connector_id}/sync", response_model=ConnectorSyncReport)
    async def sync_connector(
        connector_id: str,
        tenant_id: str = "enterprise_default",
        auto_build_graph: bool = True,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> ConnectorSyncReport:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, tenant_id)
        try:
            return await svc.sync_warehouse_connector(
                tenant_id=tenant,
                connector_id=connector_id,
                auto_build_graph=auto_build_graph,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Warehouse connector sync failed for connector_id=%s", connector_id)
            raise HTTPException(
                status_code=502,
                detail="Connector crawl failed: source unreachable or rejected the request.",
            ) from exc

    @app.delete("/v1/catalog/connectors/{connector_id}")
    async def delete_connector(
        connector_id: str,
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, tenant_id)
        removed = await svc.delete_warehouse_connector(tenant, connector_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Connector '{connector_id}' not found.")
        return {"deleted": True, "connector_id": connector_id, "tenant_id": tenant}

    @app.post("/v1/sources", response_model=ContentSourceConfig)
    async def register_source(
        req: ContentSourceConfig, principal: AuthPrincipal | None = Depends(get_principal)
    ) -> ContentSourceConfig:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        with _source_errors():
            return await svc.sources.register(req)

    @app.get("/v1/sources")
    async def list_sources(
        tenant_id: str = "enterprise_default", principal: AuthPrincipal | None = Depends(get_principal)
    ) -> dict[str, Any]:
        return {"sources": await svc.sources.list(enforcer.enforce_tenant(unwrap_principal(principal), tenant_id))}

    @app.post("/v1/sources/{source_id}/check")
    async def check_source(
        source_id: str, tenant_id: str = "enterprise_default", principal: AuthPrincipal | None = Depends(get_principal)
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        with _source_errors():
            return await svc.sources.check(enforcer.enforce_tenant(p, tenant_id), source_id)

    @app.post("/v1/sources/{source_id}/sync", response_model=SyncJobRecord, status_code=202)
    async def sync_source(
        source_id: str,
        tenant_id: str = "enterprise_default",
        build: bool = True,
        allow_large_delete: bool = False,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> SyncJobRecord:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        with _source_errors():
            return await svc.sources.submit(
                enforcer.enforce_tenant(p, tenant_id), source_id, build=build, allow_large_delete=allow_large_delete
            )

    @app.delete("/v1/sources/{source_id}")
    async def delete_source(
        source_id: str, tenant_id: str = "enterprise_default", principal: AuthPrincipal | None = Depends(get_principal)
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        with _source_errors():
            return await svc.sources.delete(enforcer.enforce_tenant(p, tenant_id), source_id)

    @app.post("/v1/catalog/mine-sql-history", response_model=SqlQueryMiningReport)
    async def mine_sql_query_history(
        req: SqlQueryMiningRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> SqlQueryMiningReport:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.ingest_sql_query_history(req)

    @app.post("/v1/graph/build", response_model=KGGraphBuildReport)
    async def build_graph(
        req: BuildGraphRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> KGGraphBuildReport:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.build_or_update_knowledge_graph(
            tenant_id=tenant,
            incremental=req.incremental,
            validate_shacl=req.validate_shacl,
            allow_dynamic_emergent=req.allow_dynamic_emergent,
            max_chunks=req.max_chunks or 0,
            kb_ids=req.kb_ids,
            max_chunks_per_kb=req.max_chunks_per_kb,
            idempotency_key=req.idempotency_key,
            extraction_version=req.extraction_version,
            verifier_mode=req.verifier_mode,
            page_selection=req.page_selection,
            llm_budget=req.llm_budget,
            max_chunks_per_page=req.max_chunks_per_page,
            scope=req.scope,
        )

    @app.get("/v1/graph/held-facts", response_model=list[HeldFactRecord])
    async def list_held_facts(
        tenant_id: str = "enterprise_default",
        status: str | None = None,
        kb_id: str | None = None,
        limit: int = 100,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[HeldFactRecord]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        return await svc.list_held_facts(
            tenant_id=tenant,
            status=status,
            kb_id=kb_id,
            caller_acl_groups=acls,
            limit=max(1, min(limit, 500)),
        )

    @app.post("/v1/graph/held-facts/{held_id}/resolve", response_model=HeldFactRecord)
    async def resolve_held_fact(
        held_id: str,
        req: ResolveHeldFactRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> HeldFactRecord:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "admin")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        try:
            return await svc.resolve_held_fact(
                tenant_id=tenant,
                held_id=held_id,
                action=req.action,
                review_note=req.review_note,
                caller_acl_groups=acls,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/graph/sagas", response_model=list[GraphBuildSagaRecord])
    async def list_graph_build_sagas(
        tenant_id: str = "enterprise_default",
        stages: str | None = None,
        limit: int = 50,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[GraphBuildSagaRecord]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        stage_list = (
            [s.strip().upper() for s in stages.split(",") if s.strip()] if stages else None
        )
        return await svc.list_build_sagas(
            tenant_id=tenant, stages=stage_list, limit=max(1, min(limit, 200))
        )

    @app.post("/v1/graph/sagas/reconcile")
    async def reconcile_graph_build_sagas(
        req: ReconcileBuildSagasRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.reconcile_build_sagas(
            tenant_id=tenant,
            stale_timeout_sec=req.stale_timeout_sec,
            include_recent_incomplete=req.include_recent_incomplete,
        )

    @app.post("/v1/graph/watermarks/invalidate")
    async def invalidate_graph_watermarks(
        req: InvalidateWatermarksRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.invalidate_watermarks(
            tenant_id=tenant,
            kb_ids=req.kb_ids,
            domain_paths=req.domain_paths,
            lexical_terms=req.lexical_terms,
            chunk_ids=req.chunk_ids,
        )

    @app.post("/v1/graph/communities/refresh")
    async def refresh_communities(
        req: RefreshCommunitiesRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.refresh_tenant_communities(tenant_id=tenant)

    @app.post("/v1/acls/sync")
    async def sync_acls(
        req: ACLGrantSyncRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "admin")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.sync_acl_grants(
            tenant_id=tenant,
            grants=[g.model_dump() for g in req.grants],
            refresh_communities=req.refresh_communities,
        )

    @app.post("/v1/jobs/build", response_model=SyncJobRecord, status_code=202)
    async def submit_build_job(
        req: BuildGraphRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> SyncJobRecord:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        if req.wait:
            return await svc.execute_tracked_build_job(tenant_id=tenant, **req.job_params())
        try:
            return await svc.submit_async_build_job(
                tenant_id=tenant, if_busy=req.if_busy, priority=req.priority, **req.job_params()
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/v1/jobs", response_model=list[SyncJobRecord])
    async def list_jobs(
        tenant_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[SyncJobRecord]:
        p = unwrap_principal(principal)
        if p is not None and not p.is_platform_admin:
            tenant_id = enforcer.enforce_tenant(p, tenant_id or p.tenant_id or "")
        return await svc.list_sync_jobs_async(
            tenant_id=tenant_id, limit=max(1, min(limit, 200)), offset=max(0, offset)
        )

    @app.get("/v1/jobs/dlq", response_model=list[DLQFailedChunkRecord])
    async def list_dlq(
        tenant_id: str | None = None,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[DLQFailedChunkRecord]:
        p = unwrap_principal(principal)
        if p is not None and not p.is_platform_admin:
            tenant_id = enforcer.enforce_tenant(p, tenant_id or p.tenant_id or "")
        return await svc.list_dlq_records_async(tenant_id=tenant_id)

    @app.get("/v1/jobs/{job_id}", response_model=SyncJobRecord)
    async def get_job_status(
        job_id: str,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> SyncJobRecord:
        p = unwrap_principal(principal)
        job = await svc.get_sync_job_async(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        enforcer.enforce_tenant(p, job.tenant_id)
        return job

    @app.post("/v1/jobs/{job_id}/cancel", response_model=SyncJobRecord)
    async def cancel_job(
        job_id: str,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> SyncJobRecord:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        job = await svc.get_sync_job_async(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        enforcer.enforce_tenant(p, job.tenant_id)
        cancelled = await svc.cancel_sync_job(job_id)
        assert cancelled is not None
        return cancelled
