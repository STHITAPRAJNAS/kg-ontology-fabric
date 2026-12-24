from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query

from ..api_models import (
    ClusterSearchRequest,
    EvaluateRouterRequest,
    RebuildChunkClustersRequest,
    RunEvalSuiteRequest,
    unwrap_principal,
)
from ..auth import AuthEnforcer, AuthPrincipal
from ..chunk_clusters import ChunkClusterBuildReport
from ..services.context_service import ContextFeedback, ContextGap, ContextPack, ContextRequest
from ..models import (
    AnswerabilityCheckRequest,
    AnswerabilityCheckResponse,
    ChunkSearchRequest,
    ConceptCard,
    ConceptSearchRequest,
    EntitySearchMatch,
    EntitySearchRequest,
    EvalSuiteReport,
    GlobalCommunitySearchRequest,
    GlobalCommunitySearchResponse,
    GraphRAGQueryRequest,
    GraphRAGQueryResponse,
    KGQualityScorecardReport,
    PPRSearchRequest,
    PPRSearchResponse,
    ReadOnlyCypherSearchRequest,
    ReadOnlyCypherSearchResponse,
    RetrievedChunkContext,
    SubgraphSearchRequest,
    SubgraphSearchResponse,
    SyncJobRecord,
)
from ..service import EnterpriseKGOntologyService


def register_query_and_retrieval_routes(
    app: FastAPI,
    svc: EnterpriseKGOntologyService,
    enforcer: AuthEnforcer,
    get_principal: Callable[..., Any],
) -> None:
    @app.post("/v1/context", response_model=ContextPack)
    async def get_context(
        req: ContextRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> ContextPack:
        """The context for one question, cited and within a token limit, for another agent to use."""
        p = unwrap_principal(principal)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.get_context(req)

    @app.post("/v1/context/feedback")
    async def context_feedback(
        req: ContextFeedback,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        """An agent says whether the context was enough. It changes no result by itself."""
        p = unwrap_principal(principal)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.record_context_feedback(req)

    @app.get("/v1/context/gaps", response_model=list[ContextGap])
    async def context_gaps(
        tenant_id: str = "enterprise_default",
        limit: int = Query(default=50, ge=1, le=500),
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[ContextGap]:
        """Questions the knowledge here did not answer, for administrators."""
        p = unwrap_principal(principal)
        enforcer.require_role(p, "admin")
        return await svc.list_context_gaps(enforcer.enforce_tenant(p, tenant_id), limit)

    @app.post("/v1/rag/query", response_model=GraphRAGQueryResponse)
    async def query_rag(
        req: GraphRAGQueryRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> GraphRAGQueryResponse:
        p = unwrap_principal(principal)
        if req.synthesize_with_llm:
            enforcer.require_role(p, "writer")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.query_graph_rag(req)

    @app.post("/v1/search/concepts", response_model=list[ConceptCard])
    async def search_concepts(
        req: ConceptSearchRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[ConceptCard]:
        p = unwrap_principal(principal)
        return await svc.search_concepts(
            enforcer.enforce_tenant(p, req.tenant_id),
            req.query,
            caller_acl_groups=enforcer.enforce_acl_groups(p, req.caller_acl_groups),
            domain_filter=req.domain_filter,
            top_k=req.top_k,
            include_drafts=req.include_drafts,
        )

    @app.post("/v1/rag/check-answerable", response_model=AnswerabilityCheckResponse)
    async def check_answerable_endpoint(
        req: AnswerabilityCheckRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> AnswerabilityCheckResponse:
        p = unwrap_principal(principal)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.check_answerable(req)

    @app.post("/v1/search/chunks", response_model=list[RetrievedChunkContext])
    async def search_chunks(
        req: ChunkSearchRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[RetrievedChunkContext]:
        p = unwrap_principal(principal)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.search_vector_chunks(req)

    @app.post("/v1/search/clusters")
    async def search_clusters(
        req: ClusterSearchRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[dict[str, Any]]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        acls = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.search_chunk_clusters(
            tenant, req.query, req.top_k, req.kb_filter, acls, req.include_chunks
        )

    @app.post("/v1/discover")
    async def discover(
        req: ClusterSearchRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        acls = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.discover_knowledge(tenant, req.query, req.top_k, acls)

    @app.post("/v1/clusters/rebuild", response_model=ChunkClusterBuildReport)
    async def rebuild_clusters(
        req: RebuildChunkClustersRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> ChunkClusterBuildReport:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        if req.incremental:
            return await svc.update_chunk_clusters(tenant, req.kb_ids)
        return await svc.rebuild_chunk_clusters(
            tenant, req.kb_ids, req.target_cluster_size, req.summarize_with_llm
        )

    @app.post("/v1/jobs/clusters", response_model=SyncJobRecord, status_code=202)
    async def submit_cluster_job(
        req: RebuildChunkClustersRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> SyncJobRecord:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.submit_chunk_cluster_job(
                tenant,
                req.kb_ids,
                req.target_cluster_size,
                req.summarize_with_llm,
                req.incremental,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/v1/search/entities", response_model=list[EntitySearchMatch])
    async def search_entities(
        req: EntitySearchRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[EntitySearchMatch]:
        p = unwrap_principal(principal)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.search_kg_entities(req)

    @app.get("/v1/entities/{entity_id}")
    async def get_entity(
        entity_id: str,
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        details = await svc.get_entity_details(
            tenant_id=tenant, entity_id=entity_id, caller_acl_groups=acls
        )
        if details is None:
            raise HTTPException(status_code=404, detail=f"Entity not found: {entity_id}")
        return details

    @app.post("/v1/search/subgraph", response_model=SubgraphSearchResponse)
    async def search_subgraph(
        req: SubgraphSearchRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> SubgraphSearchResponse:
        p = unwrap_principal(principal)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.traverse_entity_subgraph(req)

    @app.post("/v1/search/cypher", response_model=ReadOnlyCypherSearchResponse)
    async def search_cypher(
        req: ReadOnlyCypherSearchRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> ReadOnlyCypherSearchResponse:
        p = unwrap_principal(principal)
        enforcer.require_platform_admin(p)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.execute_readonly_opencypher(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/search/ppr", response_model=PPRSearchResponse)
    async def search_ppr(
        req: PPRSearchRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> PPRSearchResponse:
        p = unwrap_principal(principal)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.search_ppr_subgraph(req)

    @app.post("/v1/search/global", response_model=GlobalCommunitySearchResponse)
    async def search_global_communities(
        req: GlobalCommunitySearchRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> GlobalCommunitySearchResponse:
        p = unwrap_principal(principal)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.query_global_communities(req)

    @app.post("/v1/eval/run", response_model=EvalSuiteReport)
    async def run_eval(
        req: RunEvalSuiteRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> EvalSuiteReport:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        for case in req.cases:
            case.caller_acl_groups = enforcer.enforce_acl_groups(p, case.caller_acl_groups)
        return await svc.run_eval_suite(tenant_id=tenant, cases=req.cases)

    @app.post("/v1/eval/router")
    async def evaluate_router_endpoint(
        req: EvaluateRouterRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.evaluate_query_router(
            tenant_id=tenant,
            cases=req.cases,
            min_confidence=req.min_confidence,
        )

    @app.get("/v1/quality/report", response_model=KGQualityScorecardReport)
    async def get_quality_report(
        tenant_id: str = "enterprise_default",
        sample_size: int = 25,
        use_llm_judge: bool = False,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> KGQualityScorecardReport:
        p = unwrap_principal(principal)
        if use_llm_judge:
            enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, tenant_id)
        return await svc.audit_kg_quality(
            tenant_id=tenant,
            sample_size_faithfulness=sample_size,
            use_llm_judge=use_llm_judge,
        )

    @app.get("/v1/telemetry")
    async def get_telemetry(
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        return await svc.get_enterprise_telemetry(tenant_id=tenant)
