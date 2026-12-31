from __future__ import annotations

import asyncio
import logging
import socket
import json
import os
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from .api_models import (
    ACLGrantItem,
    ACLGrantSyncRequest,
    BatchKBRegistrationRequest,
    BatchRawDocumentIngestRequest,
    BuildGraphRequest,
    CloseOntologyProposalRequest,
    ClusterSearchRequest,
    DbtManifestIngestionRequest,
    EvaluateRouterRequest,
    HydrateKBChunksRequest,
    InduceOntologyRequest,
    InvalidateWatermarksRequest,
    McpToolCallRestRequest,
    PromoteOntologyRequest,
    RebuildChunkClustersRequest,
    ReconcileBuildSagasRequest,
    RefreshCommunitiesRequest,
    RunEvalSuiteRequest,
    SeedOntologyRequest,
    SyncLegacyKBsRequest,
    WarmupRequest,
)
from .api_routes import (
    register_governance_routes,
    register_ingestion_and_build_routes,
    register_ops_and_mcp_routes,
    register_query_and_retrieval_routes,
)
from .api_ui import GOVERNANCE_UI_HTML as _GOVERNANCE_UI_HTML
from .output_masking import MaskOutputMiddleware
from .auth import (
    AuthConfig,
    AuthEnforcer,
    AuthPrincipal,
    reset_current_principal,
    set_current_principal,
)
from .mcp_server import KGFabricMcpServer
from .service import EnterpriseKGOntologyService
from .services.job_service import runs_jobs_here

try:
    API_VERSION = _pkg_version("enterprise-kg-ontology-fabric")
except PackageNotFoundError:
    API_VERSION = "0.3.0"

VALID_SERVICE_ROLES = {"all", "ingestion", "governance", "query"}


logger = logging.getLogger(__name__)


def create_kg_fabric_app(
    service: EnterpriseKGOntologyService | None = None,
    auth_config: AuthConfig | None = None,
    enable_sync_worker: bool | None = None,
    sync_interval_sec: float | None = None,
    service_role: str | None = None,
) -> FastAPI:
    """
    Creates the FastAPI REST + MCP (`2026-07-28`) application.

    Supports independent microservice scaling via `service_role` (`KG_FABRIC_SERVICE_ROLE`):
      - `"all"` (default): mounts Ingestion/Build, Ontology Governance, and Query/Retrieval planes
      - `"ingestion"`: mounts only KB federation, catalog/warehouse ETL, graph build sagas, and jobs
      - `"governance"`: mounts only TBox induction, governance review, proposals, ODCS/OSI, OKF, and UI
      - `"query"`: mounts only low-latency Adaptive Hybrid GraphRAG, `:ChunkCluster`, search, and evals
    """
    role = (service_role or os.getenv("KG_FABRIC_SERVICE_ROLE", "all")).strip().lower() or "all"
    if role not in VALID_SERVICE_ROLES:
        raise ValueError(
            f"Invalid service_role '{role}'. Expected one of {sorted(VALID_SERVICE_ROLES)}."
        )

    svc = service or EnterpriseKGOntologyService.from_env()
    effective_auth = auth_config or AuthConfig.from_env()
    enforcer = AuthEnforcer(effective_auth)
    mcp_server = KGFabricMcpServer(svc)

    worker_enabled = (
        enable_sync_worker
        if enable_sync_worker is not None
        else os.getenv("KG_FABRIC_ENABLE_SYNC_WORKER", "false").strip().lower()
        in {"1", "true", "yes"}
    )
    worker_interval = (
        sync_interval_sec
        if sync_interval_sec is not None
        else float(os.getenv("KG_FABRIC_SYNC_INTERVAL_SEC", "300"))
    )
    warmup_enabled = os.getenv("KG_FABRIC_WARMUP_ON_STARTUP", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if warmup_enabled and role in {"all", "query"}:
            await svc.warmup()
        if worker_enabled and role in {"all", "ingestion"}:
            svc.start_sync_worker(interval_sec=worker_interval)
        if runs_jobs_here() and role in {"all", "ingestion"}:
            svc.ingestion.jobs.start_polling()
        try:
            yield
        finally:
            await svc.close()

    app = FastAPI(
        title=f"Enterprise Multi-KB Ontology & Knowledge Graph Fabric ({role.upper()})",
        version=API_VERSION,
        description=(
            "ACL-aware Hybrid GraphRAG & Governed Ontology Fabric over heterogeneous "
            "enterprise PostgreSQL pgvector KBs, data warehouses, and Neo4j/Neptune."
        ),
        lifespan=lifespan,
    )
    app.state.kg_service = svc
    app.state.mcp_server = mcp_server
    app.state.auth_enforcer = enforcer
    app.state.service_role = role

    @app.exception_handler(PermissionError)
    async def _permission_error_handler(
        _request: Request, exc: PermissionError
    ) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    async def _store_gone(_request: Request, exc: Exception) -> JSONResponse:
        logger.error("A database cannot be reached: %s: %s", type(exc).__name__, exc)
        return JSONResponse(status_code=503, content={"detail": "A database of the service cannot be reached. Try again soon."})

    async def _bad_character(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": "The request holds a character that no text can have (NUL)."})

    gone: list[type[Exception]] = [ConnectionError, TimeoutError, asyncio.TimeoutError, socket.gaierror]
    try:
        from neo4j.exceptions import ServiceUnavailable, SessionExpired

        gone += [ServiceUnavailable, SessionExpired]
    except ImportError:
        pass
    try:
        import asyncpg

        gone += [asyncpg.PostgresConnectionError, asyncpg.CannotConnectNowError, asyncpg.TooManyConnectionsError, asyncpg.AdminShutdownError]
        for bad in (asyncpg.CharacterNotInRepertoireError, asyncpg.UntranslatableCharacterError):
            app.add_exception_handler(bad, _bad_character)
    except ImportError:
        pass
    for error in gone:
        app.add_exception_handler(error, _store_gone)

    _public_paths = {
        "/health",
        "/healthz",
        "/readyz",
        "/docs",
        "/openapi.json",
        "/redoc",
        "/ui",
    }

    class _AuthASGIMiddleware:
        def __init__(self, inner_app: Any) -> None:
            self.inner_app = inner_app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http" or scope.get("path") in _public_paths:
                await self.inner_app(scope, receive, send)
                return

            request = Request(scope, receive=receive)
            try:
                principal = await enforcer.authenticate_request_async(request)
                enforcer.check_rate_limit(request, principal)
            except HTTPException as exc:
                response = JSONResponse(
                    status_code=exc.status_code, content={"detail": exc.detail}
                )
                await response(scope, receive, send)
                return

            replay_receive = receive
            query_params = parse_qs(scope.get("query_string", b"").decode("latin-1"))
            query_tenants = query_params.get("tenant_id", [])
            if query_tenants and scope.get("method", "").upper() in {"POST", "PUT", "PATCH"}:
                chunks: list[bytes] = []
                while True:
                    msg = await receive()
                    chunks.append(msg.get("body", b""))
                    if not msg.get("more_body", False):
                        break
                full_body = b"".join(chunks)
                try:
                    parsed_body = json.loads(full_body.decode("utf-8")) if full_body else None
                except Exception:
                    parsed_body = None
                if isinstance(parsed_body, dict):
                    body_tenant = parsed_body.get("tenant_id")
                    if body_tenant and str(body_tenant) != str(query_tenants[0]):
                        resp = JSONResponse(
                            status_code=403,
                            content={
                                "detail": (
                                    f"Conflicting tenant_id between query ('{query_tenants[0]}') "
                                    f"and request body ('{body_tenant}')"
                                )
                            },
                        )
                        await resp(scope, receive, send)
                        return

                sent_cached = False

                async def _replay() -> dict[str, Any]:
                    nonlocal sent_cached
                    if not sent_cached:
                        sent_cached = True
                        return {
                            "type": "http.request",
                            "body": full_body,
                            "more_body": False,
                        }
                    return {"type": "http.disconnect"}

                replay_receive = _replay

            scope.setdefault("state", {})["principal"] = principal
            ctx_token = set_current_principal(principal)
            try:
                await self.inner_app(scope, replay_receive, send)
            finally:
                reset_current_principal(ctx_token)

    app.add_middleware(_AuthASGIMiddleware)
    app.add_middleware(MaskOutputMiddleware, masker=svc.pii_redactor)

    async def get_principal(request: Request) -> AuthPrincipal | None:
        if hasattr(request.state, "principal"):
            return request.state.principal
        return enforcer.authenticate_request(request)

    register_ops_and_mcp_routes(
        app=app,
        svc=svc,
        mcp_server=mcp_server,
        enforcer=enforcer,
        effective_auth=effective_auth,
        api_version=API_VERSION,
        service_role=role,
        get_principal=get_principal,
    )
    if role in {"all", "ingestion"}:
        register_ingestion_and_build_routes(app, svc, enforcer, get_principal)
    if role in {"all", "governance"}:
        register_governance_routes(app, svc, enforcer, get_principal)
    if role in {"all", "query"}:
        register_query_and_retrieval_routes(app, svc, enforcer, get_principal)

    return app


def create_kg_fabric_app_from_env() -> FastAPI:
    """Zero-argument ASGI factory for `uvicorn` and Docker/EKS deployments."""
    return create_kg_fabric_app()


__all__ = [
    "ACLGrantItem",
    "ACLGrantSyncRequest",
    "API_VERSION",
    "BatchKBRegistrationRequest",
    "BatchRawDocumentIngestRequest",
    "BuildGraphRequest",
    "CloseOntologyProposalRequest",
    "ClusterSearchRequest",
    "DbtManifestIngestionRequest",
    "EvaluateRouterRequest",
    "HydrateKBChunksRequest",
    "InduceOntologyRequest",
    "InvalidateWatermarksRequest",
    "McpToolCallRestRequest",
    "PromoteOntologyRequest",
    "RebuildChunkClustersRequest",
    "ReconcileBuildSagasRequest",
    "RefreshCommunitiesRequest",
    "RunEvalSuiteRequest",
    "SeedOntologyRequest",
    "SyncLegacyKBsRequest",
    "VALID_SERVICE_ROLES",
    "WarmupRequest",
    "_GOVERNANCE_UI_HTML",
    "create_kg_fabric_app",
    "create_kg_fabric_app_from_env",
]
