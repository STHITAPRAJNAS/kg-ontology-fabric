from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from ..api_models import McpToolCallRestRequest, WarmupRequest, unwrap_principal
from ..auth import AuthConfig, AuthEnforcer, AuthPrincipal
from ..mcp_server import KGFabricMcpServer
from ..service import EnterpriseKGOntologyService


def register_ops_and_mcp_routes(
    app: FastAPI,
    svc: EnterpriseKGOntologyService,
    mcp_server: KGFabricMcpServer,
    enforcer: AuthEnforcer,
    effective_auth: AuthConfig,
    api_version: str,
    service_role: str,
    get_principal: Callable[..., Any],
) -> None:
    @app.get("/health")
    @app.get("/healthz")
    async def health() -> dict[str, Any]:
        worker = svc.sync_worker_status()
        readiness = svc.get_readiness_status()
        return {
            "status": "healthy",
            "ready": readiness["ready"],
            "service": "enterprise-kg-ontology-fabric",
            "service_role": service_role,
            "version": api_version,
            "auth_mode": effective_auth.mode.value,
            "domain_pack": svc.domain_pack.name,
            "mcp_cohosted": service_role in {"all", "query", "governance", "ingestion"},
            "mcp_tools_count": len(mcp_server.list_tools_metadata()),
            "sync_worker_running": worker["running"],
            "sync_worker_last_cycle": worker["last_cycle"],
            "route_latency_budgets_ms": readiness.get("route_latency_budgets_ms", {}),
        }

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        # Open to everybody who can reach the port, so without names of tenants and texts of errors
        full = svc.get_readiness_status()
        readiness = {k: full[k] for k in ("ready", "status", "cached_clusters_total", "route_latency_budgets_ms") if k in full}
        readiness["cached_tenants"] = len(full.get("cached_cluster_tenants", []))
        readiness["databases"] = databases = await svc.query.databases_reachable()
        if not databases["postgres"]:
            readiness.update(ready=False, status="database_unreachable")
        elif readiness["ready"] and not databases["graph"]:
            # Questions are answered from passages without the graph. "Not ready" would end them too
            readiness["status"] = "degraded"
        return JSONResponse(
            status_code=200 if readiness["ready"] else 503,
            content={**readiness, "service_role": service_role},
        )

    @app.post("/v1/warmup")
    async def trigger_warmup(
        req: WarmupRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        if p is not None and req.tenant_ids:
            scoped = [enforcer.enforce_tenant(p, t) for t in req.tenant_ids]
        elif p is not None and not p.is_platform_admin and p.tenant_id:
            scoped = [p.tenant_id]
        else:
            scoped = req.tenant_ids
        return await svc.warmup(tenant_ids=scoped)

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics(
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> str:
        p = unwrap_principal(principal)
        scoped_tid = None if (p is None or p.is_platform_admin) else p.tenant_id
        return svc.get_prometheus_metrics_text(tenant_id=scoped_tid)

    @app.get("/v1/metrics")
    async def json_metrics(
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        scoped_tid = None if (p is None or p.is_platform_admin) else p.tenant_id
        return svc.get_metrics_snapshot(tenant_id=scoped_tid)

    async def mcp_reply(payload: dict[str, Any], version: str | None, context_only: bool) -> Any:
        if "id" not in payload and str(payload.get("method", "")).startswith("notifications/"):
            return Response(status_code=202)  # a notification gets no answer
        proto = version if isinstance(version, str) else "2025-11-25"
        return await mcp_server.handle_jsonrpc(payload, protocol_version_header=proto, context_only=context_only)

    @app.post("/mcp")
    @app.post("/mcp/http")
    async def mcp_jsonrpc_endpoint(
        payload: dict[str, Any],
        mcp_protocol_version: str | None = Header(
            default="2025-11-25", alias="MCP-Protocol-Version"
        ),
    ) -> Any:
        return await mcp_reply(payload, mcp_protocol_version, context_only=False)

    @app.post("/mcp/context")
    async def mcp_context_endpoint(
        payload: dict[str, Any],
        mcp_protocol_version: str | None = Header(default="2025-11-25", alias="MCP-Protocol-Version"),
    ) -> Any:
        """The few read-only tools an agent needs at run time. The tenant and groups come from the token."""
        return await mcp_reply(payload, mcp_protocol_version, context_only=True)

    @app.get("/v1/mcp/tools")
    async def list_mcp_tools() -> dict[str, Any]:
        return {
            "tools": mcp_server.list_tools_metadata(),
            "resources": mcp_server.list_resources_metadata(),
            "resourceTemplates": mcp_server.list_resource_templates_metadata(),
            "prompts": mcp_server.list_prompts_metadata(),
        }

    @app.post("/v1/mcp/call")
    async def call_mcp_tool_rest(req: McpToolCallRestRequest) -> dict[str, Any]:
        try:
            result = await mcp_server.call_tool(req.tool_name, req.arguments)
            return {"tool_name": req.tool_name, "result": result, "isError": False}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
