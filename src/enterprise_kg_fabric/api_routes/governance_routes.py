from __future__ import annotations

from collections.abc import Callable
from typing import Any

import yaml

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse, Response

from ..api_models import (
    CloseOntologyProposalRequest,
    InduceOntologyRequest,
    PromoteOntologyRequest,
    ResolveConceptConflictRequest,
    ReviewConceptRequest,
    SeedOntologyRequest,
    unwrap_principal,
)
from ..api_ui import GOVERNANCE_UI_HTML
from ..auth import AuthEnforcer, AuthPrincipal
from ..models import (
    OntologyAuditEntry,
    OntologyCompatibilityReport,
    OntologyConceptReviewRequest,
    OntologyInductionReport,
)
from ..okf_bundles import (
    OKFBundleExportResponse,
    OKFBundleIngestionReport,
    OKFBundleIngestionRequest,
)
from ..ontology_governance import (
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
from ..schema_ontology_inducer import (
    SchemaOntologyInductionRequest,
    SchemaOntologyInductionResult,
)
from ..service import EnterpriseKGOntologyService


def register_governance_routes(
    app: FastAPI,
    svc: EnterpriseKGOntologyService,
    enforcer: AuthEnforcer,
    get_principal: Callable[..., Any],
) -> None:
    @app.get("/ui", response_class=HTMLResponse)
    async def governance_console_ui() -> str:
        return GOVERNANCE_UI_HTML

    @app.post("/v1/catalog/induce-ontology", response_model=SchemaOntologyInductionResult)
    async def induce_schema_ontology(
        req: SchemaOntologyInductionRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> SchemaOntologyInductionResult:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.induce_ontology_from_schema(req)

    @app.post("/v1/ontology/induce", response_model=OntologyInductionReport)
    async def induce_ontology(
        req: InduceOntologyRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> OntologyInductionReport:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        _, report = await svc.induce_and_align_ontology(
            tenant_id=tenant,
            tbox_version=req.tbox_version,
            kb_ids=req.kb_ids,
        )
        return report

    @app.get("/v1/ontology/tbox")
    async def get_tbox(
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        tbox = await svc.visible_tbox(tenant, enforcer.enforce_acl_groups(p, None))
        return tbox.model_dump()

    @app.get("/v1/ontology/export.ttl", response_class=PlainTextResponse)
    async def export_turtle(
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> str:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        from ..ontology_inducer import OWLSHACLCompiler

        return OWLSHACLCompiler.export_turtle(await svc.visible_tbox(tenant, enforcer.enforce_acl_groups(p, None)))

    @app.get("/v1/graph/export")
    async def export_knowledge_graph_format(
        tenant_id: str = "enterprise_default",
        format: str = "property_graph",
        domain_prefix: str | None = None,
        include_held: bool = True,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> Response:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        try:
            payload, media_type = await svc.export_knowledge_graph(
                tenant_id=tenant,
                fmt=format,
                caller_acl_groups=acls,
                domain_prefix=domain_prefix,
                include_held=include_held,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        headers: dict[str, str] = {}
        if isinstance(payload, bytes):
            prefix = "okf" if format.strip().lower() == "okf_zip" else "neo4j_csv"
            headers["Content-Disposition"] = f'attachment; filename="{prefix}_{tenant}.zip"'
        return Response(content=payload, media_type=media_type, headers=headers)

    @app.get("/v1/ontology/export.osi.yaml", response_class=PlainTextResponse)
    async def export_osi_yaml(
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> PlainTextResponse:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        yaml_str = await svc.export_ontology_osi_yaml(tenant_id=tenant, caller_acl_groups=acls)
        return PlainTextResponse(content=yaml_str, media_type="application/x-yaml")

    @app.get("/v1/ontology/export.ossie.yaml", response_class=PlainTextResponse)
    async def export_ossie_yaml(
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> PlainTextResponse:
        """Tables, joins and metrics as an Apache Ossie semantic model."""
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        try:
            doc = await svc.export_ossie_model(tenant, enforcer.enforce_acl_groups(p, None))
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return PlainTextResponse(content=yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), media_type="application/x-yaml")

    @app.get("/v1/ontology/export.okf.json", response_model=OKFBundleExportResponse)
    async def export_okf_json(
        tenant_id: str = "enterprise_default",
        domain_prefix: str | None = None,
        kb_ids: str | None = None,
        include_evidence_passages: bool = False,
        include_shared: bool = False,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> OKFBundleExportResponse:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        parsed_kbs = [k.strip() for k in kb_ids.split(",") if k.strip()] if kb_ids else None
        return await svc.export_ontology_okf_bundle(
            tenant_id=tenant,
            caller_acl_groups=acls,
            kb_ids=parsed_kbs,
            domain_prefix=domain_prefix,
            include_evidence_passages=include_evidence_passages,
            include_shared=include_shared,
        )

    @app.get("/v1/ontology/export.okf.zip")
    async def export_okf_zip(
        tenant_id: str = "enterprise_default",
        domain_prefix: str | None = None,
        kb_ids: str | None = None,
        include_evidence_passages: bool = False,
        include_shared: bool = False,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> Response:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        parsed_kbs = [k.strip() for k in kb_ids.split(",") if k.strip()] if kb_ids else None
        zip_bytes = await svc.export_ontology_okf_zip(
            tenant_id=tenant,
            caller_acl_groups=acls,
            kb_ids=parsed_kbs,
            domain_prefix=domain_prefix,
            include_evidence_passages=include_evidence_passages,
            include_shared=include_shared,
        )
        fn_raw = f"{tenant}_{domain_prefix}" if domain_prefix else tenant
        safe_fn = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in fn_raw)[:64]
        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="okf_{safe_fn}.zip"'},
        )

    @app.post("/v1/ontology/promote")
    async def promote_ontology(
        req: PromoteOntologyRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "admin")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        return await svc.promote_quarantined_ontology_concepts(
            tenant_id=tenant,
            min_confidence=req.min_confidence,
        )

    @app.post("/v1/ontology/seed")
    async def seed_ontology(
        req: SeedOntologyRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "admin")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.seed_ontology(tenant, req.classes, req.relations, req.reason)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/ontology/review")
    async def review_ontology_concept(
        req: OntologyConceptReviewRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "admin")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.review_ontology_concept(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/ontology/audit", response_model=list[OntologyAuditEntry])
    async def get_ontology_audit(
        tenant_id: str = "enterprise_default",
        limit: int = 100,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[OntologyAuditEntry]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        return await svc.get_ontology_audit_trail(
            tenant_id=tenant, limit=max(1, min(limit, 500))
        )

    @app.post("/v1/ontology/blast-radius", response_model=OntologyBlastRadiusReport)
    async def check_ontology_blast_radius(
        req: OntologyBlastRadiusRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> OntologyBlastRadiusReport:
        p = unwrap_principal(principal)
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        req.caller_acl_groups = enforcer.enforce_acl_groups(p, req.caller_acl_groups)
        return await svc.compute_ontology_blast_radius(req)

    @app.post("/v1/ontology/proposals", response_model=OntologyProposalRecord)
    async def create_ontology_proposal(
        req: CreateOntologyProposalRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> OntologyProposalRecord:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.create_ontology_proposal(req)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/ontology/proposals", response_model=list[OntologyProposalRecord])
    async def list_ontology_proposals(
        tenant_id: str = "enterprise_default",
        status: str | None = None,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[OntologyProposalRecord]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        return await svc.list_ontology_proposals(
            tenant_id=tenant, status=status, caller_acl_groups=acls
        )

    @app.get("/v1/ontology/proposals/{proposal_id}", response_model=OntologyProposalRecord)
    async def get_ontology_proposal(
        proposal_id: str,
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> OntologyProposalRecord:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        prop = await svc.get_ontology_proposal(
            tenant_id=tenant, proposal_id=proposal_id, caller_acl_groups=acls
        )
        if prop is None:
            raise HTTPException(
                status_code=404, detail=f"Ontology proposal not found: {proposal_id}"
            )
        return prop

    @app.get("/v1/ontology/proposals/{proposal_id}/diff", response_model=OntologyTBoxDiff)
    async def get_ontology_proposal_diff(
        proposal_id: str,
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> OntologyTBoxDiff:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        try:
            return await svc.get_ontology_proposal_diff(
                tenant_id=tenant,
                proposal_id=proposal_id,
                caller_acl_groups=enforcer.enforce_acl_groups(p, None),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get(
        "/v1/ontology/proposals/{proposal_id}/compatibility",
        response_model=OntologyCompatibilityReport,
    )
    async def get_ontology_proposal_compatibility(
        proposal_id: str,
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> OntologyCompatibilityReport:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        try:
            return await svc.check_proposal_compatibility(
                tenant_id=tenant, proposal_id=proposal_id
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/v1/ontology/proposals/{proposal_id}/comments")
    async def comment_on_ontology_proposal(
        proposal_id: str,
        req: CommentOntologyProposalRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.comment_on_ontology_proposal(proposal_id=proposal_id, request=req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/ontology/proposals/{proposal_id}/merge")
    async def merge_ontology_proposal(
        proposal_id: str,
        req: MergeOntologyProposalRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "admin")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.merge_ontology_proposal(proposal_id=proposal_id, request=req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/ontology/proposals/{proposal_id}/close", response_model=OntologyProposalRecord)
    async def close_ontology_proposal(
        proposal_id: str,
        req: CloseOntologyProposalRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> OntologyProposalRecord:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.close_ontology_proposal(
                tenant_id=tenant, proposal_id=proposal_id, reason=req.reason
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/contracts/ingest", response_model=DataContractIngestionReport)
    async def ingest_data_contract(
        req: DataContractIngestionRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> DataContractIngestionReport:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.ingest_data_contract(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/okf/builtin")
    async def get_builtin_okf_bundles(
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        unwrap_principal(principal)
        return {"bundles": svc.list_builtin_okf_bundles()}

    @app.post("/v1/okf/validate")
    async def validate_okf_bundle_endpoint(
        req: OKFBundleIngestionRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        unwrap_principal(principal)
        from ..okf_bundles import load_okf_bundle_files, validate_okf_v03_bundle

        try:
            loaded = load_okf_bundle_files(req)
            return validate_okf_v03_bundle(loaded)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/ontology/files/check")
    async def check_ontology_files_endpoint(
        req: OKFBundleIngestionRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        unwrap_principal(principal)
        from ..okf_bundles import load_okf_bundle_files
        from ..ontology_files import check_ontology_files

        try:
            problems = check_ontology_files(load_okf_bundle_files(req))
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": not problems, "problems": problems}

    @app.post("/v1/ontology/files/propose")
    async def propose_ontology_files_endpoint(
        req: OKFBundleIngestionRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        """Draft files for what builds found and the given files do not define. Changes nothing."""
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer")
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        from ..okf_bundles import load_okf_bundle_files

        try:
            # A team without files yet gets drafts for everything
            files = {} if req.files == {} else load_okf_bundle_files(req)
            return await svc.propose_ontology_files(tenant, files)
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/okf/ingest", response_model=OKFBundleIngestionReport)
    async def ingest_okf_bundle_endpoint(
        req: OKFBundleIngestionRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> OKFBundleIngestionReport:
        p = unwrap_principal(principal)
        enforcer.require_role(p, "writer" if req.stage_as_proposal else "admin")
        req.tenant_id = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            return await svc.ingest_okf_bundle(req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/concepts")
    async def list_okf_concepts(
        tenant_id: str = "enterprise_default",
        domain_prefix: str | None = None,
        status: str | None = None,
        include_drafts: bool = True,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[dict[str, Any]]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        recs = await svc.list_concepts(
            tenant_id=tenant,
            domain_prefix=domain_prefix,
            status=status,
            include_drafts=include_drafts,
            caller_acl_groups=acls,
        )
        return [r.model_dump() for r in recs]

    @app.post("/v1/concepts/{concept_id:path}/review")
    async def review_okf_concept(
        concept_id: str,
        req: ReviewConceptRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            rec = await svc.review_concept(
                tenant_id=tenant,
                concept_id=concept_id,
                action=req.action,
                note=req.note,
                edited_sections=req.edited_sections,
            )
            return rec.model_dump()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/concepts/{concept_id:path}")
    async def get_okf_concept(
        concept_id: str,
        tenant_id: str = "enterprise_default",
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        rec = await svc.get_concept(
            tenant_id=tenant,
            concept_id=concept_id,
            caller_acl_groups=acls,
        )
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Concept not found: {concept_id}")
        return rec.model_dump()

    @app.get("/v1/concept-conflicts")
    async def list_okf_concept_conflicts(
        tenant_id: str = "enterprise_default",
        status: str | None = None,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> list[dict[str, Any]]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, tenant_id)
        acls = enforcer.enforce_acl_groups(p, None)
        confs = await svc.list_concept_conflicts(
            tenant_id=tenant,
            status=status,
            caller_acl_groups=acls,
        )
        return [c.model_dump() for c in confs]

    @app.post("/v1/concept-conflicts/{conflict_id}/resolve")
    async def resolve_okf_concept_conflict(
        conflict_id: str,
        req: ResolveConceptConflictRequest,
        principal: AuthPrincipal | None = Depends(get_principal),
    ) -> dict[str, Any]:
        p = unwrap_principal(principal)
        tenant = enforcer.enforce_tenant(p, req.tenant_id)
        try:
            resolved = await svc.resolve_concept_conflict(
                tenant_id=tenant,
                conflict_id=conflict_id,
                action=req.action,
                note=req.note,
            )
            return resolved.model_dump()
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
