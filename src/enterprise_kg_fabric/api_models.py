from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .auth import AuthPrincipal
from .models import (
    EvalTestCase,
    OntologyClassDef,
    OntologyRelationDef,
    RawDocumentInput,
    VectorChunkRecord,
    VectorKBRegistration,
)


class BatchKBRegistrationRequest(BaseModel):
    registrations: list[VectorKBRegistration]


class SyncLegacyKBsRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_ids: list[str] | None = None


class HydrateKBChunksRequest(BaseModel):
    chunks: list[VectorChunkRecord]


class BatchRawDocumentIngestRequest(BaseModel):
    documents: list[RawDocumentInput]
    native_kb_dim: int = 768


class InduceOntologyRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    tbox_version: str = "1.0.0"
    kb_ids: list[str] | None = None


class BuildGraphRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    incremental: bool = True
    validate_shacl: bool = True
    allow_dynamic_emergent: bool = True
    kb_ids: list[str] | None = None
    max_chunks: int | None = None
    max_chunks_per_kb: int | None = None
    wait: bool = False
    idempotency_key: str | None = None
    extraction_version: str | None = None
    verifier_mode: str | None = None
    page_selection: Literal["scored", "all"] | None = None
    llm_budget: int | None = Field(default=None, ge=0)
    max_chunks_per_page: int = Field(default=12, ge=1, le=500)
    scope: Literal["all", "graph", "okf"] = Field(
        default="all", description="graph: ontology and facts. okf: cited concepts only. all: both."
    )
    if_busy: Literal["refuse", "queue"] = Field(
        default="refuse",
        description=(
            "Only for /v1/jobs/build. refuse: 409 if the tenant already has a job. queue: wait in line, "
            "and try again after an error."
        ),
    )
    priority: int = Field(default=0, ge=0, le=9, description="Only for /v1/jobs/build. Higher runs first.")

    def job_params(self) -> dict[str, Any]:
        """Every build setting, for a job that runs later or in another process."""
        return self.model_dump(exclude={"tenant_id", "wait", "if_busy", "priority"}, exclude_none=True)


class ResolveHeldFactRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    action: str = Field(..., description="'approve' or 'reject'")
    review_note: str = ""


class ReconcileBuildSagasRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    stale_timeout_sec: float = Field(default=60.0, ge=0.0)
    include_recent_incomplete: bool = False


class InvalidateWatermarksRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_ids: list[str] | None = None
    domain_paths: list[str] | None = None
    lexical_terms: list[str] | None = None
    chunk_ids: list[str] | None = None


class PromoteOntologyRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    min_confidence: float = Field(default=0.80, ge=0.0, le=1.0)


class McpToolCallRestRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class RunEvalSuiteRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    cases: list[EvalTestCase]


class EvaluateRouterRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    cases: list[dict[str, Any]] | None = None
    min_confidence: float = Field(default=0.60, ge=0.0, le=1.0)


class DbtManifestIngestionRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_id: str = "kb_dbt_catalog"
    manifest: dict[str, Any]
    default_acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    auto_build_graph: bool = True
    induce_domain_ontology: bool = False


class SeedOntologyRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    classes: list[OntologyClassDef] = Field(default_factory=list)
    relations: list[OntologyRelationDef] = Field(default_factory=list)
    reason: str = ""


class RebuildChunkClustersRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_ids: list[str] | None = None
    target_cluster_size: int = Field(default=50, ge=5, le=5000)
    summarize_with_llm: bool = False
    incremental: bool = False


class ClusterSearchRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    query: str
    top_k: int = Field(default=5, ge=1, le=50)
    kb_filter: list[str] | None = None
    caller_acl_groups: list[str] | None = None
    include_chunks: int = Field(default=0, ge=0, le=20)


class RefreshCommunitiesRequest(BaseModel):
    tenant_id: str = "enterprise_default"


class WarmupRequest(BaseModel):
    tenant_ids: list[str] | None = None


class ACLGrantItem(BaseModel):
    kb_id: str
    acl_groups: list[str]
    doc_id: str | None = None
    table_fqn: str | None = None


class ACLGrantSyncRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    grants: list[ACLGrantItem]
    refresh_communities: bool = False


class CloseOntologyProposalRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    reason: str = ""


class ReviewConceptRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    action: Literal["approve", "reject", "edit"]
    note: str = ""
    edited_sections: list[dict[str, Any]] | None = None


class ResolveConceptConflictRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    action: Literal["resolve", "accept"] = "resolve"
    note: str = ""


def unwrap_principal(value: Any) -> AuthPrincipal | None:
    return value if isinstance(value, AuthPrincipal) else None
