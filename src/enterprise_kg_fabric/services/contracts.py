from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any, Protocol, runtime_checkable

from ..auth import AuthEnforcer, get_current_principal
from ..models import (
    DLQFailedChunkRecord,
    EnterpriseCompiledTBox,
    HydrationReport,
    KGGraphBuildReport,
    OntologyCompatibilityReport,
    OntologyInductionReport,
    RawDocumentInput,
    SyncJobRecord,
    VectorChunkRecord,
)

try:
    from opentelemetry import trace as _otel_trace

    _TRACER = _otel_trace.get_tracer("enterprise-kg-ontology-fabric")
except ImportError:
    _TRACER = None


def otel_span(name: str):
    if _TRACER is not None:
        return _TRACER.start_as_current_span(name)
    return nullcontext()


class ServiceSecurityGuard:
    """Shared contextvars AuthPrincipal guard injected into all three bounded-context services."""

    def __init__(self, enforcer: AuthEnforcer | None = None) -> None:
        self.enforcer = enforcer or AuthEnforcer()

    def enforce_principal(
        self,
        tenant_id: str,
        requested_acls: list[str] | None = None,
        required_role: str | None = None,
    ) -> tuple[str, list[str] | None]:
        principal = get_current_principal()
        if principal is None:
            return tenant_id, requested_acls
        if required_role:
            self.enforcer.require_role(principal, required_role)
        safe_tenant = self.enforcer.enforce_tenant(principal, tenant_id)
        safe_acls = self.enforcer.enforce_acl_groups(principal, requested_acls)
        return safe_tenant, safe_acls

    def require_role(self, role: str) -> None:
        principal = get_current_principal()
        if principal is not None:
            self.enforcer.require_role(principal, role)

    def require_platform_admin(self) -> None:
        self.enforcer.require_platform_admin(get_current_principal())

    @staticmethod
    def current_actor(default_actor: str = "system") -> str:
        principal = get_current_principal()
        return principal.subject if principal is not None else default_actor


@runtime_checkable
class OntologyGovernanceContract(Protocol):
    """Explicit contract exposed by OntologyGovernanceService to Ingestion/Build and Query services."""

    async def load_or_get_tbox(
        self, tenant_id: str = "enterprise_default"
    ) -> EnterpriseCompiledTBox: ...

    def get_tbox(self, tenant_id: str = "enterprise_default") -> EnterpriseCompiledTBox: ...

    async def save_and_publish_tbox(self, tbox: EnterpriseCompiledTBox) -> None: ...

    async def induce_and_align_ontology(
        self,
        tenant_id: str = "enterprise_default",
        tbox_version: str = "1.0.0",
        kb_ids: list[str] | None = None,
    ) -> tuple[EnterpriseCompiledTBox, OntologyInductionReport]: ...

    async def induce_ontology_from_pages(
        self,
        tenant_id: str,
        pages: Sequence[Any],
        texts: Any,
        budget: Any = None,
        *,
        tbox_version: str = "1.0.0",
    ) -> tuple[EnterpriseCompiledTBox, OntologyInductionReport]: ...

    def assess_ontology_compatibility(
        self,
        old_tbox: EnterpriseCompiledTBox,
        new_tbox: EnterpriseCompiledTBox,
        relinked_classes: dict[str, str] | None = None,
        relinked_relations: dict[str, str] | None = None,
        force_global_rebuild: bool = False,
    ) -> OntologyCompatibilityReport: ...

    def evict_tenant_cache(self, tenant_id: str) -> None: ...


@runtime_checkable
class IngestionAndBuildContract(Protocol):
    """Explicit contract exposed by GraphIngestionAndBuildService to Governance and Query services."""

    async def hydrate_from_registered_legacy_kbs(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
    ) -> HydrationReport: ...

    async def ingest_raw_documents(
        self,
        documents: Sequence[RawDocumentInput],
        native_kb_dim: int = 768,
    ) -> list[VectorChunkRecord]: ...

    async def delete_document(self, tenant_id: str, kb_id: str, doc_id: str) -> dict[str, Any]: ...

    async def build_or_update_knowledge_graph(
        self,
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        **kwargs: Any,
    ) -> KGGraphBuildReport: ...

    async def submit_async_build_job(
        self,
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        validate_shacl: bool = True,
        **params: Any,
    ) -> SyncJobRecord: ...

    @property
    def jobs(self) -> Any: ...

    def list_dlq_records(self, tenant_id: str | None = None) -> list[DLQFailedChunkRecord]: ...

    async def list_dlq_records_async(
        self, tenant_id: str | None = None
    ) -> list[DLQFailedChunkRecord]: ...

    def sync_worker_status(self) -> dict[str, Any]: ...

    def get_operational_counts(self) -> dict[str, Any]: ...


@runtime_checkable
class ClusterIndexSyncContract(Protocol):
    """Explicit notification contract exposed by GraphQueryAndRetrievalService to Ingestion/Build."""

    def invalidate_cluster_cache(self, tenant_id: str) -> None: ...
    async def topics_changed(self, tenant_id: str) -> None: ...

    async def update_clusters_if_built(self, tenant_id: str, kb_id: str) -> None: ...

    async def resync_cluster_acls(
        self, tenant_id: str, changed: set[str], chunk_acl_map: dict[str, list[str]]
    ) -> None: ...

    def evict_tenant_telemetry(self, tenant_id: str) -> None: ...
