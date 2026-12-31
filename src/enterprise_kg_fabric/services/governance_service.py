from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Sequence
from contextlib import asynccontextmanager
from typing import Any

import yaml

from ..adapters.graph_stores import InMemoryOpenCypherGraphEmulator, PropertyGraphStorePort
from ..adapters.pgvector_store import InMemoryPgVectorStoreEmulator, PgVectorStorePort
from ..auth import get_current_principal
from ..catalog_ingestor import CatalogIngestionRequest, DataPlatformCatalogIngestor
from ..domain_packs import DomainRulePack, resolve_domain_pack
from ..graph_analytics import _is_acl_allowed
from ..models import (
    SHARED_TENANT_ID,
    EnterpriseCompiledTBox,
    OntologyAuditEntry,
    OntologyClassDef,
    OntologyCompatibilityMode,
    OntologyCompatibilityReport,
    OntologyConceptReviewRequest,
    OntologyInductionReport,
    OntologyRelationDef,
    OntologyStatus,
    RetrievedChunkContext,
    VectorChunkRecord,
    domain_matches_filter,
    normalize_domain_path,
    utc_now_iso,
    RawDocumentInput,
)
from ..okf_bundles import (
    OKFBundleExportResponse,
    OKFBundleIngestionReport,
    OKFBundleIngestionRequest,
    compile_okf_bundle,
    export_okf_bundle_files,
    list_builtin_okf_bundles,
    load_okf_bundle_files,
    pack_okf_bundle_zip_bytes,
)
from ..ontology_files import (
    definitions_without_a_file,
    keep_file_definitions,
    propose_ontology_files,
    refuse_change_to_file_definition,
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
from ..ontology_inducer import AutomatedOntologyInducer, OWLSHACLCompiler
from ..ossie import exchange_to_ossie
from ..schema_ontology_inducer import (
    RelationalSchemaOntologyInducer,
    SchemaOntologyInductionRequest,
    SchemaOntologyInductionResult,
)
from ..source_records import graph_for
from ..vector_clustering import (
    EmbeddingProvider,
    SemanticFeatureHashEmbeddingProvider,
    run_blocking,
)
from .contracts import IngestionAndBuildContract, ServiceSecurityGuard, otel_span


def _humanize_ontology_terms(names: Sequence[str]) -> list[str]:
    """Derives lowercase lexical surface probes (>= 3 chars) from PascalCase/UPPER_SNAKE concept names and synonyms."""
    terms: list[str] = []
    seen: set[str] = set()
    for raw in names:
        s = str(raw or "").strip()
        if not s:
            continue
        variants = [
            s.lower(),
            re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", s).replace("_", " ").replace("-", " ").lower().strip(),
        ]
        for v in variants:
            v_clean = re.sub(r"\s+", " ", v).strip()
            if len(v_clean) >= 3 and v_clean not in seen:
                seen.add(v_clean)
                terms.append(v_clean)
    return terms


def _bump_major_epoch(epoch: str) -> str:
    parts = str(epoch or "1.0.0").split(".")
    if parts and parts[0].isdigit():
        return f"{int(parts[0]) + 1}.0.0"
    return f"{epoch}_next"


class OntologyGovernanceService:
    """
    Bounded-context service owning Ontology (TBox) Induction, Governance Review, Proposals,
    Blast-Radius Analysis, ODCS/OSI Data Contracts, OKF v0.2/v0.3 Bundles, and
    Ontology Schema Compatibility & Targeted Watermark Invalidation.
    """

    def __init__(
        self,
        vector_store: PgVectorStorePort | None = None,
        graph_store: PropertyGraphStorePort | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        ontology_inducer: AutomatedOntologyInducer | None = None,
        security: ServiceSecurityGuard | None = None,
        ingestion_contract: IngestionAndBuildContract | None = None,
        canonical_embedding_dim: int = 256,
        domain_pack: DomainRulePack | str | None = None,
        induction_sample_pool_per_kb: int = 2000,
    ) -> None:
        self.canonical_dim = canonical_embedding_dim
        self.embedding_provider = embedding_provider or SemanticFeatureHashEmbeddingProvider(
            default_dim=canonical_embedding_dim
        )
        self.vector_store = vector_store or InMemoryPgVectorStoreEmulator(
            embedding_provider=self.embedding_provider,
            canonical_dim=canonical_embedding_dim,
        )
        self.graph_store = graph_store or InMemoryOpenCypherGraphEmulator()
        self.domain_pack = resolve_domain_pack(domain_pack)
        self.ontology_inducer = ontology_inducer or AutomatedOntologyInducer(
            embedding_provider=self.embedding_provider,
            domain_pack=self.domain_pack,
        )
        self.security = security or ServiceSecurityGuard()
        self._ingestion: IngestionAndBuildContract | None = ingestion_contract
        self.induction_sample_pool_per_kb = induction_sample_pool_per_kb
        self._tboxes: dict[str, EnterpriseCompiledTBox] = {}
        self._proposal_locks: dict[str, asyncio.Lock] = {}

    def bind_ingestion_contract(self, contract: IngestionAndBuildContract) -> None:
        self._ingestion = contract

    def evict_tenant_cache(self, tenant_id: str) -> None:
        self._tboxes.pop(tenant_id, None)

    async def load_or_get_tbox(
        self, tenant_id: str = "enterprise_default"
    ) -> EnterpriseCompiledTBox:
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

    async def save_and_publish_tbox(self, tbox: EnterpriseCompiledTBox) -> None:
        self._tboxes[tbox.tenant_id] = tbox
        await self.vector_store.save_tbox(tbox)
        await self.graph_store.persist_ontology_tbox(tbox)

    # -------------------------------------------------------------------------
    # Ontology Compatibility Assessment & Targeted Watermark Invalidation
    # -------------------------------------------------------------------------

    def assess_ontology_compatibility(
        self,
        old_tbox: EnterpriseCompiledTBox,
        new_tbox: EnterpriseCompiledTBox,
        relinked_classes: dict[str, str] | None = None,
        relinked_relations: dict[str, str] | None = None,
        force_global_rebuild: bool = False,
    ) -> OntologyCompatibilityReport:
        """
        Decouples TBox governance version bumps (`1.0.0 -> 1.1.0`) from blanket corpus re-extraction:
          - `COMPATIBLE_NO_REBUILD`: metadata/description edits, approving quarantined concepts (updated
            in-place in Neo4j), deprecating concepts in-place, or merging/relinking concepts in-place.
          - `ADDITIVE_TARGETED`: new APPROVED classes, new APPROVED predicates, or new synonyms -> keeps
            `extraction_schema_epoch` stable and invalidates ONLY chunks matching the added vocabulary/domain.
          - `BREAKING_GLOBAL`: un-relinked deletion of an APPROVED class/predicate, narrowing an APPROVED
            predicate's domain/range constraints, or `force_global_rebuild=True` -> bumps `extraction_schema_epoch`.
        """
        c_relinks = dict(relinked_classes or {})
        r_relinks = dict(relinked_relations or {})

        breaking_removed_classes: list[str] = []
        for cname, cdef in old_tbox.classes.items():
            if cdef.status == OntologyStatus.APPROVED and cname not in new_tbox.classes:
                norm = cname.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
                if cname not in c_relinks and norm not in new_tbox.class_alias_to_canonical:
                    breaking_removed_classes.append(cname)

        breaking_removed_relations: list[str] = []
        narrowed_predicates: list[str] = []
        for rname, rdef in old_tbox.relations.items():
            if rdef.status != OntologyStatus.APPROVED:
                continue
            if rname not in new_tbox.relations:
                norm_r = rname.strip().upper().replace(" ", "_").replace("-", "_")
                if rname not in r_relinks and norm_r not in new_tbox.relation_alias_to_canonical:
                    breaking_removed_relations.append(rname)
                continue
            new_r = new_tbox.relations[rname]
            if new_r.status == OntologyStatus.DEPRECATED:
                continue
            if rdef.domain_classes and new_r.domain_classes:
                old_dom_mapped = {c_relinks.get(c, c) for c in rdef.domain_classes}
                if not old_dom_mapped.issubset(set(new_r.domain_classes)):
                    narrowed_predicates.append(rname)
            elif not rdef.domain_classes and new_r.domain_classes:
                narrowed_predicates.append(rname)
            if rdef.range_classes and new_r.range_classes:
                old_rng_mapped = {c_relinks.get(c, c) for c in rdef.range_classes}
                if not old_rng_mapped.issubset(set(new_r.range_classes)):
                    if rname not in narrowed_predicates:
                        narrowed_predicates.append(rname)
            elif not rdef.range_classes and new_r.range_classes:
                if rname not in narrowed_predicates:
                    narrowed_predicates.append(rname)

        added_classes: list[str] = []
        added_aliases: list[str] = []
        targeted_domains: set[str] = set()
        targeted_kbs: set[str] = set()
        raw_terms: list[str] = []

        relink_sources_low = {k.lower() for k in c_relinks} | {k.lower() for k in r_relinks}
        for cname, cdef in new_tbox.classes.items():
            if cdef.status != OntologyStatus.APPROVED:
                continue
            if cname not in old_tbox.classes:
                added_classes.append(cname)
                raw_terms.extend([cname, *cdef.synonyms])
                if cdef.domain_path:
                    targeted_domains.add(cdef.domain_path)
                targeted_kbs.update(cdef.source_kb_ids)
            else:
                old_syns = {s.lower() for s in old_tbox.classes[cname].synonyms}
                new_syns = [
                    s
                    for s in cdef.synonyms
                    if s.lower() not in old_syns and s.lower() not in relink_sources_low
                ]
                if new_syns:
                    added_aliases.extend(new_syns)
                    raw_terms.extend(new_syns)
                    if cdef.domain_path:
                        targeted_domains.add(cdef.domain_path)

        added_relations: list[str] = []
        for rname, rdef in new_tbox.relations.items():
            if rdef.status != OntologyStatus.APPROVED:
                continue
            if rname not in old_tbox.relations:
                added_relations.append(rname)
                raw_terms.extend([rname, *rdef.synonyms])
                if rdef.domain_path:
                    targeted_domains.add(rdef.domain_path)
                targeted_kbs.update(rdef.source_kb_ids)
            else:
                old_rsyns = {s.lower() for s in old_tbox.relations[rname].synonyms}
                new_rsyns = [
                    s
                    for s in rdef.synonyms
                    if s.lower() not in old_rsyns and s.lower() not in relink_sources_low
                ]
                if new_rsyns:
                    added_aliases.extend(new_rsyns)
                    raw_terms.extend(new_rsyns)
                    if rdef.domain_path:
                        targeted_domains.add(rdef.domain_path)

        old_epoch = old_tbox.extraction_schema_epoch or "1.0.0"
        if (
            force_global_rebuild
            or breaking_removed_classes
            or breaking_removed_relations
            or narrowed_predicates
        ):
            new_epoch = _bump_major_epoch(old_epoch)
            reasons = []
            if force_global_rebuild:
                reasons.append("force_global_rebuild=True")
            if breaking_removed_classes:
                reasons.append(f"unrelinked removed classes={breaking_removed_classes}")
            if breaking_removed_relations:
                reasons.append(f"unrelinked removed relations={breaking_removed_relations}")
            if narrowed_predicates:
                reasons.append(f"narrowed domain/range on predicates={narrowed_predicates}")
            return OntologyCompatibilityReport(
                tenant_id=new_tbox.tenant_id,
                old_tbox_version=old_tbox.version,
                new_tbox_version=new_tbox.version,
                old_schema_epoch=old_epoch,
                new_schema_epoch=new_epoch,
                compatibility_mode=OntologyCompatibilityMode.BREAKING_GLOBAL,
                reason=f"Breaking structural ontology change ({'; '.join(reasons)}); bumped extraction_schema_epoch {old_epoch} -> {new_epoch}.",
                added_classes=sorted(added_classes),
                added_relations=sorted(added_relations),
                added_aliases=sorted(set(added_aliases)),
                breaking_removed_classes=sorted(breaking_removed_classes),
                breaking_removed_relations=sorted(breaking_removed_relations),
                narrowed_predicates=sorted(narrowed_predicates),
            )

        if added_classes or added_relations or added_aliases:
            lex_terms = _humanize_ontology_terms(raw_terms)
            return OntologyCompatibilityReport(
                tenant_id=new_tbox.tenant_id,
                old_tbox_version=old_tbox.version,
                new_tbox_version=new_tbox.version,
                old_schema_epoch=old_epoch,
                new_schema_epoch=old_epoch,
                compatibility_mode=OntologyCompatibilityMode.ADDITIVE_TARGETED,
                reason=(
                    f"Additive vocabulary evolution (+{len(added_classes)} classes, "
                    f"+{len(added_relations)} relations, +{len(set(added_aliases))} aliases); "
                    f"preserved global extraction_schema_epoch={old_epoch} with targeted watermark invalidation."
                ),
                added_classes=sorted(added_classes),
                added_relations=sorted(added_relations),
                added_aliases=sorted(set(added_aliases)),
                targeted_domain_paths=sorted(targeted_domains),
                targeted_kb_ids=sorted(targeted_kbs),
                targeted_lexical_terms=lex_terms,
            )

        return OntologyCompatibilityReport(
            tenant_id=new_tbox.tenant_id,
            old_tbox_version=old_tbox.version,
            new_tbox_version=new_tbox.version,
            old_schema_epoch=old_epoch,
            new_schema_epoch=old_epoch,
            compatibility_mode=OntologyCompatibilityMode.COMPATIBLE_NO_REBUILD,
            reason=(
                "Metadata, governance-bucket promotion, or in-place graph relink only; "
                f"preserved extraction_schema_epoch={old_epoch} with 0 chunk watermarks invalidated."
            ),
        )

    async def apply_ontology_evolution(
        self,
        old_tbox: EnterpriseCompiledTBox,
        new_tbox: EnterpriseCompiledTBox,
        relinked_classes: dict[str, str] | None = None,
        relinked_relations: dict[str, str] | None = None,
        force_global_rebuild: bool = False,
    ) -> OntologyCompatibilityReport:
        compat = self.assess_ontology_compatibility(
            old_tbox=old_tbox,
            new_tbox=new_tbox,
            relinked_classes=relinked_classes,
            relinked_relations=relinked_relations,
            force_global_rebuild=force_global_rebuild,
        )
        new_tbox.extraction_schema_epoch = compat.new_schema_epoch
        if compat.compatibility_mode == OntologyCompatibilityMode.ADDITIVE_TARGETED:
            invalidated = await self.vector_store.invalidate_chunk_watermarks(
                tenant_id=new_tbox.tenant_id,
                lexical_terms=compat.targeted_lexical_terms or None,
                domain_paths=(
                    compat.targeted_domain_paths
                    if not compat.targeted_lexical_terms and compat.targeted_domain_paths
                    else None
                ),
                kb_ids=(
                    compat.targeted_kb_ids
                    if not compat.targeted_lexical_terms
                    and not compat.targeted_domain_paths
                    and compat.targeted_kb_ids
                    else None
                ),
            )
            compat.watermarks_invalidated = invalidated
        return compat

    async def check_proposal_compatibility(
        self, tenant_id: str, proposal_id: str
    ) -> OntologyCompatibilityReport:
        safe_tenant, safe_acls = self.security.enforce_principal(tenant_id, required_role="reader")
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None or self._proposal_hidden(prop, safe_acls):
            raise KeyError(f"Ontology proposal '{proposal_id}' not found for tenant '{safe_tenant}'.")
        base_tbox = await self.load_or_get_tbox(safe_tenant)
        merged_tbox, _ = rebase_proposal_onto_live(base_tbox, prop)
        return self.assess_ontology_compatibility(
            old_tbox=base_tbox,
            new_tbox=merged_tbox,
            relinked_classes=prop.pending_class_merges,
            relinked_relations=prop.pending_relation_merges,
        )

    # -------------------------------------------------------------------------
    # Induction, Seeding & Per-Concept Governance
    # -------------------------------------------------------------------------

    async def induce_and_align_ontology(
        self,
        tenant_id: str = "enterprise_default",
        tbox_version: str = "1.0.0",
        kb_ids: list[str] | None = None,
        seed_bundle: str | None = None,
    ) -> tuple[EnterpriseCompiledTBox, OntologyInductionReport]:
        with otel_span("kg_fabric.induce_and_align_ontology"):
            safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
            if self._ingestion is not None:
                await self._ingestion.hydrate_from_registered_legacy_kbs(
                    tenant_id=safe_tenant, kb_ids=kb_ids
                )
            registered_kbs = await self.vector_store.list_registered_kbs(tenant_id=safe_tenant)
            target_kb_ids = set(kb_ids) if kb_ids else {kb.kb_id for kb in registered_kbs}

            chunks_by_kb: dict[str, list[VectorChunkRecord]] = {}
            for kb in registered_kbs:
                if kb.kb_id not in target_kb_ids:
                    continue
                chks = await self.vector_store.fetch_kb_chunks(
                    kb.kb_id, only_unindexed_or_changed=False, tenant_id=safe_tenant
                )
                if len(chks) > self.induction_sample_pool_per_kb:
                    chks = sorted(chks, key=lambda c: c.content_sha256)[
                        : self.induction_sample_pool_per_kb
                    ]
                await self.vector_store.resolve_reference_text(chks, tenant_id=safe_tenant)
                if chks:
                    chunks_by_kb[kb.kb_id] = chks

            prior_tbox = await self.load_or_get_tbox(safe_tenant)
            seed_anchor: EnterpriseCompiledTBox | str | None = (
                seed_bundle
                if (seed_bundle and seed_bundle.strip())
                else (prior_tbox if (prior_tbox.classes or prior_tbox.relations) else None)
            )
            tbox, report = await run_blocking(
                self.ontology_inducer.induce_enterprise_tbox,
                chunks_by_kb,
                safe_tenant,
                tbox_version,
                seed_anchor,
            )
            self._carry_over_prior_tbox(tbox, prior_tbox)
            if prior_tbox.classes or prior_tbox.relations:
                await self.apply_ontology_evolution(prior_tbox, tbox)
            await self.save_and_publish_tbox(tbox)
            return tbox, report

    async def induce_ontology_from_pages(
        self,
        tenant_id: str,
        pages: Sequence[Any],
        texts: Any,
        budget: Any = None,
        *,
        tbox_version: str = "1.0.0",
    ) -> tuple[EnterpriseCompiledTBox, OntologyInductionReport]:
        """
        Clusters selected `PageRecord`s by top-level domain and runs `induce_from_clusters`
        within `budget`, merging into any prior TBox while preserving steward decisions.
        """
        from ..page_clusterer import cluster_pages

        with otel_span("kg_fabric.induce_ontology_from_pages"):
            safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
            page_list = list(pages)
            prior_tbox = await self.load_or_get_tbox(safe_tenant)
            if not page_list:
                return prior_tbox, OntologyInductionReport(
                    tenant_id=safe_tenant,
                    tbox_version=prior_tbox.version or tbox_version,
                    kbs_scanned=len(prior_tbox.covered_kb_ids),
                    total_chunks_across_kbs=0,
                    sampled_centroid_chunks=0,
                    sampling_compression_ratio=0.0,
                    raw_candidate_classes_discovered=0,
                    aligned_approved_classes=sum(
                        1 for c in prior_tbox.classes.values() if c.status == OntologyStatus.APPROVED
                    ),
                    quarantined_candidate_classes=sum(
                        1
                        for c in prior_tbox.classes.values()
                        if c.status == OntologyStatus.QUARANTINED_CANDIDATE
                    ),
                    raw_candidate_relations_discovered=0,
                    aligned_approved_relations=sum(
                        1 for r in prior_tbox.relations.values() if r.status == OntologyStatus.APPROVED
                    ),
                    quarantined_candidate_relations=sum(
                        1
                        for r in prior_tbox.relations.values()
                        if r.status == OntologyStatus.QUARANTINED_CANDIDATE
                    ),
                )

            def _embed_and_cluster() -> tuple[EnterpriseCompiledTBox, OntologyInductionReport]:
                text_map = texts if isinstance(texts, dict) else dict(texts or {})
                embed_inputs: list[str] = []
                for p in page_list:
                    comp = f"{p.kb_id}::{p.page_id}"
                    body = str(text_map.get(comp, text_map.get(p.page_id, "")) or "")
                    embed_inputs.append(f"{p.title}\n{body[:500]}".strip() or p.page_id)
                batch_fn = getattr(self.embedding_provider, "embed_batch", None)
                if callable(batch_fn):
                    vecs = batch_fn(embed_inputs)
                else:
                    vecs = [self.embedding_provider.embed_text(t) for t in embed_inputs]
                clusters = cluster_pages(page_list, vecs, target_size=8)
                seed_anchor = (
                    prior_tbox if (prior_tbox.classes or prior_tbox.relations) else None
                )
                return self.ontology_inducer.induce_from_clusters(
                    clusters,
                    page_list,
                    budget,
                    texts=text_map,
                    seed_tbox=seed_anchor,
                    tenant_id=safe_tenant,
                    tbox_version=prior_tbox.version or tbox_version,
                )

            tbox, report = await run_blocking(_embed_and_cluster)
            self._carry_over_prior_tbox(tbox, prior_tbox)
            if prior_tbox.classes or prior_tbox.relations:
                await self.apply_ontology_evolution(prior_tbox, tbox)
            await self.save_and_publish_tbox(tbox)
            return tbox, report

    @staticmethod
    def _carry_over_prior_tbox(
        new: EnterpriseCompiledTBox, prior: EnterpriseCompiledTBox | None
    ) -> None:
        if prior is None:
            return
        new.extraction_schema_epoch = prior.extraction_schema_epoch
        new.covered_kb_ids = sorted(set(new.covered_kb_ids) | set(prior.covered_kb_ids))
        new.induced_from_kb_count = max(new.induced_from_kb_count, len(new.covered_kb_ids))
        for name, cls_def in prior.classes.items():
            if name not in new.classes:
                new.classes[name] = cls_def.model_copy(deep=True)
            else:
                cur_c = new.classes[name]
                for kid in cls_def.source_kb_ids:
                    if kid not in cur_c.source_kb_ids:
                        cur_c.source_kb_ids.append(kid)
                cur_c.support_chunk_count = max(
                    cur_c.support_chunk_count, cls_def.support_chunk_count
                )
                for syn in cls_def.synonyms:
                    if syn not in cur_c.synonyms:
                        cur_c.synonyms.append(syn)
                if cls_def.status == OntologyStatus.APPROVED:
                    cur_c.status = OntologyStatus.APPROVED
                elif cls_def.status == OntologyStatus.DEPRECATED:
                    cur_c.status = OntologyStatus.DEPRECATED
        for name, rel_def in prior.relations.items():
            if name not in new.relations:
                new.relations[name] = rel_def.model_copy(deep=True)
            else:
                cur_r = new.relations[name]
                for kid in rel_def.source_kb_ids:
                    if kid not in cur_r.source_kb_ids:
                        cur_r.source_kb_ids.append(kid)
                cur_r.support_chunk_count = max(
                    cur_r.support_chunk_count, rel_def.support_chunk_count
                )
                for syn in rel_def.synonyms:
                    if syn not in cur_r.synonyms:
                        cur_r.synonyms.append(syn)
                if rel_def.status == OntologyStatus.APPROVED:
                    cur_r.status = OntologyStatus.APPROVED
                elif rel_def.status == OntologyStatus.DEPRECATED:
                    cur_r.status = OntologyStatus.DEPRECATED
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
        for entry in prior.audit_trail:
            concepts: dict[str, Any] = (
                new.classes if entry.concept_kind == "CLASS" else new.relations
            )
            aliases = (
                new.class_alias_to_canonical
                if entry.concept_kind == "CLASS"
                else new.relation_alias_to_canonical
            )
            if entry.action in status_for and entry.concept_name in concepts:
                concepts[entry.concept_name].status = status_for[entry.action]
            elif entry.action == "MERGE" and entry.target_name in concepts:
                concepts.pop(entry.concept_name, None)
                for alias, canon in list(aliases.items()):
                    if canon == entry.concept_name:
                        aliases[alias] = entry.target_name
        keep_file_definitions(new, prior)

    async def induce_ontology_from_schema(
        self,
        request: SchemaOntologyInductionRequest,
    ) -> SchemaOntologyInductionResult:
        with otel_span("kg_fabric.induce_ontology_from_schema"):
            safe_tenant, _ = self.security.enforce_principal(
                request.tenant_id, required_role="writer"
            )
            scoped_req = request.model_copy(update={"tenant_id": safe_tenant})

            base_tbox = await self.load_or_get_tbox(safe_tenant)
            prior_tbox = base_tbox.model_copy(deep=True)
            tbox = base_tbox.model_copy(deep=True)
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

            keep_file_definitions(tbox, prior_tbox)
            tbox.updated_at = utc_now_iso()
            await self.apply_ontology_evolution(prior_tbox, tbox)
            await self.save_and_publish_tbox(tbox)

            created_chunks = (
                await self._ingestion.ingest_raw_documents(docs)
                if (docs and self._ingestion is not None)
                else []
            )
            ind_res.chunks_created = len(created_chunks)

            if scoped_req.auto_build_graph and created_chunks and self._ingestion is not None:
                build_rep = await self._ingestion.build_or_update_knowledge_graph(
                    tenant_id=safe_tenant,
                    incremental=True,
                    kb_ids=sorted({c.kb_id for c in created_chunks}),
                )
                ind_res.graph_entities_total = build_rep.canonical_entities_after_er
                ind_res.graph_edges_total = build_rep.active_edges_upserted

            return ind_res

    async def seed_ontology(
        self,
        tenant_id: str,
        classes: Sequence[OntologyClassDef] = (),
        relations: Sequence[OntologyRelationDef] = (),
        reason: str = "",
    ) -> dict[str, Any]:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="admin")
        if not classes and not relations:
            raise ValueError("Provide at least one class or relation to seed.")
        loaded = await self.load_or_get_tbox(safe_tenant)
        prior_tbox = loaded.model_copy(deep=True)
        tbox = loaded.model_copy(deep=True)
        actor = self.security.current_actor("local_admin")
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

        refuse_change_to_file_definition(
            tbox, [c.class_name for c in classes], [r.predicate for r in relations]
        )
        for cls_def in classes:
            seeded = cls_def.model_copy(
                update={"status": OntologyStatus.APPROVED, "confidence": 1.0}
            )
            tbox.classes[seeded.class_name] = seeded
            for syn in [seeded.class_name, *seeded.synonyms]:
                norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
                tbox.class_alias_to_canonical[norm] = seeded.class_name
            _audit("CLASS", seeded.class_name)
        for rel_def in relations:
            unknown = [
                c
                for c in [*rel_def.domain_classes, *rel_def.range_classes]
                if c not in tbox.classes
            ]
            if unknown:
                raise ValueError(
                    f"Relation '{rel_def.predicate}' references unknown classes: {unknown}"
                )
            seeded_rel = rel_def.model_copy(
                update={"status": OntologyStatus.APPROVED, "confidence": 1.0}
            )
            tbox.relations[seeded_rel.predicate] = seeded_rel
            for syn in [seeded_rel.predicate, *seeded_rel.synonyms]:
                norm = syn.strip().upper().replace(" ", "_").replace("-", "_")
                tbox.relation_alias_to_canonical[norm] = seeded_rel.predicate
            _audit("RELATION", seeded_rel.predicate)

        tbox.updated_at = utc_now_iso()
        compat = await self.apply_ontology_evolution(prior_tbox, tbox)
        await self.save_and_publish_tbox(tbox)
        return {
            "tenant_id": safe_tenant,
            "new_tbox_version": tbox.version,
            "extraction_schema_epoch": tbox.extraction_schema_epoch,
            "compatibility_mode": compat.compatibility_mode.value,
            "watermarks_invalidated": compat.watermarks_invalidated,
            "classes_seeded": [c.class_name for c in classes],
            "relations_seeded": [r.predicate for r in relations],
        }

    async def promote_quarantined_ontology_concepts(
        self,
        tenant_id: str = "enterprise_default",
        min_confidence: float = 0.80,
    ) -> dict[str, Any]:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="admin")
        loaded = await self.load_or_get_tbox(safe_tenant)
        prior_tbox = loaded.model_copy(deep=True)
        tbox = loaded.model_copy(deep=True)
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

        compat: OntologyCompatibilityReport | None = None
        if promoted_classes or promoted_relations:
            parts = tbox.version.split(".")
            if len(parts) == 3 and parts[1].isdigit():
                tbox.version = f"{parts[0]}.{int(parts[1]) + 1}.0"
            actor = self.security.current_actor("local_admin")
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
            # In-place promotion updates existing quarantined entities/edges below — 0 watermarks invalidated!
            tbox.extraction_schema_epoch = prior_tbox.extraction_schema_epoch
            compat = OntologyCompatibilityReport(
                tenant_id=safe_tenant,
                old_tbox_version=prior_tbox.version,
                new_tbox_version=tbox.version,
                old_schema_epoch=prior_tbox.extraction_schema_epoch,
                new_schema_epoch=tbox.extraction_schema_epoch,
                compatibility_mode=OntologyCompatibilityMode.COMPATIBLE_NO_REBUILD,
                reason="Quarantined concepts promoted in-place in graph store; 0 chunk watermarks invalidated.",
            )
            await self.save_and_publish_tbox(tbox)
        else:
            self._tboxes[safe_tenant] = tbox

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

        if promoted_entities_list or promoted_edges_list:
            await self.graph_store.upsert_entities_and_bitemporal_edges(
                tenant_id=safe_tenant,
                entities=promoted_entities_list,
                edges=promoted_edges_list,
            )

        return {
            "tenant_id": safe_tenant,
            "new_tbox_version": tbox.version,
            "extraction_schema_epoch": tbox.extraction_schema_epoch,
            "compatibility_mode": (
                compat.compatibility_mode.value
                if compat is not None
                else OntologyCompatibilityMode.COMPATIBLE_NO_REBUILD.value
            ),
            "watermarks_invalidated": 0,
            "promoted_classes": promoted_classes,
            "promoted_relations": promoted_relations,
            "promoted_entities": len(promoted_entities_list),
            "promoted_edges": len(promoted_edges_list),
        }

    def export_ontology_turtle(self, tenant_id: str = "enterprise_default") -> str:
        return OWLSHACLCompiler.export_turtle(self.get_tbox(tenant_id))

    async def review_ontology_concept(
        self, req: OntologyConceptReviewRequest
    ) -> dict[str, Any]:
        safe_tenant, _ = self.security.enforce_principal(req.tenant_id, required_role="admin")
        loaded = await self.load_or_get_tbox(safe_tenant)
        prior_tbox = loaded.model_copy(deep=True)
        tbox = loaded.model_copy(deep=True)
        kind = req.concept_kind.strip().upper()
        action = req.action.strip().lower()
        if kind not in {"CLASS", "RELATION"}:
            raise ValueError("concept_kind must be 'CLASS' or 'RELATION'.")
        if action not in {"approve", "reject", "merge"}:
            raise ValueError("action must be 'approve', 'reject', or 'merge'.")

        refuse_change_to_file_definition(
            tbox,
            [req.concept_name] if kind == "CLASS" else [],
            [req.concept_name] if kind == "RELATION" else [],
        )
        actor = self.security.current_actor("local_admin")
        graph_items_updated = 0
        c_relinks: dict[str, str] = {}
        r_relinks: dict[str, str] = {}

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
                    c_relinks[req.concept_name] = req.relink_to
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
                c_relinks[req.concept_name] = req.target_name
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
                        raise ValueError(
                            f"Valid target relation required for relink_to: {req.relink_to}"
                        )
                    r_relinks[req.concept_name] = req.relink_to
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
                    raise ValueError(
                        f"Valid target_name relation required for merge: {req.target_name}"
                    )
                if req.target_name == req.concept_name:
                    raise ValueError("Cannot merge a relation into itself.")
                r_relinks[req.concept_name] = req.target_name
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
        # In-place approve/reject/merge already migrated live graph & entity embeddings -> keep schema epoch stable!
        tbox.extraction_schema_epoch = prior_tbox.extraction_schema_epoch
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
        await self.save_and_publish_tbox(tbox)
        return {
            "tenant_id": safe_tenant,
            "new_tbox_version": tbox.version,
            "extraction_schema_epoch": tbox.extraction_schema_epoch,
            "compatibility_mode": OntologyCompatibilityMode.COMPATIBLE_NO_REBUILD.value,
            "watermarks_invalidated": 0,
            "graph_items_updated": graph_items_updated,
            "audit_entry": entry.model_dump(),
        }

    async def get_ontology_audit_trail(
        self, tenant_id: str = "enterprise_default", limit: int = 100
    ) -> list[OntologyAuditEntry]:
        safe_tenant, acls = self.security.enforce_principal(tenant_id, None, required_role="reader")
        tbox = await self.load_or_get_tbox(safe_tenant)
        entries = [*tbox.audit_trail, *await self.concept_audit_entries(safe_tenant, acls, limit=limit)]
        return sorted(entries, key=lambda e: e.created_at, reverse=True)[:limit]

    async def concept_audit_entries(
        self, tenant_id: str, caller_acl_groups: list[str] | None, *, limit: int = 200
    ) -> list[OntologyAuditEntry]:
        """Reviews of OKF concepts and conflicts, without those whose concepts the caller may not see."""
        entries = await self.vector_store.list_concept_audit(tenant_id, limit=limit)
        if caller_acl_groups is None or not entries:
            return entries
        concepts = await self.vector_store.list_concepts(
            tenant_id, caller_acl_groups=caller_acl_groups, include_shared=False
        )
        visible = {c.concept_id for c in concepts}
        visible |= {
            cf.conflict_id
            for cf in await self.vector_store.list_concept_conflicts(tenant_id, include_shared=False)
            if set(cf.concept_ids) <= visible
        }
        return [e for e in entries if e.concept_name in visible]

    # -------------------------------------------------------------------------
    # Blast Radius, Draft Proposals, ODCS/OSI Data Contracts & OKF Bundles
    # -------------------------------------------------------------------------

    async def compute_ontology_blast_radius(
        self, request: OntologyBlastRadiusRequest
    ) -> OntologyBlastRadiusReport:
        safe_tenant, safe_acls = self.security.enforce_principal(
            request.tenant_id, request.caller_acl_groups, required_role="reader"
        )
        scoped_req = request.model_copy(
            update={"tenant_id": safe_tenant, "caller_acl_groups": safe_acls}
        )
        tbox = await self.load_or_get_tbox(safe_tenant)
        entities, active_edges = await self._concept_usage(
            safe_tenant, tbox, request.concept_kind, request.concept_name
        )
        shown = compute_blast_radius_from_graph(
            request=scoped_req, tbox=tbox, entities=entities, active_edges=active_edges
        )
        if safe_acls is None or not shown.safe_to_remove_without_relink:
            return shown
        full = compute_blast_radius_from_graph(
            request=scoped_req.model_copy(update={"caller_acl_groups": None}),
            tbox=tbox,
            entities=entities,
            active_edges=active_edges,
        )
        if full.safe_to_remove_without_relink:
            return shown
        return shown.model_copy(
            update={
                "safe_to_remove_without_relink": False,
                "recommended_action": "Relink to another concept before removing it.",
                "warning": f"'{shown.concept_name}' is used by assets outside your access; removing it needs a relink.",
            }
        )

    async def _concept_usage(
        self,
        tenant_id: str,
        tbox: EnterpriseCompiledTBox,
        concept_kind: str,
        concept_name: str,
    ) -> tuple[dict[str, Any], list[Any]]:
        cls_def = tbox.classes.get(concept_name) if concept_kind.upper() == "CLASS" else None
        return await self.graph_store.fetch_concept_usage_subgraph(
            tenant_id,
            concept_kind,
            concept_name,
            list(cls_def.synonyms) if cls_def else [],
        )

    async def _in_use(self, tenant_id: str, concept_kind: str, concept_name: str) -> bool:
        tbox = await self.load_or_get_tbox(tenant_id)
        entities, active_edges = await self._concept_usage(
            tenant_id, tbox, concept_kind, concept_name
        )
        report = compute_blast_radius_from_graph(
            request=OntologyBlastRadiusRequest(
                tenant_id=tenant_id,
                concept_kind=concept_kind,
                concept_name=concept_name,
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
        safe_tenant, _ = self.security.enforce_principal(
            request.tenant_id, required_role="writer"
        )
        actor = self.security.current_actor("local_writer")

        base_tbox = await self.load_or_get_tbox(safe_tenant)
        draft_tbox = base_tbox.model_copy(deep=True)
        source = request.source

        if request.induce_from_kbs:
            if self._ingestion is not None:
                await self._ingestion.hydrate_from_registered_legacy_kbs(
                    tenant_id=safe_tenant, kb_ids=request.kb_ids
                )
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
                    chks = sorted(chks, key=lambda c: c.content_sha256)[
                        : self.induction_sample_pool_per_kb
                    ]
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
        if safe_acls is None:
            return False
        if not _is_acl_allowed(proposal.acl_groups, safe_acls):
            return True
        return bool(proposal.staged_documents) and not any(
            _is_acl_allowed(d.acl_groups, safe_acls) for d in proposal.staged_documents
        )

    @staticmethod
    def _filter_proposal_staged_docs(
        proposal: OntologyProposalRecord, safe_acls: list[str] | None
    ) -> OntologyProposalRecord:
        if safe_acls is None or not proposal.staged_documents:
            return proposal
        filtered = [d for d in proposal.staged_documents if _is_acl_allowed(d.acl_groups, safe_acls)]
        return proposal.model_copy(update={"staged_documents": filtered})

    async def list_ontology_proposals(
        self,
        tenant_id: str = "enterprise_default",
        status: str | None = None,
        caller_acl_groups: list[str] | None = None,
    ) -> list[OntologyProposalRecord]:
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        proposals = await self.vector_store.list_ontology_proposals(safe_tenant, status=status)
        return [
            self._filter_proposal_staged_docs(p, safe_acls)
            for p in proposals
            if not self._proposal_hidden(p, safe_acls)
        ]

    async def get_ontology_proposal(
        self,
        tenant_id: str,
        proposal_id: str,
        caller_acl_groups: list[str] | None = None,
    ) -> OntologyProposalRecord | None:
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None or self._proposal_hidden(prop, safe_acls):
            return None
        return self._filter_proposal_staged_docs(prop, safe_acls)

    async def get_ontology_proposal_diff(
        self,
        tenant_id: str,
        proposal_id: str,
        caller_acl_groups: list[str] | None = None,
    ) -> OntologyTBoxDiff:
        prop = await self.get_ontology_proposal(
            tenant_id, proposal_id, caller_acl_groups=caller_acl_groups
        )
        if prop is None:
            raise KeyError(
                f"Ontology proposal '{proposal_id}' not found for tenant '{tenant_id}'."
            )
        base_tbox = await self.load_or_get_tbox(prop.tenant_id)
        return compute_tbox_diff(base_tbox, prop)

    @asynccontextmanager
    async def _proposal_lock(self, tenant_id: str):  # type: ignore[no-untyped-def]
        import hashlib

        lock = self._proposal_locks.setdefault(tenant_id, asyncio.Lock())
        key = int.from_bytes(hashlib.sha256(f"proposal:{tenant_id}".encode()).digest()[:7], "big")
        async with lock:
            while not await self.vector_store.try_acquire_advisory_lock(key):
                await asyncio.sleep(0.05)
            try:
                yield
            finally:
                await self.vector_store.release_advisory_lock(key)

    async def comment_on_ontology_proposal(
        self, proposal_id: str, request: CommentOntologyProposalRequest
    ) -> dict[str, Any]:
        safe_tenant, _ = self.security.enforce_principal(request.tenant_id, required_role="writer")
        async with self._proposal_lock(safe_tenant):
            return await self._comment_on_ontology_proposal(proposal_id, request)

    async def _comment_on_ontology_proposal(
        self, proposal_id: str, request: CommentOntologyProposalRequest
    ) -> dict[str, Any]:
        safe_tenant, safe_acls = self.security.enforce_principal(
            request.tenant_id, required_role="writer"
        )
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None or self._proposal_hidden(prop, safe_acls):
            raise KeyError(
                f"Ontology proposal '{proposal_id}' not found for tenant '{safe_tenant}'."
            )
        if prop.status != OntologyProposalStatus.OPEN:
            raise ValueError(
                f"Proposal '{proposal_id}' has status '{prop.status.value}' and can no longer be revised."
            )
        actor = self.security.current_actor("local_writer")
        cmt = apply_comment_and_revise_proposal(prop, request, author=actor)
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
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        async with self._proposal_lock(safe_tenant):
            return await self._close_ontology_proposal(safe_tenant, proposal_id, reason)

    async def _close_ontology_proposal(
        self, tenant_id: str, proposal_id: str, reason: str = ""
    ) -> OntologyProposalRecord:
        safe_tenant, safe_acls = self.security.enforce_principal(tenant_id, required_role="writer")
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None or self._proposal_hidden(prop, safe_acls):
            raise KeyError(
                f"Ontology proposal '{proposal_id}' not found for tenant '{safe_tenant}'."
            )
        if prop.status != OntologyProposalStatus.OPEN:
            raise ValueError(f"Proposal '{proposal_id}' is already '{prop.status.value}'.")
        actor = self.security.current_actor("local_writer")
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
        safe_tenant, _ = self.security.enforce_principal(request.tenant_id, required_role="admin")
        async with self._proposal_lock(safe_tenant):
            return await self._merge_ontology_proposal(proposal_id, request)

    async def _merge_ontology_proposal(
        self, proposal_id: str, request: MergeOntologyProposalRequest
    ) -> dict[str, Any]:
        safe_tenant, safe_acls = self.security.enforce_principal(
            request.tenant_id, required_role="admin"
        )
        prop = await self.vector_store.get_ontology_proposal(safe_tenant, proposal_id)
        if prop is None:
            raise KeyError(
                f"Ontology proposal '{proposal_id}' not found for tenant '{safe_tenant}'."
            )
        if prop.status == OntologyProposalStatus.MERGED and prop.staged_ingest_pending:
            return await self._ingest_merged_proposal_documents(prop, request)
        if prop.status != OntologyProposalStatus.OPEN:
            raise ValueError(
                f"Proposal '{proposal_id}' has status '{prop.status.value}' and cannot be merged."
            )
        if request.ingest_staged_documents and prop.staged_documents:
            self.security.require_role("writer")

        base_tbox = await self.load_or_get_tbox(safe_tenant)
        prior_tbox = base_tbox.model_copy(deep=True)
        diff = compute_tbox_diff(base_tbox, prop)

        class_relinks = {**prop.pending_class_merges, **request.relink_classes}
        rel_relinks = {**prop.pending_relation_merges, **request.relink_relations}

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
            entities, active_edges = await self._concept_usage(
                safe_tenant, base_tbox, "CLASS", dep_cls
            )
            br_req = OntologyBlastRadiusRequest(
                tenant_id=safe_tenant,
                concept_kind="CLASS",
                concept_name=dep_cls,
                proposed_action="merge" if tgt else "deprecate",
                target_name=tgt,
                caller_acl_groups=None,
            )
            br = compute_blast_radius_from_graph(
                br_req, tbox=base_tbox, entities=entities, active_edges=active_edges
            )
            shown = (
                br
                if safe_acls is None
                else compute_blast_radius_from_graph(
                    br_req.model_copy(update={"caller_acl_groups": safe_acls}),
                    tbox=base_tbox,
                    entities=entities,
                    active_edges=active_edges,
                )
            )
            blast_reports.append(shown.model_dump())
            if not br.safe_to_remove_without_relink and not tgt and not request.force:
                raise ValueError(
                    f"Destructive deprecate blocked: '{dep_cls}' is in use. {shown.warning} "
                    f"Provide `relink_classes={{'{dep_cls}': '<TargetClass>'}}` or `force=True`."
                )

        for dep_rel in diff.deprecated_relations:
            tgt_r = rel_relinks.get(dep_rel)
            entities, active_edges = await self._concept_usage(
                safe_tenant, base_tbox, "RELATION", dep_rel
            )
            br_req = OntologyBlastRadiusRequest(
                tenant_id=safe_tenant,
                concept_kind="RELATION",
                concept_name=dep_rel,
                proposed_action="merge" if tgt_r else "deprecate",
                target_name=tgt_r,
                caller_acl_groups=None,
            )
            br = compute_blast_radius_from_graph(
                br_req, tbox=base_tbox, entities=entities, active_edges=active_edges
            )
            shown = (
                br
                if safe_acls is None
                else compute_blast_radius_from_graph(
                    br_req.model_copy(update={"caller_acl_groups": safe_acls}),
                    tbox=base_tbox,
                    entities=entities,
                    active_edges=active_edges,
                )
            )
            blast_reports.append(shown.model_dump())
            if not br.safe_to_remove_without_relink and not tgt_r and not request.force:
                raise ValueError(
                    f"Destructive deprecate blocked: '{dep_rel}' is in use. {shown.warning} "
                    f"Provide `relink_relations={{'{dep_rel}': '<TargetPredicate>'}}` or `force=True`."
                )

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

        parts = merged_tbox.version.split(".")
        if len(parts) == 3 and parts[1].isdigit():
            merged_tbox.version = f"{parts[0]}.{int(parts[1]) + 1}.0"
        merged_tbox.updated_at = utc_now_iso()

        actor = self.security.current_actor("local_admin")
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
                cnt_map = (
                    merged_tbox.classes
                    if item.concept_kind == "CLASS"
                    else merged_tbox.relations
                )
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

        compat = await self.apply_ontology_evolution(
            prior_tbox,
            merged_tbox,
            relinked_classes=class_relinks,
            relinked_relations=rel_relinks,
        )
        await self.save_and_publish_tbox(merged_tbox)

        prop.status = OntologyProposalStatus.MERGED
        prop.merged_by = actor
        prop.merged_tbox_version = merged_tbox.version
        prop.updated_at = utc_now_iso()
        prop.staged_ingest_pending = bool(
            request.ingest_staged_documents and prop.staged_documents
        )
        await self.vector_store.save_ontology_proposal(prop)

        result = await self._ingest_merged_proposal_documents(prop, request)
        result.update(
            changes_applied=diff.total_changes,
            relinked_graph_items=relinked_graph_items,
            blast_radius_checks=blast_reports,
            extraction_schema_epoch=merged_tbox.extraction_schema_epoch,
            compatibility_mode=compat.compatibility_mode.value,
            watermarks_invalidated=compat.watermarks_invalidated,
        )
        return result

    async def _ingest_merged_proposal_documents(
        self, prop: OntologyProposalRecord, request: MergeOntologyProposalRequest
    ) -> dict[str, Any]:
        docs = prop.staged_documents if prop.staged_ingest_pending else []
        if docs:
            self.security.require_role("writer")
            await self._remove_documents(prop.tenant_id, prop.staged_removals)
        created = (
            await self._ingestion.ingest_raw_documents(docs)
            if (docs and self._ingestion is not None)
            else []
        )
        if request.auto_build_graph and created and self._ingestion is not None:
            await self._ingestion.build_or_update_knowledge_graph(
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
        kw = {
            "raw": raw,
            "tenant_id": safe_tenant,
            "kb_id": request.kb_id,
            "default_acl_groups": request.default_acl_groups,
        }
        if fmt == "odcs":
            cid, title, owner, tables, classes, docs, terms, slas = parse_odcs_contract(**kw)
            return cid, title, owner, tables, classes, docs, terms, slas, 0
        cid, title, tables, classes, docs, terms, metrics = parse_osi_semantic_model(**kw)
        return cid, title, "", tables, classes, docs, terms, 0, metrics

    async def ingest_data_contract(
        self, request: DataContractIngestionRequest
    ) -> DataContractIngestionReport:
        safe_tenant, _ = self.security.enforce_principal(
            request.tenant_id,
            required_role="writer" if request.stage_as_proposal else "admin",
        )
        actor = self.security.current_actor("local_writer")

        raw = load_contract_dict(request.payload, request.yaml_text)
        fmt = detect_contract_format(raw, request.contract_format)
        try:
            parsed = self._parse_contract(raw, fmt, safe_tenant, request)
        except (TypeError, AttributeError, RecursionError) as exc:
            raise ValueError(f"Malformed {fmt.upper()} contract: {str(exc)[:200]}") from exc
        (
            contract_id,
            title,
            owner_team,
            tables,
            semantic_classes,
            contract_docs,
            terms_count,
            sla_count,
            metrics_count,
        ) = parsed

        base_tbox = await self.load_or_get_tbox(safe_tenant)
        prior_tbox = base_tbox.model_copy(deep=True)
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

        parts = draft_tbox.version.split(".")
        if len(parts) == 3 and parts[1].isdigit():
            draft_tbox.version = f"{parts[0]}.{int(parts[1]) + 1}.0"
        await self.apply_ontology_evolution(prior_tbox, draft_tbox)
        await self.save_and_publish_tbox(draft_tbox)

        created_chunks = (
            await self._ingestion.ingest_raw_documents(all_docs)
            if (all_docs and self._ingestion is not None)
            else []
        )
        if request.auto_build_graph and created_chunks and self._ingestion is not None:
            await self._ingestion.build_or_update_knowledge_graph(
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
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        tbox = await self._tbox_for(safe_tenant, safe_acls)
        entities = await self.graph_store.get_all_entities(safe_tenant)
        active_edges = await self.graph_store.get_all_edges(safe_tenant, active_only=True)
        return export_osi_semantic_model_yaml(
            tenant_id=safe_tenant,
            tbox=tbox,
            entities=entities,
            active_edges=active_edges,
            caller_acl_groups=safe_acls,
        )

    async def export_ossie_model(self, tenant_id: str = "enterprise_default", caller_acl_groups: list[str] | None = None) -> dict[str, Any]:
        """The caller's tables, joins and metrics as an Apache Ossie semantic model."""
        doc = yaml.safe_load(await self.export_ontology_osi_yaml(tenant_id, caller_acl_groups))
        return exchange_to_ossie(doc, name=re.sub(r"\W+", "_", doc["tenant_id"]))

    @staticmethod
    def list_builtin_okf_bundles() -> list[dict[str, Any]]:
        return list_builtin_okf_bundles()

    async def _outdated_bundle_documents(
        self,
        tenant_id: str,
        request: OKFBundleIngestionRequest,
        bundle_id: str,
        docs: Sequence[RawDocumentInput],
        caller_acl_groups: list[str] | None,
    ) -> tuple[list[tuple[str, str]], list[str]]:
        """
        `(kb_id, doc_id)` to delete, and the names of files that were not sent again. Leftover parts of a
        file that was sent are always deleted. A missing file is deleted only with `remove_missing`.
        """
        sent_ids = {d.doc_id for d in docs}
        sent_paths = {str(d.metadata.get("okf_path")) for d in docs}
        remove: set[str] = set()
        missing: set[str] = set()
        for chk in await self.vector_store.fetch_kb_chunks(request.kb_id, tenant_id=tenant_id):
            path = str(chk.metadata.get("okf_path") or "")
            if chk.metadata.get("okf_bundle_id") != bundle_id or not path or chk.doc_id in sent_ids:
                continue
            if caller_acl_groups is not None and not _is_acl_allowed(chk.acl_groups, caller_acl_groups):
                continue
            if path not in sent_paths:
                missing.add(path)
                if not request.remove_missing:
                    continue
            remove.add(chk.doc_id)
        return [(request.kb_id, d) for d in sorted(remove)], sorted(missing)

    async def _remove_documents(self, tenant_id: str, documents: Sequence[tuple[str, str]]) -> None:
        for kb_id, doc_id in documents if self._ingestion is not None else ():
            await self._ingestion.delete_document(tenant_id, kb_id, doc_id)

    async def ingest_okf_bundle(
        self, request: OKFBundleIngestionRequest
    ) -> OKFBundleIngestionReport:
        if request.shared_across_tenants or request.tenant_id == SHARED_TENANT_ID:
            if get_current_principal() is not None:
                self.security.require_platform_admin()
        safe_tenant, caller_acls = self.security.enforce_principal(
            request.tenant_id,
            required_role="writer" if request.stage_as_proposal else "admin",
        )
        actor = self.security.current_actor("local_writer")

        files = load_okf_bundle_files(request)
        base_tbox = await self.load_or_get_tbox(safe_tenant)
        prior_tbox = base_tbox.model_copy(deep=True)
        existing_entities = dict(await self.graph_store.get_all_entities(safe_tenant))
        if safe_tenant != SHARED_TENANT_ID:
            for s_eid, s_ent in (await self.graph_store.get_all_entities(SHARED_TENANT_ID)).items():
                existing_entities.setdefault(s_eid, s_ent)
        # A link in the bundle must not tell its author a name that the author may not read
        existing_entities, _ = graph_for(existing_entities, [], caller_acls)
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
            extract_prose_with_llm=request.extract_prose_with_llm,
        )

        removals, missing_files = await self._outdated_bundle_documents(
            safe_tenant, request, stats["bundle_id"], docs, caller_acls
        )

        for kind, name, path in definitions_without_a_file(
            draft_tbox, stats["bundle_id"], stats["ontology_names"]
        ):
            missing_files = sorted({*missing_files, f"{path} (was {name})" if path in files else path})
            if request.remove_missing:
                group = draft_tbox.classes if kind == "CLASS" else draft_tbox.relations
                group[name].status = OntologyStatus.DEPRECATED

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
                staged_removals=removals,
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
                files_not_in_bundle=missing_files,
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
            self.security.require_role("writer")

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
        await self.apply_ontology_evolution(prior_tbox, draft_tbox)
        await self.save_and_publish_tbox(draft_tbox)

        await self._remove_documents(safe_tenant, removals)
        created_chunks = (
            await self._ingestion.ingest_raw_documents(docs)
            if (docs and self._ingestion is not None)
            else []
        )
        if request.auto_build_graph and created_chunks and self._ingestion is not None:
            await self._ingestion.build_or_update_knowledge_graph(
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
            files_not_in_bundle=missing_files,
            documents_removed=len(removals),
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

    async def visible_tbox(self, tenant_id: str, caller_acl_groups: list[str] | None = None) -> EnterpriseCompiledTBox:
        """
        The ontology as this caller may see it. A class or relation that builds found only in knowledge
        bases the caller cannot read is left out: its name and description come from their text. One that they
        share with a readable knowledge base is shown without description and synonyms. What a
        reviewed file or a domain pack defines is for the whole tenant.
        """
        return await self._tbox_for(*self.security.enforce_principal(tenant_id, caller_acl_groups))

    async def _tbox_for(self, safe_tenant: str, acls: list[str] | None) -> EnterpriseCompiledTBox:
        tbox = await self.load_or_get_tbox(safe_tenant)
        if acls is None:
            return tbox
        named = {kb for d in (*tbox.classes.values(), *tbox.relations.values()) for kb in d.source_kb_ids}
        if not named:
            return tbox
        known = {kb.kb_id for kb in await self.vector_store.list_registered_kbs(tenant_id=safe_tenant, include_shared=True)}
        readable = await self.vector_store.readable_kb_ids(safe_tenant, acls)
        hidden = (named & known) - readable
        if not hidden:
            return tbox
        out = tbox.model_copy(deep=True)
        for defs in (out.classes, out.relations):
            for name, d in list(defs.items()):
                if d.source_kb_ids and set(d.source_kb_ids) <= hidden and not d.defined_in:
                    del defs[name]
                else:
                    if hidden.intersection(d.source_kb_ids) and not d.defined_in:
                        # Nobody noted which knowledge base gave these words
                        d.description = ""
                        d.synonyms = []
                    d.source_kb_ids = [kb for kb in d.source_kb_ids if kb not in hidden]
        return out

    async def propose_ontology_files(self, tenant_id: str, files: dict[str, str]) -> dict[str, Any]:
        """Draft files for classes and relations that builds found and `files` do not define. Changes nothing."""
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        tbox = await self.visible_tbox(safe_tenant)
        new, notes = propose_ontology_files(tbox, files)
        return {"files": new, "notes": notes}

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
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        tbox = await self._tbox_for(safe_tenant, safe_acls)
        entities = dict(await self.graph_store.get_all_entities(safe_tenant))
        active_edges = list(await self.graph_store.get_all_edges(safe_tenant, active_only=True))
        if include_shared and safe_tenant != SHARED_TENANT_ID:
            shared_ents = await self.graph_store.get_all_entities(SHARED_TENANT_ID)
            for s_eid, s_ent in shared_ents.items():
                entities.setdefault(s_eid, s_ent)
            active_edges.extend(
                await self.graph_store.get_all_edges(SHARED_TENANT_ID, active_only=True)
            )
            shared_tbox = await self._tbox_for(SHARED_TENANT_ID, safe_acls)
            if shared_tbox.classes or shared_tbox.relations:
                tbox = tbox.model_copy(deep=True)
                for cname, cdef in shared_tbox.classes.items():
                    tbox.classes.setdefault(cname, cdef)
                for rname, rdef in shared_tbox.relations.items():
                    tbox.relations.setdefault(rname, rdef)

        readable, _ = graph_for(entities, [], safe_acls)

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
            for ent in readable.values():
                if ent.governance_bucket == OntologyStatus.DEPRECATED:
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

        all_concepts = await self.vector_store.list_concepts(
            safe_tenant, caller_acl_groups=None, include_shared=include_shared
        )
        all_conflicts = await self.vector_store.list_concept_conflicts(
            safe_tenant, include_shared=include_shared
        )
        reviews = await self.concept_audit_entries(safe_tenant, safe_acls)
        files = export_okf_bundle_files(
            tenant_id=safe_tenant,
            # A copy: the export adds the concept reviews to its change log, not to the ontology
            tbox=tbox.model_copy(
                update={
                    "audit_trail": sorted([*tbox.audit_trail, *reviews], key=lambda e: e.created_at)
                }
            ),
            entities=entities,
            active_edges=active_edges,
            caller_acl_groups=safe_acls,
            kb_ids=kb_ids,
            domain_prefix=norm_prefix or None,
            kb_domain_by_id=kb_domain_by_id,
            evidence_chunks_by_id=evidence_chunks_by_id,
            topic_clusters=topic_clusters,
            concepts=all_concepts,
            concept_conflicts=all_conflicts,
        )
        domain_paths = sorted(
            p[len("domains/") : -len("/index.md")]
            for p in files
            if p.startswith("domains/") and p.endswith("/index.md")
        )
        return OKFBundleExportResponse(
            okf_version="0.3",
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
