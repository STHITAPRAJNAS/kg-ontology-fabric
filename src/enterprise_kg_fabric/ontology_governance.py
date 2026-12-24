"""
Agentic Ontology Governance: Draft Proposal Branches, Visual TBox Diffs,
Iterative Steward Comment Refinement, Pre-Merge Blast-Radius Checks with Safe Relinking,
and Open Data Contract Standard (ODCS v3) + Open Semantic Interchange (OSI v1.0) Adapters.
"""
from __future__ import annotations

import html
import json
import re
import uuid
from enum import Enum
from typing import Any, Callable, Literal, Sequence

import yaml
from pydantic import BaseModel, Field

from .catalog_ingestor import (
    CatalogColumnSpec,
    CatalogForeignKeySpec,
    CatalogTableSpec,
)
from .ossie import is_ossie, ossie_to_exchange
from .models import (
    EnterpriseCompiledTBox,
    KGEntityNode,
    KGRelationEdge,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    RawDocumentInput,
    UpperOntologyCategory,
    utc_now_iso,
)
from .schema_ontology_inducer import (
    TableArchetype,
    RelationalSchemaOntologyInducer,
    SchemaOntologyInductionRequest,
)

MAX_CONTRACT_YAML_BYTES = 2 * 1024 * 1024  # 2 MiB hard cap against YAML memory exhaustion


def _is_acl_visible(item_acls: Sequence[str] | None, caller_acls: Sequence[str] | None) -> bool:
    if caller_acls is None:
        return True
    item_set = {str(g).strip().lower() for g in (item_acls or ["public"]) if str(g).strip()}
    if not item_set or "public" in item_set:
        return True
    caller_set = {str(g).strip().lower() for g in caller_acls if str(g).strip()}
    return bool(item_set.intersection(caller_set))


def _mermaid_safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned[:64]


# ---------------------------------------------------------------------------
# 1. Ontology Draft Proposals, Comments, Structured Edits & Visual Diffs
# ---------------------------------------------------------------------------


class OntologyProposalStatus(str, Enum):
    OPEN = "OPEN"
    MERGED = "MERGED"
    CLOSED = "CLOSED"


class OntologyProposalEdits(BaseModel):
    """Structured TBox mutations applied onto an isolated draft proposal branch."""

    upsert_classes: list[OntologyClassDef] = Field(default_factory=list)
    upsert_relations: list[OntologyRelationDef] = Field(default_factory=list)
    deprecate_classes: list[str] = Field(default_factory=list)
    deprecate_relations: list[str] = Field(default_factory=list)
    merge_classes: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of {old_class_name: target_canonical_class_name}",
    )
    merge_relations: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of {old_predicate: target_canonical_predicate}",
    )


class OntologyProposalComment(BaseModel):
    comment_id: str = Field(default_factory=lambda: f"cmt_{uuid.uuid4().hex[:10]}")
    author: str = "steward"
    text: str
    target_concept: str | None = None
    applied_changes: list[str] = Field(default_factory=list)
    revision_mode: Literal["comment_only", "structured_edits", "directive_parser", "live_llm"] = "comment_only"
    created_at: str = Field(default_factory=utc_now_iso)


class OntologyProposalRecord(BaseModel):
    """
    Isolated draft TBox branch allowing agents, schema/contract inducers, and domain stewards
    to iterate on ontology additions, edits, merges, and deprecations before admin merge.
    """

    proposal_id: str = Field(default_factory=lambda: f"prop_{uuid.uuid4().hex[:10]}")
    tenant_id: str = "enterprise_default"
    title: str
    description: str = ""
    source: str = "manual"  # "manual" | "document_induction" | "schema_induction" | "odcs_contract" | "osi_yaml"
    status: OntologyProposalStatus = OntologyProposalStatus.OPEN
    base_tbox_version: str = "1.0.0"
    base_tbox: EnterpriseCompiledTBox | None = Field(
        default=None,
        description=(
            "Snapshot of the live TBox when the branch was created (audit trail dropped). Used for a "
            "three-way rebase so only concepts this proposal changed are applied at merge time."
        ),
    )
    draft_tbox: EnterpriseCompiledTBox
    pending_class_merges: dict[str, str] = Field(default_factory=dict)
    pending_relation_merges: dict[str, str] = Field(default_factory=dict)
    staged_documents: list[RawDocumentInput] = Field(
        default_factory=list,
        description="Optional catalog/contract documents staged to ingest when this proposal is merged.",
    )
    staged_removals: list[tuple[str, str]] = Field(
        default_factory=list,
        description="`(kb_id, doc_id)` of earlier bundle documents to delete when this proposal is merged.",
    )
    comments: list[OntologyProposalComment] = Field(default_factory=list)
    acl_groups: list[str] = Field(
        default_factory=lambda: ["public"],
        description="Who may see the proposal at all; a proposal staged from a restricted contract inherits its groups.",
    )
    staged_ingest_pending: bool = Field(
        default=False,
        description="Merged, but its staged documents are not ingested yet; merging it again retries the ingest.",
    )
    created_by: str = "system"
    merged_by: str | None = None
    merged_tbox_version: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class CreateOntologyProposalRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    title: str
    description: str = ""
    source: str = "manual"
    induce_from_kbs: bool = Field(
        default=False,
        description="If True, runs document ontology induction onto the draft branch instead of mutating live TBox.",
    )
    kb_ids: list[str] | None = None
    edits: OntologyProposalEdits = Field(default_factory=OntologyProposalEdits)


class CommentOntologyProposalRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    comment: str
    target_concept: str | None = None
    auto_apply_comment: bool = Field(
        default=True,
        description="Parses explicit steward directives (or invokes live LLM when configured) to revise draft_tbox.",
    )
    edits: OntologyProposalEdits | None = None


class MergeOntologyProposalRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    reason: str = ""
    relink_classes: dict[str, str] = Field(
        default_factory=dict,
        description="Safe relinking map {deprecated_or_removed_class: target_class} for in-use classes.",
    )
    relink_relations: dict[str, str] = Field(
        default_factory=dict,
        description="Safe relinking map {deprecated_or_removed_predicate: target_predicate} for in-use relations.",
    )
    force: bool = Field(
        default=False,
        description="If True, allows admin merge even when deprecated concepts have non-zero blast radius without relink.",
    )
    ingest_staged_documents: bool = True
    auto_build_graph: bool = True


class OntologyDiffItem(BaseModel):
    concept_kind: Literal["CLASS", "RELATION"]
    name: str
    change_type: Literal["ADDED", "MODIFIED", "DEPRECATED", "MERGED"]
    target_name: str | None = None
    field_changes: dict[str, dict[str, Any]] = Field(default_factory=dict)
    old_description: str = ""
    new_description: str = ""
    summary: str = ""


class OntologyTBoxDiff(BaseModel):
    proposal_id: str
    tenant_id: str
    base_tbox_version: str
    added_classes: list[str] = Field(default_factory=list)
    modified_classes: list[str] = Field(default_factory=list)
    deprecated_classes: list[str] = Field(default_factory=list)
    merged_classes: dict[str, str] = Field(default_factory=dict)
    added_relations: list[str] = Field(default_factory=list)
    modified_relations: list[str] = Field(default_factory=list)
    deprecated_relations: list[str] = Field(default_factory=list)
    merged_relations: dict[str, str] = Field(default_factory=dict)
    conflicts: list[str] = Field(
        default_factory=list,
        description="Concepts changed both on this branch and in the live TBox since the branch was created.",
    )
    items: list[OntologyDiffItem] = Field(default_factory=list)
    total_changes: int = 0
    mermaid_diff: str = ""
    html_diff: str = ""


# ---------------------------------------------------------------------------
# 2. Blast-Radius Models
# ---------------------------------------------------------------------------


class OntologyBlastRadiusRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    concept_kind: Literal["CLASS", "RELATION"]
    concept_name: str
    proposed_action: Literal["deprecate", "merge", "modify"] = "deprecate"
    target_name: str | None = None
    caller_acl_groups: list[str] | None = None


class OntologyBlastRadiusReport(BaseModel):
    tenant_id: str
    concept_kind: Literal["CLASS", "RELATION"]
    concept_name: str
    proposed_action: str
    exists_in_tbox: bool = True
    entity_count: int = 0
    sample_entities: list[str] = Field(default_factory=list)
    active_edge_count: int = 0
    affected_tables: list[str] = Field(default_factory=list)
    affected_columns: list[str] = Field(default_factory=list)
    affected_data_contracts: list[str] = Field(default_factory=list)
    affected_owner_teams: list[str] = Field(default_factory=list)
    dependent_relations: list[str] = Field(default_factory=list)
    safe_to_remove_without_relink: bool = True
    recommended_action: str = ""
    warning: str = ""


# ---------------------------------------------------------------------------
# 3. Data Contract (ODCS v3 / Data Contract Spec) & OSI Semantic Models
# ---------------------------------------------------------------------------


class DataContractIngestionRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_id: str = "kb_data_contracts"
    contract_format: Literal["auto", "odcs", "osi"] = "auto"
    payload: dict[str, Any] | None = None
    yaml_text: str | None = None
    stage_as_proposal: bool = Field(
        default=True,
        description=(
            "If True, stages induced domain classes/relations and contract docs on a draft "
            "OntologyProposalRecord branch rather than mutating the live TBox immediately."
        ),
    )
    proposal_title: str = ""
    default_acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    auto_build_graph: bool = True


class DataContractIngestionReport(BaseModel):
    tenant_id: str
    kb_id: str
    detected_format: Literal["odcs", "osi"]
    contract_id: str
    contract_title: str
    owner_team: str = ""
    staged_as_proposal: bool
    proposal_id: str | None = None
    tables_parsed: int = 0
    columns_parsed: int = 0
    foreign_keys_parsed: int = 0
    business_terms_parsed: int = 0
    metrics_parsed: int = 0
    sla_rules_parsed: int = 0
    domain_classes_induced: int = 0
    domain_relations_induced: int = 0
    documents_ingested: int = 0
    chunks_created: int = 0


# ---------------------------------------------------------------------------
# Core Draft Editing, Comment Refinement & Visual Diff Functions
# ---------------------------------------------------------------------------


CORE_META_CLASSES = frozenset(
    {"DataCatalog", "DataSchema", "DataTable", "DataColumn", "DataContract", "BusinessTerm", "MetricDefinition"}
)


def _edited_names(edits: OntologyProposalEdits) -> set[str]:
    return {
        *(c.class_name for c in edits.upsert_classes),
        *(r.predicate for r in edits.upsert_relations),
        *edits.deprecate_classes,
        *edits.deprecate_relations,
        *edits.merge_classes,
        *edits.merge_relations,
        *edits.merge_classes.values(),
        *edits.merge_relations.values(),
    }


def apply_edits_to_draft_tbox(
    draft_tbox: EnterpriseCompiledTBox,
    edits: OntologyProposalEdits,
    pending_class_merges: dict[str, str] | None = None,
    pending_relation_merges: dict[str, str] | None = None,
) -> list[str]:
    """Applies structured edits onto `draft_tbox` in-place and returns human-readable change notes."""
    core = {
        *(c.class_name for c in edits.upsert_classes),
        *edits.deprecate_classes,
        *edits.merge_classes,
    } & CORE_META_CLASSES
    if core:
        raise ValueError(f"Core catalog classes cannot be changed by a proposal: {sorted(core)}")
    from .ontology_files import refuse_change_to_file_definition

    refuse_change_to_file_definition(
        draft_tbox,
        [*(c.class_name for c in edits.upsert_classes), *edits.deprecate_classes, *edits.merge_classes],
        [*(r.predicate for r in edits.upsert_relations), *edits.deprecate_relations, *edits.merge_relations],
    )
    applied: list[str] = []
    c_merges = pending_class_merges if pending_class_merges is not None else {}
    r_merges = pending_relation_merges if pending_relation_merges is not None else {}

    for cls_def in edits.upsert_classes:
        draft_tbox.classes[cls_def.class_name] = cls_def.model_copy(deep=True)
        for syn in [cls_def.class_name, *cls_def.synonyms]:
            norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
            if norm:
                draft_tbox.class_alias_to_canonical[norm] = cls_def.class_name
        applied.append(f"upserted class '{cls_def.class_name}'")

    for rel_def in edits.upsert_relations:
        unknown = [
            c
            for c in [*rel_def.domain_classes, *rel_def.range_classes]
            if c not in draft_tbox.classes
        ]
        if unknown:
            raise ValueError(
                f"Draft relation '{rel_def.predicate}' references unknown classes not in draft TBox: {unknown}"
            )
        draft_tbox.relations[rel_def.predicate] = rel_def.model_copy(deep=True)
        for syn in [rel_def.predicate, *rel_def.synonyms]:
            norm = syn.strip().upper().replace(" ", "_").replace("-", "_")
            if norm:
                draft_tbox.relation_alias_to_canonical[norm] = rel_def.predicate
        applied.append(f"upserted relation '{rel_def.predicate}'")

    for cname in edits.deprecate_classes:
        if cname not in draft_tbox.classes:
            raise KeyError(f"Cannot deprecate unknown class '{cname}' in draft TBox.")
        draft_tbox.classes[cname].status = OntologyStatus.DEPRECATED
        applied.append(f"deprecated class '{cname}'")

    for rname in edits.deprecate_relations:
        if rname not in draft_tbox.relations:
            raise KeyError(f"Cannot deprecate unknown relation '{rname}' in draft TBox.")
        draft_tbox.relations[rname].status = OntologyStatus.DEPRECATED
        applied.append(f"deprecated relation '{rname}'")

    for old_cls, tgt_cls in edits.merge_classes.items():
        if old_cls == tgt_cls:
            raise ValueError(f"Cannot merge class '{old_cls}' into itself.")
        if tgt_cls not in draft_tbox.classes:
            raise KeyError(f"Merge target class '{tgt_cls}' does not exist in draft TBox.")
        src = draft_tbox.classes.pop(old_cls, None)
        tgt = draft_tbox.classes[tgt_cls]
        syns_to_add = [old_cls] + (list(src.synonyms) if src else [])
        for syn in syns_to_add:
            if syn != tgt_cls and syn not in tgt.synonyms:
                tgt.synonyms.append(syn)
            norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
            if norm:
                draft_tbox.class_alias_to_canonical[norm] = tgt_cls
        # Rewrite domain/range references in draft relations
        for rel in draft_tbox.relations.values():
            rel.domain_classes = list(
                dict.fromkeys(tgt_cls if c == old_cls else c for c in rel.domain_classes)
            )
            rel.range_classes = list(
                dict.fromkeys(tgt_cls if c == old_cls else c for c in rel.range_classes)
            )
        c_merges[old_cls] = tgt_cls
        applied.append(f"merged class '{old_cls}' -> '{tgt_cls}'")

    for old_rel, tgt_rel in edits.merge_relations.items():
        if old_rel == tgt_rel:
            raise ValueError(f"Cannot merge relation '{old_rel}' into itself.")
        if tgt_rel not in draft_tbox.relations:
            raise KeyError(f"Merge target relation '{tgt_rel}' does not exist in draft TBox.")
        src_r = draft_tbox.relations.pop(old_rel, None)
        tgt_r = draft_tbox.relations[tgt_rel]
        syns_to_add = [old_rel] + (list(src_r.synonyms) if src_r else [])
        for syn in syns_to_add:
            if syn != tgt_rel and syn not in tgt_r.synonyms:
                tgt_r.synonyms.append(syn)
            norm = syn.strip().upper().replace(" ", "_").replace("-", "_")
            if norm:
                draft_tbox.relation_alias_to_canonical[norm] = tgt_rel
        r_merges[old_rel] = tgt_rel
        applied.append(f"merged relation '{old_rel}' -> '{tgt_rel}'")

    draft_tbox.updated_at = utc_now_iso()
    return applied


def _apply_comment_directives(
    proposal: OntologyProposalRecord,
    comment_text: str,
    target_concept: str | None,
) -> list[str]:
    """
    Deterministic directive parser for steward feedback comments when structured `edits`
    are not supplied and live LLM generation is disabled:
      - `description: <new description>` (requires `target_concept`)
      - `add synonym(s): a, b` (requires `target_concept`)
      - `add required property: prop_name` (requires `target_concept` class)
      - `approve <Concept>` / `deprecate <Concept>`
      - `merge <OldConcept> into <TargetConcept>` / `rename <OldConcept> to <NewConcept>`
    """
    applied: list[str] = []
    draft = proposal.draft_tbox
    txt = comment_text.strip()

    # 1. Explicit merge / rename pattern: "merge X into Y" or "rename X to Y"
    m_merge = re.search(
        r"\b(?:merge|relink)\s+`?([A-Za-z_][A-Za-z0-9_]*)`?\s+(?:into|to)\s+`?([A-Za-z_][A-Za-z0-9_]*)`?",
        txt,
        re.I,
    )
    if m_merge:
        src_name, tgt_name = m_merge.group(1), m_merge.group(2)
        if src_name in draft.classes and tgt_name in draft.classes:
            applied.extend(
                apply_edits_to_draft_tbox(
                    draft,
                    OntologyProposalEdits(merge_classes={src_name: tgt_name}),
                    proposal.pending_class_merges,
                    proposal.pending_relation_merges,
                )
            )
        elif src_name in draft.relations and tgt_name in draft.relations:
            applied.extend(
                apply_edits_to_draft_tbox(
                    draft,
                    OntologyProposalEdits(merge_relations={src_name: tgt_name}),
                    proposal.pending_class_merges,
                    proposal.pending_relation_merges,
                )
            )

    m_rename = None if m_merge else re.search(
        r"\brename\s+`?([A-Za-z_][A-Za-z0-9_]*)`?\s+to\s+`?([A-Za-z_][A-Za-z0-9_]*)`?",
        txt,
        re.I,
    )
    if m_rename:
        old_n, new_n = m_rename.group(1), m_rename.group(2)
        if new_n in draft.classes or new_n in draft.relations:
            pass  # renaming onto an existing concept would overwrite it; use "merge X into Y"
        elif old_n in draft.classes and old_n != new_n:
            cloned = draft.classes[old_n].model_copy(
                deep=True, update={"class_name": new_n, "status": OntologyStatus.APPROVED}
            )
            draft.classes[new_n] = cloned
            applied.extend(
                apply_edits_to_draft_tbox(
                    draft,
                    OntologyProposalEdits(merge_classes={old_n: new_n}),
                    proposal.pending_class_merges,
                    proposal.pending_relation_merges,
                )
            )
        elif old_n in draft.relations and old_n != new_n:
            cloned_r = draft.relations[old_n].model_copy(
                deep=True, update={"predicate": new_n, "status": OntologyStatus.APPROVED}
            )
            draft.relations[new_n] = cloned_r
            applied.extend(
                apply_edits_to_draft_tbox(
                    draft,
                    OntologyProposalEdits(merge_relations={old_n: new_n}),
                    proposal.pending_class_merges,
                    proposal.pending_relation_merges,
                )
            )

    # 2. Explicit deprecate / approve pattern
    for m_dep in re.finditer(r"\bdeprecate\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", txt, re.I):
        cname = m_dep.group(1)
        if cname in draft.classes and draft.classes[cname].status != OntologyStatus.DEPRECATED:
            draft.classes[cname].status = OntologyStatus.DEPRECATED
            applied.append(f"deprecated class '{cname}'")
        elif cname in draft.relations and draft.relations[cname].status != OntologyStatus.DEPRECATED:
            draft.relations[cname].status = OntologyStatus.DEPRECATED
            applied.append(f"deprecated relation '{cname}'")

    for m_app in re.finditer(r"\bapprove\s+`?([A-Za-z_][A-Za-z0-9_]*)`?", txt, re.I):
        cname = m_app.group(1)
        if cname in draft.classes and draft.classes[cname].status != OntologyStatus.APPROVED:
            draft.classes[cname].status = OntologyStatus.APPROVED
            applied.append(f"approved class '{cname}'")
        elif cname in draft.relations and draft.relations[cname].status != OntologyStatus.APPROVED:
            draft.relations[cname].status = OntologyStatus.APPROVED
            applied.append(f"approved relation '{cname}'")

    # 3. Target-concept field refinements (`description:`, `synonyms:`, `required:`)
    if target_concept:
        concept_obj: OntologyClassDef | OntologyRelationDef | None = (
            draft.classes.get(target_concept) or draft.relations.get(target_concept)
        )
        if concept_obj is not None:
            m_desc = re.search(r"(?:description|definition)\s*:\s*(.+?)(?:\n|$)", txt, re.I)
            if m_desc:
                new_desc = m_desc.group(1).strip().strip('"').strip("'")
                if new_desc and new_desc != concept_obj.description:
                    concept_obj.description = new_desc
                    applied.append(f"updated description on '{target_concept}'")

            m_syn = re.search(r"(?:add\s+)?synonyms?\s*:\s*(.+?)(?:\n|$)", txt, re.I)
            if m_syn:
                raw_syns = [
                    s.strip().strip("`\"'")
                    for s in m_syn.group(1).split(",")
                    if s.strip().strip("`\"'")
                ]
                added_s = []
                for s in raw_syns:
                    if s not in concept_obj.synonyms:
                        concept_obj.synonyms.append(s)
                        added_s.append(s)
                    if isinstance(concept_obj, OntologyClassDef):
                        norm = s.lower().replace(" ", "").replace("_", "").replace("-", "")
                        if norm:
                            draft.class_alias_to_canonical[norm] = concept_obj.class_name
                    else:
                        norm = s.upper().replace(" ", "_").replace("-", "_")
                        if norm:
                            draft.relation_alias_to_canonical[norm] = concept_obj.predicate
                if added_s:
                    applied.append(f"added synonyms {added_s} on '{target_concept}'")

            if isinstance(concept_obj, OntologyClassDef):
                m_req = re.search(r"(?:add\s+)?required(?:\s+propert(?:y|ies))?\s*:\s*(.+?)(?:\n|$)", txt, re.I)
                if m_req:
                    props = [
                        p.strip().strip("`\"'")
                        for p in m_req.group(1).split(",")
                        if p.strip().strip("`\"'")
                    ]
                    added_p = []
                    for p in props:
                        if p not in concept_obj.required_properties:
                            concept_obj.required_properties.append(p)
                            added_p.append(p)
                    if added_p:
                        applied.append(f"added required_properties {added_p} on '{target_concept}'")

    if applied:
        draft.updated_at = utc_now_iso()
    return applied


def apply_comment_and_revise_proposal(
    proposal: OntologyProposalRecord,
    request: CommentOntologyProposalRequest,
    author: str,
    llm_generate_fn: Callable[[str, str], str] | None = None,
) -> OntologyProposalComment:
    """
    Records a steward/agent feedback comment on an OPEN proposal and optionally revises
    the isolated `draft_tbox` via structured `edits`, live LLM JSON patch, or directive parsing.
    """
    if proposal.status != OntologyProposalStatus.OPEN:
        raise ValueError(
            f"Proposal '{proposal.proposal_id}' is '{proposal.status.value}' and cannot be modified."
        )

    applied_changes: list[str] = []
    mode: Literal["comment_only", "structured_edits", "directive_parser", "live_llm"] = "comment_only"

    if request.edits is not None:
        applied_changes.extend(
            apply_edits_to_draft_tbox(
                proposal.draft_tbox,
                request.edits,
                proposal.pending_class_merges,
                proposal.pending_relation_merges,
            )
        )
        if applied_changes:
            mode = "structured_edits"

    if request.auto_apply_comment and not applied_changes:
        if llm_generate_fn is not None:
            class_names = sorted(proposal.draft_tbox.classes.keys())[:80]
            rel_names = sorted(proposal.draft_tbox.relations.keys())[:80]
            comment_tokens = {t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", request.comment)}
            context_defs: dict[str, Any] = {}
            for cname, cdef in proposal.draft_tbox.classes.items():
                if cname == request.target_concept or cname.lower() in comment_tokens:
                    context_defs[f"CLASS:{cname}"] = cdef.model_dump(
                        include={
                            "class_name",
                            "upper_category",
                            "domain_path",
                            "parent_class",
                            "description",
                            "synonyms",
                            "required_properties",
                            "status",
                        }
                    )
            for rname, rdef in proposal.draft_tbox.relations.items():
                if rname == request.target_concept or rname.lower() in comment_tokens:
                    context_defs[f"RELATION:{rname}"] = rdef.model_dump(
                        include={
                            "predicate",
                            "domain_path",
                            "domain_classes",
                            "range_classes",
                            "description",
                            "synonyms",
                            "is_functional",
                            "is_transitive",
                            "status",
                        }
                    )
            valid_cats = [m.value for m in UpperOntologyCategory]
            prompt = (
                "Translate the reviewer's ontology feedback comment into a JSON object matching "
                "OntologyProposalEdits:\n"
                "{\n"
                '  "upsert_classes": [{"class_name": "...", "upper_category": "p:SystemOrAsset", '
                '"domain_path": "", "parent_class": null, "description": "...", "synonyms": [], '
                '"required_properties": [], "status": "APPROVED"}],\n'
                '  "upsert_relations": [{"predicate": "...", "domain_path": "", "domain_classes": [], '
                '"range_classes": [], "description": "...", "synonyms": [], "is_functional": false, '
                '"is_transitive": false, "status": "APPROVED"}],\n'
                '  "deprecate_classes": [],\n'
                '  "deprecate_relations": [],\n'
                '  "merge_classes": {},\n'
                '  "merge_relations": {}\n'
                "}\n"
                f"Valid upper_category values: {valid_cats}\n"
                "Valid status values: ['APPROVED', 'QUARANTINED_CANDIDATE', 'DEPRECATED']\n"
                "Only modify concepts explicitly mentioned in the comment or Target concept; preserve existing fields when updating a concept.\n"
                f"Target concept: {request.target_concept or 'none'}\n"
                f"Current definitions of referenced concepts: {json.dumps(context_defs)}\n"
                f"Existing draft classes: {class_names}\n"
                f"Existing draft relations: {rel_names}\n"
                f"Reviewer comment: {request.comment}\n"
                "Return ONLY valid JSON."
            )
            import inspect

            sys_msg = "You revise W3C OWL/SHACL draft ontologies from data steward review comments. Output raw JSON only."
            if "json_format" in inspect.signature(llm_generate_fn).parameters:
                raw_out = llm_generate_fn(prompt, sys_msg, json_format="json") or ""  # type: ignore[call-arg]
            else:
                raw_out = llm_generate_fn(prompt, sys_msg) or ""
            cleaned = raw_out.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
            brace_idx = cleaned.find("{")
            draft = proposal.draft_tbox.model_copy(deep=True)
            c_merges = dict(proposal.pending_class_merges)
            r_merges = dict(proposal.pending_relation_merges)
            try:
                raw_dict, _ = json.JSONDecoder().raw_decode(
                    cleaned[brace_idx:] if brace_idx >= 0 else cleaned
                )
                parsed_edits = OntologyProposalEdits.model_validate(raw_dict)
                # The comment is untrusted text: the model may only touch concepts the comment names.
                # Whole identifiers only: "CustomerAccount" in a comment must not authorise "Account".
                allowed = {t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", request.comment)}
                stray = sorted(
                    n for n in _edited_names(parsed_edits)
                    if n.lower() not in allowed and n != request.target_concept
                )
                if stray:
                    raise ValueError(f"model proposed edits to concepts the comment does not name: {stray}")
                changes = apply_edits_to_draft_tbox(draft, parsed_edits, c_merges, r_merges)
            except (ValueError, KeyError) as exc:  # json and pydantic errors are ValueErrors
                applied_changes.append(f"LLM revision not applied: {str(exc)[:300]}")
            else:
                proposal.draft_tbox = draft
                proposal.pending_class_merges.clear()
                proposal.pending_class_merges.update(c_merges)
                proposal.pending_relation_merges.clear()
                proposal.pending_relation_merges.update(r_merges)
                applied_changes.extend(changes)
                if changes:
                    mode = "live_llm"
        else:
            applied_changes.extend(
                _apply_comment_directives(proposal, request.comment, request.target_concept)
            )
            if applied_changes:
                mode = "directive_parser"

    cmt = OntologyProposalComment(
        author=author,
        text=request.comment,
        target_concept=request.target_concept,
        applied_changes=applied_changes,
        revision_mode=mode,
    )
    proposal.comments.append(cmt)
    proposal.updated_at = utc_now_iso()
    return cmt


def snapshot_base_tbox(tbox: EnterpriseCompiledTBox) -> EnterpriseCompiledTBox:
    """Deep copy of the live TBox used as a proposal's merge base (audit trail omitted to keep rows small)."""
    return tbox.model_copy(deep=True, update={"audit_trail": []})


def _class_sig(c: OntologyClassDef) -> tuple[Any, ...]:
    return (
        c.description,
        c.upper_category.value,
        c.domain_path,
        c.parent_class,
        tuple(sorted(c.synonyms)),
        tuple(sorted(c.required_properties)),
        repr((c.property_rules, c.relation_rules, sorted(c.disjoint_with), sorted(c.policies), c.defined_in)),
        c.status.value,
    )


def _relation_sig(r: OntologyRelationDef) -> tuple[Any, ...]:
    return (
        r.description,
        r.domain_path,
        tuple(sorted(r.domain_classes)),
        tuple(sorted(r.range_classes)),
        tuple(sorted(r.synonyms)),
        r.is_functional,
        r.is_transitive,
        r.inverse_predicate,
        r.defined_in,
        r.status.value,
    )


def rebase_proposal_onto_live(
    live_tbox: EnterpriseCompiledTBox,
    proposal: OntologyProposalRecord,
) -> tuple[EnterpriseCompiledTBox, list[str]]:
    """
    Three-way rebase of a proposal branch onto the current live TBox.

    Returns `(effective_tbox, conflicts)`: the TBox that merging would produce, and the concept names
    that both the branch and the live TBox changed (differently) since the branch's base snapshot.
    Concepts the branch did not touch keep their live definition; concepts both sides added are
    union-merged (synonyms, required properties, domains/ranges) keeping the live description.
    Proposals without a base snapshot apply every draft concept (legacy behaviour).
    """
    eff = live_tbox.model_copy(deep=True)
    snap = proposal.base_tbox
    draft = proposal.draft_tbox
    conflicts: list[str] = []

    for name, d_cls in draft.classes.items():
        s_cls = snap.classes.get(name) if snap is not None else None
        l_cls = live_tbox.classes.get(name)
        if s_cls is not None and _class_sig(s_cls) == _class_sig(d_cls):
            continue  # untouched on this branch
        if l_cls is None:
            eff.classes[name] = d_cls.model_copy(deep=True)
        elif snap is not None and s_cls is None:
            merged = l_cls.model_copy(deep=True)
            merged.synonyms = list(dict.fromkeys([*l_cls.synonyms, *d_cls.synonyms]))
            merged.required_properties = list(
                dict.fromkeys([*l_cls.required_properties, *d_cls.required_properties])
            )
            merged.source_kb_ids = list(dict.fromkeys([*l_cls.source_kb_ids, *d_cls.source_kb_ids]))
            merged.description = l_cls.description or d_cls.description
            merged.domain_path = l_cls.domain_path or d_cls.domain_path
            merged.parent_class = l_cls.parent_class or d_cls.parent_class
            eff.classes[name] = merged
        else:
            if (
                s_cls is not None
                and _class_sig(l_cls) != _class_sig(s_cls)
                and _class_sig(l_cls) != _class_sig(d_cls)
            ):
                conflicts.append(f"CLASS:{name}")
            eff.classes[name] = d_cls.model_copy(deep=True)

    for name, d_rel in draft.relations.items():
        s_rel = snap.relations.get(name) if snap is not None else None
        l_rel = live_tbox.relations.get(name)
        if s_rel is not None and _relation_sig(s_rel) == _relation_sig(d_rel):
            continue
        if l_rel is None:
            eff.relations[name] = d_rel.model_copy(deep=True)
        elif snap is not None and s_rel is None:
            merged_r = l_rel.model_copy(deep=True)
            merged_r.synonyms = list(dict.fromkeys([*l_rel.synonyms, *d_rel.synonyms]))
            merged_r.domain_classes = list(dict.fromkeys([*l_rel.domain_classes, *d_rel.domain_classes]))
            merged_r.range_classes = list(dict.fromkeys([*l_rel.range_classes, *d_rel.range_classes]))
            merged_r.source_kb_ids = list(dict.fromkeys([*l_rel.source_kb_ids, *d_rel.source_kb_ids]))
            merged_r.description = l_rel.description or d_rel.description
            merged_r.domain_path = l_rel.domain_path or d_rel.domain_path
            eff.relations[name] = merged_r
        else:
            if (
                s_rel is not None
                and _relation_sig(l_rel) != _relation_sig(s_rel)
                and _relation_sig(l_rel) != _relation_sig(d_rel)
            ):
                conflicts.append(f"RELATION:{name}")
            eff.relations[name] = d_rel.model_copy(deep=True)

    for old_c, tgt_c in proposal.pending_class_merges.items():
        eff.classes.pop(old_c, None)
        for rel in eff.relations.values():
            rel.domain_classes = list(dict.fromkeys(tgt_c if c == old_c else c for c in rel.domain_classes))
            rel.range_classes = list(dict.fromkeys(tgt_c if c == old_c else c for c in rel.range_classes))
    for old_r in proposal.pending_relation_merges:
        eff.relations.pop(old_r, None)

    for alias, canon in draft.class_alias_to_canonical.items():
        if snap is None or snap.class_alias_to_canonical.get(alias) != canon:
            eff.class_alias_to_canonical[alias] = canon
    for alias, canon in draft.relation_alias_to_canonical.items():
        if snap is None or snap.relation_alias_to_canonical.get(alias) != canon:
            eff.relation_alias_to_canonical[alias] = canon

    if snap is not None:
        for old, kept, live in (
            (snap.class_alias_to_canonical, draft.class_alias_to_canonical, eff.class_alias_to_canonical),
            (snap.relation_alias_to_canonical, draft.relation_alias_to_canonical, eff.relation_alias_to_canonical),
        ):
            for alias, canon in old.items():
                if alias not in kept and live.get(alias) == canon:
                    del live[alias]  # the branch dropped this synonym

    return eff, conflicts


def compute_tbox_diff(
    base_tbox: EnterpriseCompiledTBox,
    proposal: OntologyProposalRecord,
) -> OntologyTBoxDiff:
    """
    Computes an exact structural + visual diff between the live `base_tbox` and the TBox that
    merging `proposal` would produce (three-way rebase, see `rebase_proposal_onto_live`), including
    struck-through old descriptions vs new descriptions and a color-coded Mermaid diagram.
    All HTML strings are `html.escape`-sanitized.
    """
    draft, conflicts = rebase_proposal_onto_live(base_tbox, proposal)
    added_classes: list[str] = []
    modified_classes: list[str] = []
    deprecated_classes: list[str] = []
    merged_classes: dict[str, str] = dict(proposal.pending_class_merges)

    added_relations: list[str] = []
    modified_relations: list[str] = []
    deprecated_relations: list[str] = []
    merged_relations: dict[str, str] = dict(proposal.pending_relation_merges)

    items: list[OntologyDiffItem] = []

    # 1. Classes diff
    all_class_names = sorted(set(base_tbox.classes.keys()) | set(draft.classes.keys()))
    for cname in all_class_names:
        b_cls = base_tbox.classes.get(cname)
        d_cls = draft.classes.get(cname)

        if b_cls is None and d_cls is not None:
            if d_cls.status == OntologyStatus.DEPRECATED:
                continue
            added_classes.append(cname)
            items.append(
                OntologyDiffItem(
                    concept_kind="CLASS",
                    name=cname,
                    change_type="ADDED",
                    new_description=d_cls.description,
                    field_changes={
                        "upper_category": {"before": None, "after": d_cls.upper_category.value},
                        "synonyms": {"before": [], "after": list(d_cls.synonyms)},
                        "required_properties": {"before": [], "after": list(d_cls.required_properties)},
                        "status": {"before": None, "after": d_cls.status.value},
                    },
                    summary=f"Added class '{cname}' ({d_cls.upper_category.value})",
                )
            )
        elif b_cls is not None and d_cls is None:
            if cname in merged_classes:
                tgt = merged_classes[cname]
                items.append(
                    OntologyDiffItem(
                        concept_kind="CLASS",
                        name=cname,
                        change_type="MERGED",
                        target_name=tgt,
                        old_description=b_cls.description,
                        new_description=draft.classes[tgt].description if tgt in draft.classes else "",
                        summary=f"Merged class '{cname}' -> '{tgt}'",
                    )
                )
            else:
                deprecated_classes.append(cname)
                items.append(
                    OntologyDiffItem(
                        concept_kind="CLASS",
                        name=cname,
                        change_type="DEPRECATED",
                        old_description=b_cls.description,
                        summary=f"Removed class '{cname}'",
                    )
                )
        elif b_cls is not None and d_cls is not None:
            if b_cls.status != OntologyStatus.DEPRECATED and d_cls.status == OntologyStatus.DEPRECATED:
                deprecated_classes.append(cname)
                items.append(
                    OntologyDiffItem(
                        concept_kind="CLASS",
                        name=cname,
                        change_type="DEPRECATED",
                        old_description=b_cls.description,
                        new_description=d_cls.description,
                        field_changes={
                            "status": {"before": b_cls.status.value, "after": d_cls.status.value}
                        },
                        summary=f"Deprecated class '{cname}'",
                    )
                )
                continue

            changes: dict[str, dict[str, Any]] = {}
            if b_cls.description != d_cls.description:
                changes["description"] = {"before": b_cls.description, "after": d_cls.description}
            if b_cls.upper_category != d_cls.upper_category:
                changes["upper_category"] = {
                    "before": b_cls.upper_category.value,
                    "after": d_cls.upper_category.value,
                }
            if sorted(b_cls.synonyms) != sorted(d_cls.synonyms):
                changes["synonyms"] = {"before": list(b_cls.synonyms), "after": list(d_cls.synonyms)}
            if sorted(b_cls.required_properties) != sorted(d_cls.required_properties):
                changes["required_properties"] = {
                    "before": list(b_cls.required_properties),
                    "after": list(d_cls.required_properties),
                }
            for name in ("parent_class", "property_rules", "relation_rules", "disjoint_with", "policies", "defined_in"):
                before, after = b_cls.model_dump()[name], d_cls.model_dump()[name]
                if before != after:
                    changes[name] = {"before": before, "after": after}
            if b_cls.status != d_cls.status:
                changes["status"] = {"before": b_cls.status.value, "after": d_cls.status.value}

            if changes:
                modified_classes.append(cname)
                items.append(
                    OntologyDiffItem(
                        concept_kind="CLASS",
                        name=cname,
                        change_type="MODIFIED",
                        field_changes=changes,
                        old_description=b_cls.description,
                        new_description=d_cls.description,
                        summary=f"Modified class '{cname}' ({', '.join(sorted(changes.keys()))})",
                    )
                )

    # 2. Relations diff
    all_rel_names = sorted(set(base_tbox.relations.keys()) | set(draft.relations.keys()))
    for rname in all_rel_names:
        b_rel = base_tbox.relations.get(rname)
        d_rel = draft.relations.get(rname)

        if b_rel is None and d_rel is not None:
            if d_rel.status == OntologyStatus.DEPRECATED:
                continue
            added_relations.append(rname)
            items.append(
                OntologyDiffItem(
                    concept_kind="RELATION",
                    name=rname,
                    change_type="ADDED",
                    new_description=d_rel.description,
                    field_changes={
                        "domain_classes": {"before": [], "after": list(d_rel.domain_classes)},
                        "range_classes": {"before": [], "after": list(d_rel.range_classes)},
                        "is_functional": {"before": None, "after": d_rel.is_functional},
                        "status": {"before": None, "after": d_rel.status.value},
                    },
                    summary=(
                        f"Added relation '{rname}' "
                        f"({d_rel.domain_classes or ['*']} -> {d_rel.range_classes or ['*']})"
                    ),
                )
            )
        elif b_rel is not None and d_rel is None:
            if rname in merged_relations:
                tgt = merged_relations[rname]
                items.append(
                    OntologyDiffItem(
                        concept_kind="RELATION",
                        name=rname,
                        change_type="MERGED",
                        target_name=tgt,
                        old_description=b_rel.description,
                        new_description=draft.relations[tgt].description if tgt in draft.relations else "",
                        summary=f"Merged relation '{rname}' -> '{tgt}'",
                    )
                )
            else:
                deprecated_relations.append(rname)
                items.append(
                    OntologyDiffItem(
                        concept_kind="RELATION",
                        name=rname,
                        change_type="DEPRECATED",
                        old_description=b_rel.description,
                        summary=f"Removed relation '{rname}'",
                    )
                )
        elif b_rel is not None and d_rel is not None:
            if b_rel.status != OntologyStatus.DEPRECATED and d_rel.status == OntologyStatus.DEPRECATED:
                deprecated_relations.append(rname)
                items.append(
                    OntologyDiffItem(
                        concept_kind="RELATION",
                        name=rname,
                        change_type="DEPRECATED",
                        old_description=b_rel.description,
                        new_description=d_rel.description,
                        field_changes={
                            "status": {"before": b_rel.status.value, "after": d_rel.status.value}
                        },
                        summary=f"Deprecated relation '{rname}'",
                    )
                )
                continue

            r_changes: dict[str, dict[str, Any]] = {}
            if b_rel.description != d_rel.description:
                r_changes["description"] = {"before": b_rel.description, "after": d_rel.description}
            if sorted(b_rel.domain_classes) != sorted(d_rel.domain_classes):
                r_changes["domain_classes"] = {
                    "before": list(b_rel.domain_classes),
                    "after": list(d_rel.domain_classes),
                }
            if sorted(b_rel.range_classes) != sorted(d_rel.range_classes):
                r_changes["range_classes"] = {
                    "before": list(b_rel.range_classes),
                    "after": list(d_rel.range_classes),
                }
            if sorted(b_rel.synonyms) != sorted(d_rel.synonyms):
                r_changes["synonyms"] = {"before": list(b_rel.synonyms), "after": list(d_rel.synonyms)}
            if b_rel.is_functional != d_rel.is_functional:
                r_changes["is_functional"] = {"before": b_rel.is_functional, "after": d_rel.is_functional}
            if b_rel.status != d_rel.status:
                r_changes["status"] = {"before": b_rel.status.value, "after": d_rel.status.value}

            if r_changes:
                modified_relations.append(rname)
                items.append(
                    OntologyDiffItem(
                        concept_kind="RELATION",
                        name=rname,
                        change_type="MODIFIED",
                        field_changes=r_changes,
                        old_description=b_rel.description,
                        new_description=d_rel.description,
                        summary=f"Modified relation '{rname}' ({', '.join(sorted(r_changes.keys()))})",
                    )
                )

    # 3. Build Mermaid visual graph diff
    m_lines = [
        "flowchart LR",
        "    classDef added fill:#dcfce7,stroke:#16a34a,color:#14532d,stroke-width:2px;",
        "    classDef modified fill:#fef3c7,stroke:#d97706,color:#78350f,stroke-width:2px;",
        "    classDef deprecated fill:#fee2e2,stroke:#dc2626,color:#7f1d1d,stroke-dasharray: 5 5;",
        "    classDef unchanged fill:#f1f5f9,stroke:#64748b,color:#1e293b;",
    ]
    declared_nodes: set[str] = set()

    def _emit_node(cls_name: str, style: str, prefix: str = "") -> str:
        nid = _mermaid_safe_id(cls_name)
        if nid not in declared_nodes:
            safe_lbl = cls_name.replace('"', "'")
            m_lines.append(f'    {nid}["{prefix}{safe_lbl}"]:::{style}')
            declared_nodes.add(nid)
        return nid

    for c in added_classes:
        _emit_node(c, "added", "+ ")
    for c in modified_classes:
        _emit_node(c, "modified", "~ ")
    for c in deprecated_classes:
        _emit_node(c, "deprecated", "- ")
    for old_c, tgt_c in sorted(merged_classes.items()):
        n_old = _emit_node(old_c, "deprecated", "- ")
        n_tgt = _emit_node(
            tgt_c,
            "added" if tgt_c in added_classes else ("modified" if tgt_c in modified_classes else "unchanged"),
        )
        m_lines.append(f'    {n_old} -. "MERGED INTO" .-> {n_tgt}')

    changed_rels = set(added_relations) | set(modified_relations) | set(deprecated_relations)
    for rname in sorted(changed_rels):
        rel_obj = draft.relations.get(rname) or base_tbox.relations.get(rname)
        if rel_obj is None:
            continue
        prefix = "+ " if rname in added_relations else ("~ " if rname in modified_relations else "- ")
        doms = rel_obj.domain_classes or ["Entity"]
        rngs = rel_obj.range_classes or ["Entity"]
        for d_cls in doms[:2]:
            d_style = (
                "added"
                if d_cls in added_classes
                else ("modified" if d_cls in modified_classes else ("deprecated" if d_cls in deprecated_classes else "unchanged"))
            )
            nd = _emit_node(d_cls, d_style)
            for r_cls in rngs[:2]:
                r_style = (
                    "added"
                    if r_cls in added_classes
                    else ("modified" if r_cls in modified_classes else ("deprecated" if r_cls in deprecated_classes else "unchanged"))
                )
                nr = _emit_node(r_cls, r_style)
                arrow = "-.->" if rname in deprecated_relations else "-->"
                safe_pred = rname.replace('"', "'")
                m_lines.append(f'    {nd} {arrow}|"{prefix}{safe_pred}"| {nr}')

    # 4. Build XSS-escaped HTML visual diff with <del> strike-through and <ins> highlights
    html_cards: list[str] = []
    badge_styles = {
        "ADDED": ("#064e3b", "#6ee7b7", "+ ADDED"),
        "MODIFIED": ("#78350f", "#fcd34d", "~ MODIFIED"),
        "DEPRECATED": ("#7f1d1d", "#fca5a5", "- DEPRECATED"),
        "MERGED": ("#4c1d95", "#c4b5fd", "⇄ MERGED"),
    }
    for it in items:
        bg, fg, label = badge_styles[it.change_type]
        esc_name = html.escape(it.name)
        esc_kind = html.escape(it.concept_kind)
        target_html = (
            f' &rarr; <strong>{html.escape(it.target_name)}</strong>' if it.target_name else ""
        )
        desc_block = ""
        if it.change_type == "ADDED" and it.new_description:
            desc_block = (
                f'<div style="margin-top:4px;color:#86efac;"><ins style="text-decoration:none;">'
                f'+ {html.escape(it.new_description)}</ins></div>'
            )
        elif it.change_type in ("DEPRECATED", "MERGED") and it.old_description:
            desc_block = (
                f'<div style="margin-top:4px;color:#fca5a5;"><del>'
                f'{html.escape(it.old_description)}</del></div>'
            )
        elif it.change_type == "MODIFIED" and (it.old_description != it.new_description):
            old_part = (
                f'<div><del style="color:#fca5a5;">{html.escape(it.old_description)}</del></div>'
                if it.old_description
                else ""
            )
            new_part = (
                f'<div><ins style="color:#86efac;text-decoration:none;">+ {html.escape(it.new_description)}</ins></div>'
                if it.new_description
                else ""
            )
            desc_block = f'<div style="margin-top:4px;">{old_part}{new_part}</div>'

        meta_parts: list[str] = []
        for fname, delta in sorted(it.field_changes.items()):
            if fname == "description":
                continue
            meta_parts.append(
                f"<code>{html.escape(fname)}</code>: "
                f"<del style='color:#94a3b8;'>{html.escape(str(delta.get('before')))}</del> &rarr; "
                f"<ins style='color:#e2e8f0;text-decoration:none;'>{html.escape(str(delta.get('after')))}</ins>"
            )
        meta_html = (
            f'<div style="margin-top:4px;font-size:12px;color:#cbd5e1;">{" | ".join(meta_parts)}</div>'
            if meta_parts
            else ""
        )
        name_html = (
            f"<del>{esc_name}</del>{target_html}"
            if it.change_type in ("DEPRECATED", "MERGED")
            else f"<strong>{esc_name}</strong>"
        )
        html_cards.append(
            f'<div class="onto-diff-card" data-change="{html.escape(it.change_type)}" '
            f'style="border:1px solid #334155;border-radius:6px;padding:8px 10px;margin-bottom:6px;background:#0f172a;">'
            f'<span style="background:{bg};color:{fg};padding:2px 6px;border-radius:4px;font-size:11px;font-weight:600;">'
            f"{label}</span> "
            f'<span style="color:#94a3b8;font-size:11px;margin-left:4px;">[{esc_kind}]</span> '
            f'<span style="color:#f8fafc;margin-left:6px;">{name_html}</span>'
            f"{desc_block}{meta_html}</div>"
        )

    if not html_cards:
        html_diff = '<div style="color:#94a3b8;font-size:13px;">No TBox differences against current live ontology.</div>'
    else:
        html_diff = "\n".join(html_cards)

    return OntologyTBoxDiff(
        proposal_id=proposal.proposal_id,
        tenant_id=proposal.tenant_id,
        base_tbox_version=base_tbox.version,
        added_classes=added_classes,
        modified_classes=modified_classes,
        deprecated_classes=deprecated_classes,
        merged_classes=merged_classes,
        added_relations=added_relations,
        modified_relations=modified_relations,
        deprecated_relations=deprecated_relations,
        merged_relations=merged_relations,
        conflicts=conflicts,
        items=items,
        total_changes=len(items),
        mermaid_diff="\n".join(m_lines),
        html_diff=html_diff,
    )


# ---------------------------------------------------------------------------
# Pre-Merge Blast-Radius Analyzer (ABAC-Filtered)
# ---------------------------------------------------------------------------


def compute_blast_radius_from_graph(
    request: OntologyBlastRadiusRequest,
    tbox: EnterpriseCompiledTBox,
    entities: dict[str, KGEntityNode],
    active_edges: Sequence[KGRelationEdge],
) -> OntologyBlastRadiusReport:
    """
    Traces all physical DataTables, DataColumns, DataContracts, OwnerTeams, TBox relations,
    and ABox entities/edges impacted by deprecating, merging, or modifying a TBox concept.
    All returned asset names and counts obey `request.caller_acl_groups`.
    """
    kind = request.concept_kind.upper()
    cname = request.concept_name.strip()
    caller_acls = request.caller_acl_groups

    visible_entities = {
        eid: ent
        for eid, ent in entities.items()
        if _is_acl_visible(ent.acl_groups, caller_acls)
    }
    visible_edges = [
        e
        for e in active_edges
        if e.t_invalid == "ACTIVE"
        and e.source_entity_id in visible_entities
        and e.target_entity_id in visible_entities
        and _is_acl_visible(e.acl_groups, caller_acls)
    ]

    affected_tables: set[str] = set()
    affected_columns: set[str] = set()
    affected_contracts: set[str] = set()
    affected_teams: set[str] = set()
    dependent_relations: set[str] = set()
    matched_entity_names: list[str] = []
    impacted_edge_ids: set[str] = set()

    if kind == "CLASS":
        exists = cname in tbox.classes
        cls_obj = tbox.classes.get(cname)
        synonyms_low = {cname.lower()}
        if cls_obj:
            synonyms_low.update(s.lower() for s in cls_obj.synonyms)

        class_entity_ids: set[str] = set()
        for eid, ent in visible_entities.items():
            if ent.governance_bucket == OntologyStatus.DEPRECATED:
                continue
            if ent.ontology_class == cname:
                class_entity_ids.add(eid)
                matched_entity_names.append(ent.canonical_name)

        for rname, rdef in tbox.relations.items():
            if rdef.status == OntologyStatus.DEPRECATED:
                continue
            if cname in rdef.domain_classes or cname in rdef.range_classes:
                dependent_relations.add(rname)

        for edge in visible_edges:
            s_ent = visible_entities[edge.source_entity_id]
            t_ent = visible_entities[edge.target_entity_id]
            if edge.source_entity_id in class_entity_ids or edge.target_entity_id in class_entity_ids:
                impacted_edge_ids.add(edge.edge_id)
            # Physical DataTable -> Domain Class mapping (`IMPLEMENTS_DOMAIN_CLASS` or `MAPS_TO_TERM`)
            if edge.predicate == "IMPLEMENTS_DOMAIN_CLASS" and (
                t_ent.ontology_class == cname or t_ent.canonical_name == cname
            ):
                if s_ent.ontology_class == "DataTable":
                    affected_tables.add(s_ent.canonical_name)
                impacted_edge_ids.add(edge.edge_id)
            elif edge.predicate == "MAPS_TO_TERM" and t_ent.canonical_name.lower() in synonyms_low:
                if s_ent.ontology_class == "DataTable":
                    affected_tables.add(s_ent.canonical_name)
                impacted_edge_ids.add(edge.edge_id)
    else:
        exists = cname in tbox.relations
        for edge in visible_edges:
            s_ent = visible_entities[edge.source_entity_id]
            t_ent = visible_entities[edge.target_entity_id]
            sem_pred = str(edge.qualifiers.get("semantic_predicate") or "")
            if edge.predicate == cname or sem_pred == cname:
                impacted_edge_ids.add(edge.edge_id)
                if s_ent.ontology_class == "DataTable":
                    affected_tables.add(s_ent.canonical_name)
                    from_col = edge.qualifiers.get("from_column")
                    if from_col:
                        affected_columns.add(f"{s_ent.canonical_name}.{from_col}")
                if t_ent.ontology_class == "DataTable":
                    affected_tables.add(t_ent.canonical_name)
                    to_col = edge.qualifiers.get("to_column")
                    if to_col:
                        affected_columns.add(f"{t_ent.canonical_name}.{to_col}")

    # Expand physical dependencies for every affected DataTable: columns, data contracts, owner teams
    if affected_tables:
        for edge in visible_edges:
            s_ent = visible_entities[edge.source_entity_id]
            t_ent = visible_entities[edge.target_entity_id]
            if s_ent.canonical_name in affected_tables:
                if edge.predicate == "HAS_COLUMN":
                    affected_columns.add(t_ent.canonical_name)
                elif edge.predicate in {"GOVERNED_BY_CONTRACT", "GOVERNED_BY"}:
                    affected_contracts.add(t_ent.canonical_name)
                elif edge.predicate in {"MAINTAINED_BY_TEAM", "OWNED_BY_TEAM"}:
                    affected_teams.add(t_ent.canonical_name)

    # Also trace owner teams attached directly to affected DataContracts
    if affected_contracts:
        for edge in visible_edges:
            s_ent = visible_entities[edge.source_entity_id]
            t_ent = visible_entities[edge.target_entity_id]
            if s_ent.canonical_name in affected_contracts and edge.predicate in {
                "OWNED_BY_TEAM",
                "MAINTAINED_BY_TEAM",
            }:
                affected_teams.add(t_ent.canonical_name)

    ent_count = len(matched_entity_names)
    edge_count = len(impacted_edge_ids)
    safe_without_relink = (
        ent_count == 0
        and edge_count == 0
        and len(affected_tables) == 0
        and len(affected_contracts) == 0
        and len(dependent_relations) == 0
    )

    if request.proposed_action == "modify":
        rec_action = f"Review {ent_count} entities and {len(affected_tables)} table(s) that use '{cname}' before changing it."
        warning = ""
    elif safe_without_relink:
        rec_action = f"Safe to {request.proposed_action} '{cname}': zero dependent entities, tables, or contracts."
        warning = ""
    elif request.target_name:
        rec_action = (
            f"Relink {ent_count} entities, {edge_count} edges, and {len(affected_tables)} tables "
            f"from '{cname}' -> '{request.target_name}' during merge."
        )
        warning = (
            f"Concept '{cname}' is actively used by {len(affected_tables)} table(s) and "
            f"{len(affected_contracts)} contract(s); relinking to '{request.target_name}' is required."
        )
    else:
        rec_action = (
            f"Supply a target concept via relink_classes/relink_relations (or merge '{cname}' into an "
            f"existing APPROVED concept) before deprecating."
        )
        warning = (
            f"Destructive {request.proposed_action} blocked by default: '{cname}' impacts "
            f"{ent_count} entities, {edge_count} active edges, {len(affected_tables)} table(s), "
            f"{len(affected_contracts)} data contract(s), and {len(affected_teams)} owner team(s)."
        )

    return OntologyBlastRadiusReport(
        tenant_id=request.tenant_id,
        concept_kind=request.concept_kind,
        concept_name=cname,
        proposed_action=request.proposed_action,
        exists_in_tbox=exists,
        entity_count=ent_count,
        sample_entities=sorted(set(matched_entity_names))[:15],
        active_edge_count=edge_count,
        affected_tables=sorted(affected_tables),
        affected_columns=sorted(affected_columns),
        affected_data_contracts=sorted(affected_contracts),
        affected_owner_teams=sorted(affected_teams),
        dependent_relations=sorted(dependent_relations),
        safe_to_remove_without_relink=safe_without_relink,
        recommended_action=rec_action,
        warning=warning,
    )


# ---------------------------------------------------------------------------
# ODCS v3 / Data Contract Specification & OSI v1.0 Parsers + Exporter
# ---------------------------------------------------------------------------


def _term_class_name(name: str) -> str:
    """A glossary term already written as a class name (`EnterpriseCustomer`) keeps its casing."""
    name = name.strip()
    if re.fullmatch(r"[A-Z][A-Za-z0-9]*", name):
        return name
    return RelationalSchemaOntologyInducer.normalize_table_to_class_name(name)


class _NoAliasSafeLoader(yaml.SafeLoader):
    def fetch_alias(self) -> None:
        raise ValueError("YAML aliases (*name) are not allowed in contracts.")


def load_contract_dict(
    payload: dict[str, Any] | None,
    yaml_text: str | None,
) -> dict[str, Any]:
    if payload is not None:
        if not isinstance(payload, dict):
            raise ValueError("Contract payload must be a JSON/YAML object.")
        if len(json.dumps(payload, default=str)) > MAX_CONTRACT_YAML_BYTES:
            raise ValueError(f"Contract payload exceeds maximum size of {MAX_CONTRACT_YAML_BYTES} bytes.")
        return payload
    if not yaml_text or not yaml_text.strip():
        raise ValueError("Provide either `payload` (dict) or `yaml_text` (YAML/JSON string).")
    raw_bytes = yaml_text.encode("utf-8")
    if len(raw_bytes) > MAX_CONTRACT_YAML_BYTES:
        raise ValueError(
            f"Contract YAML exceeds maximum size of {MAX_CONTRACT_YAML_BYTES} bytes."
        )
    try:
        loaded = yaml.load(yaml_text, Loader=_NoAliasSafeLoader)  # noqa: S506 - SafeLoader subclass
    except (yaml.YAMLError, RecursionError) as exc:
        raise ValueError(f"Contract is not valid YAML/JSON: {str(exc)[:200]}") from exc
    if not isinstance(loaded, dict):
        raise ValueError("Parsed YAML/JSON contract root must be a mapping/object.")
    return loaded


def detect_contract_format(raw: dict[str, Any], requested: Literal["auto", "odcs", "osi"]) -> Literal["odcs", "osi"]:
    if requested in ("odcs", "osi"):
        return requested
    if (
        is_ossie(raw)
        or raw.get("format") == "osi_semantic_interchange"
        or "semantic_models" in raw
        or ("tables" in raw and ("metrics" in raw or "relationships" in raw or "terms" in raw))
    ):
        return "osi"
    if (
        "dataContractSpecification" in raw
        or str(raw.get("kind", "")).lower() == "datacontract"
        or "models" in raw
        or "schema" in raw
    ):
        return "odcs"
    raise ValueError(
        "Could not auto-detect contract format. Specify `contract_format='odcs'` or `contract_format='osi'`."
    )


def get_data_contract_tbox_definitions() -> tuple[dict[str, OntologyClassDef], dict[str, OntologyRelationDef]]:
    classes = {
        "DataContract": OntologyClassDef(
            class_name="DataContract",
            upper_category=UpperOntologyCategory.POLICY_OR_STANDARD,
            description="Open Data Contract Standard (ODCS) / Data Contract Specification governing physical datasets, SLAs, and business semantics.",
            synonyms=["ODCSContract", "DatasetContract"],
            required_properties=["contract_id"],
            confidence=1.0,
            status=OntologyStatus.APPROVED,
        ),
    }
    relations = {
        "GOVERNED_BY_CONTRACT": OntologyRelationDef(
            predicate="GOVERNED_BY_CONTRACT",
            domain_classes=["DataTable"],
            range_classes=["DataContract"],
            description="Links a physical warehouse DataTable to the Open Data Contract governing its schema, quality, and SLAs.",
            is_functional=False,
            confidence=1.0,
            status=OntologyStatus.APPROVED,
        ),
        "OWNED_BY_TEAM": OntologyRelationDef(
            predicate="OWNED_BY_TEAM",
            domain_classes=["DataContract", "DataTable"],
            range_classes=["EngineeringTeam"],
            description="Accountable engineering or domain data-product owner team.",
            is_functional=False,
            confidence=1.0,
            status=OntologyStatus.APPROVED,
        ),
    }
    return classes, relations


def _as_list(value: Any) -> list[Any]:
    """Contract fields that should be lists; anything else (a string, number or mapping) counts as empty."""
    return value if isinstance(value, list) else []


def _split_table_fqn(raw_name: str, default_catalog: str = "contracts", default_schema: str = "public") -> tuple[str, str, str]:
    parts = [p.strip() for p in raw_name.split(".") if p.strip()]
    if len(parts) > 3:
        raise ValueError(f"Table name '{raw_name[:200]}' has more than catalog.schema.table parts.")
    if len(parts) == 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return default_catalog, parts[0], parts[1]
    return default_catalog, default_schema, (parts[0] if parts else "unnamed_table")


def parse_odcs_contract(
    raw: dict[str, Any],
    tenant_id: str,
    kb_id: str,
    default_acl_groups: Sequence[str],
) -> tuple[
    str,
    str,
    str,
    list[CatalogTableSpec],
    dict[str, OntologyClassDef],
    list[RawDocumentInput],
    int,
    int,
]:
    """
    Parses BOTH:
      1. Bitol / Linux Foundation Open Data Contract Standard v3 (`apiVersion: v3.*`, `kind: DataContract`, `schema: [...]`, `slaProperties: [...]`)
      2. Data Contract Specification v1.x (`dataContractSpecification: 1.1.0`, `info: {...}`, `models: {...}`, `definitions: {...}`, `servicelevels: {...}`)
    Returns: `(contract_id, title, owner_team, catalog_tables, semantic_term_classes, contract_docs, business_terms_count, sla_count)`.
    """
    info = raw.get("info") if isinstance(raw.get("info"), dict) else {}
    contract_id = str(raw.get("id") or info.get("id") or raw.get("name") or f"odcs_{uuid.uuid4().hex[:8]}").strip()
    title = str(
        raw.get("name")
        or info.get("title")
        or contract_id
    ).strip()
    version = str(raw.get("version") or info.get("version") or "1.0.0").strip()
    domain_name = str(raw.get("domain") or info.get("domain") or "contracts").strip()

    owner_team = str(info.get("owner") or raw.get("owner") or "").strip()
    if not owner_team and isinstance(raw.get("team"), list) and raw["team"]:
        first_member = raw["team"][0]
        if isinstance(first_member, dict):
            owner_team = str(first_member.get("role") or first_member.get("username") or first_member.get("name") or "").strip()
    elif not owner_team and isinstance(raw.get("team"), dict):
        owner_team = str(raw["team"].get("name") or raw["team"].get("owner") or "").strip()

    desc_obj = raw.get("description")
    if isinstance(desc_obj, dict):
        contract_desc = " ".join(
            str(desc_obj.get(k, "")).strip()
            for k in ("purpose", "usage", "limitations")
            if desc_obj.get(k)
        ).strip()
    else:
        contract_desc = str(desc_obj or info.get("description") or "").strip()

    acls = list(default_acl_groups or ["public"])
    raw_tags = raw.get("tags") if isinstance(raw.get("tags"), list) else []
    compliance_tags = [
        str(t).strip()
        for t in raw_tags
        if any(k in str(t).upper() for k in ("PCI", "GDPR", "HIPAA", "SOX", "SOC2", "ISO", "PII"))
    ]

    # Business definitions / glossary terms declared inside the contract
    definitions = raw.get("definitions") if isinstance(raw.get("definitions"), dict) else {}
    semantic_classes: dict[str, OntologyClassDef] = {}
    for def_key, def_val in definitions.items():
        if not isinstance(def_val, dict):
            continue
        cls_name = _term_class_name(str(def_val.get("title") or def_val.get("businessName") or def_key))
        syns = [str(s) for s in _as_list(def_val.get("synonyms")) if str(s).strip()]
        if def_key != cls_name and def_key not in syns:
            syns.append(str(def_key))
        semantic_classes[cls_name] = OntologyClassDef(
            class_name=cls_name,
            upper_category=RelationalSchemaOntologyInducer.infer_upper_category(cls_name, TableArchetype.DOMAIN_ENTITY),
            description=str(def_val.get("description") or f"Defined in data contract {contract_id}"),
            synonyms=syns,
            source_kb_ids=[kb_id],
            confidence=0.98,
            status=OntologyStatus.APPROVED,
        )

    # First pass: collect table FQNs by short model/object name so FK `references: orders.order_id` resolve cleanly
    short_to_fqn: dict[str, str] = {}
    raw_models: list[tuple[str, dict[str, Any]]] = []

    if isinstance(raw.get("models"), dict):
        for m_key, m_spec in raw["models"].items():
            m_name = str(m_key)
            if isinstance(m_spec, dict):
                phys = str(m_spec.get("physicalName") or m_name)
                cat, sch, tbl = _split_table_fqn(phys, default_catalog=domain_name)
                short_to_fqn[m_name.lower()] = f"{cat}.{sch}.{tbl}"
                short_to_fqn[tbl.lower()] = f"{cat}.{sch}.{tbl}"
                raw_models.append((f"{cat}.{sch}.{tbl}", m_spec))

    if isinstance(raw.get("schema"), list):
        for s_obj in raw["schema"]:
            if isinstance(s_obj, dict):
                obj_name = str(s_obj.get("physicalName") or s_obj.get("name") or "unnamed")
                cat, sch, tbl = _split_table_fqn(obj_name, default_catalog=domain_name)
                fqn = f"{cat}.{sch}.{tbl}"
                if s_obj.get("name"):
                    short_to_fqn[str(s_obj["name"]).lower()] = fqn
                short_to_fqn[tbl.lower()] = fqn
                raw_models.append((fqn, s_obj))

    tables: list[CatalogTableSpec] = []
    terms_seen: set[str] = set(semantic_classes.keys())

    for fqn, spec in raw_models:
        cat, sch, tbl_name = fqn.split(".", 2)
        cols: list[CatalogColumnSpec] = []
        fks: list[CatalogForeignKeySpec] = []
        tbl_terms: list[str] = []

        b_name = str(spec.get("businessName") or spec.get("title") or "").strip()
        if b_name:
            tbl_terms.append(b_name)
            terms_seen.add(b_name)

        # Fields can be a dict (`models.<table_name>.fields`) or list (`schema[i].properties`)
        field_items: list[tuple[str, dict[str, Any]]] = []
        if isinstance(spec.get("fields"), dict):
            for fname, fspec in spec["fields"].items():
                if isinstance(fspec, dict):
                    field_items.append((str(fname), fspec))
        elif isinstance(spec.get("properties"), list):
            for prop in spec["properties"]:
                if isinstance(prop, dict) and prop.get("name"):
                    field_items.append((str(prop["name"]), prop))

        pk_fields = {
            str(p).lower()
            for p in (spec.get("primaryKey") or [])
            if isinstance(spec.get("primaryKey"), list)
        }

        for col_name, fspec in field_items:
            dtype = str(
                fspec.get("physicalType")
                or fspec.get("type")
                or fspec.get("logicalType")
                or "STRING"
            ).upper()
            is_pk = bool(
                fspec.get("primaryKey")
                or fspec.get("primary")
                or col_name.lower() in pk_fields
            )
            nullable = not bool(fspec.get("required") or is_pk)
            c_tags: dict[str, str] = {}
            if fspec.get("pii"):
                c_tags["pii"] = str(fspec.get("pii"))
            if fspec.get("classification"):
                c_tags["classification"] = str(fspec.get("classification"))
            if fspec.get("businessName"):
                b_col = str(fspec["businessName"]).strip()
                c_tags["business_name"] = b_col
                tbl_terms.append(b_col)
                terms_seen.add(b_col)
            if fspec.get("$ref") or fspec.get("definition"):
                ref_key = str(fspec.get("$ref") or fspec.get("definition")).rsplit("/", 1)[-1]
                tbl_terms.append(ref_key)
                terms_seen.add(ref_key)

            cols.append(
                CatalogColumnSpec(
                    name=col_name,
                    data_type=dtype,
                    nullable=nullable,
                    is_primary_key=is_pk,
                    comment=str(fspec.get("description") or ""),
                    tags=c_tags,
                )
            )

            # Foreign key references in DCS (`references: customers.customer_id`) or ODCS v3 (`relationships: [{to: ...}]`)
            ref_target = fspec.get("references")
            if isinstance(ref_target, str) and "." in ref_target:
                ref_tbl_raw, ref_col = ref_target.rsplit(".", 1)
                resolved_tbl = short_to_fqn.get(ref_tbl_raw.lower())
                if not resolved_tbl:
                    rc, rs, rt = _split_table_fqn(ref_tbl_raw, default_catalog=cat, default_schema=sch)
                    resolved_tbl = f"{rc}.{rs}.{rt}"
                fks.append(
                    CatalogForeignKeySpec(
                        from_column=col_name,
                        to_table=resolved_tbl,
                        to_column=ref_col.strip(),
                        constraint_name=f"odcs_fk_{tbl_name}_{col_name}",
                    )
                )
            if isinstance(fspec.get("relationships"), list):
                for rel in fspec["relationships"]:
                    if isinstance(rel, dict) and rel.get("to"):
                        to_str = str(rel["to"])
                        if "." in to_str:
                            ref_tbl_raw, ref_col = to_str.rsplit(".", 1)
                            resolved_tbl = short_to_fqn.get(ref_tbl_raw.lower())
                            if not resolved_tbl:
                                rc, rs, rt = _split_table_fqn(ref_tbl_raw, default_catalog=cat, default_schema=sch)
                                resolved_tbl = f"{rc}.{rs}.{rt}"
                            fks.append(
                                CatalogForeignKeySpec(
                                    from_column=col_name,
                                    to_table=resolved_tbl,
                                    to_column=ref_col.strip(),
                                    constraint_name=f"odcs_rel_{tbl_name}_{col_name}",
                                )
                            )

        tables.append(
            CatalogTableSpec(
                catalog_name=cat,
                schema_name=sch,
                table_name=tbl_name,
                table_type=str(spec.get("type") or "TABLE").upper(),
                comment=str(spec.get("description") or contract_desc),
                owner=owner_team,
                acl_groups=acls,
                columns=cols,
                foreign_keys=fks,
                business_terms=sorted(set(tbl_terms)),
                compliance_tags=compliance_tags,
            )
        )

    # Extract SLA / quality rules
    sla_lines: list[str] = []
    if isinstance(raw.get("slaProperties"), list):
        for s_item in raw["slaProperties"]:
            if isinstance(s_item, dict):
                sla_lines.append(
                    f"{s_item.get('property', 'sla')}: {s_item.get('value', '')} {s_item.get('unit', '')}".strip()
                )
    if isinstance(raw.get("servicelevels"), dict):
        for s_key, s_val in raw["servicelevels"].items():
            if isinstance(s_val, dict):
                sla_lines.append(f"{s_key}: {s_val.get('description') or json.dumps(s_val, default=str)}")
            else:
                sla_lines.append(f"{s_key}: {s_val}")

    # Build contract governance document with structured triples linking every table -> DataContract -> EngineeringTeam
    contract_triples: list[dict[str, Any]] = []
    if owner_team:
        contract_triples.append(
            {
                "subject": contract_id,
                "subject_class": "DataContract",
                "predicate": "OWNED_BY_TEAM",
                "object": owner_team,
                "object_class": "EngineeringTeam",
                "confidence": 1.0,
                "qualifiers": {"contract_version": version},
            }
        )
    for tbl in tables:
        contract_triples.append(
            {
                "subject": tbl.fqn,
                "subject_class": "DataTable",
                "predicate": "GOVERNED_BY_CONTRACT",
                "object": contract_id,
                "object_class": "DataContract",
                "confidence": 1.0,
                "qualifiers": {"contract_title": title, "contract_version": version},
            }
        )

    sla_prose = "\n".join(f"- {line}" for line in sla_lines) if sla_lines else "- Standard availability"
    table_list_prose = ", ".join(f"`{t.fqn}`" for t in tables) or "none"
    contract_doc = RawDocumentInput(
        doc_id=f"odcs_contract_{re.sub(r'[^A-Za-z0-9_]+', '_', contract_id)}",
        kb_id=kb_id,
        tenant_id=tenant_id,
        domain_tag="data_contracts",
        title=f"Data Contract: {title} ({contract_id} v{version})",
        source_uri=f"odcs://{contract_id}@{version}",
        acl_groups=acls,
        content=(
            f"# Open Data Contract `{contract_id}` — {title} (v{version})\n"
            f"Owner Team: {owner_team or 'unassigned'} | Domain: {domain_name}\n"
            f"Description: {contract_desc or 'Enterprise ODCS data contract.'}\n"
            f"Governed Tables: {table_list_prose}\n"
            f"Service Levels & Quality Guarantees:\n{sla_prose}\n"
        ),
        metadata={
            "contract_id": contract_id,
            "contract_format": "odcs",
            "contract_version": version,
            "owner_team": owner_team,
            "structured_triples": contract_triples,
        },
    )

    return (
        contract_id,
        title,
        owner_team,
        tables,
        semantic_classes,
        [contract_doc],
        len(terms_seen),
        len(sla_lines),
    )


def parse_osi_semantic_model(
    raw: dict[str, Any],
    tenant_id: str,
    kb_id: str,
    default_acl_groups: Sequence[str],
) -> tuple[
    str,
    str,
    list[CatalogTableSpec],
    dict[str, OntologyClassDef],
    list[RawDocumentInput],
    int,
    int,
]:
    """
    Parses an Open Semantic Interchange (`osi_semantic_interchange` v1.0, compatible with
    `adk-auto-ontology-nl2sql`'s `osi_yaml_adapter.py`, as well as `semantic_models` YAML)
    into `CatalogTableSpec`s, certified `BusinessTerm`/`MetricDefinition` TBox & graph triples.
    Apache Ossie models are read as well.
    """
    if is_ossie(raw):
        raw = ossie_to_exchange(raw)
    acls = list(default_acl_groups or ["public"])
    model_id = str(raw.get("model_id") or raw.get("name") or f"osi_{tenant_id}").strip()
    title = str(raw.get("title") or raw.get("description") or f"OSI Semantic Model ({model_id})").strip()

    raw_tables = list(_as_list(raw.get("tables")))
    raw_terms = list(_as_list(raw.get("terms")))
    raw_metrics = list(_as_list(raw.get("metrics")))
    raw_rels = list(_as_list(raw.get("relationships")))

    # Also support `semantic_models: [{name, datasets/tables, metrics, dimensions, relationships}]`
    if isinstance(raw.get("semantic_models"), list):
        for sm in raw["semantic_models"]:
            if not isinstance(sm, dict):
                continue
            model_id = str(sm.get("name") or model_id)
            for ds in sm.get("datasets") or sm.get("tables") or []:
                if isinstance(ds, dict):
                    raw_tables.append(
                        {
                            "asset_fqn": ds.get("physical_name") or ds.get("asset_fqn") or ds.get("name"),
                            "description": ds.get("description", ""),
                            "primary_keys": ds.get("primary_keys") or [],
                            "columns": ds.get("columns") or ds.get("fields") or ds.get("dimensions") or [],
                        }
                    )
            for m in sm.get("metrics") or []:
                if isinstance(m, dict):
                    raw_metrics.append(
                        {
                            "metric_id": m.get("name") or m.get("metric_id"),
                            "display_name": m.get("label") or m.get("display_name") or m.get("name"),
                            "description": m.get("description", ""),
                            "sql_expr": m.get("expr") or m.get("expression") or m.get("sql_expr", ""),
                            "source_assets": [
                                str(a) for a in (m.get("source_assets") or ([m["dataset"]] if m.get("dataset") else []))
                            ],
                        }
                    )
            for r in sm.get("relationships") or []:
                if isinstance(r, dict):
                    raw_rels.append(r)

    # Index relationships by `left_asset` FQN
    fks_by_fqn: dict[str, list[CatalogForeignKeySpec]] = {}
    short_to_fqn: dict[str, str] = {}
    normalized_table_entries: list[tuple[str, dict[str, Any]]] = []
    for t_obj in raw_tables:
        if not isinstance(t_obj, dict):
            continue
        raw_fqn = str(t_obj.get("asset_fqn") or t_obj.get("name") or "")
        if not raw_fqn:
            continue
        cat, sch, tbl_n = _split_table_fqn(raw_fqn, default_catalog="osi", default_schema="semantic")
        fqn = f"{cat}.{sch}.{tbl_n}"
        short_to_fqn[raw_fqn.lower()] = fqn
        short_to_fqn[tbl_n.lower()] = fqn
        normalized_table_entries.append((fqn, t_obj))

    for r_obj in raw_rels:
        if not isinstance(r_obj, dict):
            continue
        l_raw = str(r_obj.get("left_asset") or r_obj.get("from_table") or r_obj.get("left_dataset") or "")
        r_raw = str(r_obj.get("right_asset") or r_obj.get("to_table") or r_obj.get("right_dataset") or "")
        l_col = str(r_obj.get("left_col") or r_obj.get("from_column") or "id")
        r_col = str(r_obj.get("right_col") or r_obj.get("to_column") or "id")
        if not l_raw or not r_raw:
            continue
        l_fqn = short_to_fqn.get(l_raw.lower()) or ".".join(_split_table_fqn(l_raw, "osi", "semantic"))
        r_fqn = short_to_fqn.get(r_raw.lower()) or ".".join(_split_table_fqn(r_raw, "osi", "semantic"))
        fks_by_fqn.setdefault(l_fqn, []).append(
            CatalogForeignKeySpec(
                from_column=l_col,
                to_table=r_fqn,
                to_column=r_col,
                constraint_name=f"osi_rel_{l_fqn.rsplit('.', 1)[-1]}_{l_col}_{r_col}",
            )
        )

    # Map terms and metrics onto their source tables
    terms_by_fqn: dict[str, list[str]] = {}
    metrics_by_fqn: dict[str, list[str]] = {}
    semantic_classes: dict[str, OntologyClassDef] = {}
    extra_triples: list[dict[str, Any]] = []

    for term in raw_terms:
        if not isinstance(term, dict):
            continue
        t_name = str(term.get("name") or term.get("term_id") or "").strip()
        if not t_name:
            continue
        syns = [str(s) for s in _as_list(term.get("synonyms")) if str(s).strip()]
        cls_name = _term_class_name(t_name)
        semantic_classes[cls_name] = OntologyClassDef(
            class_name=cls_name,
            upper_category=RelationalSchemaOntologyInducer.infer_upper_category(cls_name, TableArchetype.DOMAIN_ENTITY),
            description=str(term.get("description") or f"OSI semantic term '{t_name}'"),
            synonyms=list(dict.fromkeys(([t_name] if t_name != cls_name else []) + syns)),
            source_kb_ids=[kb_id],
            confidence=0.97,
            status=(
                OntologyStatus.APPROVED
                if str(term.get("cert_status", "CERTIFIED")).upper() in {"CERTIFIED", "APPROVED"}
                else OntologyStatus.QUARANTINED_CANDIDATE
            ),
        )
        for asset in _as_list(term.get("mapped_assets")):
            fqn = short_to_fqn.get(str(asset).lower()) or ".".join(_split_table_fqn(str(asset), "osi", "semantic"))
            terms_by_fqn.setdefault(fqn, []).append(t_name)

    for met in raw_metrics:
        if not isinstance(met, dict):
            continue
        m_name = str(met.get("display_name") or met.get("metric_id") or "").strip()
        if not m_name:
            continue
        sql_expr = str(met.get("sql_expr") or "")
        for asset in _as_list(met.get("source_assets")):
            fqn = short_to_fqn.get(str(asset).lower()) or ".".join(_split_table_fqn(str(asset), "osi", "semantic"))
            metrics_by_fqn.setdefault(fqn, []).append(m_name)
            extra_triples.append(
                {
                    "subject": fqn,
                    "subject_class": "DataTable",
                    "predicate": "MEASURES_METRIC",
                    "object": m_name,
                    "object_class": "MetricDefinition",
                    "confidence": 1.0,
                    "qualifiers": {
                        "sql_expr": sql_expr, "grain": str(met.get("default_grain") or ""),
                        "description": str(met.get("description") or ""), "synonyms": [str(x) for x in met.get("synonyms") or []],
                    },
                }
            )

    tables: list[CatalogTableSpec] = []
    for fqn, t_obj in normalized_table_entries:
        cat, sch, tbl_n = fqn.split(".", 2)
        pks = {str(k).lower() for k in (t_obj.get("primary_keys") or [])}
        cols: list[CatalogColumnSpec] = []
        for c_obj in t_obj.get("columns") or []:
            if not isinstance(c_obj, dict) or not c_obj.get("name"):
                continue
            cname = str(c_obj["name"])
            is_pk = bool(c_obj.get("is_primary_key") or cname.lower() in pks)
            cols.append(
                CatalogColumnSpec(
                    name=cname,
                    data_type=str(c_obj.get("data_type") or c_obj.get("type") or "STRING").upper(),
                    nullable=bool(c_obj.get("is_nullable", not is_pk)),
                    is_primary_key=is_pk,
                    comment=str(c_obj.get("description") or ""),
                    sample_values=[str(v) for v in _as_list(c_obj.get("sample_values"))[:5]],
                )
            )
        declared = [str(g) for g in _as_list(t_obj.get("acl_groups"))]
        t_acls = [g for g in declared if g in acls] if declared else acls
        if not t_acls:
            raise ValueError(f"Table '{fqn}' ACL groups {declared} share no group with the contract's {acls}.")
        tables.append(
            CatalogTableSpec(
                catalog_name=cat,
                schema_name=sch,
                table_name=tbl_n,
                comment=str(t_obj.get("description") or ""),
                acl_groups=t_acls,
                columns=cols,
                foreign_keys=fks_by_fqn.get(fqn, []),
                business_terms=sorted(set(terms_by_fqn.get(fqn, []))),
                metrics=sorted(set(metrics_by_fqn.get(fqn, []))),
            )
        )

    osi_doc = RawDocumentInput(
        doc_id=f"osi_model_{re.sub(r'[^A-Za-z0-9_]+', '_', model_id)}",
        kb_id=kb_id,
        tenant_id=tenant_id,
        domain_tag="osi_semantics",
        title=title,
        source_uri=f"osi://{model_id}",
        acl_groups=acls,
        content=(
            f"# Open Semantic Interchange Model `{model_id}`\n"
            f"Tables: {', '.join(t.fqn for t in tables) or 'none'}\n"
            f"Business Terms: {', '.join(sorted(semantic_classes.keys())) or 'none'}\n"
            f"Metrics: {', '.join(str(m.get('display_name') or m.get('metric_id')) for m in raw_metrics if isinstance(m, dict)) or 'none'}\n"
            + "".join(
                f"\n- **{m.get('display_name') or m.get('metric_id')}**: {m.get('description') or 'No description'}"
                + (f" Formula: `{m['sql_expr']}`" if m.get("sql_expr") else "")
                + (f" Also called: {', '.join(m['synonyms'])}." if m.get("synonyms") else "")
                for m in raw_metrics
                if isinstance(m, dict)
            )
        ),
        metadata={
            "contract_id": model_id,
            "contract_format": "osi",
            "structured_triples": extra_triples,
        },
    )

    return (
        model_id,
        title,
        tables,
        semantic_classes,
        [osi_doc],
        len(raw_terms),
        len(raw_metrics),
    )


def _clean_osi_summary(summary: str | None) -> str:
    if not summary:
        return ""
    if " mentioned in KB " in summary:
        return ""
    return summary


def export_osi_semantic_model_yaml(
    tenant_id: str,
    tbox: EnterpriseCompiledTBox,
    entities: dict[str, KGEntityNode],
    active_edges: Sequence[KGRelationEdge],
    caller_acl_groups: Sequence[str] | None = None,
) -> str:
    """
    Exports an ABAC-filtered Open Semantic Interchange (`osi_semantic_interchange` v1.0)
    YAML document compatible with `adk-auto-ontology-nl2sql`'s `osi_yaml_adapter.py`.
    Restricted DataTables, columns, metrics, terms, and join relationships outside
    `caller_acl_groups` are omitted.
    """
    visible_entities = {
        eid: ent
        for eid, ent in entities.items()
        if ent.governance_bucket != OntologyStatus.DEPRECATED
        and _is_acl_visible(ent.acl_groups, caller_acl_groups)
    }
    visible_edges = [
        e
        for e in active_edges
        if e.t_invalid == "ACTIVE"
        and e.governance_bucket != OntologyStatus.DEPRECATED
        and e.source_entity_id in visible_entities
        and e.target_entity_id in visible_entities
        and _is_acl_visible(e.acl_groups, caller_acl_groups)
    ]

    table_entities = {
        ent.canonical_name: ent
        for ent in visible_entities.values()
        if ent.ontology_class == "DataTable"
    }
    cols_by_table: dict[str, list[dict[str, Any]]] = {fqn: [] for fqn in table_entities}
    pks_by_table: dict[str, list[str]] = {fqn: [] for fqn in table_entities}
    class_to_tables: dict[str, list[str]] = {}
    metrics_map: dict[str, dict[str, Any]] = {}
    relationships_list: list[dict[str, Any]] = []

    for edge in visible_edges:
        s_ent = visible_entities[edge.source_entity_id]
        t_ent = visible_entities[edge.target_entity_id]

        if edge.predicate == "HAS_COLUMN" and s_ent.canonical_name in table_entities:
            col_short = t_ent.canonical_name.rsplit(".", 1)[-1]
            is_pk = bool(edge.qualifiers.get("is_primary_key", False))
            if is_pk and col_short not in pks_by_table[s_ent.canonical_name]:
                pks_by_table[s_ent.canonical_name].append(col_short)
            cols_by_table[s_ent.canonical_name].append(
                {
                    "name": col_short,
                    "data_type": str(edge.qualifiers.get("data_type", "STRING")),
                    "is_nullable": bool(edge.qualifiers.get("nullable", not is_pk)),
                    "description": _clean_osi_summary(t_ent.summary),
                }
            )
        elif edge.predicate == "IMPLEMENTS_DOMAIN_CLASS" and s_ent.canonical_name in table_entities:
            class_to_tables.setdefault(t_ent.canonical_name, []).append(s_ent.canonical_name)
        elif edge.predicate == "MAPS_TO_TERM" and s_ent.canonical_name in table_entities:
            class_to_tables.setdefault(t_ent.canonical_name, []).append(s_ent.canonical_name)
        elif edge.predicate == "MEASURES_METRIC" and s_ent.canonical_name in table_entities:
            m_name = t_ent.canonical_name
            m_entry = metrics_map.setdefault(
                m_name,
                {
                    "metric_id": f"met_{re.sub(r'[^a-z0-9_]+', '_', m_name.lower())}",
                    "display_name": m_name,
                    "synonyms": [x for x in edge.qualifiers.get("synonyms") or t_ent.aliases if x != m_name],
                    "description": str(edge.qualifiers.get("description") or "") or _clean_osi_summary(t_ent.summary) or f"Metric measured on {s_ent.canonical_name}",
                    "sql_expr": str(edge.qualifiers.get("sql_expr") or edge.qualifiers.get("measure_column") or ""),
                    "source_assets": [],
                    "required_filters": [],
                    "default_grain": str(edge.qualifiers.get("grain") or edge.qualifiers.get("grain_class") or ""),
                    "cert_status": "CERTIFIED",
                },
            )
            if s_ent.canonical_name not in m_entry["source_assets"]:
                m_entry["source_assets"].append(s_ent.canonical_name)
        elif edge.predicate == "JOINS_WITH" and (
            s_ent.canonical_name in table_entities and t_ent.canonical_name in table_entities
        ):
            relationships_list.append(
                {
                    "left_asset": s_ent.canonical_name,
                    "left_col": str(edge.qualifiers.get("from_column") or "id"),
                    "right_asset": t_ent.canonical_name,
                    "right_col": str(edge.qualifiers.get("to_column") or "id"),
                    "cardinality": "N:1",
                    "semantic_predicate": str(edge.qualifiers.get("semantic_predicate") or "JOINS_WITH"),
                    "confidence": float(edge.confidence),
                    "provenance": "INFERRED_FROM_COLUMN_NAMES" if edge.qualifiers.get("inferred") else "KG_ONTOLOGY_FABRIC",
                    "cert_status": "CERTIFIED" if edge.governance_bucket == OntologyStatus.APPROVED else "CANDIDATE",
                }
            )

    tables_out = [
        {
            "asset_fqn": fqn,
            "provider_id": str(t_ent.properties.get("platform") or "warehouse"),
            "tier": "GOLD",
            "description": _clean_osi_summary(t_ent.summary),
            "primary_keys": sorted(pks_by_table.get(fqn, [])),
            "mandatory_filters": [],
            "columns": sorted(cols_by_table.get(fqn, []), key=lambda c: c["name"]),
        }
        for fqn, t_ent in sorted(table_entities.items())
    ]

    meta_classes = CORE_META_CLASSES
    hidden_table_fqns = {
        ent.canonical_name
        for ent in entities.values()
        if ent.ontology_class == "DataTable"
        and ent.canonical_name not in table_entities
    }
    terms_out: list[dict[str, Any]] = []
    for cname, cdef in sorted(tbox.classes.items()):
        if cname in meta_classes or cdef.status == OntologyStatus.DEPRECATED:
            continue
        mapped = sorted(set(class_to_tables.get(cname, [])))
        desc = cdef.description
        for h_fqn in hidden_table_fqns:
            if h_fqn in desc:
                replacement = f"`{mapped[0]}`" if mapped else "restricted dataset"
                desc = desc.replace(f"`{h_fqn}`", replacement).replace(h_fqn, replacement.strip("`"))
        # When caller_acl_groups is restricted and a class was exclusively backed by tables
        # in the graph, only expose `mapped_assets` visible to the caller.
        terms_out.append(
            {
                "term_id": f"term_{re.sub(r'[^a-z0-9_]+', '_', cname.lower())}",
                "name": cname,
                "upper_category": cdef.upper_category.value,
                "synonyms": list(cdef.synonyms),
                "description": desc,
                "mapped_assets": mapped,
                "mapped_columns": list(cdef.required_properties),
                "cert_status": "CERTIFIED" if cdef.status == OntologyStatus.APPROVED else "CANDIDATE",
            }
        )

    payload = {
        "schema_version": "1.0",
        "format": "osi_semantic_interchange",
        "tenant_id": tenant_id,
        "tbox_version": tbox.version,
        "tables": tables_out,
        "terms": terms_out,
        "metrics": [metrics_map[k] for k in sorted(metrics_map.keys())],
        "relationships": sorted(
            relationships_list,
            key=lambda r: (r["left_asset"], r["left_col"], r["right_asset"], r["right_col"]),
        ),
    }
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


def build_contract_draft_tbox(
    base_tbox: EnterpriseCompiledTBox,
    tenant_id: str,
    kb_id: str,
    platform_label: str,
    tables: Sequence[CatalogTableSpec],
    semantic_classes: dict[str, OntologyClassDef],
    catalog_classes: dict[str, OntologyClassDef],
    catalog_relations: dict[str, OntologyRelationDef],
    default_acl_groups: Sequence[str],
) -> tuple[EnterpriseCompiledTBox, list[RawDocumentInput], int, int]:
    """
    Compiles catalog + data-contract + schema-induced domain classes & relations onto a cloned
    `draft_tbox` without mutating `base_tbox`, returning `(draft_tbox, schema_docs, classes_added, relations_added)`.
    """
    draft = base_tbox.model_copy(deep=True)
    contract_classes, contract_relations = get_data_contract_tbox_definitions()

    for cname, cdef in {**catalog_classes, **contract_classes}.items():
        draft.classes.setdefault(cname, cdef.model_copy(deep=True))
    for rname, rdef in {**catalog_relations, **contract_relations}.items():
        draft.relations.setdefault(rname, rdef.model_copy(deep=True))

    # Add explicit semantic classes from contract `definitions` / OSI `terms` first so schema induction aligns to them!
    if core := sorted(set(semantic_classes) & CORE_META_CLASSES):
        raise ValueError(f"Contract terms cannot redefine core catalog classes: {core}")
    for cname, cdef in semantic_classes.items():
        draft.classes[cname] = cdef.model_copy(deep=True)
        for syn in [cname, *cdef.synonyms]:
            norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
            if norm:
                draft.class_alias_to_canonical[norm] = cname

    schema_docs: list[RawDocumentInput] = []
    induced_cls_count = len(semantic_classes)
    induced_rel_count = 0

    if tables:
        ind_req = SchemaOntologyInductionRequest(
            tenant_id=tenant_id,
            kb_id=f"{kb_id}_domain_onto",
            platform=platform_label,
            tables=list(tables),
            default_acl_groups=list(default_acl_groups or ["public"]),
            auto_build_graph=False,
        )
        ind_classes, ind_relations, s_docs, ind_res = RelationalSchemaOntologyInducer.induce_from_schema(
            ind_req, draft
        )
        schema_docs.extend(s_docs)
        for cname, cdef in ind_classes.items():
            if cname in semantic_classes:
                # Preserve richer contract business definition while merging required_properties & synonyms
                merged_syns = list(dict.fromkeys([*draft.classes[cname].synonyms, *cdef.synonyms]))
                merged_props = list(
                    dict.fromkeys([*draft.classes[cname].required_properties, *cdef.required_properties])
                )
                draft.classes[cname] = draft.classes[cname].model_copy(
                    update={"synonyms": merged_syns, "required_properties": merged_props}
                )
            else:
                draft.classes[cname] = cdef
                induced_cls_count += 1
            for syn in [cname, *draft.classes[cname].synonyms]:
                norm = syn.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
                if norm:
                    draft.class_alias_to_canonical[norm] = cname

        for rname, rdef in ind_relations.items():
            draft.relations[rname] = rdef
            for syn in [rname, *rdef.synonyms]:
                norm = syn.strip().upper().replace(" ", "_").replace("-", "_")
                if norm:
                    draft.relation_alias_to_canonical[norm] = rname
        induced_rel_count = ind_res.domain_relations_induced

    draft.updated_at = utc_now_iso()
    return draft, schema_docs, induced_cls_count, induced_rel_count
