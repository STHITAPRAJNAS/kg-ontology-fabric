from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Sequence
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

SHARED_TENANT_ID = "__shared__"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_domain_path(raw: str | None) -> str:
    """
    Normalizes an enterprise Domain / Subdomain hierarchy path (e.g. 'Finance / Treasury' -> 'finance/treasury').
    Rejects '..' path traversal segments while preserving flat domain tags like 'sre_cloud'.
    """
    if not raw:
        return ""
    cleaned = str(raw).strip().replace("\\", "/")
    if not cleaned:
        return ""
    segments: list[str] = []
    for part in cleaned.split("/"):
        seg = part.strip()
        if not seg or seg == ".":
            continue
        if seg == "..":
            raise ValueError(f"Path traversal ('..') is forbidden in domain_path: '{raw[:120]}'")
        slug = re.sub(r"[^a-z0-9._-]+", "_", seg.lower()).strip("_")
        if slug in ("", ".", ".."):
            raise ValueError(f"Invalid segment in domain_path: '{raw[:120]}'")
        segments.append(slug)
    return "/".join(segments)


def domain_matches_filter(item_domain: str | None, domain_filters: Sequence[str] | None) -> bool:
    """
    Hierarchical prefix match for Domain / Subdomain filters:
    `domain_filters=['finance']` matches `'finance'`, `'finance/billing'`, and `'finance/treasury'`,
    without matching sibling domains like `'finances'`.
    """
    if not domain_filters:
        return True
    norm_item = normalize_domain_path(item_domain)
    if not norm_item:
        return False
    normalized_filters = [normalize_domain_path(f) for f in domain_filters if f and normalize_domain_path(f)]
    if not normalized_filters:
        return True
    return any(norm_item == nf or norm_item.startswith(f"{nf}/") for nf in normalized_filters)


def normalize_ontology_class_name(raw: str | None) -> str:
    """
    Normalizes an LLM- or user-proposed ontology class name into a clean PascalCase IRI-safe
    identifier (e.g. 'TLS Terminator' -> 'TLSTerminator', 'hardware security module' -> 'HardwareSecurityModule').
    Preserves clean single-token PascalCase names (e.g. 'CloudService', 'SLAContract').
    """
    cleaned = str(raw or "").strip()
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", cleaned):
        return cleaned[0].upper() + cleaned[1:]
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", cleaned) if p]
    if not parts:
        return "DomainConcept"
    joined = "".join(p if p[0].isupper() else (p[0].upper() + p[1:]) for p in parts)
    if joined[0].isdigit():
        joined = f"Concept{joined}"
    return joined


def normalize_ontology_predicate(raw: str | None) -> str:
    """
    Normalizes an LLM- or user-proposed ontology relation predicate into UPPER_SNAKE_CASE
    (e.g. 'requires immediate/deployment' -> 'REQUIRES_IMMEDIATE_DEPLOYMENT', 'initiatedBy' -> 'INITIATED_BY').
    """
    words = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", str(raw or "").strip())
    cleaned = re.sub(r"[^A-Z0-9]+", "_", words.upper()).strip("_")
    if not cleaned:
        return "RELATED_TO"
    if cleaned[0].isdigit():
        cleaned = f"REL_{cleaned}"
    return cleaned


class UpperOntologyCategory(str, Enum):
    """
    Layer-0 Upper Ontology Categories anchoring all induced domain classes across 100s of KBs.
    Prevents semantic unmooring and drives cross-KB ontology alignment & entity resolution blocking.
    """

    ACTOR_OR_ORG = "p:ActorOrOrg"
    SYSTEM_OR_ASSET = "p:SystemOrAsset"
    PROCESS_OR_EVENT = "p:ProcessOrEvent"
    POLICY_OR_STANDARD = "p:PolicyOrStandard"
    DATA_OR_ARTIFACT = "p:DataOrArtifact"
    LOCATION_OR_REGION = "p:LocationOrRegion"
    METRIC_OR_FINANCIAL = "p:MetricOrFinancial"


class OntologyStatus(str, Enum):
    APPROVED = "APPROVED"
    QUARANTINED_CANDIDATE = "QUARANTINED_CANDIDATE"
    DEPRECATED = "DEPRECATED"


class KBSourceType(str, Enum):
    EXISTING_PGVECTOR_KB = "EXISTING_PGVECTOR_KB"
    EXISTING_OPENSEARCH_KB = "EXISTING_OPENSEARCH_KB"
    MANAGED_RAW_DOC_KB = "MANAGED_RAW_DOC_KB"


# Knowledge bases of other teams: the app keeps pointers, and reads text and vectors where they are
OUTSIDE_SOURCES = frozenset({KBSourceType.EXISTING_PGVECTOR_KB, KBSourceType.EXISTING_OPENSEARCH_KB})


class PageMetadataMapping(BaseModel):
    """Maps optional page-level metadata keys inside embedded vector chunk metadata."""

    page_id: str | None = None
    chunk_index: str | None = None
    title: str | None = None
    url: str | None = None
    space: str | None = None
    version: str | None = None
    labels: str | None = None
    ancestors: str | None = None
    status: str | None = None
    author: str | None = None
    updated_at: str | None = None
    view_count: str | None = None
    inbound_links: str | None = None


class ImportedPageMetadataRecord(BaseModel):
    """Out-of-band Confluence/SharePoint page metadata & permissions stored in `kg_page_metadata`."""

    tenant_id: str = "enterprise_default"
    kb_id: str = ""
    page_id: str
    acl_groups: list[str] | None = None
    version: str | None = None
    updated_at: str | None = None
    space: str | None = None
    labels: list[str] | None = None
    author: str | None = None
    owner: str | None = None
    view_count: int | None = None
    inbound_links: int | None = None

    def model_post_init(self, __context: Any) -> None:
        self.page_id = self.page_id.strip()
        if not self.page_id:
            raise ValueError("`page_id` in ImportedPageMetadataRecord must be non-empty.")
        if self.acl_groups is not None:
            cleaned = sorted({str(g).strip().lower() for g in self.acl_groups if str(g).strip()})
            if not cleaned:
                raise ValueError("`acl_groups` in ImportedPageMetadataRecord cannot be an empty list.")
            self.acl_groups = cleaned


class VectorKBColumnMapping(BaseModel):
    """Maps heterogeneous legacy pgvector table columns into the unified reader contract."""

    layout: Literal["custom", "llamaindex"] = "custom"
    id_column: str = "chunk_id"
    text_column: str = "content"
    embedding_column: str = "embedding"
    metadata_column: str = "metadata"
    doc_id_column: str = "doc_id"
    updated_at_column: str = "updated_at"

    def model_post_init(self, __context: Any) -> None:
        if self.layout == "llamaindex":
            explicit = self.model_fields_set
            if "id_column" not in explicit:
                self.id_column = "node_id"
            if "text_column" not in explicit:
                self.text_column = "text"
            if "metadata_column" not in explicit:
                self.metadata_column = "metadata_"
            if "doc_id_column" not in explicit:
                self.doc_id_column = ""
            if "updated_at_column" not in explicit:
                self.updated_at_column = ""


class VectorKBRegistration(BaseModel):
    """
    Metadata registration for one of potentially 100s of enterprise vector KBs.
    Each KB can live in its own Postgres schema/table and have its own native embedding dimension.
    """

    kb_id: str = Field(..., description="Unique KB identifier, e.g. 'kb_014_sre_incidents'")
    tenant_id: str = Field(
        default="enterprise_default",
        description="Hard database isolation boundary (PostgreSQL RLS + Neo4j tenant_id). Use '__shared__' or shared_across_tenants=True for cross-tenant reference KBs.",
    )
    domain_tag: str = Field(
        ...,
        description="Enterprise domain or hierarchical domain/subdomain path, e.g. 'finance', 'finance/treasury', 'sre_cloud'.",
    )
    shared_across_tenants: bool = Field(
        default=False,
        description="When True (or tenant_id='__shared__'), this KB is readable across all isolated DB tenants (still governed by ABAC acl_groups). Writes require platform_admin.",
    )
    source_type: KBSourceType = Field(default=KBSourceType.EXISTING_PGVECTOR_KB)
    postgres_dsn_alias: str = Field(
        default="primary_pgvector_cluster",
        description="Name of the database in KG_FABRIC_PG_DSN_ALIASES, or of the cluster in KG_FABRIC_OPENSEARCH_ALIASES",
    )
    schema_name: str = Field(default="public")
    table_name: str = Field(..., description="PostgreSQL pgvector table, or OpenSearch index, backing this KB")
    embedding_dim: int = Field(default=768, ge=16, le=4096)
    embedding_model_id: str = Field(default="text-embedding-004")
    column_mapping: VectorKBColumnMapping = Field(default_factory=VectorKBColumnMapping)
    page_mapping: PageMetadataMapping = Field(default_factory=PageMetadataMapping)
    acl_metadata_keys: list[str] = Field(
        default_factory=list,
        description="Optional metadata keys containing immutable principal IDs (e.g. SharePoint `allowed_group_ids`, `allowed_siteGroup_ids`, `allowed_user_ids`). Display-name keys are forbidden.",
    )
    default_acl_groups: list[str] | None = Field(
        default=None,
        description=(
            "Optional fallback ACL groups applied ONLY when a source row in an existing pgvector KB "
            "omits `metadata.acl_groups`. When None (default), rows without `acl_groups` are refused."
        ),
    )
    acknowledge_no_page_restrictions: bool = Field(
        default=False,
        description="Required (and recorded in the governance audit trail) before applying space-wide `default_acl_groups` to a LlamaIndex table lacking per-page restrictions.",
    )
    owner_team: str = Field(default="platform-engineering")
    security_classification: str = Field(default="INTERNAL")
    registered_at: str = Field(default_factory=utc_now_iso)

    def model_post_init(self, __context: Any) -> None:
        from .acl import _token_prefix_for_metadata_key

        self.domain_tag = normalize_domain_path(self.domain_tag) or "general"
        if self.source_type == KBSourceType.EXISTING_OPENSEARCH_KB and "id_column" not in self.column_mapping.model_fields_set:
            self.column_mapping = self.column_mapping.model_copy(update={"id_column": "_id"})
        cleaned_keys: list[str] = []
        for k in self.acl_metadata_keys:
            ks = str(k).strip()
            if not ks:
                continue
            _token_prefix_for_metadata_key(ks)  # raises ValueError on *_display_names
            if ks not in cleaned_keys:
                cleaned_keys.append(ks)
        self.acl_metadata_keys = cleaned_keys
        if self.default_acl_groups is not None:
            cleaned = sorted({str(g).strip().lower() for g in self.default_acl_groups if str(g).strip()})
            self.default_acl_groups = cleaned or None
        if (
            self.column_mapping.layout == "llamaindex"
            and self.default_acl_groups is not None
            and not self.acknowledge_no_page_restrictions
        ):
            raise ValueError(
                "LlamaIndex tables (such as Confluence) do not carry page-level restrictions; "
                "either import page permissions via `kg-fabric import-page-metadata` or set "
                "`acknowledge_no_page_restrictions=True` (recorded in the audit trail)."
            )
        if self.shared_across_tenants:
            self.tenant_id = SHARED_TENANT_ID
        elif self.tenant_id == SHARED_TENANT_ID:
            self.shared_across_tenants = True


def _without_nul(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace("\x00", "") if "\x00" in value else value
    if isinstance(value, dict):
        return {_without_nul(k): _without_nul(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_nul(v) for v in value]
    return value


class RawDocumentInput(BaseModel):
    """Raw unstructured or semi-structured document ingested via LlamaIndex node parsing."""

    doc_id: str
    kb_id: str
    tenant_id: str = "enterprise_default"
    domain_tag: str = "general"
    shared_across_tenants: bool = False
    title: str
    source_uri: str = ""
    mime_type: str = "text/markdown"
    content: str
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    metadata: dict[str, Any] = Field(default_factory=dict)
    okf_concept: dict[str, Any] | None = Field(default=None, exclude_if=lambda v: v is None, description="Set by an OKF import.")

    def model_post_init(self, __context: Any) -> None:
        # PostgreSQL stores no NUL characters, and one of them would fail the whole batch
        self.title, self.content, self.metadata = _without_nul(self.title), _without_nul(self.content), _without_nul(self.metadata)
        self.domain_tag = normalize_domain_path(self.domain_tag) or "general"
        if self.shared_across_tenants:
            self.tenant_id = SHARED_TENANT_ID
        elif self.tenant_id == SHARED_TENANT_ID:
            self.shared_across_tenants = True


class VectorChunkRecord(BaseModel):
    """
    Canonical representation of a chunk either reverse-hydrated from an existing pgvector KB
    or produced by the LlamaIndex RawDocumentIngestor.
    """

    chunk_id: str
    kb_id: str
    tenant_id: str = "enterprise_default"
    domain_tag: str = "general"
    doc_id: str
    text: str
    content_sha256: str = ""
    native_embedding: list[float] = Field(default_factory=list)
    native_embedding_dim: int = 0
    canonical_embedding: list[float] = Field(default_factory=list)
    parent_node_id: str | None = None
    prev_node_id: str | None = None
    next_node_id: str | None = None
    section_path: str = ""
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: str = Field(default_factory=utc_now_iso)

    def model_post_init(self, __context: Any) -> None:
        self.domain_tag = normalize_domain_path(self.domain_tag) or "general"
        if not self.content_sha256:
            self.content_sha256 = compute_sha256(self.text)
        if self.native_embedding and not self.native_embedding_dim:
            self.native_embedding_dim = len(self.native_embedding)


class OntologyRelationRule(BaseModel):
    """What one class requires of one relation, checked with SHACL."""

    predicate: str
    target_classes: list[str] = Field(default_factory=list)
    min_count: int | None = None
    max_count: int | None = None
    differs_from: str | None = Field(
        default=None, description="Predicate that may not lead to the same item, e.g. maker and approver."
    )


class OntologyPropertyRule(BaseModel):
    """What one class requires of one property, checked with SHACL."""

    name: str
    required: bool = False
    pattern: str = ""


class OntologyClassDef(BaseModel):
    """Terminological Box (TBox) Class Definition with cross-KB alignment & Domain/Subdomain provenance."""

    class_name: str
    upper_category: UpperOntologyCategory
    domain_path: str = Field(
        default="",
        description="Optional enterprise domain or domain/subdomain path owning/specializing this class (e.g. 'finance/treasury').",
    )
    parent_class: str | None = Field(
        default=None,
        description="Optional parent ontology class (`rdfs:subClassOf` / OKF `extends`) when a subdomain specializes a parent domain class.",
    )
    description: str = ""
    external_ref: str = Field(
        default="",
        description="Optional verified published external standard identifier/IRI (e.g. FIBO, ISO 20022, Schema.org). Empty unless verified.",
    )
    synonyms: list[str] = Field(default_factory=list)
    required_properties: list[str] = Field(default_factory=list)
    property_rules: list[OntologyPropertyRule] = Field(default_factory=list)
    relation_rules: list[OntologyRelationRule] = Field(default_factory=list)
    disjoint_with: list[str] = Field(default_factory=list)
    policies: list[str] = Field(default_factory=list, description="Titles of the policies that govern this class.")
    defined_in: str = Field(
        default="",
        description="`okf://<bundle>/<path>` of the ontology file that defines this class. Builds may not change it then.",
    )
    source_kb_ids: list[str] = Field(default_factory=list)
    support_chunk_count: int = 1
    confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    status: OntologyStatus = OntologyStatus.APPROVED

    def model_post_init(self, __context: Any) -> None:
        if self.domain_path:
            self.domain_path = normalize_domain_path(self.domain_path)


class OntologyRelationDef(BaseModel):
    """Terminological Box (TBox) Object Property / Predicate Rule."""

    predicate: str
    domain_path: str = Field(
        default="",
        description="Optional enterprise domain or domain/subdomain path defining this predicate.",
    )
    domain_classes: list[str] = Field(default_factory=list)
    range_classes: list[str] = Field(default_factory=list)
    description: str = ""
    external_ref: str = Field(
        default="",
        description="Optional verified published external standard identifier/IRI (e.g. FIBO, ISO 20022, Schema.org). Empty unless verified.",
    )
    synonyms: list[str] = Field(default_factory=list)
    is_functional: bool = False
    is_transitive: bool = False
    inverse_predicate: str | None = None
    defined_in: str = Field(
        default="",
        description="`okf://<bundle>/<path>` of the ontology file that defines this relation. Builds may not change it then.",
    )
    source_kb_ids: list[str] = Field(default_factory=list)
    support_chunk_count: int = 1
    confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    status: OntologyStatus = OntologyStatus.APPROVED

    def model_post_init(self, __context: Any) -> None:
        if self.domain_path:
            self.domain_path = normalize_domain_path(self.domain_path)


class OntologyAuditEntry(BaseModel):
    """Governance audit record for per-concept approve / reject / merge actions."""

    entry_id: str
    tenant_id: str
    action: str  # "APPROVE" | "REJECT" | "MERGE"
    concept_kind: str  # "CLASS" | "RELATION"
    concept_name: str
    target_name: str | None = None
    actor: str = "system"
    reason: str = ""
    tbox_version: str = "1.0.0"
    created_at: str = Field(default_factory=utc_now_iso)


class OntologyConceptReviewRequest(BaseModel):
    """Per-concept governance review request: approve, reject, or merge a class/relation."""

    tenant_id: str = "enterprise_default"
    concept_kind: str = Field(..., description="'CLASS' or 'RELATION'")
    concept_name: str
    action: str = Field(..., description="'approve', 'reject', or 'merge'")
    target_name: str | None = Field(
        default=None, description="Target canonical class/relation name when action='merge'"
    )
    relink_to: str | None = Field(
        default=None,
        description="Optional target canonical class/relation to re-point existing graph entities/edges when action='reject'",
    )
    enforce_blast_radius: bool = Field(
        default=False,
        description="When True, blocks rejecting/deprecating a concept with non-zero blast radius unless relink_to is supplied.",
    )
    reason: str = ""


class EnterpriseCompiledTBox(BaseModel):
    """
    Compiled & aligned Enterprise Ontology across 100s of KBs.
    Includes Approved classes/predicates, Quarantined candidates, alias lookup maps,
    and an immutable per-concept governance audit trail.
    """

    tenant_id: str = "enterprise_default"
    version: str = "1.0.0"
    extraction_schema_epoch: str = Field(
        default="1.0.0",
        description="Monotonic schema compatibility epoch for chunk watermarks; only increments on breaking ontology changes, decoupling routine metadata/additive TBox edits from global re-extraction.",
    )
    induced_from_kb_count: int = 0
    covered_kb_ids: list[str] = Field(
        default_factory=list,
        description="Distinct KB IDs whose pages/chunks have been covered by ontology induction.",
    )
    sampled_centroid_chunks: int = 0
    total_corpus_chunks: int = 0
    classes: dict[str, OntologyClassDef] = Field(default_factory=dict)
    relations: dict[str, OntologyRelationDef] = Field(default_factory=dict)
    class_alias_to_canonical: dict[str, str] = Field(default_factory=dict)
    relation_alias_to_canonical: dict[str, str] = Field(default_factory=dict)
    audit_trail: list[OntologyAuditEntry] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)

    def resolve_class(self, raw_class_name: str) -> str:
        norm = re.sub(r"[^a-z0-9]", "", raw_class_name.strip().lower())
        return self.class_alias_to_canonical.get(norm, normalize_ontology_class_name(raw_class_name))

    def is_a(self, class_name: str, wanted: Collection[str]) -> bool:
        """True if the class, or a class above it, is one of `wanted`."""
        seen: set[str] = set()
        cur: str | None = class_name
        while cur and cur not in seen:
            if cur in wanted:
                return True
            seen.add(cur)
            cur = self.classes[cur].parent_class if cur in self.classes else None
        return False

    def resolve_predicate(self, raw_predicate: str) -> str:
        norm = normalize_ontology_predicate(raw_predicate)
        if norm in self.relation_alias_to_canonical or norm in self.relations:
            return self.relation_alias_to_canonical.get(norm, norm)
        # A model may write INITIATEDBY for INITIATED_BY
        flat = norm.replace("_", "")
        for alias, name in self.relation_alias_to_canonical.items():
            if alias.replace("_", "") == flat:
                return name
        return next((name for name in self.relations if name.replace("_", "") == flat), norm)


class VerifierMode(str, Enum):
    """Proof-before-output fact verification modes (`exact`, `fuzzy`, `off`)."""

    EXACT = "exact"
    FUZZY = "fuzzy"
    OFF = "off"


class SourceLocator(BaseModel):
    """Fine-grained sub-chunk source provenance coordinates across text, tables, code, and media."""

    doc_id: str = ""
    chunk_id: str = ""
    char_start: int | None = None
    char_end: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    page_number: int | None = None
    slide_number: int | None = None
    sheet_name: str = ""
    row_index: int | None = None
    cell_ref: str = ""
    symbol_path: str = ""
    media_t_start_ms: int | None = None
    media_t_end_ms: int | None = None


class HeldFactStatus(str, Enum):
    """Lifecycle state of an unverified or out-of-schema triple in the `held` quarantine."""

    HELD = "HELD"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class HeldFactRecord(BaseModel):
    """Quarantined (`held`) triple that failed proof-before-output quote or schema verification."""

    held_id: str
    tenant_id: str = "enterprise_default"
    kb_id: str
    doc_id: str = ""
    chunk_id: str
    subject_name: str
    subject_class: str
    predicate: str
    object_name: str
    object_class: str
    evidence_quote: str = ""
    confidence: float = 0.0
    verifier_mode: str = "exact"
    hold_reason: str
    match_similarity: float = 0.0
    source_locator: SourceLocator | None = None
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    status: HeldFactStatus = HeldFactStatus.HELD
    reviewed_by: str | None = None
    review_note: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class ExtractedEntityMention(BaseModel):
    """Raw entity extracted from a chunk by LlamaIndex Schema/Dynamic Path Extractor."""

    surface_name: str
    proposed_class: str
    upper_category: UpperOntologyCategory | None = None
    summary: str = ""
    attributes: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    is_novel_class: bool = False
    source_locator: SourceLocator | None = None


class ExtractedRelationTriple(BaseModel):
    """Raw relation triple extracted from a chunk by LlamaIndex Schema/Dynamic Path Extractor."""

    subject_name: str
    subject_class: str
    predicate: str
    object_name: str
    object_class: str
    evidence_snippet: str = ""
    confidence: float = Field(default=0.90, ge=0.0, le=1.0)
    t_valid: str = Field(default_factory=utc_now_iso)
    is_novel_predicate: bool = False
    source_locator: SourceLocator | None = None
    qualifiers: dict[str, Any] = Field(
        default_factory=dict,
        description="N-ary reified claim qualifiers e.g. {'condition': 'latency > 200ms', 'approved_by': 'vp_sre'}",
    )


class ChunkExtractionResult(BaseModel):
    chunk_id: str
    kb_id: str
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    entities: list[ExtractedEntityMention] = Field(default_factory=list)
    triples: list[ExtractedRelationTriple] = Field(default_factory=list)
    held_triples: list[HeldFactRecord] = Field(default_factory=list)


class SourceRecord(BaseModel):
    """What pages with the same readers said about a node or an edge. See `source_records.py`."""

    kb_ids: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)
    acl_groups: list[str]
    needs_all_groups: bool = Field(default=False, description="Several pages that can no longer be told apart: only for people who may read all of them")
    # of a node
    name: str = ""
    aliases: list[str] = Field(default_factory=list)
    ontology_class: str = ""
    domain_path: str = ""
    summary: str = ""
    properties: dict[str, Any] = Field(default_factory=dict)
    # of an edge
    quotes: list[str] = Field(default_factory=list)
    qualifiers: dict[str, Any] = Field(default_factory=dict)
    t_valid: str = ""
    confidence: float = 0.90


class KGEntityNode(BaseModel):
    """
    Canonical Knowledge Graph Entity Node (ABox) stored in Neo4j/Neptune
    and indexed in PostgreSQL pgvector `canonical_entity_embeddings`.
    """

    entity_id: str
    tenant_id: str = "enterprise_default"
    canonical_name: str
    ontology_class: str
    upper_category: UpperOntologyCategory
    domain_path: str = Field(
        default="",
        description="Optional enterprise domain or domain/subdomain path (e.g. 'finance', 'finance/treasury').",
    )
    aliases: list[str] = Field(default_factory=list)
    summary: str = ""
    properties: dict[str, Any] = Field(default_factory=dict)
    source_kb_ids: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    mention_count: int = 1
    confidence: float = 0.92
    governance_bucket: OntologyStatus = OntologyStatus.APPROVED
    embedding: list[float] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)
    # Never part of an answer. Callers get what `source_records.entity_for` makes of it
    sources: list[SourceRecord] = Field(default_factory=list, exclude=True, repr=False)

    def model_post_init(self, __context: Any) -> None:
        raw_dom = self.domain_path or str(self.properties.get("domain_path") or "")
        if raw_dom:
            self.domain_path = normalize_domain_path(raw_dom)
            self.properties.setdefault("domain_path", self.domain_path)


class KGRelationEdge(BaseModel):
    """
    Bi-Temporal Knowledge Graph Relationship Edge (ABox) in Neo4j/Neptune
    linking canonical entities across KBs, with N-ary reified qualifiers and ABAC ACLs.
    """

    edge_id: str
    tenant_id: str = "enterprise_default"
    source_entity_id: str
    target_entity_id: str
    predicate: str
    is_functional: bool = False
    confidence: float = 0.90
    t_valid: str = Field(default_factory=utc_now_iso)
    t_invalid: str = "ACTIVE"
    source_kb_ids: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    evidence_snippets: list[str] = Field(default_factory=list)
    qualifiers: dict[str, Any] = Field(default_factory=dict)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    governance_bucket: OntologyStatus = OntologyStatus.APPROVED
    sources: list[SourceRecord] = Field(default_factory=list, exclude=True, repr=False)


class KBWatermarkState(BaseModel):
    """Incremental Change-Data-Capture (CDC) watermark per (kb_id, chunk_id)."""

    kb_id: str
    chunk_id: str
    content_sha256: str
    tbox_version: str
    extraction_version: str = "ext-v1"
    last_indexed_at: str = Field(default_factory=utc_now_iso)


class OntologyInductionReport(BaseModel):
    tenant_id: str
    tbox_version: str
    kbs_scanned: int
    total_chunks_across_kbs: int
    sampled_centroid_chunks: int
    sampling_compression_ratio: float
    raw_candidate_classes_discovered: int
    aligned_approved_classes: int
    quarantined_candidate_classes: int
    raw_candidate_relations_discovered: int
    aligned_approved_relations: int
    quarantined_candidate_relations: int
    merged_synonym_mappings: dict[str, list[str]] = Field(default_factory=dict)


class HydrationReport(BaseModel):
    hydrated: int = 0
    failed_kbs: dict[str, str] = Field(default_factory=dict)
    skipped_missing_acl: dict[str, int] = Field(default_factory=dict)
    slow_sources: dict[str, str] = Field(default_factory=dict, description="Source tables that lack an index, and which")

    def __int__(self) -> int:
        return int(self.hydrated)


class KGGraphBuildReport(BaseModel):
    tenant_id: str
    tbox_version: str
    kbs_processed: int
    total_chunks_inspected: int
    delta_chunks_extracted: int
    delta_chunks_attempted: int = 0
    skipped_unchanged_chunks_via_watermark: int
    raw_entity_mentions: int
    canonical_entities_after_er: int
    cross_kb_merged_entities: int
    sibling_collisions_prevented: int
    active_edges_upserted: int
    superseded_bitemporal_edges_closed: int
    shacl_conformance_passed: bool
    saga_id: str = ""
    idempotency_hit: bool = False
    extraction_version: str = "ext-v1"
    verifier_mode: str = "exact"
    verified_facts_accepted: int = 0
    held_facts_quarantined: int = 0
    hydration_failures: dict[str, str] = Field(default_factory=dict)
    skipped_missing_acl: dict[str, int] = Field(default_factory=dict)
    pages_total: int = 0
    pages_selected: int = 0
    pages_deferred: int = 0
    llm_calls_by_stage: dict[str, int] = Field(default_factory=dict)
    graph_rejected: dict[str, int] = Field(default_factory=dict)


class GraphBuildSagaStage(str, Enum):
    """Durable cross-store checkpoint stages for graph build sagas (PostgreSQL + OpenCypher graph)."""

    PLANNED = "PLANNED"
    PROVENANCE_RETRACTED = "PROVENANCE_RETRACTED"
    GRAPH_UPSERTED = "GRAPH_UPSERTED"
    ENTITY_EMBEDDINGS_SYNCED = "ENTITY_EMBEDDINGS_SYNCED"
    WATERMARKS_COMMITTED = "WATERMARKS_COMMITTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    COMPENSATED = "COMPENSATED"
    RECONCILED_FORWARD = "RECONCILED_FORWARD"


class GraphBuildSagaRecord(BaseModel):
    """Durable saga state enabling idempotent retries and crash reconciliation across Postgres + Neo4j/Neptune."""

    saga_id: str
    tenant_id: str
    idempotency_key: str
    stage: GraphBuildSagaStage = GraphBuildSagaStage.PLANNED
    tbox_version: str = "1.0.0"
    extraction_schema_epoch: str = "1.0.0"
    extraction_version: str = "ext-v1"
    affected_chunks: list[dict[str, str]] = Field(default_factory=list)
    succeeded_chunks: list[dict[str, str]] = Field(default_factory=list)
    retracted_chunk_ids: list[str] = Field(default_factory=list)
    pre_existing_entity_ids: list[str] = Field(default_factory=list)
    upserted_entity_ids: list[str] = Field(default_factory=list)
    report: KGGraphBuildReport | None = None
    failed_at_stage: str | None = None
    error: str | None = None
    reconciliation_action: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class OntologyCompatibilityMode(str, Enum):
    """Classification of ontology evolution impact on existing chunk extraction watermarks."""

    COMPATIBLE_NO_REBUILD = "COMPATIBLE_NO_REBUILD"
    ADDITIVE_TARGETED = "ADDITIVE_TARGETED"
    BREAKING_GLOBAL = "BREAKING_GLOBAL"


class OntologyCompatibilityReport(BaseModel):
    """Assessment decoupling TBox vocabulary edits from blanket corpus re-extraction."""

    tenant_id: str = "enterprise_default"
    old_tbox_version: str
    new_tbox_version: str
    old_schema_epoch: str
    new_schema_epoch: str
    compatibility_mode: OntologyCompatibilityMode
    reason: str
    added_classes: list[str] = Field(default_factory=list)
    added_relations: list[str] = Field(default_factory=list)
    added_aliases: list[str] = Field(default_factory=list)
    breaking_removed_classes: list[str] = Field(default_factory=list)
    breaking_removed_relations: list[str] = Field(default_factory=list)
    narrowed_predicates: list[str] = Field(default_factory=list)
    targeted_domain_paths: list[str] = Field(default_factory=list)
    targeted_kb_ids: list[str] = Field(default_factory=list)
    targeted_lexical_terms: list[str] = Field(default_factory=list)
    watermarks_invalidated: int = 0


class QueryRouteDecision(str, Enum):
    """Adaptive-RAG query routing strategies."""

    FACTUAL_VECTOR = "FACTUAL_VECTOR"
    LOCAL_MULTIHOP_PPR = "LOCAL_MULTIHOP_PPR"
    STRUCTURED_AGGREGATION = "STRUCTURED_AGGREGATION"
    GLOBAL_SENSEMAKING = "GLOBAL_SENSEMAKING"
    HYBRID_DRIFT = "HYBRID_DRIFT"
    CONCEPT_LOOKUP = "CONCEPT_LOOKUP"


class GraphRAGQueryRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    query: str
    kb_filter: list[str] | None = None
    domain_filter: list[str] | None = None
    caller_acl_groups: list[str] | None = Field(
        default=None,
        description="Optional ABAC caller groups (e.g. ['public', 'sre']). None disables ACL filtering for admin queries.",
    )
    top_k_chunks: int = Field(default=6, ge=1, le=50)
    max_graph_hops: int = Field(default=2, ge=1, le=4)
    include_quarantined_overflow: bool = False
    as_of_iso: str | None = None
    use_adaptive_routing: bool = False
    use_ppr_ranking: bool = True
    enable_bipartite_passage_ppr: bool = Field(
        default=True,
        description="HippoRAG 2 bipartite entity-passage Personalized PageRank with dense-sparse reset.",
    )
    enable_mmr_diversity: bool = Field(
        default=True,
        description="Maximal Marginal Relevance + multi-entity seed coverage diversification.",
    )
    synthesize_with_llm: bool = Field(
        default=False,
        description="Optional grounded LLM answer synthesis with citations (default False for agent callers).",
    )
    use_concepts: bool = Field(
        default=True,
        description=(
            "Look up reviewed concepts before any other route, and refuse to answer without enough "
            "evidence. Has no effect while the tenant has no concepts the caller can see."
        ),
    )


class RetrievedChunkContext(BaseModel):
    chunk_id: str
    kb_id: str
    domain_tag: str = ""
    doc_id: str
    text: str
    rrf_score: float = 0.0
    similarity_score: float = 0.0
    retrieval_channels: list[str] = Field(default_factory=list)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedGraphFact(BaseModel):
    edge_id: str
    source_name: str
    source_class: str
    predicate: str
    target_name: str
    target_class: str
    hop_distance: int
    source_kb_ids: list[str]
    is_cross_kb_bridge: bool
    t_valid: str
    t_invalid: str
    confidence: float
    ppr_score: float = 0.0
    qualifiers: dict[str, Any] = Field(default_factory=dict)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])


class QueryRouteExplanation(BaseModel):
    """Measurable route decision metadata with confidence score, matched features, and safe-fallback trace."""

    selected_route: QueryRouteDecision
    candidate_route: QueryRouteDecision
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    reason: str = ""
    matched_signals: list[str] = Field(default_factory=list)
    route_scores: dict[str, float] = Field(default_factory=dict)
    fallback_applied: bool = False
    cost_tier: str = "medium"


class EvidenceCitation(BaseModel):
    kb_id: str = ""
    page_id: str = ""
    chunk_id: str = ""
    title: str = ""
    url: str = ""
    quote: str = ""


class EvidenceItem(BaseModel):
    """One citable piece of evidence, with its trust labels."""

    kind: Literal["concept", "graph_fact", "chunk", "community"]
    text: str
    citations: list[EvidenceCitation] = Field(default_factory=list)
    trust: str = "unverified"
    status: str = ""
    stale: bool = False
    domain_path: str = ""
    concept_id: str = ""


class ConceptConflict(BaseModel):
    conflict_id: str
    tenant_id: str = "enterprise_default"
    concept_ids: list[str]
    summary: str
    quotes: dict[str, str] = Field(default_factory=dict)
    status: Literal["open", "resolved", "accepted"] = "open"
    agreed_domains: list[str] = Field(default_factory=list)
    resolution_notes: list[dict[str, str]] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


class ConceptCard(BaseModel):
    """Short, permission-filtered view of a concept for search results."""

    concept_id: str
    title: str
    description: str
    kind: str
    domain_path: str
    trust: Literal["human-reviewed", "machine-confirmed", "unverified"]
    status: str
    stale: bool
    has_visible_conflict: bool
    score: float


class QueryMissRecord(BaseModel):
    """A question no concept answered. Holds no caller identity and no unredacted text."""

    miss_id: str
    tenant_id: str
    question: str
    caller_hash: str
    domain: str = ""
    route: str = ""
    fallback_reason: str = ""
    chunk_keys: list[str] = Field(
        default_factory=list, description="`kb_id::chunk_id` of the text that answered, best first"
    )
    acl_groups: list[str] | None = None
    note: str = Field(default="", description="What an agent said was missing.")
    created_at: str = Field(default_factory=utc_now_iso)


class GraphRAGQueryResponse(BaseModel):
    query: str
    tenant_id: str
    tbox_version: str
    route_taken: QueryRouteDecision = QueryRouteDecision.LOCAL_MULTIHOP_PPR
    route_explanation: QueryRouteExplanation | None = None
    synthesized_answer: str
    generated_opencypher_query: str
    opencypher_results: list[dict[str, Any]] = Field(default_factory=list)
    seed_entities_matched: list[str] = Field(default_factory=list)
    cross_kb_bridge_entities: list[str] = Field(default_factory=list)
    graph_facts: list[RetrievedGraphFact] = Field(default_factory=list)
    chunk_contexts: list[RetrievedChunkContext] = Field(default_factory=list)
    community_summaries_used: list[dict[str, Any]] = Field(default_factory=list)
    provenance_kbs_contributing: list[str] = Field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    evidence: list[EvidenceItem] = Field(default_factory=list)
    concepts: list[ConceptCard] = Field(default_factory=list)
    conflicts: list[ConceptConflict] = Field(default_factory=list)
    answerable: bool = True
    fallback_reason: str = Field(
        default="",
        description=(
            "Empty when a concept or a fact about a named entity answered the question, "
            "'no_concept' when only raw text did, 'insufficient_evidence' when nothing did."
        ),
    )


class ConceptSearchRequest(BaseModel):
    """Concept lookup by name or topic. Returns cards, not full pages."""

    tenant_id: str = "enterprise_default"
    query: str
    top_k: int = Field(default=5, ge=1, le=20)
    domain_filter: list[str] | None = None
    include_drafts: bool = True
    caller_acl_groups: list[str] | None = None


class ChunkSearchRequest(BaseModel):
    """Granular multi-KB vector + BM25 search primitive for autonomous agents."""

    tenant_id: str = "enterprise_default"
    query: str
    top_k: int = Field(default=6, ge=1, le=50)
    kb_filter: list[str] | None = None
    domain_filter: list[str] | None = None
    caller_acl_groups: list[str] | None = None


class EntitySearchRequest(BaseModel):
    """Granular entity lookup & resolution primitive across all KBs."""

    tenant_id: str = "enterprise_default"
    query: str
    ontology_class_filter: str | None = None
    domain_filter: list[str] | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    include_quarantined: bool = False
    caller_acl_groups: list[str] | None = None


class EntitySearchMatch(BaseModel):
    entity_id: str
    canonical_name: str
    ontology_class: str
    upper_category: UpperOntologyCategory
    domain_path: str = ""
    aliases: list[str] = Field(default_factory=list)
    source_kb_ids: list[str] = Field(default_factory=list)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    is_cross_kb_bridge: bool = False
    match_score: float = 0.0


class SubgraphSearchRequest(BaseModel):
    """Granular K-hop bi-temporal subgraph traversal primitive around specific entities."""

    tenant_id: str = "enterprise_default"
    seed_entities: list[str] = Field(
        ..., description="List of entity_ids or canonical entity names (e.g. ['payment-router-01'])"
    )
    max_hops: int = Field(default=2, ge=1, le=4)
    predicate_filter: list[str] | None = None
    as_of_iso: str | None = None
    include_quarantined: bool = False
    caller_acl_groups: list[str] | None = None


class SubgraphSearchResponse(BaseModel):
    tenant_id: str
    resolved_seed_entity_ids: list[str] = Field(default_factory=list)
    cross_kb_bridge_entities: list[str] = Field(default_factory=list)
    facts: list[RetrievedGraphFact] = Field(default_factory=list)


class ReadOnlyCypherSearchRequest(BaseModel):
    """Guarded read-only OpenCypher query primitive for ontology-aware agents."""

    tenant_id: str = "enterprise_default"
    cypher_query: str
    params: dict[str, Any] = Field(default_factory=dict)


class ReadOnlyCypherSearchResponse(BaseModel):
    tenant_id: str
    cypher_query: str
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0


class CommunitySummaryRecord(BaseModel):
    """Hierarchical Leiden/Louvain community summary (Microsoft GraphRAG Global Search)."""

    community_id: str
    tenant_id: str
    level: int = 0
    title: str
    summary: str
    member_entity_names: list[str] = Field(default_factory=list)
    member_classes: list[str] = Field(default_factory=list)
    contributing_kb_ids: list[str] = Field(default_factory=list)
    top_predicates: list[str] = Field(default_factory=list)
    high_level_themes: list[str] = Field(default_factory=list)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    member_entity_acls: dict[str, list[str]] = Field(default_factory=dict)
    members: list[dict[str, Any]] = Field(
        default_factory=list, repr=False,
        description="For administrators: every member and relation with what each of its sources says. Callers get a summary made from what they may read.",
    )
    embedding: list[float] = Field(default_factory=list)


class GlobalCommunitySearchRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    query: str
    top_k_communities: int = Field(default=4, ge=1, le=20)
    caller_acl_groups: list[str] | None = None


class GlobalCommunitySearchResponse(BaseModel):
    tenant_id: str
    query: str
    synthesized_global_answer: str
    communities_matched: list[CommunitySummaryRecord] = Field(default_factory=list)
    engine_used: str = "leiden_or_louvain"


class PPRSearchRequest(BaseModel):
    """HippoRAG 2 Personalized PageRank hub-damped subgraph retrieval request."""

    tenant_id: str = "enterprise_default"
    seed_entities: list[str]
    top_k_facts: int = Field(default=15, ge=1, le=100)
    alpha: float = Field(default=0.85, ge=0.1, le=0.99)
    as_of_iso: str | None = None
    caller_acl_groups: list[str] | None = None


class PPRSearchResponse(BaseModel):
    tenant_id: str
    engine_used: str
    top_ranked_nodes: list[dict[str, Any]] = Field(default_factory=list)
    top_ranked_passages: list[dict[str, Any]] = Field(default_factory=list)
    ranked_facts: list[RetrievedGraphFact] = Field(default_factory=list)


class SyncJobStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class DLQFailedChunkRecord(BaseModel):
    dlq_id: str
    tenant_id: str
    kb_id: str
    chunk_id: str
    error_message: str
    retry_count: int = 0
    failed_at: str = Field(default_factory=utc_now_iso)


class JobRunAs(BaseModel):
    """On whose authority a job runs. Never returned to callers."""

    subject: str
    tenant_id: str | None = None
    acl_groups: list[str] = Field(default_factory=list)
    roles: list[str] = Field(default_factory=list)
    is_admin: bool = False
    steward_domains: list[str] = Field(default_factory=list)
    is_service_account: bool = False


class SyncJobRecord(BaseModel):
    job_id: str
    tenant_id: str
    kind: str = "build"
    params: dict[str, Any] = Field(default_factory=dict)
    priority: int = Field(default=0, description="0 to 9; higher runs first.")
    run_after: str | None = None
    attempts: int = 0
    resumable: bool = Field(default=False, description="Another worker can run it from what is stored here.")
    retry_on_error: bool = False
    chunk_retries: int = 0
    llm_calls_used: int = 0
    worker_id: str | None = None
    run_as: JobRunAs | None = None
    status: SyncJobStatus = SyncJobStatus.QUEUED
    incremental: bool = True
    report: KGGraphBuildReport | None = None
    dlq_count: int = 0
    chunks_done: int = 0
    progress: str = Field(default="", description="What a running job does now, in words.")
    batches_done: int = 0
    attempts_before_progress: int = Field(default=0, description="Tries that no longer count, because the job got on since.")
    error: str | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    heartbeat_at: str | None = None
    completed_at: str | None = None

    @property
    def tries(self) -> int:
        """Tries since the job last got on. `attempts` itself never goes back: it tells workers apart."""
        return self.attempts - self.attempts_before_progress

    def batch_done(self, chunks: int) -> None:
        self.chunks_done += chunks
        self.batches_done += 1
        if chunks:
            self.got_on()

    def got_on(self) -> None:
        self.attempts_before_progress = max(0, self.attempts - 1)


class EvalTestCase(BaseModel):
    query: str
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    caller_acl_groups: list[str] | None = None
    as_of_iso: str | None = None


class EvalSuiteReport(BaseModel):
    tenant_id: str
    cases_evaluated: int
    mean_multihop_recall: float
    vector_only_baseline_recall: float = 0.0
    graphrag_recall_lift: float = 0.0
    abac_zero_leakage_rate: float
    citation_groundedness_rate: float
    ragas_available: bool = False
    case_details: list[dict[str, Any]] = Field(default_factory=list)


class QualityIssueFinding(BaseModel):
    severity: str  # "HIGH" | "MEDIUM" | "LOW" | "INFO"
    category: str  # "TBOX" | "EXTRACTION" | "ENTITY_RESOLUTION" | "TOPOLOGY" | "GOVERNANCE"
    message: str
    affected_ids: list[str] = Field(default_factory=list)
    remediation: str = ""


class OntologyTBoxQualityMetrics(BaseModel):
    tbox_version: str
    approved_classes: int = 0
    quarantined_classes: int = 0
    approved_relations: int = 0
    quarantined_relations: int = 0
    shacl_conforms: bool = True
    shacl_violation_count: int = 0
    schema_utilization_rate: float = 1.0
    unused_classes: list[str] = Field(default_factory=list)
    unused_relations: list[str] = Field(default_factory=list)
    near_duplicate_class_pairs: list[dict[str, Any]] = Field(default_factory=list)
    domain_range_compliance_rate: float = 1.0
    domain_range_violations_count: int = 0


class ExtractionAndERQualityMetrics(BaseModel):
    total_chunks_evaluated: int = 0
    zero_extraction_chunk_count: int = 0
    zero_extraction_chunk_rate: float = 0.0
    dlq_failed_chunks_count: int = 0
    provenance_grounded_edge_rate: float = 1.0
    sampled_edges_checked: int = 0
    sampled_triple_faithfulness_score: float = 1.0
    faithfulness_judge_mode: str = "deterministic_evidence_entailment"
    suspected_unmerged_duplicate_pairs: list[dict[str, Any]] = Field(default_factory=list)
    over_merged_suspects: list[dict[str, Any]] = Field(default_factory=list)


class GraphTopologyQualityMetrics(BaseModel):
    canonical_entities_count: int = 0
    active_edges_count: int = 0
    superseded_edges_count: int = 0
    orphan_entity_count: int = 0
    orphan_entity_rate: float = 0.0
    connected_components_count: int = 0
    giant_component_ratio: float = 0.0
    registered_kbs_count: int = 0
    connected_kbs_count: int = 0
    cross_kb_linkage_coverage: float = 0.0
    cross_kb_bridge_entity_count: int = 0
    average_degree: float = 0.0
    top_hub_degree_share: float = 0.0
    top_hubs: list[dict[str, Any]] = Field(default_factory=list)
    community_count: int = 0
    community_modularity: float = 0.0


class KGQualityScorecardReport(BaseModel):
    tenant_id: str
    generated_at: str = Field(default_factory=utc_now_iso)
    overall_score: float  # 0.0 - 100.0
    grade: str  # "A+" | "A" | "A-" | "B+" | "B" | "C" | "D" | "F"
    dimension_scores: dict[str, float] = Field(default_factory=dict)
    tbox_metrics: OntologyTBoxQualityMetrics
    extraction_er_metrics: ExtractionAndERQualityMetrics
    topology_metrics: GraphTopologyQualityMetrics
    findings: list[QualityIssueFinding] = Field(default_factory=list)


class AnswerabilityCheckRequest(BaseModel):
    query: str
    tenant_id: str = "enterprise_default"
    caller_acl_groups: list[str] | None = None


class AnswerabilityCheckResponse(BaseModel):
    query: str
    tenant_id: str
    answerable: bool
    status: str  # "ANSWERABLE" | "PARTIAL" | "UNANSWERABLE"
    coverage_score: float
    matched_tbox_classes: list[str] = Field(default_factory=list)
    matched_entities: list[str] = Field(default_factory=list)
    unmatched_terms: list[str] = Field(default_factory=list)
    evidence_counts: dict[str, int] = Field(default_factory=dict)
    clarification_hint: str | None = None
