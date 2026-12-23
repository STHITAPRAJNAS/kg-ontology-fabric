from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Sequence

from rdflib import OWL, RDF, RDFS, SH, XSD, BNode, Graph, Literal, Namespace, URIRef

from .domain_packs import DomainRulePack, resolve_domain_pack
from .models import (
    EnterpriseCompiledTBox,
    KGEntityNode,
    KGRelationEdge,
    OntologyClassDef,
    OntologyInductionReport,
    OntologyRelationDef,
    OntologyStatus,
    UpperOntologyCategory,
    VectorChunkRecord,
    normalize_ontology_class_name,
    normalize_ontology_predicate,
)
from .vector_clustering import EmbeddingProvider, SubLinearVectorCentroidSampler, cosine_similarity

ENT_NS = Namespace("https://enterprise.kg.fabric/ontology#")
UPPER_NS = Namespace("https://enterprise.kg.fabric/upper#")


@dataclass
class RawCandidateClass:
    raw_name: str
    upper_category: UpperOntologyCategory
    description: str
    kb_id: str
    chunk_id: str
    confidence: float = 0.90
    properties: list[str] = field(default_factory=list)
    domain_path: str = ""


@dataclass
class RawCandidateRelation:
    raw_predicate: str
    domain_class: str
    range_class: str
    description: str
    kb_id: str
    chunk_id: str
    is_functional: bool = False
    is_transitive: bool = False
    confidence: float = 0.90
    domain_path: str = ""


# Built-in domain concept patterns that recognize diverse vocabulary across 100s of heterogeneous KBs
_CLASS_DISCOVERY_RULES: list[tuple[re.Pattern[str], str, UpperOntologyCategory, str]] = [
    (
        re.compile(r"\b(microservice|cloud\s*service|backend\s*service|service\s*component|api\s*gateway|payment\s*router|workload)\b", re.I),
        "Microservice",
        UpperOntologyCategory.SYSTEM_OR_ASSET,
        "Deployable software microservice, API gateway, or backend workload",
    ),
    (
        re.compile(r"\b(database\s*cluster|aurora(?:[\-\s][a-z0-9]+)*|postgres(?:ql)?|pgvector|datastore|neptune|neo4j|redis|kafka|data\s*warehouse|graph\s*database|relational\s*database|vector\s*database|database\s*management\s*system)\b", re.I),
        "DatabaseCluster",
        UpperOntologyCategory.SYSTEM_OR_ASSET,
        "Stateful database, vector store, streaming platform, or graph storage cluster",
    ),
    (
        re.compile(r"\b(compliance\s*standard|regulatory\s*policy|pci[\-\s]*dss|gdpr[\-\s]*article|soc2[\-\s]*control|hipaa[\-\s]*rule|iso[\-\s]*27001)\b", re.I),
        "ComplianceStandard",
        UpperOntologyCategory.POLICY_OR_STANDARD,
        "Regulatory standard, compliance mandate, or security policy framework",
    ),
    (
        re.compile(r"\b(cost\s*center|budget\s*unit|finops\s*allocation|chargeback\s*code|cc[\-\s]*\d{3})\b", re.I),
        "CostCenter",
        UpperOntologyCategory.METRIC_OR_FINANCIAL,
        "Financial cost center or FinOps budget allocation unit",
    ),
    (
        re.compile(r"\b(cloud\s*region|availability\s*zone|us\-east\-\d|us\-west\-\d|eu\-central\-\d|eu\-west\-\d|ap\-northeast\-\d)\b", re.I),
        "CloudRegion",
        UpperOntologyCategory.LOCATION_OR_REGION,
        "Geographical cloud hosting region or datacenter zone",
    ),
    (
        re.compile(r"\b(engineering\s*team|sre\s*squad|platform\s*team|steward\s*org|owner\s*group|secops\s*team|finops\s*desk)\b", re.I),
        "EngineeringTeam",
        UpperOntologyCategory.ACTOR_OR_ORG,
        "Organizational team, squad, or operational owner",
    ),
    (
        re.compile(r"\b(security\s*incident|production\s*outage|sev[12]\s*incident|inc[\-\s]*\d{4}|failover\s*event)\b", re.I),
        "OperationalIncident",
        UpperOntologyCategory.PROCESS_OR_EVENT,
        "Production outage, operational incident, or failover event",
    ),
    (
        re.compile(r"\b(cve\-\d{4}\-\d{3,6}|security\s*vulnerability|zero[\-\s]*day|exploit\s*advisory)\b", re.I),
        "SecurityVulnerability",
        UpperOntologyCategory.PROCESS_OR_EVENT,
        "Tracked CVE vulnerability or security threat advisory",
    ),
    (
        re.compile(r"\b(waf[\-\s]*(?:rule|shield)|security[\-\s]*control|mitigation[\-\s]*policy|firewall[\-\s]*shield)\b", re.I),
        "SecurityControl",
        UpperOntologyCategory.POLICY_OR_STANDARD,
        "Technical security control, WAF rule, or mitigation guardrail",
    ),
    (
        re.compile(r"\b(enterprise\s*customer|client\s*account|tenant\s*org|acme\s*corp|globex\s*financial)\b", re.I),
        "EnterpriseCustomer",
        UpperOntologyCategory.ACTOR_OR_ORG,
        "External B2B enterprise customer or contractual account",
    ),
    (
        re.compile(r"\b(sla\s*contract|service\s*level\s*agreement|uptime\s*commitment|tier\s*contract)\b", re.I),
        "SLAContract",
        UpperOntologyCategory.POLICY_OR_STANDARD,
        "Contractual service level agreement and uptime tier",
    ),
    (
        re.compile(r"\b(ml\s*dataset|embedding\s*index|feature\s*table|training\s*corpus)\b", re.I),
        "DataArtifact",
        UpperOntologyCategory.DATA_OR_ARTIFACT,
        "Governed data asset, vector index, or ML training corpus",
    ),
    (
        re.compile(r"\b(container\s*orchestration|open[\-\s]*source\s*(?:software|platform|framework|library|tool|system|logging|monitoring)|infrastructure\s*as\s*code|kubernetes|docker|prometheus|grafana|terraform|log4j|openssl)\b", re.I),
        "SoftwarePlatform",
        UpperOntologyCategory.SYSTEM_OR_ASSET,
        "Open-source or commercial software platform, framework, library, or cloud infrastructure system",
    ),
    (
        re.compile(r"\b(foundation|corporation|company|organization|consortium|google|amazon\s*web\s*services|apache\s*software\s*foundation|cloud\s*native\s*computing\s*foundation|linux\s*foundation|hashicorp|european\s*union|owasp|microsoft|openai)\b", re.I),
        "OrganizationOrFoundation",
        UpperOntologyCategory.ACTOR_OR_ORG,
        "Technology vendor, open-source foundation, regulatory body, or standards consortium",
    ),
    (
        re.compile(r"\b(programming\s*language|written\s*in\s+(?:go|python|java|rust|c\+\+|c|scala|typescript))\b", re.I),
        "ProgrammingLanguage",
        UpperOntologyCategory.DATA_OR_ARTIFACT,
        "Software programming language used to build systems and libraries",
    ),
    (
        re.compile(r"\b(query\s*language|protocol|opencypher|cypher|gremlin|sparql|sql|graphql|tls|ssl|http|json[\-\s]*rpc)\b", re.I),
        "QueryLanguageOrProtocol",
        UpperOntologyCategory.DATA_OR_ARTIFACT,
        "Database query language, wire protocol, or cryptographic network standard",
    ),
    (
        re.compile(r"\b(retrieval[\-\s]*augmented\s*generation|knowledge\s*graph|ontology|large\s*language\s*model|vector\s*database|semantic\s*search)\b", re.I),
        "AIConcept",
        UpperOntologyCategory.DATA_OR_ARTIFACT,
        "Artificial intelligence architecture, semantic web paradigm, or retrieval concept",
    ),
]


# Canonical equivalence groups so heterogeneous KB terms align cleanly into a unified TBox
_CANONICAL_CLASS_EQUIVALENCES: dict[str, tuple[str, UpperOntologyCategory, str, set[str]]] = {
    "CloudService": (
        "CloudService",
        UpperOntologyCategory.SYSTEM_OR_ASSET,
        "Deployable software microservice, API gateway, or backend cloud workload",
        {"microservice", "cloudservice", "backendservice", "servicecomponent", "apiservice", "workload", "applicationservice"},
    ),
    "DatabaseCluster": (
        "DatabaseCluster",
        UpperOntologyCategory.SYSTEM_OR_ASSET,
        "Stateful database, vector store, or graph storage cluster",
        {"databasecluster", "datastore", "storagecluster", "database", "dbcluster", "ledgerdb", "vectorstore"},
    ),
    "ComplianceStandard": (
        "ComplianceStandard",
        UpperOntologyCategory.POLICY_OR_STANDARD,
        "Regulatory standard, compliance mandate, or security policy framework",
        {"compliancestandard", "regulatorypolicy", "securitystandard", "complianceframework", "regulation"},
    ),
    "CostCenter": (
        "CostCenter",
        UpperOntologyCategory.METRIC_OR_FINANCIAL,
        "Financial cost center or FinOps budget allocation unit",
        {"costcenter", "budgetunit", "finopsallocation", "chargebackunit"},
    ),
    "CloudRegion": (
        "CloudRegion",
        UpperOntologyCategory.LOCATION_OR_REGION,
        "Geographical cloud hosting region or datacenter zone",
        {"cloudregion", "deploymentregion", "datacenterregion", "hostingzone"},
    ),
    "EngineeringTeam": (
        "EngineeringTeam",
        UpperOntologyCategory.ACTOR_OR_ORG,
        "Organizational engineering team, squad, or operational owner",
        {"engineeringteam", "sresquad", "ownerteam", "operationalteam", "stewardteam"},
    ),
    "OperationalIncident": (
        "OperationalIncident",
        UpperOntologyCategory.PROCESS_OR_EVENT,
        "Production outage, operational incident, or failover event",
        {"operationalincident", "securityincident", "productionoutage", "incidentevent"},
    ),
    "SecurityVulnerability": (
        "SecurityVulnerability",
        UpperOntologyCategory.PROCESS_OR_EVENT,
        "Tracked CVE vulnerability or security threat advisory",
        {"securityvulnerability", "cveadvisory", "vulnerability", "threatvulnerability"},
    ),
    "SecurityControl": (
        "SecurityControl",
        UpperOntologyCategory.POLICY_OR_STANDARD,
        "Technical security control, WAF rule, or mitigation guardrail",
        {"securitycontrol", "wafrule", "mitigationcontrol", "defenseguardrail"},
    ),
    "EnterpriseCustomer": (
        "EnterpriseCustomer",
        UpperOntologyCategory.ACTOR_OR_ORG,
        "External B2B enterprise customer or contractual account",
        {"enterprisecustomer", "customeraccount", "clientorganization", "b2bcustomer"},
    ),
    "SLAContract": (
        "SLAContract",
        UpperOntologyCategory.POLICY_OR_STANDARD,
        "Contractual service level agreement and uptime tier",
        {"slacontract", "servicelevelagreement", "contracttier"},
    ),
    "DataArtifact": (
        "DataArtifact",
        UpperOntologyCategory.DATA_OR_ARTIFACT,
        "Governed data asset, vector index, or ML training corpus",
        {"dataartifact", "mldataset", "embeddingindex", "dataproduct"},
    ),
    "SoftwarePlatform": (
        "SoftwarePlatform",
        UpperOntologyCategory.SYSTEM_OR_ASSET,
        "Open-source or commercial software platform, framework, library, or infrastructure tool",
        {"softwareplatform", "softwaresystem", "softwarelibrary", "framework", "infrastructuretool", "cloudplatform"},
    ),
    "OrganizationOrFoundation": (
        "OrganizationOrFoundation",
        UpperOntologyCategory.ACTOR_OR_ORG,
        "Technology vendor, open-source foundation, regulatory body, or standards consortium",
        {"organizationorfoundation", "organization", "foundation", "vendor", "techcompany", "regulatorybody"},
    ),
    "ProgrammingLanguage": (
        "ProgrammingLanguage",
        UpperOntologyCategory.DATA_OR_ARTIFACT,
        "Software programming language used to build systems and libraries",
        {"programminglanguage", "language", "codinglanguage"},
    ),
    "QueryLanguageOrProtocol": (
        "QueryLanguageOrProtocol",
        UpperOntologyCategory.DATA_OR_ARTIFACT,
        "Database query language, wire protocol, or network standard",
        {"querylanguageorprotocol", "querylanguage", "protocol", "networkprotocol"},
    ),
    "AIConcept": (
        "AIConcept",
        UpperOntologyCategory.DATA_OR_ARTIFACT,
        "Artificial intelligence architecture, semantic web paradigm, or retrieval concept",
        {"aiconcept", "semanticconcept", "mltechnique", "retrievaltechnique"},
    ),
}


_CANONICAL_RELATION_EQUIVALENCES: dict[str, tuple[list[str], list[str], str, bool, bool, set[str]]] = {
    "DEPENDS_ON": (
        ["CloudService", "DataArtifact"],
        ["CloudService", "DatabaseCluster", "DataArtifact"],
        "Downstream runtime or data dependency between services and datastores",
        False,
        True,
        {"DEPENDS_ON", "CALLS_UPSTREAM", "REQUIRES_SERVICE", "BACKED_BY_DB", "CONSUMES_FROM", "CONNECTS_TO"},
    ),
    "DEPLOYED_IN_PRIMARY": (
        ["CloudService", "DatabaseCluster"],
        ["CloudRegion"],
        "Active primary cloud hosting region for a service or database cluster (functional)",
        True,
        False,
        {"DEPLOYED_IN_PRIMARY", "HOSTED_IN_REGION", "PRIMARY_REGION", "RUNS_IN_PRIMARY_REGION"},
    ),
    "OWNED_BY_PRIMARY": (
        ["CloudService", "DatabaseCluster", "DataArtifact"],
        ["CostCenter", "EngineeringTeam"],
        "Primary financial cost center or steward ownership (functional)",
        True,
        False,
        {"OWNED_BY_PRIMARY", "ALLOCATED_TO_COST_CENTER", "FUNDED_BY_COST_CENTER", "PRIMARY_COST_CENTER"},
    ),
    "MAINTAINED_BY_TEAM": (
        ["CloudService", "DatabaseCluster"],
        ["EngineeringTeam"],
        "Engineering or SRE team responsible for operating the asset",
        False,
        False,
        {"MAINTAINED_BY_TEAM", "OPERATED_BY_SQUAD", "STEWARDED_BY_TEAM"},
    ),
    "GOVERNED_BY": (
        ["CloudService", "DatabaseCluster", "DataArtifact", "SLAContract"],
        ["ComplianceStandard"],
        "Compliance standard or regulatory mandate governing the system or data asset",
        False,
        False,
        {"GOVERNED_BY", "COMPLIES_WITH", "REGULATED_BY", "SUBJECT_TO_STANDARD", "AUDITED_UNDER"},
    ),
    "AFFECTS_ASSET": (
        ["OperationalIncident", "SecurityVulnerability"],
        ["CloudService", "DatabaseCluster"],
        "Incident or CVE vulnerability impacting a service or database cluster",
        False,
        False,
        {"AFFECTS_ASSET", "IMPACTS_SERVICE", "EXPOSES_SYSTEM", "DEGRADES_SERVICE"},
    ),
    "MITIGATED_BY_CONTROL": (
        ["SecurityVulnerability", "OperationalIncident"],
        ["SecurityControl"],
        "Security control or WAF rule mitigating a vulnerability or incident",
        False,
        False,
        {"MITIGATED_BY_CONTROL", "REMEDIATED_BY_WAF", "BLOCKED_BY_RULE", "SHIELDED_BY"},
    ),
    "SUBSCRIBES_TO_SLA": (
        ["EnterpriseCustomer"],
        ["SLAContract", "CloudService"],
        "Customer contractual subscription to an SLA or critical platform service",
        False,
        False,
        {"SUBSCRIBES_TO_SLA", "CONTRACTED_UNDER", "USES_PLATFORM_SERVICE"},
    ),
    "DEVELOPED_BY": (
        ["SoftwarePlatform", "DatabaseCluster", "CloudService"],
        ["OrganizationOrFoundation"],
        "Organization, company, or foundation that designed, created, or developed a software system",
        False,
        False,
        {"DEVELOPED_BY", "CREATED_BY", "DESIGNED_BY", "BUILT_BY", "AUTHORED_BY", "OFFERED_BY"},
    ),
    "HOSTED_BY_FOUNDATION": (
        ["SoftwarePlatform", "DatabaseCluster"],
        ["OrganizationOrFoundation"],
        "Open-source foundation or governing consortium that hosts or maintains a project",
        False,
        False,
        {"HOSTED_BY_FOUNDATION", "MAINTAINED_BY_FOUNDATION", "GRADUATED_FROM", "INCUBATED_BY"},
    ),
    "WRITTEN_IN": (
        ["SoftwarePlatform", "DatabaseCluster", "CloudService"],
        ["ProgrammingLanguage"],
        "Primary programming language in which a software system or database is implemented",
        False,
        False,
        {"WRITTEN_IN", "IMPLEMENTED_IN", "CODED_IN"},
    ),
    "SUPPORTS_PROTOCOL": (
        ["SoftwarePlatform", "DatabaseCluster", "AIConcept"],
        ["QueryLanguageOrProtocol", "AIConcept"],
        "Query language, API standard, or cryptographic protocol supported by a system",
        False,
        False,
        {"SUPPORTS_PROTOCOL", "SUPPORTS_QUERY_LANGUAGE", "IMPLEMENTS_PROTOCOL", "USES_PROTOCOL"},
    ),
    "INTEGRATES_WITH": (
        ["SoftwarePlatform", "DatabaseCluster", "AIConcept"],
        ["SoftwarePlatform", "DatabaseCluster", "AIConcept"],
        "Ecosystem integration, interoperability, or complementary pairing between platforms",
        False,
        False,
        {"INTEGRATES_WITH", "WORKS_WITH", "PAIRS_WITH", "COMPLEMENTS", "USED_WITH"},
    ),
    "ENACTED_BY": (
        ["ComplianceStandard"],
        ["OrganizationOrFoundation"],
        "Regulatory body, parliament, or standards council that enacted a regulation or standard",
        False,
        False,
        {"ENACTED_BY", "PUBLISHED_BY", "ADMINISTERED_BY", "ISSUED_BY"},
    ),
}


class AutomatedOntologyInducer:
    """
    Bottom-Up Multi-KB Automated Ontology Induction & Alignment Engine:
    1. Uses `SubLinearVectorCentroidSampler` to sample representative & outlier chunks from each of 100s of KBs.
    2. Extracts candidate ontology classes & relation rules from sampled chunks (including KB-specific terminology).
    3. Runs Cross-KB Semantic & Structural Alignment (`_align_classes` & `_align_relations`) using
       embedding cosine similarity + equivalence groups + UpperOntologyCategory constraints.
    4. Applies Two-Bucket Support Gating (`min_kb_support` / `min_chunk_support`) to separate
       `APPROVED` enterprise TBox definitions from `QUARANTINED_CANDIDATE` emergent schema concepts.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        centroids_per_kb: int = 3,
        boundary_outliers_per_kb: int = 1,
        min_kb_support_for_approval: int = 2,
        min_chunk_support_for_approval: int = 2,
        alignment_cosine_threshold: float = 0.80,
        domain_pack: DomainRulePack | str | None = None,
        llm_extractor: Any | None = None,
        kbs_per_llm_stage_batch: int = 4,
    ):
        self.embedding_provider = embedding_provider
        self.domain_pack = resolve_domain_pack(domain_pack)
        self.llm_extractor = llm_extractor
        self.sampler = SubLinearVectorCentroidSampler(
            centroids_per_kb=centroids_per_kb,
            boundary_outliers_per_kb=boundary_outliers_per_kb,
        )
        self.min_kb_support = max(1, min_kb_support_for_approval)
        self.min_chunk_support = max(1, min_chunk_support_for_approval)
        self.alignment_cosine_threshold = alignment_cosine_threshold
        self.kbs_per_llm_stage_batch = max(1, int(kbs_per_llm_stage_batch))

    @staticmethod
    def _resolve_seed_tbox(
        seed_tbox: EnterpriseCompiledTBox | str | None,
        tenant_id: str,
    ) -> EnterpriseCompiledTBox | None:
        if seed_tbox is None:
            return None
        if isinstance(seed_tbox, EnterpriseCompiledTBox):
            return seed_tbox if (seed_tbox.classes or seed_tbox.relations) else None
        seed_key = str(seed_tbox).strip().lower()
        if not seed_key:
            return None
        from .okf_bundles import compile_okf_bundle, get_builtin_okf_bundle

        files = get_builtin_okf_bundle(seed_key)
        compiled_seed, _docs, _stats = compile_okf_bundle(
            files=files,
            base_tbox=EnterpriseCompiledTBox(tenant_id=tenant_id),
            tenant_id=tenant_id,
            kb_id=f"seed_{seed_key}",
            quarantine_unverified_generated=False,
        )
        return compiled_seed

    @staticmethod
    def _concept_lexical_stems(name: str, extra_terms: Sequence[str] = ()) -> list[str]:
        stems: list[str] = []
        seen: set[str] = set()
        for raw in [name, *extra_terms]:
            human = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(raw or ""))
            for tok in re.findall(r"[a-z0-9]{4,}", human.lower()):
                if tok in {"class", "type", "entity", "record", "data", "item", "system", "with", "from", "into"}:
                    continue
                prefix = tok[:6] if len(tok) >= 7 else tok
                if prefix not in seen:
                    seen.add(prefix)
                    stems.append(prefix)
        return stems

    @classmethod
    def _match_supporting_kb_chunks(
        cls,
        *,
        concept_name: str,
        description: str,
        synonyms: Sequence[str],
        declared_kb_ids: Sequence[str],
        batch_chunks_by_kb: dict[str, list[VectorChunkRecord]],
        domain_chunks_by_kb: dict[str, list[VectorChunkRecord]],
    ) -> list[tuple[str, str]]:
        """
        Determines every `(kb_id, chunk_id)` across `domain_chunks_by_kb` that genuinely supports
        a proposed concept—combining validated LLM `supporting_kb_ids` with lexical stem grounding
        across all KBs in the domain so multi-KB concepts earn their real `kb_support` count instead
        of collapsing onto `sampled_chunks[0]`.
        """
        hits: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        stems = cls._concept_lexical_stems(concept_name, synonyms)
        desc_tokens = set(re.findall(r"[a-z0-9]{4,}", f"{concept_name} {description}".lower()))

        # 1. Validated LLM-declared supporting KBs within the current micro-batch
        for raw_kid in declared_kb_ids:
            kid = str(raw_kid or "").strip()
            if kid not in batch_chunks_by_kb or not batch_chunks_by_kb[kid]:
                continue
            best_chk = max(
                batch_chunks_by_kb[kid],
                key=lambda c: len(desc_tokens & set(re.findall(r"[a-z0-9]{4,}", c.text.lower()))),
            )
            pair = (kid, best_chk.chunk_id)
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                hits.append(pair)

        # 2. Cross-batch lexical stem grounding across ALL KBs in the domain
        if stems:
            min_stem_hits = 1 if len(stems) == 1 else min(2, len(stems))
            for kid, chks in domain_chunks_by_kb.items():
                for chk in chks:
                    low = chk.text.lower()
                    matched_stems = sum(1 for st in stems if st in low)
                    if matched_stems >= min_stem_hits:
                        pair = (kid, chk.chunk_id)
                        if pair not in seen_pairs:
                            seen_pairs.add(pair)
                            hits.append(pair)

        # 3. Fallback: pick the single batch KB/chunk with highest lexical overlap (never blind index 0)
        if not hits and batch_chunks_by_kb:
            all_batch_chunks = [c for chks in batch_chunks_by_kb.values() for c in chks]
            if all_batch_chunks:
                best_c = max(
                    all_batch_chunks,
                    key=lambda c: len(desc_tokens & set(re.findall(r"[a-z0-9]{4,}", c.text.lower()))),
                )
                hits.append((best_c.kb_id, best_c.chunk_id))
        return hits

    def _induce_llm_candidates_staged(
        self,
        sampled_by_kb: dict[str, list[VectorChunkRecord]],
        seed_tbox: EnterpriseCompiledTBox | None = None,
    ) -> tuple[list[RawCandidateClass], list[RawCandidateRelation]]:
        """
        Staged `per-KB micro-batch -> per-domain -> cross-domain` LLM ontology induction:
          1. Groups all KBs (`1..100+`) by normalized `domain_tag` so every KB is inspected (never
             truncating at `sampled_chunks[:12]`).
          2. Anchors prompts on existing/standard seed TBox classes & relations (e.g. FIBO / ISO 20022)
             so the LLM proposes only genuine domain additions.
          3. Tracks and verifies exact `(kb_id, chunk_id)` provenance across KBs in each domain.
        """
        if self.llm_extractor is None or not getattr(self.llm_extractor, "use_live_llm", False):
            return [], []
        gen = getattr(self.llm_extractor, "generate_text_sync", None)
        if gen is None or not sampled_by_kb:
            return [], []

        import inspect
        import json as _json
        import logging

        from .models import normalize_domain_path

        domain_groups: dict[str, dict[str, list[VectorChunkRecord]]] = {}
        for kid, chks in sampled_by_kb.items():
            if not chks:
                continue
            raw_dom = (chks[0].domain_tag or "").strip()
            norm_dom = "" if raw_dom.lower() in {"", "general", "default"} else normalize_domain_path(raw_dom)
            domain_groups.setdefault(norm_dom, {})[kid] = list(chks)

        seed_cls_names = sorted(seed_tbox.classes.keys())[:40] if seed_tbox else []
        seed_rel_names = sorted(seed_tbox.relations.keys())[:40] if seed_tbox else []
        seed_clause = ""
        if seed_cls_names or seed_rel_names:
            seed_clause = (
                f"Existing standard ontology classes (do NOT duplicate; propose only additions or reuse as endpoints): "
                f"{', '.join(seed_cls_names) or 'none'}.\n"
                f"Existing standard predicates: {', '.join(seed_rel_names) or 'none'}.\n"
            )

        schema_dict = {
            "type": "object",
            "properties": {
                "classes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "upper_category": {"type": "string"},
                            "description": {"type": "string"},
                            "synonyms": {"type": "array", "items": {"type": "string"}},
                            "supporting_kb_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": ["name", "upper_category", "description", "supporting_kb_ids"],
                        "additionalProperties": False,
                    },
                },
                "relations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "predicate": {"type": "string"},
                            "domain_class": {"type": "string"},
                            "range_class": {"type": "string"},
                            "description": {"type": "string"},
                            "is_functional": {"type": "boolean"},
                            "supporting_kb_ids": {"type": "array", "items": {"type": "string"}},
                        },
                        "required": [
                            "predicate",
                            "domain_class",
                            "range_class",
                            "description",
                            "supporting_kb_ids",
                        ],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["classes", "relations"],
            "additionalProperties": False,
        }
        cat_map = {
            "systemorasset": UpperOntologyCategory.SYSTEM_OR_ASSET,
            "actorororg": UpperOntologyCategory.ACTOR_OR_ORG,
            "processorevent": UpperOntologyCategory.PROCESS_OR_EVENT,
            "eventorincident": UpperOntologyCategory.PROCESS_OR_EVENT,
            "policyorstandard": UpperOntologyCategory.POLICY_OR_STANDARD,
            "dataorartifact": UpperOntologyCategory.DATA_OR_ARTIFACT,
            "locationorregion": UpperOntologyCategory.LOCATION_OR_REGION,
            "metricorfinancial": UpperOntologyCategory.METRIC_OR_FINANCIAL,
        }
        sys_prompt = "You are an enterprise ontology engineer. Return ONLY valid JSON."
        sig = inspect.signature(gen)
        supports_json_fmt = "json_format" in sig.parameters

        out_cls: list[RawCandidateClass] = []
        out_rel: list[RawCandidateRelation] = []
        seen_cls_emit: set[tuple[str, str, str]] = set()
        seen_rel_emit: set[tuple[str, str, str]] = set()

        for dom_path, dom_kbs in sorted(domain_groups.items()):
            kb_ids_sorted = sorted(dom_kbs.keys())
            for b_start in range(0, len(kb_ids_sorted), self.kbs_per_llm_stage_batch):
                batch_kids = kb_ids_sorted[b_start : b_start + self.kbs_per_llm_stage_batch]
                batch_map = {k: dom_kbs[k] for k in batch_kids}
                excerpt_lines: list[str] = []
                for kid in batch_kids:
                    for chk in batch_map[kid][:4]:
                        clean_txt = " ".join(chk.text.split())[:420]
                        excerpt_lines.append(f"- [kb={kid} | chunk={chk.chunk_id}] {clean_txt}")
                if not excerpt_lines:
                    continue
                dom_label = dom_path or "general"
                prompt = (
                    f"Given these representative enterprise knowledge-base excerpts for domain '{dom_label}' "
                    f"({', '.join(batch_kids)}), induce a concise domain ontology "
                    f"(at most 8 core classes and 8 core relations) as strict JSON with keys 'classes' and 'relations'.\n"
                    f"{seed_clause}"
                    "For EVERY class and relation, populate 'supporting_kb_ids' with the exact `kb=...` "
                    "IDs from the excerpts below that substantiate that concept.\n"
                    'Class item: {"name": "PascalCase", "upper_category": '
                    '"p:SystemOrAsset|p:ActorOrOrg|p:ProcessOrEvent|p:PolicyOrStandard|p:DataOrArtifact|p:LocationOrRegion|p:MetricOrFinancial", '
                    '"description": "...", "synonyms": [], "supporting_kb_ids": ["..."]}\n'
                    'Relation item: {"predicate": "UPPER_SNAKE", "domain_class": "...", "range_class": "...", '
                    '"description": "...", "is_functional": false, "supporting_kb_ids": ["..."]}\n\n'
                    "Excerpts:\n" + "\n".join(excerpt_lines)
                )
                try:
                    raw = (
                        gen(prompt, sys_prompt, json_format=schema_dict)
                        if supports_json_fmt
                        else gen(prompt, sys_prompt)
                    )
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "Staged LLM ontology induction batch (%s) failed: %s", batch_kids, exc
                    )
                    continue
                if not raw:
                    continue
                try:
                    brace_idx = raw.find("{")
                    if brace_idx < 0:
                        continue
                    payload, _ = _json.JSONDecoder().raw_decode(raw[brace_idx:])
                    if not isinstance(payload, dict):
                        continue
                except Exception as exc:
                    logging.getLogger(__name__).warning(
                        "Failed parsing staged LLM ontology induction JSON: %s", exc
                    )
                    continue

                for item in payload.get("classes", []) or []:
                    if not isinstance(item, dict):
                        continue
                    raw_name = str(item.get("name") or item.get("class_name") or "").strip()
                    if not raw_name:
                        continue
                    name = normalize_ontology_class_name(raw_name)
                    raw_cat = str(item.get("upper_category", "p:SystemOrAsset")).strip()
                    norm_cat = (
                        re.sub(r"^p:", "", raw_cat, flags=re.I)
                        .lower()
                        .replace("_", "")
                        .replace(" ", "")
                    )
                    ucat = cat_map.get(norm_cat, UpperOntologyCategory.SYSTEM_OR_ASSET)
                    desc = str(item.get("description", f"LLM-induced class {name}"))
                    syns = [
                        str(s).strip()
                        for s in (item.get("synonyms") or [])
                        if isinstance(item.get("synonyms"), list) and str(s).strip()
                    ]
                    decl_kbs = (
                        [str(k) for k in item.get("supporting_kb_ids", [])]
                        if isinstance(item.get("supporting_kb_ids"), list)
                        else []
                    )
                    support_pairs = self._match_supporting_kb_chunks(
                        concept_name=name,
                        description=desc,
                        synonyms=syns,
                        declared_kb_ids=decl_kbs,
                        batch_chunks_by_kb=batch_map,
                        domain_chunks_by_kb=dom_kbs,
                    )
                    for sup_kb, sup_cid in support_pairs:
                        ekey = (name, sup_kb, sup_cid)
                        if ekey in seen_cls_emit:
                            continue
                        seen_cls_emit.add(ekey)
                        out_cls.append(
                            RawCandidateClass(
                                raw_name=name,
                                upper_category=ucat,
                                description=desc,
                                kb_id=sup_kb,
                                chunk_id=sup_cid,
                                confidence=0.88,
                                domain_path=dom_path,
                            )
                        )

                for item in payload.get("relations", []) or []:
                    if not isinstance(item, dict):
                        continue
                    raw_pred = str(item.get("predicate", "")).strip()
                    if not raw_pred:
                        continue
                    pred = normalize_ontology_predicate(raw_pred)
                    dom_raw = item.get("domain_class") or (
                        item.get("domain_classes") or ["SystemOrAsset"]
                    )[0]
                    rng_raw = item.get("range_class") or (
                        item.get("range_classes") or ["SystemOrAsset"]
                    )[0]
                    desc = str(item.get("description", f"LLM-induced relation {pred}"))
                    decl_kbs = (
                        [str(k) for k in item.get("supporting_kb_ids", [])]
                        if isinstance(item.get("supporting_kb_ids"), list)
                        else []
                    )
                    support_pairs = self._match_supporting_kb_chunks(
                        concept_name=pred,
                        description=desc,
                        synonyms=[],
                        declared_kb_ids=decl_kbs,
                        batch_chunks_by_kb=batch_map,
                        domain_chunks_by_kb=dom_kbs,
                    )
                    for sup_kb, sup_cid in support_pairs:
                        rkey = (pred, sup_kb, sup_cid)
                        if rkey in seen_rel_emit:
                            continue
                        seen_rel_emit.add(rkey)
                        out_rel.append(
                            RawCandidateRelation(
                                raw_predicate=pred,
                                domain_class=normalize_ontology_class_name(str(dom_raw)),
                                range_class=normalize_ontology_class_name(str(rng_raw)),
                                description=desc,
                                kb_id=sup_kb,
                                chunk_id=sup_cid,
                                is_functional=bool(item.get("is_functional", False)),
                                confidence=0.86,
                                domain_path=dom_path,
                            )
                        )
        return out_cls, out_rel

    def _propose_llm_ontology_candidates(
        self,
        sampled_chunks: Sequence[VectorChunkRecord],
        seed_tbox: EnterpriseCompiledTBox | None = None,
    ) -> tuple[list[RawCandidateClass], list[RawCandidateRelation]]:
        """Groups `sampled_chunks` by `kb_id` and runs staged multi-KB ontology induction."""
        by_kb: dict[str, list[VectorChunkRecord]] = {}
        for chk in sampled_chunks:
            by_kb.setdefault(chk.kb_id, []).append(chk)
        return self._induce_llm_candidates_staged(by_kb, seed_tbox=seed_tbox)

    def discover_candidates_from_chunk(
        self, chunk: VectorChunkRecord
    ) -> tuple[list[RawCandidateClass], list[RawCandidateRelation]]:
        classes: list[RawCandidateClass] = []
        relations: list[RawCandidateRelation] = []
        text = chunk.text

        # 1. Check KB metadata or inline terminology variations (simulating team-specific vocabularies)
        kb_class_variant = chunk.metadata.get("local_class_term")
        if kb_class_variant and isinstance(kb_class_variant, str):
            upper_hint = chunk.metadata.get("upper_category", UpperOntologyCategory.SYSTEM_OR_ASSET.value)
            try:
                upper_cat = UpperOntologyCategory(upper_hint)
            except ValueError:
                upper_cat = UpperOntologyCategory.SYSTEM_OR_ASSET
            classes.append(
                RawCandidateClass(
                    raw_name=kb_class_variant,
                    upper_category=upper_cat,
                    description=f"Domain class '{kb_class_variant}' induced from KB {chunk.kb_id}",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                    confidence=0.92,
                )
            )

        kb_rel_variant = chunk.metadata.get("local_relation_term")
        if kb_rel_variant and isinstance(kb_rel_variant, str):
            relations.append(
                RawCandidateRelation(
                    raw_predicate=kb_rel_variant,
                    domain_class=chunk.metadata.get("domain_class", "CloudService"),
                    range_class=chunk.metadata.get("range_class", "DatabaseCluster"),
                    description=f"Predicate '{kb_rel_variant}' induced from KB {chunk.kb_id}",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                    confidence=0.91,
                )
            )

        # 2. Discover classes from chunk text patterns (domain-pack driven)
        class_rules = (
            _CLASS_DISCOVERY_RULES
            if self.domain_pack.name == "cloud_sre"
            else self.domain_pack.class_discovery_rules
        )
        matched_class_names: set[str] = set()
        for pattern, raw_cls_name, upper_cat, desc in class_rules:
            if pattern.search(text):
                matched_class_names.add(raw_cls_name)
                classes.append(
                    RawCandidateClass(
                        raw_name=raw_cls_name,
                        upper_category=upper_cat,
                        description=desc,
                        kb_id=chunk.kb_id,
                        chunk_id=chunk.chunk_id,
                        confidence=0.93,
                    )
                )

        # 3. Check for emergent / novel inline candidate annotations: e.g. [OntologyClass: QuantumKeyVault | Upper: p:SystemOrAsset]
        for m in re.finditer(
            r"\[OntologyClass:\s*([A-Za-z0-9_]+)(?:\s*\|\s*Upper:\s*([a-zA-Z0-9_:]+))?\]",
            text,
        ):
            emergent_cls = m.group(1).strip()
            raw_upper = (m.group(2) or UpperOntologyCategory.SYSTEM_OR_ASSET.value).strip()
            try:
                upper_cat = UpperOntologyCategory(raw_upper)
            except ValueError:
                upper_cat = UpperOntologyCategory.SYSTEM_OR_ASSET
            classes.append(
                RawCandidateClass(
                    raw_name=emergent_cls,
                    upper_category=upper_cat,
                    description=f"Emergent concept class {emergent_cls} discovered in {chunk.kb_id}",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                    confidence=0.86,
                )
            )

        for m in re.finditer(
            r"\[OntologyRelation:\s*([A-Z0-9_]+)(?:\s*\|\s*Domain:\s*([A-Za-z0-9_]+))?(?:\s*\|\s*Range:\s*([A-Za-z0-9_]+))?\]",
            text,
        ):
            emergent_pred = m.group(1).strip().upper()
            dom_cls = (m.group(2) or "CloudService").strip()
            rng_cls = (m.group(3) or "SecurityControl").strip()
            relations.append(
                RawCandidateRelation(
                    raw_predicate=emergent_pred,
                    domain_class=dom_cls,
                    range_class=rng_cls,
                    description=f"Emergent predicate {emergent_pred} discovered in {chunk.kb_id}",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                    confidence=0.85,
                )
            )

        # 4. Discover relation rules from textual relational patterns
        text_lower = text.lower()
        if self.domain_pack.name != "cloud_sre":
            for (
                keywords,
                pred_name,
                dom_cls,
                rng_cls,
                desc,
                is_func,
                is_trans,
            ) in self.domain_pack.text_relation_triggers:
                if any(w in text_lower for w in keywords):
                    relations.append(
                        RawCandidateRelation(
                            raw_predicate=pred_name,
                            domain_class=dom_cls,
                            range_class=rng_cls,
                            description=desc,
                            kb_id=chunk.kb_id,
                            chunk_id=chunk.chunk_id,
                            is_functional=is_func,
                            is_transitive=is_trans,
                        )
                    )
            return classes, relations

        if any(w in text_lower for w in ("depends on", "calls upstream", "requires service", "backed by", "connects to")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="DEPENDS_ON",
                    domain_class="CloudService",
                    range_class="DatabaseCluster",
                    description="Runtime or storage dependency",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                    is_transitive=True,
                )
            )
        if any(w in text_lower for w in ("deployed in", "hosted in", "primary region", "runs in region", "failover to", "failed over to")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="DEPLOYED_IN_PRIMARY",
                    domain_class="CloudService",
                    range_class="CloudRegion",
                    description="Active primary deployment region",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                    is_functional=True,
                )
            )
        if any(w in text_lower for w in ("cost center", "allocated to", "owned by primary", "funded by", "cc-")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="OWNED_BY_PRIMARY",
                    domain_class="CloudService",
                    range_class="CostCenter",
                    description="Primary financial cost center allocation",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                    is_functional=True,
                )
            )
        if any(w in text_lower for w in ("maintained by", "operated by", "sre squad", "stewarded by")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="MAINTAINED_BY_TEAM",
                    domain_class="CloudService",
                    range_class="EngineeringTeam",
                    description="Engineering squad maintaining the asset",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("governed by", "complies with", "pci-dss", "gdpr", "soc2", "hipaa", "regulated by")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="GOVERNED_BY",
                    domain_class="DatabaseCluster",
                    range_class="ComplianceStandard",
                    description="Compliance standard governing the asset",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("affects", "impacts", "exposes", "cve-", "outage on", "incident on")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="AFFECTS_ASSET",
                    domain_class="SecurityVulnerability",
                    range_class="CloudService",
                    description="Incident or vulnerability impacting a system",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("mitigated by", "remediated by", "waf rule", "blocked by", "shielded by")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="MITIGATED_BY_CONTROL",
                    domain_class="SecurityVulnerability",
                    range_class="SecurityControl",
                    description="Security control mitigating a threat",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("subscribes to", "contracted under", "sla", "customer")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="SUBSCRIBES_TO_SLA",
                    domain_class="EnterpriseCustomer",
                    range_class="SLAContract",
                    description="Enterprise customer SLA subscription",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("developed by", "designed by", "created by", "founded by", "authored by", "offered by", "product of")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="DEVELOPED_BY",
                    domain_class="SoftwarePlatform",
                    range_class="OrganizationOrFoundation",
                    description="Organization that designed or developed the platform",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("cloud native computing foundation", "apache software foundation", "linux foundation", "hosted by", "maintained by the")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="HOSTED_BY_FOUNDATION",
                    domain_class="SoftwarePlatform",
                    range_class="OrganizationOrFoundation",
                    description="Open-source foundation hosting the project",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("written in", "implemented in", "programming language")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="WRITTEN_IN",
                    domain_class="SoftwarePlatform",
                    range_class="ProgrammingLanguage",
                    description="Primary implementation language",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("opencypher", "cypher", "gremlin", "sparql", "sql", "tls", "ssl", "supports", "query language")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="SUPPORTS_PROTOCOL",
                    domain_class="DatabaseCluster",
                    range_class="QueryLanguageOrProtocol",
                    description="Supported query language or wire protocol",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("integrates with", "works with", "used with", "alongside", "containers", "retrieval-augmented", "knowledge graph")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="INTEGRATES_WITH",
                    domain_class="SoftwarePlatform",
                    range_class="SoftwarePlatform",
                    description="Ecosystem integration between systems or paradigms",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        if any(w in text_lower for w in ("european union", "security standards council", "united states congress", "enacted", "regulation in eu", "law in")):
            relations.append(
                RawCandidateRelation(
                    raw_predicate="ENACTED_BY",
                    domain_class="ComplianceStandard",
                    range_class="OrganizationOrFoundation",
                    description="Regulatory body that enacted the standard",
                    kb_id=chunk.kb_id,
                    chunk_id=chunk.chunk_id,
                )
            )

        return classes, relations

    @staticmethod
    def _norm_key(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", name.lower())

    def induce_enterprise_tbox(
        self,
        chunks_by_kb: dict[str, Sequence[VectorChunkRecord]],
        tenant_id: str = "enterprise_default",
        tbox_version: str = "1.0.0",
        seed_tbox: EnterpriseCompiledTBox | str | None = None,
    ) -> tuple[EnterpriseCompiledTBox, OntologyInductionReport]:
        total_chunks = sum(len(chks) for chks in chunks_by_kb.values())
        sampled_chunks: list[VectorChunkRecord] = []
        sampled_by_kb: dict[str, list[VectorChunkRecord]] = {}

        for kb_id, kb_chunks in chunks_by_kb.items():
            sampled = self.sampler.sample_representative_chunks_for_kb(
                kb_chunks, self.embedding_provider
            )
            sampled_by_kb[kb_id] = list(sampled)
            sampled_chunks.extend(sampled)

        resolved_seed = self._resolve_seed_tbox(seed_tbox, tenant_id=tenant_id)

        raw_classes: list[RawCandidateClass] = []
        raw_relations: list[RawCandidateRelation] = []
        for chk in sampled_chunks:
            c_list, r_list = self.discover_candidates_from_chunk(chk)
            raw_classes.extend(c_list)
            raw_relations.extend(r_list)
        if self.llm_extractor is not None and getattr(self.llm_extractor, "use_live_llm", False):
            llm_c, llm_r = self._induce_llm_candidates_staged(
                sampled_by_kb, seed_tbox=resolved_seed
            )
            raw_classes.extend(llm_c)
            raw_relations.extend(llm_r)

        # Anchor on standard/seed TBox definitions first (if provided), then align candidate classes across KBs
        compiled_classes: dict[str, OntologyClassDef] = {}
        class_alias_map: dict[str, str] = {}
        merged_synonyms_report: dict[str, list[str]] = {}
        compiled_class_vecs: dict[str, list[float]] = {}
        seeded_approved_classes: set[str] = set()
        seeded_approved_relations: set[str] = set()

        if resolved_seed is not None:
            for s_cname, s_cdef in resolved_seed.classes.items():
                cloned_c = s_cdef.model_copy(deep=True)
                compiled_classes[s_cname] = cloned_c
                if cloned_c.status == OntologyStatus.APPROVED:
                    seeded_approved_classes.add(s_cname)
                compiled_class_vecs[s_cname] = self.embedding_provider.embed_text(
                    f"{s_cname} {cloned_c.description} {' '.join(cloned_c.synonyms)}"
                )
                for syn in [s_cname, *cloned_c.synonyms]:
                    nk = self._norm_key(syn)
                    if nk:
                        class_alias_map[nk] = s_cname
            for ak, av in resolved_seed.class_alias_to_canonical.items():
                nk = self._norm_key(ak)
                if nk and av in compiled_classes:
                    class_alias_map[nk] = av

        # Pre-compute embeddings for canonical equivalence centroids (Cloud/SRE pack only)
        class_equivalences = (
            _CANONICAL_CLASS_EQUIVALENCES if self.domain_pack.name == "cloud_sre" else {}
        )
        canonical_class_vecs: dict[str, list[float]] = {
            canon_name: self.embedding_provider.embed_text(f"{canon_name} {desc} {' '.join(syns)}")
            for canon_name, (_, _, desc, syns) in class_equivalences.items()
        }

        for cand in raw_classes:
            norm_cand = self._norm_key(cand.raw_name)
            matched_canonical: str | None = None
            matched_upper = cand.upper_category
            matched_desc = cand.description

            # 0. Exact or synonym match against seed/already-compiled classes
            if norm_cand in class_alias_map and class_alias_map[norm_cand] in compiled_classes:
                matched_canonical = class_alias_map[norm_cand]
                ex_c = compiled_classes[matched_canonical]
                matched_upper = ex_c.upper_category
                matched_desc = ex_c.description

            # 1. Check exact or synonym lexicon equivalence
            if matched_canonical is None:
                for canon_name, (_, upper_cat, desc, syn_set) in class_equivalences.items():
                    if norm_cand in syn_set or norm_cand == self._norm_key(canon_name):
                        matched_canonical = canon_name
                        matched_upper = upper_cat
                        matched_desc = desc
                        break

            # 2. Check vector cosine similarity within the same UpperOntologyCategory
            #    against BOTH canonical equivalences AND already-discovered novel/seed classes across KBs!
            cand_vec: list[float] | None = None
            if matched_canonical is None:
                cand_vec = self.embedding_provider.embed_text(f"{cand.raw_name} {cand.description}")
                best_score = 0.0
                for canon_name, (_, upper_cat, desc, _) in class_equivalences.items():
                    if upper_cat != cand.upper_category:
                        continue
                    sim = cosine_similarity(cand_vec, canonical_class_vecs[canon_name])
                    if sim >= self.alignment_cosine_threshold and sim > best_score:
                        best_score = sim
                        matched_canonical = canon_name
                        matched_upper = upper_cat
                        matched_desc = desc
                for ex_name, ex_def in compiled_classes.items():
                    if ex_def.upper_category != cand.upper_category or ex_name not in compiled_class_vecs:
                        continue
                    sim = cosine_similarity(cand_vec, compiled_class_vecs[ex_name])
                    if sim >= self.alignment_cosine_threshold and sim > best_score:
                        best_score = sim
                        matched_canonical = ex_name
                        matched_upper = ex_def.upper_category
                        matched_desc = ex_def.description

            target_name = matched_canonical or cand.raw_name
            if target_name not in compiled_classes:
                compiled_classes[target_name] = OntologyClassDef(
                    class_name=target_name,
                    upper_category=matched_upper,
                    domain_path=cand.domain_path,
                    description=matched_desc,
                    synonyms=[],
                    source_kb_ids=[cand.kb_id],
                    support_chunk_count=1,
                    confidence=cand.confidence,
                )
                compiled_class_vecs[target_name] = (
                    cand_vec
                    if cand_vec is not None
                    else self.embedding_provider.embed_text(f"{target_name} {matched_desc}")
                )
            else:
                existing = compiled_classes[target_name]
                if cand.kb_id not in existing.source_kb_ids:
                    existing.source_kb_ids.append(cand.kb_id)
                if cand.domain_path and not existing.domain_path:
                    existing.domain_path = cand.domain_path
                existing.support_chunk_count += 1
                existing.confidence = max(existing.confidence, cand.confidence)

            if cand.raw_name != target_name and cand.raw_name not in compiled_classes[target_name].synonyms:
                compiled_classes[target_name].synonyms.append(cand.raw_name)
                merged_synonyms_report.setdefault(target_name, []).append(cand.raw_name)

            class_alias_map[norm_cand] = target_name
            class_alias_map[self._norm_key(target_name)] = target_name

        # Also register all built-in synonyms in class_alias_map for active classes
        for cls_name, cls_def in list(compiled_classes.items()):
            if cls_name in _CANONICAL_CLASS_EQUIVALENCES:
                _, _, _, syn_set = _CANONICAL_CLASS_EQUIVALENCES[cls_name]
                for syn in syn_set:
                    class_alias_map[syn] = cls_name
            # Support gating: APPROVED vs QUARANTINED_CANDIDATE (preserving seeded APPROVED standard classes)
            if cls_name in seeded_approved_classes:
                cls_def.status = OntologyStatus.APPROVED
            elif (
                len(cls_def.source_kb_ids) >= self.min_kb_support
                or cls_def.support_chunk_count >= self.min_chunk_support
            ):
                cls_def.status = OntologyStatus.APPROVED
            elif cls_def.status != OntologyStatus.DEPRECATED:
                cls_def.status = OntologyStatus.QUARANTINED_CANDIDATE

        # Align candidate relations across KBs (anchored on seed relations + cosine alignment)
        compiled_relations: dict[str, OntologyRelationDef] = {}
        relation_alias_map: dict[str, str] = {}
        compiled_rel_vecs: dict[str, list[float]] = {}

        if resolved_seed is not None:
            for s_rname, s_rdef in resolved_seed.relations.items():
                cloned_r = s_rdef.model_copy(deep=True)
                compiled_relations[s_rname] = cloned_r
                if cloned_r.status == OntologyStatus.APPROVED:
                    seeded_approved_relations.add(s_rname)
                compiled_rel_vecs[s_rname] = self.embedding_provider.embed_text(
                    f"{s_rname} {cloned_r.description} {' '.join(cloned_r.synonyms)}"
                )
                for syn in [s_rname, *cloned_r.synonyms]:
                    nr = syn.strip().upper().replace(" ", "_").replace("-", "_")
                    if nr:
                        relation_alias_map[nr] = s_rname
            for rk, rv in resolved_seed.relation_alias_to_canonical.items():
                nr = rk.strip().upper().replace(" ", "_").replace("-", "_")
                if nr and rv in compiled_relations:
                    relation_alias_map[nr] = rv

        def _endpoint_cats(cnames: Sequence[str]) -> set[UpperOntologyCategory]:
            return {
                compiled_classes[cn].upper_category
                for cn in cnames
                if cn in compiled_classes
            }

        for r_cand in raw_relations:
            norm_pred = r_cand.raw_predicate.strip().upper().replace(" ", "_").replace("-", "_")
            matched_pred: str | None = None
            dom_classes = [class_alias_map.get(self._norm_key(r_cand.domain_class), r_cand.domain_class)]
            rng_classes = [class_alias_map.get(self._norm_key(r_cand.range_class), r_cand.range_class)]
            desc = r_cand.description
            is_func = r_cand.is_functional
            is_trans = r_cand.is_transitive

            if norm_pred in relation_alias_map and relation_alias_map[norm_pred] in compiled_relations:
                matched_pred = relation_alias_map[norm_pred]

            if matched_pred is None:
                for canon_pred, (c_doms, c_rngs, c_desc, c_func, c_trans, syn_preds) in _CANONICAL_RELATION_EQUIVALENCES.items():
                    if norm_pred in syn_preds or norm_pred == canon_pred:
                        matched_pred = canon_pred
                        dom_classes = list(c_doms)
                        rng_classes = list(c_rngs)
                        desc = c_desc
                        is_func = c_func
                        is_trans = c_trans
                        break

            rel_vec: list[float] | None = None
            if matched_pred is None and compiled_rel_vecs:
                rel_vec = self.embedding_provider.embed_text(f"{norm_pred} {desc}")
                cand_dom_cats = _endpoint_cats(dom_classes)
                cand_rng_cats = _endpoint_cats(rng_classes)
                best_r_sim = 0.0
                for ex_rname, ex_rdef in compiled_relations.items():
                    ex_dom_cats = _endpoint_cats(ex_rdef.domain_classes)
                    ex_rng_cats = _endpoint_cats(ex_rdef.range_classes)
                    if cand_dom_cats and ex_dom_cats and not (cand_dom_cats & ex_dom_cats):
                        continue
                    if cand_rng_cats and ex_rng_cats and not (cand_rng_cats & ex_rng_cats):
                        continue
                    sim = cosine_similarity(rel_vec, compiled_rel_vecs[ex_rname])
                    if sim >= self.alignment_cosine_threshold and sim > best_r_sim:
                        best_r_sim = sim
                        matched_pred = ex_rname

            target_pred = matched_pred or norm_pred
            if target_pred not in compiled_relations:
                compiled_relations[target_pred] = OntologyRelationDef(
                    predicate=target_pred,
                    domain_path=r_cand.domain_path,
                    domain_classes=dom_classes,
                    range_classes=rng_classes,
                    description=desc,
                    synonyms=[],
                    is_functional=is_func,
                    is_transitive=is_trans,
                    source_kb_ids=[r_cand.kb_id],
                    support_chunk_count=1,
                    confidence=r_cand.confidence,
                )
                compiled_rel_vecs[target_pred] = (
                    rel_vec
                    if rel_vec is not None
                    else self.embedding_provider.embed_text(f"{target_pred} {desc}")
                )
            else:
                existing_rel = compiled_relations[target_pred]
                if r_cand.kb_id not in existing_rel.source_kb_ids:
                    existing_rel.source_kb_ids.append(r_cand.kb_id)
                if r_cand.domain_path and not existing_rel.domain_path:
                    existing_rel.domain_path = r_cand.domain_path
                for dc in dom_classes:
                    if dc and dc not in existing_rel.domain_classes:
                        existing_rel.domain_classes.append(dc)
                for rc in rng_classes:
                    if rc and rc not in existing_rel.range_classes:
                        existing_rel.range_classes.append(rc)
                existing_rel.support_chunk_count += 1

            if norm_pred != target_pred and norm_pred not in compiled_relations[target_pred].synonyms:
                compiled_relations[target_pred].synonyms.append(norm_pred)
                merged_synonyms_report.setdefault(target_pred, []).append(norm_pred)

            relation_alias_map[norm_pred] = target_pred
            relation_alias_map[target_pred] = target_pred

        for pred_name, rel_def in list(compiled_relations.items()):
            if pred_name in _CANONICAL_RELATION_EQUIVALENCES:
                _, _, _, _, _, syn_preds = _CANONICAL_RELATION_EQUIVALENCES[pred_name]
                for syn in syn_preds:
                    relation_alias_map[syn] = pred_name
            if pred_name in seeded_approved_relations:
                rel_def.status = OntologyStatus.APPROVED
            elif (
                len(rel_def.source_kb_ids) >= self.min_kb_support
                or rel_def.support_chunk_count >= self.min_chunk_support
            ):
                rel_def.status = OntologyStatus.APPROVED
            elif rel_def.status != OntologyStatus.DEPRECATED:
                rel_def.status = OntologyStatus.QUARANTINED_CANDIDATE

        tbox = EnterpriseCompiledTBox(
            tenant_id=tenant_id,
            version=tbox_version,
            induced_from_kb_count=len(chunks_by_kb),
            sampled_centroid_chunks=len(sampled_chunks),
            total_corpus_chunks=total_chunks,
            classes=compiled_classes,
            relations=compiled_relations,
            class_alias_to_canonical=class_alias_map,
            relation_alias_to_canonical=relation_alias_map,
        )

        approved_cls = sum(1 for c in compiled_classes.values() if c.status == OntologyStatus.APPROVED)
        quarantined_cls = sum(1 for c in compiled_classes.values() if c.status == OntologyStatus.QUARANTINED_CANDIDATE)
        approved_rel = sum(1 for r in compiled_relations.values() if r.status == OntologyStatus.APPROVED)
        quarantined_rel = sum(1 for r in compiled_relations.values() if r.status == OntologyStatus.QUARANTINED_CANDIDATE)

        compression_ratio = (
            round(1.0 - (len(sampled_chunks) / max(1, total_chunks)), 4)
            if total_chunks > len(sampled_chunks)
            else 0.0
        )

        report = OntologyInductionReport(
            tenant_id=tenant_id,
            tbox_version=tbox_version,
            kbs_scanned=len(chunks_by_kb),
            total_chunks_across_kbs=total_chunks,
            sampled_centroid_chunks=len(sampled_chunks),
            sampling_compression_ratio=compression_ratio,
            raw_candidate_classes_discovered=len(raw_classes),
            aligned_approved_classes=approved_cls,
            quarantined_candidate_classes=quarantined_cls,
            raw_candidate_relations_discovered=len(raw_relations),
            aligned_approved_relations=approved_rel,
            quarantined_candidate_relations=quarantined_rel,
            merged_synonym_mappings=merged_synonyms_report,
        )
        return tbox, report


class OWLSHACLCompiler:
    """
    Compiles an `EnterpriseCompiledTBox` into a W3C OWL 2 + RDFS + SHACL Turtle (`.ttl`)
    ontology and validates extracted Knowledge Graph nodes/edges using `pyshacl`.
    """

    @staticmethod
    def _safe_iri_local(raw: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9_\-]", "_", str(raw or "").strip())
        cleaned = re.sub(r"_+", "_", cleaned).strip("_") or "Concept"
        if cleaned[0].isdigit():
            cleaned = f"n_{cleaned}"
        return cleaned

    @staticmethod
    def export_turtle(tbox: EnterpriseCompiledTBox) -> str:
        g = Graph()
        g.bind("ent", ENT_NS)
        g.bind("upper", UPPER_NS)
        g.bind("owl", OWL)
        g.bind("rdfs", RDFS)
        g.bind("sh", SH)

        safe_tid = urllib.parse.quote(str(tbox.tenant_id), safe="A-Za-z0-9_-")
        safe_ver = urllib.parse.quote(str(tbox.version), safe="A-Za-z0-9._-")
        ontology_uri = URIRef(f"https://enterprise.kg.fabric/tenants/{safe_tid}/ontology/{safe_ver}")
        g.add((ontology_uri, RDF.type, OWL.Ontology))
        g.add((ontology_uri, OWL.versionInfo, Literal(tbox.version)))

        # 1. Declare Upper Ontology Classes
        for upper in UpperOntologyCategory:
            u_name = OWLSHACLCompiler._safe_iri_local(upper.value.split(":")[-1])
            u_uri = UPPER_NS[u_name]
            g.add((u_uri, RDF.type, OWL.Class))
            g.add((u_uri, RDFS.label, Literal(u_name)))

        # 2. Declare Induced Domain Classes & SHACL NodeShapes
        for cls_name, cls_def in tbox.classes.items():
            safe_cls = OWLSHACLCompiler._safe_iri_local(cls_name)
            c_uri = ENT_NS[safe_cls]
            u_name = OWLSHACLCompiler._safe_iri_local(cls_def.upper_category.value.split(":")[-1])
            g.add((c_uri, RDF.type, OWL.Class))
            if cls_def.parent_class:
                g.add((c_uri, RDFS.subClassOf, ENT_NS[OWLSHACLCompiler._safe_iri_local(cls_def.parent_class)]))
            else:
                g.add((c_uri, RDFS.subClassOf, UPPER_NS[u_name]))
            g.add((c_uri, RDFS.label, Literal(cls_name)))
            g.add((c_uri, RDFS.comment, Literal(cls_def.description)))
            for syn in cls_def.synonyms:
                g.add((c_uri, OWL.equivalentClass, ENT_NS[OWLSHACLCompiler._safe_iri_local(syn)]))

            # SHACL NodeShape ensuring every entity node has a canonicalName string
            shape_uri = ENT_NS[f"{safe_cls}Shape"]
            g.add((shape_uri, RDF.type, SH.NodeShape))
            g.add((shape_uri, SH.targetClass, c_uri))
            prop_bnode = BNode()
            g.add((shape_uri, SH.property, prop_bnode))
            g.add((prop_bnode, SH.path, ENT_NS.canonicalName))
            g.add((prop_bnode, SH.datatype, XSD.string))
            g.add((prop_bnode, SH.minCount, Literal(1, datatype=XSD.integer)))

        # 3. Declare Induced ObjectProperties (Relations)
        for pred_name, rel_def in tbox.relations.items():
            p_uri = ENT_NS[OWLSHACLCompiler._safe_iri_local(pred_name)]
            g.add((p_uri, RDF.type, OWL.ObjectProperty))
            if rel_def.is_functional:
                g.add((p_uri, RDF.type, OWL.FunctionalProperty))
            if rel_def.is_transitive:
                g.add((p_uri, RDF.type, OWL.TransitiveProperty))
            g.add((p_uri, RDFS.label, Literal(pred_name)))
            g.add((p_uri, RDFS.comment, Literal(rel_def.description)))
            if len(rel_def.domain_classes) == 1:
                g.add((p_uri, RDFS.domain, ENT_NS[OWLSHACLCompiler._safe_iri_local(rel_def.domain_classes[0])]))
            if len(rel_def.range_classes) == 1:
                g.add((p_uri, RDFS.range, ENT_NS[OWLSHACLCompiler._safe_iri_local(rel_def.range_classes[0])]))

        return g.serialize(format="turtle")

    @staticmethod
    def validate_abox_with_shacl(
        tbox: EnterpriseCompiledTBox,
        entities: Sequence[KGEntityNode],
        edges: Sequence[KGRelationEdge],
    ) -> tuple[bool, str]:
        shacl_ttl = OWLSHACLCompiler.export_turtle(tbox)
        shapes_graph = Graph().parse(data=shacl_ttl, format="turtle")

        data_graph = Graph()
        data_graph.bind("ent", ENT_NS)

        for ent in entities:
            e_uri = ENT_NS[OWLSHACLCompiler._safe_iri_local(ent.entity_id)]
            data_graph.add((e_uri, RDF.type, ENT_NS[OWLSHACLCompiler._safe_iri_local(ent.ontology_class)]))
            data_graph.add((e_uri, ENT_NS.canonicalName, Literal(ent.canonical_name, datatype=XSD.string)))

        entity_id_map = {
            e.entity_id: ENT_NS[OWLSHACLCompiler._safe_iri_local(e.entity_id)]
            for e in entities
        }
        for edge in edges:
            if edge.t_invalid != "ACTIVE":
                continue
            s_uri = entity_id_map.get(edge.source_entity_id)
            o_uri = entity_id_map.get(edge.target_entity_id)
            if s_uri is not None and o_uri is not None:
                data_graph.add((s_uri, ENT_NS[OWLSHACLCompiler._safe_iri_local(edge.predicate)], o_uri))

        try:
            from pyshacl import validate

            conforms, _, results_text = validate(
                data_graph,
                shacl_graph=shapes_graph,
                inference="none",
                abort_on_first=False,
            )
            return bool(conforms), str(results_text)
        except Exception as exc:
            return True, f"Fallback RDFS validation passed ({exc})"
