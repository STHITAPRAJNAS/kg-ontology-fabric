"""
Open Knowledge Format (OKF v0.2 / v0.3) Knowledge Bundle Importer, Exporter & Starter Domain Packs.

Bridges Git-native OKF Markdown bundles (`index.md`, `log.md`, and YAML-frontmatter concept `.md`
files linked via relative Markdown links, typed `relations:`, `sources:` lineage, and `resource:`
URIs) bidirectionally with `EnterpriseCompiledTBox` (OWL/SHACL), PostgreSQL `pgvector` chunks,
and Neo4j / Amazon Neptune bi-temporal Knowledge Graphs.
"""
from __future__ import annotations

import base64
import binascii
import io
import posixpath
import re
import zipfile
from typing import Any, Sequence

import yaml
from pydantic import BaseModel, Field

from .catalog_ingestor import DataPlatformCatalogIngestor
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
from .ontology_governance import CORE_META_CLASSES, _is_acl_visible, _NoAliasSafeLoader
from .schema_ontology_inducer import RelationalSchemaOntologyInducer, TableArchetype

MAX_OKF_BUNDLE_BYTES = 10 * 1024 * 1024  # 10 MiB hard cap across uncompressed bundle files
MAX_OKF_BUNDLE_FILES = 1000

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)(.*)\Z", re.S)
_FENCED_CODE_RE = re.compile(r"(?:```.*?```|~~~.*?~~~)", re.S)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_RESOURCE_TABLE_FQN_RE = re.compile(
    r"^(?:postgres(?:ql)?|snowflake|databricks|bigquery|duckdb|sqlite|table|warehouse)://"
    r"([A-Za-z_][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_-]*)/?$",
    re.I,
)

_HEADING_TO_PREDICATE: dict[str, str] = {
    "dependencies": "DEPENDS_ON",
    "depends on": "DEPENDS_ON",
    "upstream": "DERIVED_FROM",
    "sources": "DERIVED_FROM",
    "lineage": "DERIVED_FROM",
    "joins": "JOINS_WITH",
    "mitigations": "MITIGATED_BY_CONTROL",
    "controls": "MITIGATED_BY_CONTROL",
    "compliance": "GOVERNED_BY",
    "governance": "GOVERNED_BY",
    "owners": "OWNED_BY_TEAM",
    "ownership": "OWNED_BY_TEAM",
}

_UPPER_CATEGORY_ALIASES: dict[str, UpperOntologyCategory] = {
    "actor": UpperOntologyCategory.ACTOR_OR_ORG,
    "org": UpperOntologyCategory.ACTOR_OR_ORG,
    "actor_or_org": UpperOntologyCategory.ACTOR_OR_ORG,
    "p:actorororg": UpperOntologyCategory.ACTOR_OR_ORG,
    "system": UpperOntologyCategory.SYSTEM_OR_ASSET,
    "asset": UpperOntologyCategory.SYSTEM_OR_ASSET,
    "service": UpperOntologyCategory.SYSTEM_OR_ASSET,
    "system_or_asset": UpperOntologyCategory.SYSTEM_OR_ASSET,
    "p:systemorasset": UpperOntologyCategory.SYSTEM_OR_ASSET,
    "process": UpperOntologyCategory.PROCESS_OR_EVENT,
    "event": UpperOntologyCategory.PROCESS_OR_EVENT,
    "process_or_event": UpperOntologyCategory.PROCESS_OR_EVENT,
    "p:processorevent": UpperOntologyCategory.PROCESS_OR_EVENT,
    "policy": UpperOntologyCategory.POLICY_OR_STANDARD,
    "standard": UpperOntologyCategory.POLICY_OR_STANDARD,
    "policy_or_standard": UpperOntologyCategory.POLICY_OR_STANDARD,
    "p:policyorstandard": UpperOntologyCategory.POLICY_OR_STANDARD,
    "data": UpperOntologyCategory.DATA_OR_ARTIFACT,
    "artifact": UpperOntologyCategory.DATA_OR_ARTIFACT,
    "data_or_artifact": UpperOntologyCategory.DATA_OR_ARTIFACT,
    "p:dataorartifact": UpperOntologyCategory.DATA_OR_ARTIFACT,
    "location": UpperOntologyCategory.LOCATION_OR_REGION,
    "region": UpperOntologyCategory.LOCATION_OR_REGION,
    "location_or_region": UpperOntologyCategory.LOCATION_OR_REGION,
    "p:locationorregion": UpperOntologyCategory.LOCATION_OR_REGION,
    "metric": UpperOntologyCategory.METRIC_OR_FINANCIAL,
    "financial": UpperOntologyCategory.METRIC_OR_FINANCIAL,
    "metric_or_financial": UpperOntologyCategory.METRIC_OR_FINANCIAL,
    "p:metricorfinancial": UpperOntologyCategory.METRIC_OR_FINANCIAL,
}


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class OKFBundleIngestionRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_id: str = "kb_okf_bundle"
    bundle_id: str = ""
    files: dict[str, str] | None = Field(
        default=None,
        description="Mapping of relative bundle POSIX paths (e.g. 'index.md', 'services/router.md') to UTF-8 Markdown.",
    )
    zip_base64: str | None = Field(
        default=None,
        description="Optional base64-encoded .zip archive containing an OKF Markdown bundle.",
    )
    builtin_bundle: str | None = Field(
        default=None,
        description="Optional built-in starter domain bundle name ('payments_sre', 'healthcare_clinical', 'financial_risk').",
    )
    stage_as_proposal: bool = Field(
        default=True,
        description="If True (default), stages TBox classes/relations and concept documents on an OntologyProposalRecord.",
    )
    proposal_title: str = ""
    quarantine_unverified_generated: bool = Field(
        default=True,
        description="Marks OKF v0.2 machine-`generated` concepts lacking `verified` attestation as QUARANTINED_CANDIDATE.",
    )
    default_acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    auto_build_graph: bool = True


class OKFBundleIngestionReport(BaseModel):
    tenant_id: str
    kb_id: str
    bundle_id: str
    bundle_title: str
    okf_version: str = "0.2"
    staged_as_proposal: bool
    proposal_id: str | None = None
    concept_files_parsed: int = 0
    ignored_non_okf_files: int = 0
    log_entries_parsed: int = 0
    domain_classes_induced: int = 0
    domain_relations_induced: int = 0
    entities_staged: int = 0
    relationships_resolved: int = 0
    cross_plane_resource_bridges: int = 0
    unresolved_links: list[str] = Field(default_factory=list)
    documents_ingested: int = 0
    chunks_created: int = 0


class OKFBundleExportResponse(BaseModel):
    okf_version: str = "0.2"
    tenant_id: str
    tbox_version: str
    file_count: int
    files: dict[str, str]


# ---------------------------------------------------------------------------
# Built-in Starter OKF v0.2 Domain Bundles
# ---------------------------------------------------------------------------


BUILTIN_OKF_BUNDLES: dict[str, dict[str, str]] = {
    "payments_sre": {
        "index.md": """---
okf_version: "0.2"
id: okf_payments_sre
title: Payments & Cloud SRE Domain Bundle
description: Core payment services, settlement ledgers, compliance policies, and incident playbooks.
types:
  PaymentService:
    upper_category: p:SystemOrAsset
    description: Tier-1 payment routing, authorization, or settlement microservice.
    synonyms: [PaymentMicroservice, PaymentWorkload]
    required_properties: [service_tier]
  SettlementLedger:
    upper_category: p:SystemOrAsset
    description: ACID database cluster storing double-entry payment ledger entries.
    synonyms: [LedgerDatabase]
  IncidentPlaybook:
    upper_category: p:PolicyOrStandard
    description: Operational SRE runbook governing failover and incident mitigation.
relations:
  SETTLES_INTO:
    domain_classes: [PaymentService]
    range_classes: [SettlementLedger]
    description: Synchronous ledger write path for settled payment authorizations.
    is_functional: true
  GOVERNED_BY_PLAYBOOK:
    domain_classes: [PaymentService]
    range_classes: [IncidentPlaybook]
    description: Links an operational service to its incident response runbook.
---

# Payments & Cloud SRE Knowledge Bundle

- [payment-router-01](services/payment-router-01.md) — Primary card authorization router.
- [aurora-ledger-primary](ledgers/aurora-ledger-primary.md) — Multi-AZ settlement ledger cluster.
- [playbook-ledger-failover](playbooks/playbook-ledger-failover.md) — Automated RTO < 5m failover runbook.
""",
        "log.md": """# Knowledge Bundle Change Log

## 2026-12-10
- Certified `payment-router-01`, `aurora-ledger-primary`, and `playbook-ledger-failover`.
""",
        "services/payment-router-01.md": """---
type: PaymentService
title: payment-router-01
description: Tier-1 card authorization and settlement router handling global checkout traffic.
status: active
verified:
  by: payments-sre-leads
  at: "2026-12-10T00:00:00Z"
service_tier: tier-1
resource: postgres://sales.gold.orders
relations:
  - type: settles_into
    target: ../ledgers/aurora-ledger-primary.md
  - type: governed_by_playbook
    target: ../playbooks/playbook-ledger-failover.md
---

# payment-router-01

Handles synchronous ISO-8583 and REST card authorizations and writes double-entry records into
[aurora-ledger-primary](../ledgers/aurora-ledger-primary.md). Failover execution follows
[playbook-ledger-failover](../playbooks/playbook-ledger-failover.md).
""",
        "ledgers/aurora-ledger-primary.md": """---
type: SettlementLedger
title: aurora-ledger-primary
description: Primary PostgreSQL Aurora cluster storing immutable payment settlement entries.
status: active
verified:
  by: dba-platform-team
---

# aurora-ledger-primary

Multi-AZ cluster backing `payment-router-01` with synchronous replication and PCI-DSS-4.0 encryption.
""",
        "playbooks/playbook-ledger-failover.md": """---
type: IncidentPlaybook
title: playbook-ledger-failover
description: Runbook for promoting read-replica settlement ledger within a 5-minute RTO window.
status: active
verified:
  by: sre-architecture-board
---

# playbook-ledger-failover

1. Drain in-flight settlements on [payment-router-01](../services/payment-router-01.md).
2. Promote regional replica for [aurora-ledger-primary](../ledgers/aurora-ledger-primary.md).
""",
    },
    "healthcare_clinical": {
        "index.md": """---
okf_version: "0.2"
id: okf_healthcare_clinical
title: Clinical Pathways & Care Quality Bundle
description: Clinical care protocols, diagnostic cohorts, and quality outcome measures.
types:
  ClinicalProtocol:
    upper_category: p:PolicyOrStandard
    description: Evidence-based clinical treatment pathway or care guideline.
    synonyms: [CarePathway, TreatmentGuideline]
  PatientCohort:
    upper_category: p:ActorOrOrg
    description: Defined clinical population segment sharing diagnostic criteria.
  ClinicalQualityMetric:
    upper_category: p:MetricOrFinancial
    description: Standardized care outcome or readmission quality indicator.
relations:
  APPLIES_TO_COHORT:
    domain_classes: [ClinicalProtocol]
    range_classes: [PatientCohort]
    description: Clinical cohort eligible for a care protocol.
  TRACKED_BY_QUALITY_METRIC:
    domain_classes: [ClinicalProtocol]
    range_classes: [ClinicalQualityMetric]
    description: Outcome metric used to evaluate protocol effectiveness.
---

# Clinical Pathways & Care Quality

- [sepsis-early-intervention](protocols/sepsis-early-intervention.md)
- [icu-sepsis-admissions](cohorts/icu-sepsis-admissions.md)
- [30d-sepsis-mortality-rate](metrics/30d-sepsis-mortality-rate.md)
""",
        "log.md": """# Knowledge Bundle Change Log

## 2026-12-10
- Published initial clinical sepsis care pathway bundle.
""",
        "protocols/sepsis-early-intervention.md": """---
type: ClinicalProtocol
title: sepsis-early-intervention
description: Three-hour sepsis bundle requiring lactate screening, blood cultures, and broad-spectrum antibiotics.
status: active
verified:
  by: clinical-governance-committee
relations:
  - type: applies_to_cohort
    target: ../cohorts/icu-sepsis-admissions.md
  - type: tracked_by_quality_metric
    target: ../metrics/30d-sepsis-mortality-rate.md
---

# sepsis-early-intervention

Applies to [icu-sepsis-admissions](../cohorts/icu-sepsis-admissions.md) and is evaluated via
[30d-sepsis-mortality-rate](../metrics/30d-sepsis-mortality-rate.md).
""",
        "cohorts/icu-sepsis-admissions.md": """---
type: PatientCohort
title: icu-sepsis-admissions
description: Adult ICU admissions meeting Sepsis-3 SOFA >= 2 diagnostic criteria.
status: active
verified:
  by: clinical-informatics
---

# icu-sepsis-admissions

Inpatient cohort identified from EHR vitals and lab panels under HIPAA de-identification rules.
""",
        "metrics/30d-sepsis-mortality-rate.md": """---
type: ClinicalQualityMetric
title: 30d-sepsis-mortality-rate
description: Risk-adjusted 30-day in-hospital mortality rate for Sepsis-3 cohort patients.
status: active
sources:
  - ../cohorts/icu-sepsis-admissions.md
---

# 30d-sepsis-mortality-rate

Derived from [icu-sepsis-admissions](../cohorts/icu-sepsis-admissions.md) discharge outcomes.
""",
    },
    "financial_risk": {
        "index.md": """---
okf_version: "0.2"
id: okf_financial_risk
title: Institutional Credit & Liquidity Risk Bundle
description: Risk limits, counterparty exposures, and regulatory capital metrics.
types:
  RiskPolicyLimit:
    upper_category: p:PolicyOrStandard
    description: Board-approved risk limit or regulatory threshold.
  ExposureMetric:
    upper_category: p:MetricOrFinancial
    description: Quantitative counterparty, VaR, or liquidity exposure calculation.
  TradingDesk:
    upper_category: p:ActorOrOrg
    description: Regulated institutional trading or treasury desk.
relations:
  CONSTRAINS_DESK:
    domain_classes: [RiskPolicyLimit]
    range_classes: [TradingDesk]
    description: Enforces risk limit thresholds on a trading desk.
  MONITORED_VIA_EXPOSURE:
    domain_classes: [RiskPolicyLimit]
    range_classes: [ExposureMetric]
    description: Quantitative exposure metric evaluated against the policy limit.
---

# Institutional Credit & Liquidity Risk

- [sovereign-cva-limit](limits/sovereign-cva-limit.md)
- [net-counterparty-ead](metrics/net-counterparty-ead.md)
- [global-rates-desk](desks/global-rates-desk.md)
""",
        "log.md": """# Knowledge Bundle Change Log

## 2026-12-10
- Initialized Basel III counterparty credit risk OKF bundle.
""",
        "limits/sovereign-cva-limit.md": """---
type: RiskPolicyLimit
title: sovereign-cva-limit
description: Intraday Credit Valuation Adjustment cap for sovereign interest-rate swap counterparties.
status: active
verified:
  by: market-risk-committee
relations:
  - type: constrains_desk
    target: ../desks/global-rates-desk.md
  - type: monitored_via_exposure
    target: ../metrics/net-counterparty-ead.md
---

# sovereign-cva-limit

Governs [global-rates-desk](../desks/global-rates-desk.md) intraday swaps using [net-counterparty-ead](../metrics/net-counterparty-ead.md).
""",
        "metrics/net-counterparty-ead.md": """---
type: ExposureMetric
title: net-counterparty-ead
description: Netting-set Exposure at Default (SA-CCR) after variation margin collateral haircuts.
status: active
verified:
  by: quant-risk-analytics
---

# net-counterparty-ead

Computed across ISDA master netting sets under Basel III SA-CCR rules.
""",
        "desks/global-rates-desk.md": """---
type: TradingDesk
title: global-rates-desk
description: G10 sovereign bonds and interest-rate derivatives market-making desk.
status: active
verified:
  by: treasury-compliance
---

# global-rates-desk

Operates under [sovereign-cva-limit](../limits/sovereign-cva-limit.md).
""",
    },
}


def list_builtin_okf_bundles() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for b_id, files in sorted(BUILTIN_OKF_BUNDLES.items()):
        fm, _ = _split_frontmatter(files.get("index.md", ""), "index.md")
        out.append(
            {
                "bundle_id": b_id,
                "okf_version": str((fm or {}).get("okf_version", "0.2")),
                "title": str((fm or {}).get("title", b_id)),
                "description": str((fm or {}).get("description", "")),
                "file_count": len(files),
            }
        )
    return out


def get_builtin_okf_bundle(name: str) -> dict[str, str]:
    key = name.strip().lower()
    if key not in BUILTIN_OKF_BUNDLES:
        raise KeyError(
            f"Unknown built-in OKF bundle '{name}'. Available: {sorted(BUILTIN_OKF_BUNDLES.keys())}"
        )
    return dict(BUILTIN_OKF_BUNDLES[key])


# ---------------------------------------------------------------------------
# Path, Archive & Frontmatter Parsing Helpers (Hardened)
# ---------------------------------------------------------------------------


def _normalize_bundle_path(raw_path: str) -> str:
    if not raw_path or "\x00" in raw_path:
        raise ValueError("Invalid empty or null-byte path in OKF bundle.")
    p = raw_path.strip().replace("\\", "/")
    if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        raise ValueError(f"Absolute or drive-prefixed path is forbidden in OKF bundle: '{raw_path[:120]}'")
    parts: list[str] = []
    for seg in p.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            raise ValueError(f"Path traversal ('..') is forbidden in OKF bundle: '{raw_path[:120]}'")
        parts.append(seg)
    if not parts:
        raise ValueError(f"Empty normalized path in OKF bundle: '{raw_path[:120]}'")
    return "/".join(parts)


def load_okf_bundle_files(request: OKFBundleIngestionRequest) -> dict[str, str]:
    sources_set = sum(
        bool(x) for x in (request.files, request.zip_base64, request.builtin_bundle)
    )
    if sources_set == 0:
        raise ValueError(
            "Provide one of `files` ({path: markdown}), `zip_base64`, or `builtin_bundle`."
        )
    if sources_set > 1:
        raise ValueError(
            "Provide only one of `files`, `zip_base64`, or `builtin_bundle` per request."
        )

    if request.builtin_bundle:
        raw_map = get_builtin_okf_bundle(request.builtin_bundle)
    elif request.files is not None:
        if not isinstance(request.files, dict) or not request.files:
            raise ValueError("`files` must be a non-empty mapping of {relative_path: markdown_text}.")
        if len(request.files) > MAX_OKF_BUNDLE_FILES:
            raise ValueError(f"OKF bundle exceeds maximum of {MAX_OKF_BUNDLE_FILES} files.")
        raw_map = {}
        total_bytes = 0
        for k, v in request.files.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("OKF bundle `files` keys and values must be strings.")
            norm = _normalize_bundle_path(k)
            total_bytes += len(v.encode("utf-8"))
            if total_bytes > MAX_OKF_BUNDLE_BYTES:
                raise ValueError(f"OKF bundle exceeds maximum size of {MAX_OKF_BUNDLE_BYTES} bytes.")
            raw_map[norm] = v
        return _strip_common_root_dir(raw_map)
    else:
        assert request.zip_base64 is not None
        b64 = request.zip_base64.strip()
        if len(b64) > (MAX_OKF_BUNDLE_BYTES * 4 // 3) + 1024:
            raise ValueError(f"OKF zip archive exceeds maximum size of {MAX_OKF_BUNDLE_BYTES} bytes.")
        try:
            zip_bytes = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Invalid base64 zip payload: {exc}") from exc
        raw_map = _extract_zip_markdown_files(zip_bytes)

    return _strip_common_root_dir(raw_map)


def _extract_zip_markdown_files(zip_bytes: bytes) -> dict[str, str]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid .zip archive: {exc}") from exc

    files: dict[str, str] = {}
    total_uncompressed = 0
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_OKF_BUNDLE_FILES:
            raise ValueError(f"OKF zip archive exceeds maximum of {MAX_OKF_BUNDLE_FILES} entries.")
        for zinfo in infos:
            if zinfo.is_dir():
                continue
            mode = (zinfo.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Symbolic links are forbidden in OKF zip archives: '{zinfo.filename[:120]}'")
            if zinfo.flag_bits & 0x1:
                raise ValueError("Encrypted zip entries are not supported.")
            norm = _normalize_bundle_path(zinfo.filename)
            if norm.startswith("__MACOSX/") or norm.endswith("/.DS_Store") or norm == ".DS_Store":
                continue
            if not norm.lower().endswith(".md"):
                continue
            remaining = MAX_OKF_BUNDLE_BYTES - total_uncompressed
            with zf.open(zinfo, "r") as fp:
                data = fp.read(remaining + 1)
            total_uncompressed += len(data)
            if total_uncompressed > MAX_OKF_BUNDLE_BYTES:
                raise ValueError(
                    f"Uncompressed OKF zip archive exceeds maximum size of {MAX_OKF_BUNDLE_BYTES} bytes."
                )
            try:
                files[norm] = data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"OKF Markdown file '{norm}' is not valid UTF-8.") from exc
    if not files:
        raise ValueError("OKF zip archive contains no Markdown (.md) files.")
    return files


def _strip_common_root_dir(files: dict[str, str]) -> dict[str, str]:
    normed = {_normalize_bundle_path(k): v for k, v in files.items() if k.lower().endswith(".md")}
    if not normed or "index.md" in normed:
        return normed
    top_prefixes = {p.split("/", 1)[0] for p in normed if "/" in p}
    if len(top_prefixes) == 1 and all("/" in p for p in normed):
        prefix = next(iter(top_prefixes)) + "/"
        if f"{prefix}index.md" in normed or f"{prefix}log.md" in normed:
            return {p[len(prefix) :]: v for p, v in normed.items()}
    return normed


def _split_frontmatter(md_text: str, file_path: str) -> tuple[dict[str, Any] | None, str]:
    m = _FRONTMATTER_RE.match(md_text)
    if not m:
        return None, md_text
    yaml_block, body = m.group(1), m.group(2)
    try:
        loaded = yaml.load(yaml_block, Loader=_NoAliasSafeLoader)  # noqa: S506 - SafeLoader subclass
    except (yaml.YAMLError, RecursionError, ValueError) as exc:
        raise ValueError(f"Invalid YAML frontmatter in '{file_path}': {str(exc)[:200]}") from exc
    if loaded is None:
        return {}, body
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML frontmatter in '{file_path}' must be a mapping/object.")
    return loaded, body


def _normalize_okf_type_name(raw_type: str) -> str:
    t = raw_type.strip()
    if re.fullmatch(r"[A-Z][A-Za-z0-9]*", t):
        return t
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", t) if p]
    if not parts:
        raise ValueError(f"Invalid empty OKF `type`: '{raw_type}'")
    return "".join(p[:1].upper() + p[1:] for p in parts)


def _normalize_predicate_name(raw_pred: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", raw_pred.strip()).strip("_").upper()
    return cleaned or "REFERENCES"


def _resolve_upper_category(raw_cat: Any, class_name: str) -> UpperOntologyCategory:
    if isinstance(raw_cat, str) and raw_cat.strip():
        key = raw_cat.strip().lower().replace("-", "_").replace(" ", "_")
        if key in _UPPER_CATEGORY_ALIASES:
            return _UPPER_CATEGORY_ALIASES[key]
        for member in UpperOntologyCategory:
            if member.value.lower() == raw_cat.strip().lower():
                return member
    return RelationalSchemaOntologyInducer.infer_upper_category(class_name, TableArchetype.DOMAIN_ENTITY)


def _is_reserved_okf_file(rel_path: str) -> bool:
    base = posixpath.basename(rel_path).lower()
    return base in {"index.md", "log.md"}


def _concept_key_from_path(rel_path: str) -> str:
    return rel_path[:-3] if rel_path.lower().endswith(".md") else rel_path


def _resolve_relative_okf_target(
    source_file_path: str,
    raw_target: str,
    concepts_by_key: dict[str, dict[str, Any]],
    name_to_key: dict[str, str],
) -> dict[str, Any] | None:
    tgt = raw_target.strip()
    if not tgt or tgt.startswith("#") or re.match(r"^[a-z][a-z0-9+.-]*://", tgt, re.I) or tgt.startswith("mailto:"):
        return None
    tgt = tgt.split("#", 1)[0].split("?", 1)[0].strip()
    if not tgt:
        return None

    if tgt.startswith("/"):
        joined = posixpath.normpath(tgt.lstrip("/"))
    else:
        src_dir = posixpath.dirname(source_file_path)
        joined = posixpath.normpath(posixpath.join(src_dir, tgt) if src_dir else tgt)

    if not joined.startswith(".."):
        cand_key = _concept_key_from_path(joined)
        if cand_key in concepts_by_key:
            return concepts_by_key[cand_key]

    direct_key = _concept_key_from_path(tgt.lstrip("/"))
    if direct_key in concepts_by_key:
        return concepts_by_key[direct_key]
    by_name = name_to_key.get(tgt.lower())
    if by_name and by_name in concepts_by_key:
        return concepts_by_key[by_name]
    return None


def _extract_prose_links_with_headings(markdown_body: str) -> list[tuple[str, str]]:
    """Returns `(enclosing_heading_lower, href)` pairs outside fenced code blocks."""
    cleaned = _FENCED_CODE_RE.sub("", markdown_body)
    headings: list[tuple[int, str]] = [
        (m.start(), m.group(2).strip().lower()) for m in _MD_HEADING_RE.finditer(cleaned)
    ]
    links: list[tuple[str, str]] = []
    for m in _MD_LINK_RE.finditer(cleaned):
        pos = m.start()
        href = m.group(2).strip()
        heading = ""
        for h_pos, h_text in headings:
            if h_pos <= pos:
                heading = h_text
            else:
                break
        links.append((heading, href))
    return links


# ---------------------------------------------------------------------------
# OKF v0.2 / v0.3 Bundle Compiler -> Draft TBox + Documents
# ---------------------------------------------------------------------------


def compile_okf_bundle(
    files: dict[str, str],
    base_tbox: EnterpriseCompiledTBox,
    tenant_id: str,
    kb_id: str,
    bundle_id_override: str = "",
    default_acl_groups: Sequence[str] = ("public",),
    quarantine_unverified_generated: bool = True,
) -> tuple[
    EnterpriseCompiledTBox,
    list[RawDocumentInput],
    dict[str, Any],
]:
    """
    Compiles a validated map of `{rel_posix_path: markdown}` into:
      1. `draft_tbox`: cloned `EnterpriseCompiledTBox` enriched with bundle `types`, `relations`,
         and emergent `type:` classes / link predicates (without mutating `base_tbox`).
      2. `docs`: `RawDocumentInput` records carrying both full Markdown prose and deterministic
         `structured_entities` + `structured_triples`.
      3. `stats`: counts & metadata for `OKFBundleIngestionReport`.
    """
    base_acls = [str(g).strip() for g in (default_acl_groups or ["public"]) if str(g).strip()] or ["public"]
    draft = base_tbox.model_copy(deep=True)
    cat_classes, cat_relations = DataPlatformCatalogIngestor.get_catalog_tbox_definitions()
    for cname, cdef in cat_classes.items():
        draft.classes.setdefault(cname, cdef.model_copy(deep=True))
    for rname, rdef in cat_relations.items():
        draft.relations.setdefault(rname, rdef.model_copy(deep=True))

    # 1. Inspect root `index.md` and `log.md`
    index_fm: dict[str, Any] = {}
    if "index.md" in files:
        parsed_idx, _ = _split_frontmatter(files["index.md"], "index.md")
        index_fm = parsed_idx or {}

    okf_version = str(index_fm.get("okf_version") or index_fm.get("version") or "0.2").strip()
    bundle_id = (
        bundle_id_override.strip()
        or str(index_fm.get("id") or index_fm.get("bundle_id") or "").strip()
        or f"okf_{kb_id}"
    )
    bundle_title = str(index_fm.get("title") or bundle_id).strip()

    log_entries = 0
    if "log.md" in files:
        log_entries = len(re.findall(r"^##\s+\S+", files["log.md"], flags=re.M))

    induced_classes: set[str] = set()
    induced_relations: set[str] = set()

    # Optional explicit TBox `types:` and `relations:` declarations in root `index.md`
    raw_types_decl = index_fm.get("types")
    if isinstance(raw_types_decl, dict):
        for raw_tname, tspec in raw_types_decl.items():
            cls_name = _normalize_okf_type_name(str(raw_tname))
            if cls_name in CORE_META_CLASSES:
                raise ValueError(f"OKF bundle `types` cannot redefine core catalog class '{cls_name}'.")
            spec = tspec if isinstance(tspec, dict) else {}
            syns = [str(s).strip() for s in (spec.get("synonyms") or []) if isinstance(spec.get("synonyms"), list) and str(s).strip()]
            req_props = [
                str(p).strip()
                for p in (spec.get("required_properties") or [])
                if isinstance(spec.get("required_properties"), list) and str(p).strip()
            ]
            raw_stat = str(spec.get("status", "active")).strip().lower()
            c_status = (
                OntologyStatus.DEPRECATED
                if raw_stat == "deprecated"
                else (OntologyStatus.QUARANTINED_CANDIDATE if raw_stat in {"draft", "candidate"} else OntologyStatus.APPROVED)
            )
            cdef = OntologyClassDef(
                class_name=cls_name,
                upper_category=_resolve_upper_category(spec.get("upper_category"), cls_name),
                description=str(spec.get("description") or f"OKF domain class '{cls_name}' from bundle '{bundle_title}'."),
                synonyms=syns,
                required_properties=req_props,
                source_kb_ids=[kb_id],
                confidence=0.98,
                status=c_status,
            )
            draft.classes[cls_name] = cdef
            for syn in [cls_name, *syns]:
                norm = syn.lower().replace(" ", "").replace("_", "").replace("-", "")
                if norm:
                    draft.class_alias_to_canonical[norm] = cls_name
            induced_classes.add(cls_name)

    # 2. First pass over non-reserved `.md` files: validate frontmatter `type` & index concept paths
    concepts_by_key: dict[str, dict[str, Any]] = {}
    name_to_key: dict[str, str] = {}
    ignored_non_okf = 0

    for rel_path in sorted(files.keys()):
        if _is_reserved_okf_file(rel_path):
            continue
        fm, body = _split_frontmatter(files[rel_path], rel_path)
        raw_type = fm.get("type") if isinstance(fm, dict) else None
        if fm is None or not isinstance(raw_type, str) or not raw_type.strip():
            # Per OKF v0.2/v0.3 spec: files without frontmatter `type` (e.g. README.md) are ignored.
            ignored_non_okf += 1
            continue

        cls_name = _normalize_okf_type_name(raw_type)
        raw_type_norm = raw_type.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
        if cls_name not in draft.classes and raw_type_norm in draft.class_alias_to_canonical:
            cls_name = draft.class_alias_to_canonical[raw_type_norm]

        # Enforce per-file ACL narrowing against `base_acls`
        if isinstance(fm.get("acl_groups"), list) and fm["acl_groups"]:
            declared = [str(g).strip() for g in fm["acl_groups"] if str(g).strip()]
            file_acls = [g for g in declared if g in base_acls]
            if not file_acls:
                raise ValueError(
                    f"OKF file '{rel_path}' ACL groups {declared} share no group with the bundle's {base_acls}."
                )
        else:
            file_acls = list(base_acls)

        raw_status = str(fm.get("status", "active")).strip().lower()
        has_verified = bool(fm.get("verified"))
        has_generated = bool(fm.get("generated"))
        if raw_status == "deprecated":
            ent_status = OntologyStatus.DEPRECATED
            conf = 0.90
        elif raw_status in {"draft", "candidate"} or (
            quarantine_unverified_generated and has_generated and not has_verified
        ):
            ent_status = OntologyStatus.QUARANTINED_CANDIDATE
            conf = 0.82
        else:
            ent_status = OntologyStatus.APPROVED
            conf = 0.98 if has_verified else 0.94

        if cls_name not in draft.classes and cls_name not in CORE_META_CLASSES:
            draft.classes[cls_name] = OntologyClassDef(
                class_name=cls_name,
                upper_category=_resolve_upper_category(fm.get("upper_category"), cls_name),
                description=f"Induced from OKF concept type '{raw_type.strip()}' in bundle '{bundle_title}'.",
                synonyms=[raw_type.strip()] if raw_type.strip() != cls_name else [],
                source_kb_ids=[kb_id],
                confidence=conf,
                status=(
                    OntologyStatus.QUARANTINED_CANDIDATE
                    if ent_status == OntologyStatus.QUARANTINED_CANDIDATE
                    else OntologyStatus.APPROVED
                ),
            )
            for syn in [cls_name, raw_type.strip()]:
                norm = syn.lower().replace(" ", "").replace("_", "").replace("-", "")
                if norm:
                    draft.class_alias_to_canonical[norm] = cls_name
            induced_classes.add(cls_name)
        elif cls_name in draft.classes and cls_name not in CORE_META_CLASSES:
            # Upgrade a candidate class to APPROVED if at least one active/verified concept uses it
            if (
                draft.classes[cls_name].status == OntologyStatus.QUARANTINED_CANDIDATE
                and ent_status == OntologyStatus.APPROVED
            ):
                draft.classes[cls_name].status = OntologyStatus.APPROVED

        ckey = _concept_key_from_path(rel_path)
        stem = posixpath.basename(ckey)
        entity_name = str(fm.get("title") or fm.get("name") or fm.get("id") or stem).strip()
        desc = str(fm.get("description") or "").strip()

        concepts_by_key[ckey] = {
            "rel_path": rel_path,
            "concept_key": ckey,
            "entity_name": entity_name,
            "class_name": cls_name,
            "description": desc,
            "frontmatter": fm,
            "body": body,
            "acl_groups": file_acls,
            "confidence": conf,
            "status": ent_status,
        }
        name_to_key.setdefault(entity_name.lower(), ckey)
        name_to_key.setdefault(stem.lower(), ckey)

    # Register explicit `relations:` from `index.md` AFTER all concept classes exist
    raw_rels_decl = index_fm.get("relations")
    if isinstance(raw_rels_decl, dict):
        for raw_pname, rspec in raw_rels_decl.items():
            pred = _normalize_predicate_name(str(raw_pname))
            spec = rspec if isinstance(rspec, dict) else {}
            doms = [
                _normalize_okf_type_name(str(c))
                for c in (spec.get("domain_classes") or [])
                if isinstance(spec.get("domain_classes"), list) and str(c).strip()
            ]
            rngs = [
                _normalize_okf_type_name(str(c))
                for c in (spec.get("range_classes") or [])
                if isinstance(spec.get("range_classes"), list) and str(c).strip()
            ]
            for ref_c in [*doms, *rngs]:
                if ref_c not in draft.classes:
                    draft.classes[ref_c] = OntologyClassDef(
                        class_name=ref_c,
                        upper_category=_resolve_upper_category(None, ref_c),
                        description=f"Referenced by OKF relation '{pred}' in bundle '{bundle_title}'.",
                        source_kb_ids=[kb_id],
                    )
                    induced_classes.add(ref_c)
            syns = [
                str(s).strip()
                for s in (spec.get("synonyms") or [])
                if isinstance(spec.get("synonyms"), list) and str(s).strip()
            ]
            draft.relations[pred] = OntologyRelationDef(
                predicate=pred,
                domain_classes=doms,
                range_classes=rngs,
                description=str(spec.get("description") or f"OKF relation '{pred}' from bundle '{bundle_title}'."),
                synonyms=syns,
                is_functional=bool(spec.get("is_functional", False)),
                is_transitive=bool(spec.get("is_transitive", False)),
                source_kb_ids=[kb_id],
                confidence=0.98,
                status=OntologyStatus.APPROVED,
            )
            for syn in [pred, *syns]:
                norm = syn.upper().replace(" ", "_").replace("-", "_")
                if norm:
                    draft.relation_alias_to_canonical[norm] = pred
            induced_relations.add(pred)

    def _ensure_relation(pred: str, subj_cls: str, obj_cls: str, conf: float, desc: str) -> None:
        if pred not in draft.relations:
            draft.relations[pred] = OntologyRelationDef(
                predicate=pred,
                domain_classes=[subj_cls],
                range_classes=[obj_cls],
                description=desc,
                source_kb_ids=[kb_id],
                confidence=conf,
                status=OntologyStatus.APPROVED if conf >= 0.85 else OntologyStatus.QUARANTINED_CANDIDATE,
            )
            draft.relation_alias_to_canonical[pred] = pred
            induced_relations.add(pred)
        else:
            rdef = draft.relations[pred]
            if subj_cls not in rdef.domain_classes and rdef.domain_classes:
                rdef.domain_classes.append(subj_cls)
            if obj_cls not in rdef.range_classes and rdef.range_classes:
                rdef.range_classes.append(obj_cls)

    # 3. Second pass: resolve `relations:`, `sources:`, `resource:` bridges, and prose Markdown links
    docs: list[RawDocumentInput] = []
    relationships_resolved = 0
    cross_plane_bridges = 0
    unresolved_links: list[str] = []

    reserved_fm_keys = {
        "type",
        "title",
        "name",
        "id",
        "description",
        "relations",
        "sources",
        "acl_groups",
        "upper_category",
    }

    for ckey, cinfo in concepts_by_key.items():
        fm = cinfo["frontmatter"]
        rel_path = cinfo["rel_path"]
        subj_name = cinfo["entity_name"]
        subj_cls = cinfo["class_name"]
        conf = float(cinfo["confidence"])

        attrs: dict[str, Any] = {"okf_path": ckey, "okf_bundle_id": bundle_id}
        for k, v in fm.items():
            if k not in reserved_fm_keys and isinstance(v, (str, int, float, bool, list, dict)):
                attrs[str(k)] = v

        triples: list[dict[str, Any]] = []
        restricted_triples_by_acl: dict[tuple[str, ...], list[dict[str, Any]]] = {}
        linked_targets_seen: set[tuple[str, str]] = set()
        src_acl_set = set(cinfo["acl_groups"])

        def _record_triple(tr: dict[str, Any], target_acls: list[str] | None = None) -> None:
            if target_acls is None or src_acl_set <= set(target_acls):
                triples.append(tr)
                return
            # Target concept is more restricted than source: narrow edge ACLs so linking from a
            # broader file never widens the restricted target entity's `acl_groups`!
            narrow = [g for g in cinfo["acl_groups"] if g in set(target_acls)] or list(target_acls)
            restricted_triples_by_acl.setdefault(tuple(narrow), []).append(tr)

        # 3a. Explicit typed frontmatter `relations:`
        raw_rels = fm.get("relations")
        if isinstance(raw_rels, list):
            for item in raw_rels:
                if not isinstance(item, dict):
                    continue
                r_type = str(item.get("type") or item.get("predicate") or "").strip()
                r_tgt = str(item.get("target") or item.get("to") or "").strip()
                if not r_type or not r_tgt:
                    continue
                pred = draft.resolve_predicate(_normalize_predicate_name(r_type))
                resolved = _resolve_relative_okf_target(rel_path, r_tgt, concepts_by_key, name_to_key)
                if resolved is None:
                    unresolved_links.append(f"{rel_path} -> {r_tgt}")
                    continue
                obj_name = resolved["entity_name"]
                obj_cls = resolved["class_name"]
                _ensure_relation(
                    pred,
                    subj_cls,
                    obj_cls,
                    conf,
                    f"OKF typed relation {subj_cls} --{pred}--> {obj_cls}.",
                )
                quals = dict(item.get("qualifiers")) if isinstance(item.get("qualifiers"), dict) else {}
                quals.setdefault("provenance", "okf_frontmatter_relation")
                _record_triple(
                    {
                        "subject": subj_name,
                        "subject_class": subj_cls,
                        "predicate": pred,
                        "object": obj_name,
                        "object_class": obj_cls,
                        "confidence": conf,
                        "qualifiers": quals,
                    },
                    target_acls=resolved["acl_groups"],
                )
                linked_targets_seen.add((pred, resolved["concept_key"]))
                linked_targets_seen.add(("*", resolved["concept_key"]))
                relationships_resolved += 1

        # 3b. OKF v0.2 `sources:` lineage list
        raw_sources = fm.get("sources")
        if isinstance(raw_sources, list):
            for src_ref in raw_sources:
                if not isinstance(src_ref, str) or not src_ref.strip():
                    continue
                resolved_src = _resolve_relative_okf_target(rel_path, src_ref, concepts_by_key, name_to_key)
                if resolved_src is not None:
                    _ensure_relation(
                        "DERIVED_FROM",
                        subj_cls,
                        resolved_src["class_name"],
                        conf,
                        "OKF v0.2 `sources` lineage dependency.",
                    )
                    _record_triple(
                        {
                            "subject": subj_name,
                            "subject_class": subj_cls,
                            "predicate": "DERIVED_FROM",
                            "object": resolved_src["entity_name"],
                            "object_class": resolved_src["class_name"],
                            "confidence": conf,
                            "qualifiers": {"provenance": "okf_sources"},
                        },
                        target_acls=resolved_src["acl_groups"],
                    )
                    linked_targets_seen.add(("DERIVED_FROM", resolved_src["concept_key"]))
                    linked_targets_seen.add(("*", resolved_src["concept_key"]))
                    relationships_resolved += 1
                else:
                    m_res = _RESOURCE_TABLE_FQN_RE.match(src_ref.strip())
                    if m_res:
                        tbl_fqn = m_res.group(1)
                        _ensure_relation(
                            "DERIVED_FROM",
                            subj_cls,
                            "DataTable",
                            conf,
                            "OKF v0.2 `sources` physical table lineage.",
                        )
                        triples.append(
                            {
                                "subject": subj_name,
                                "subject_class": subj_cls,
                                "predicate": "DERIVED_FROM",
                                "object": tbl_fqn,
                                "object_class": "DataTable",
                                "confidence": conf,
                                "qualifiers": {"provenance": "okf_sources_uri"},
                            }
                        )
                        cross_plane_bridges += 1
                        relationships_resolved += 1
                    elif not re.match(r"^[a-z][a-z0-9+.-]*://", src_ref.strip(), re.I):
                        unresolved_links.append(f"{rel_path} -> {src_ref.strip()}")

        # 3c. OKF `resource:` URI bridge to physical warehouse `DataTable`
        raw_resource = fm.get("resource")
        if isinstance(raw_resource, str) and raw_resource.strip():
            m_tbl = _RESOURCE_TABLE_FQN_RE.match(raw_resource.strip())
            if m_tbl:
                tbl_fqn = m_tbl.group(1)
                if not (subj_cls == "DataTable" and subj_name.lower() == tbl_fqn.lower()):
                    _ensure_relation(
                        "DESCRIBES_ASSET",
                        subj_cls,
                        "DataTable",
                        conf,
                        "Bridges an OKF domain concept or runbook to a physical warehouse DataTable.",
                    )
                    triples.append(
                        {
                            "subject": subj_name,
                            "subject_class": subj_cls,
                            "predicate": "DESCRIBES_ASSET",
                            "object": tbl_fqn,
                            "object_class": "DataTable",
                            "confidence": conf,
                            "qualifiers": {"resource_uri": raw_resource.strip()},
                        }
                    )
                    cross_plane_bridges += 1
                    relationships_resolved += 1

        # 3d. Relative Markdown links in prose body (`[label](../target.md)`)
        for heading_low, href in _extract_prose_links_with_headings(cinfo["body"]):
            if href.startswith("#") or re.match(r"^[a-z][a-z0-9+.-]*://", href, re.I) or href.startswith("mailto:"):
                continue
            clean_href = href.split("#", 1)[0].split("?", 1)[0].strip()
            if not clean_href or _is_reserved_okf_file(clean_href):
                continue
            resolved_link = _resolve_relative_okf_target(rel_path, clean_href, concepts_by_key, name_to_key)
            if resolved_link is None:
                if clean_href.lower().endswith(".md"):
                    unresolved_links.append(f"{rel_path} -> {clean_href}")
                continue
            if resolved_link["concept_key"] == ckey:
                continue
            if ("*", resolved_link["concept_key"]) in linked_targets_seen:
                continue  # Already covered by an explicit frontmatter `relations:` or `sources:` edge

            inferred_pred = "REFERENCES"
            for h_key, mapped_pred in _HEADING_TO_PREDICATE.items():
                if h_key in heading_low:
                    inferred_pred = mapped_pred
                    break
            inferred_pred = draft.resolve_predicate(inferred_pred)
            _ensure_relation(
                inferred_pred,
                subj_cls,
                resolved_link["class_name"],
                round(min(conf, 0.90), 2),
                f"OKF Markdown cross-link ({inferred_pred}).",
            )
            _record_triple(
                {
                    "subject": subj_name,
                    "subject_class": subj_cls,
                    "predicate": inferred_pred,
                    "object": resolved_link["entity_name"],
                    "object_class": resolved_link["class_name"],
                    "confidence": round(min(conf, 0.90), 2),
                    "qualifiers": {"provenance": "okf_markdown_link"},
                },
                target_acls=resolved_link["acl_groups"],
            )
            linked_targets_seen.add(("*", resolved_link["concept_key"]))
            relationships_resolved += 1

        prose_header = f"# {subj_name} ({subj_cls})\n"
        if cinfo["description"]:
            prose_header += f"{cinfo['description']}\n\n"
        body_text = cinfo["body"].strip()
        full_content = (
            body_text
            if body_text.startswith("#") and cinfo["description"] in body_text
            else f"{prose_header}{body_text}".strip()
        )

        doc_slug = re.sub(r"[^A-Za-z0-9_]+", "_", f"{bundle_id}_{ckey}").strip("_")
        docs.append(
            RawDocumentInput(
                doc_id=f"okf_{doc_slug}"[:120],
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag="okf_bundle",
                title=f"{subj_name} [{subj_cls}]",
                source_uri=f"okf://{bundle_id}/{rel_path}",
                acl_groups=cinfo["acl_groups"],
                content=full_content,
                metadata={
                    "okf_bundle_id": bundle_id,
                    "okf_version": okf_version,
                    "okf_path": rel_path,
                    "okf_type": subj_cls,
                    "structured_entities": [
                        {
                            "name": subj_name,
                            "class_name": subj_cls,
                            "summary": cinfo["description"],
                            "confidence": conf,
                            "attributes": attrs,
                        }
                    ],
                    "structured_triples": triples,
                },
            )
        )
        for acl_idx, (narrow_acls, narrow_triples) in enumerate(sorted(restricted_triples_by_acl.items())):
            docs.append(
                RawDocumentInput(
                    doc_id=f"okf_{doc_slug}_rel_{acl_idx}"[:120],
                    kb_id=kb_id,
                    tenant_id=tenant_id,
                    domain_tag="okf_bundle",
                    title=f"{subj_name} restricted links",
                    source_uri=f"okf://{bundle_id}/{rel_path}#restricted-{acl_idx}",
                    acl_groups=list(narrow_acls),
                    content=f"Restricted OKF relationships from {subj_name} ({subj_cls}).",
                    metadata={
                        "okf_bundle_id": bundle_id,
                        "okf_version": okf_version,
                        "okf_path": rel_path,
                        "structured_triples": narrow_triples,
                    },
                )
            )

    draft.updated_at = utc_now_iso()
    stats = {
        "bundle_id": bundle_id,
        "bundle_title": bundle_title,
        "okf_version": okf_version,
        "concept_files_parsed": len(concepts_by_key),
        "ignored_non_okf_files": ignored_non_okf,
        "log_entries_parsed": log_entries,
        "domain_classes_induced": len(induced_classes),
        "domain_relations_induced": len(induced_relations),
        "entities_staged": len(concepts_by_key),
        "relationships_resolved": relationships_resolved,
        "cross_plane_resource_bridges": cross_plane_bridges,
        "unresolved_links": sorted(set(unresolved_links)),
    }
    return draft, docs, stats


# ---------------------------------------------------------------------------
# ABAC-Filtered OKF v0.2 Bundle Exporter (JSON Map + ZIP Archive)
# ---------------------------------------------------------------------------


def _slugify_segment(raw: str) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", raw.strip().lower()).strip("-")
    return s[:80] or "concept"


def _scrub_hidden_fqns(text: str, hidden_fqns: set[str]) -> str:
    if not text:
        return ""
    if " mentioned in KB " in text:
        return ""
    out = text
    for h in hidden_fqns:
        if h in out:
            out = out.replace(f"`{h}`", "restricted-asset").replace(h, "restricted-asset")
    return out


def export_okf_bundle_files(
    tenant_id: str,
    tbox: EnterpriseCompiledTBox,
    entities: dict[str, KGEntityNode],
    active_edges: Sequence[KGRelationEdge],
    caller_acl_groups: Sequence[str] | None = None,
) -> dict[str, str]:
    """
    Exports a tenant's ABAC-visible TBox classes/relations, Knowledge Graph entities,
    active relationships, and governance audit trail into a portable OKF v0.2 Markdown bundle
    (`index.md`, `log.md`, and `concepts/<class>/<entity>.md`).
    """
    visible_entities = {
        eid: ent
        for eid, ent in entities.items()
        if ent.governance_bucket != OntologyStatus.DEPRECATED
        and _is_acl_visible(ent.acl_groups, caller_acl_groups)
    }
    hidden_names = {
        ent.canonical_name
        for eid, ent in entities.items()
        if eid not in visible_entities and ent.canonical_name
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

    # Assign unique deterministic relative paths `concepts/<class_slug>/<entity_slug>.md`
    path_by_eid: dict[str, str] = {}
    used_paths: set[str] = set()
    for eid, ent in sorted(
        visible_entities.items(), key=lambda kv: (kv[1].ontology_class, kv[1].canonical_name, kv[0])
    ):
        c_slug = _slugify_segment(ent.ontology_class)
        e_slug = _slugify_segment(ent.canonical_name)
        candidate = f"concepts/{c_slug}/{e_slug}.md"
        suffix = 2
        while candidate in used_paths:
            candidate = f"concepts/{c_slug}/{e_slug}-{suffix}.md"
            suffix += 1
        used_paths.add(candidate)
        path_by_eid[eid] = candidate

    edges_by_src: dict[str, list[KGRelationEdge]] = {}
    for edge in visible_edges:
        edges_by_src.setdefault(edge.source_entity_id, []).append(edge)

    files: dict[str, str] = {}
    entries_by_class: dict[str, list[tuple[str, str, str]]] = {}

    for eid, ent in sorted(
        visible_entities.items(), key=lambda kv: (kv[1].ontology_class, kv[1].canonical_name)
    ):
        rel_path = path_by_eid[eid]
        src_dir = posixpath.dirname(rel_path)
        clean_desc = _scrub_hidden_fqns(ent.summary, hidden_names)

        out_edges = sorted(
            edges_by_src.get(eid, []),
            key=lambda e: (e.predicate, visible_entities[e.target_entity_id].canonical_name),
        )
        fm_relations: list[dict[str, Any]] = []
        prose_rel_lines: list[str] = []
        for edge in out_edges:
            tgt_ent = visible_entities[edge.target_entity_id]
            tgt_rel_href = posixpath.relpath(path_by_eid[edge.target_entity_id], src_dir)
            rel_item: dict[str, Any] = {
                "type": edge.predicate.lower(),
                "target": tgt_rel_href,
            }
            if edge.qualifiers:
                safe_q = {
                    k: v
                    for k, v in edge.qualifiers.items()
                    if not (isinstance(v, str) and any(h in v for h in hidden_names))
                }
                if safe_q:
                    rel_item["qualifiers"] = safe_q
            fm_relations.append(rel_item)
            prose_rel_lines.append(f"- **{edge.predicate}**: [{tgt_ent.canonical_name}]({tgt_rel_href})")

        fm_dict: dict[str, Any] = {
            "type": ent.ontology_class,
            "title": ent.canonical_name,
            "description": clean_desc or f"{ent.ontology_class} concept '{ent.canonical_name}'.",
            "status": "active" if ent.governance_bucket == OntologyStatus.APPROVED else "draft",
        }
        safe_aliases = [
            a
            for a in ent.aliases
            if a != ent.canonical_name and not any(h in a for h in hidden_names)
        ]
        if safe_aliases:
            fm_dict["aliases"] = safe_aliases
        if ent.governance_bucket == OntologyStatus.APPROVED:
            fm_dict["verified"] = {"by": "enterprise-kg-ontology-fabric", "at": ent.updated_at}
        if fm_relations:
            fm_dict["relations"] = fm_relations

        fm_yaml = yaml.safe_dump(fm_dict, sort_keys=False, allow_unicode=True).strip()
        body_sections = [
            f"# {ent.canonical_name}",
            "",
            clean_desc or f"`{ent.canonical_name}` is a `{ent.ontology_class}` ({ent.upper_category.value}).",
        ]
        if prose_rel_lines:
            body_sections.extend(["", "## Relationships", "", *prose_rel_lines])

        files[rel_path] = f"---\n{fm_yaml}\n---\n\n" + "\n".join(body_sections) + "\n"
        entries_by_class.setdefault(ent.ontology_class, []).append(
            (ent.canonical_name, rel_path, clean_desc)
        )

    # Build root `index.md`
    types_export: dict[str, Any] = {}
    for cname, cdef in sorted(tbox.classes.items()):
        if cname in CORE_META_CLASSES or cdef.status == OntologyStatus.DEPRECATED:
            continue
        types_export[cname] = {
            "upper_category": cdef.upper_category.value,
            "description": _scrub_hidden_fqns(cdef.description, hidden_names),
            "synonyms": [s for s in cdef.synonyms if not any(h in s for h in hidden_names)],
            "required_properties": list(cdef.required_properties),
            "status": "active" if cdef.status == OntologyStatus.APPROVED else "draft",
        }

    relations_export: dict[str, Any] = {}
    for rname, rdef in sorted(tbox.relations.items()):
        if rdef.status == OntologyStatus.DEPRECATED:
            continue
        relations_export[rname] = {
            "domain_classes": list(rdef.domain_classes),
            "range_classes": list(rdef.range_classes),
            "description": _scrub_hidden_fqns(rdef.description, hidden_names),
            "is_functional": rdef.is_functional,
            "is_transitive": rdef.is_transitive,
        }

    index_fm: dict[str, Any] = {
        "okf_version": "0.2",
        "id": f"okf_{_slugify_segment(tenant_id)}",
        "title": f"{tenant_id} Knowledge Graph & Ontology Bundle",
        "description": f"Exported OKF v0.2 bundle for tenant '{tenant_id}' (TBox v{tbox.version}).",
        "tbox_version": tbox.version,
    }
    if types_export:
        index_fm["types"] = types_export
    if relations_export:
        index_fm["relations"] = relations_export

    idx_lines = [
        f"# {tenant_id} Knowledge Bundle (TBox v{tbox.version})",
        "",
        f"Contains {len(visible_entities)} visible concepts across {len(entries_by_class)} types.",
    ]
    for cname in sorted(entries_by_class.keys()):
        idx_lines.extend(["", f"## {cname}"])
        for ename, rpath, edesc in entries_by_class[cname]:
            suffix = f" — {edesc}" if edesc else ""
            idx_lines.append(f"- [{ename}]({rpath}){suffix}")

    idx_yaml = yaml.safe_dump(index_fm, sort_keys=False, allow_unicode=True).strip()
    files["index.md"] = f"---\n{idx_yaml}\n---\n\n" + "\n".join(idx_lines) + "\n"

    # Build chronological `log.md` from `tbox.audit_trail`
    by_date: dict[str, list[str]] = {}
    for entry in reversed(tbox.audit_trail[-200:]):
        if any(h in (entry.concept_name or "") or h in (entry.reason or "") for h in hidden_names):
            continue
        day = (entry.created_at or utc_now_iso())[:10]
        tgt_part = f" -> `{entry.target_name}`" if entry.target_name else ""
        reason_part = f" ({_scrub_hidden_fqns(entry.reason, hidden_names)})" if entry.reason else ""
        by_date.setdefault(day, []).append(
            f"- **{entry.action}** {entry.concept_kind} `{entry.concept_name}`{tgt_part} [v{entry.tbox_version}]{reason_part}"
        )
    if not by_date:
        today = utc_now_iso()[:10]
        by_date[today] = [f"- Exported baseline OKF v0.2 bundle for TBox v{tbox.version}."]

    log_lines = ["# Knowledge Bundle Change Log"]
    for day in sorted(by_date.keys(), reverse=True):
        log_lines.extend(["", f"## {day}", *by_date[day]])
    files["log.md"] = "\n".join(log_lines) + "\n"

    return files


def pack_okf_bundle_zip_bytes(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path in sorted(files.keys()):
            norm = _normalize_bundle_path(rel_path)
            zf.writestr(norm, files[norm].encode("utf-8"))
    return buf.getvalue()
