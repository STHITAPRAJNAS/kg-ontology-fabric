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
import hashlib
import io
import posixpath
import re
import zipfile
from typing import Any, Sequence

import yaml
from pydantic import BaseModel, Field

from .catalog_ingestor import DataPlatformCatalogIngestor
from .models import (
    SHARED_TENANT_ID,
    EnterpriseCompiledTBox,
    KGEntityNode,
    KGRelationEdge,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    RawDocumentInput,
    RetrievedChunkContext,
    UpperOntologyCategory,
    domain_matches_filter,
    normalize_domain_path,
    utc_now_iso,
)
from .okf_concepts import concept_from_okf
from .ontology_governance import CORE_META_CLASSES, _is_acl_visible, _NoAliasSafeLoader
from .source_records import graph_for
from .schema_ontology_inducer import RelationalSchemaOntologyInducer, TableArchetype

MAX_OKF_BUNDLE_BYTES = 10 * 1024 * 1024  # 10 MiB hard cap across uncompressed bundle files
MAX_OKF_BUNDLE_FILES = 1000

_OKF_CROSS_BUNDLE_URI_RE = re.compile(r"^okf://([A-Za-z0-9._-]+)/(.+)$", re.I)
_STRUCTURAL_OKF_DIRS: frozenset[str] = frozenset(
    {
        "concepts",
        "services",
        "ledgers",
        "playbooks",
        "protocols",
        "cohorts",
        "metrics",
        "limits",
        "desks",
        "tables",
        "policies",
        "entities",
        "topics",
        "runbooks",
        "models",
        "agreements",
        "controls",
        "systems",
        "actors",
        "events",
        "invoices",
        "customers",
        "counterparties",
        "facilities",
    }
)

_FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)(.*)\Z", re.S)
_FENCED_CODE_RE = re.compile(r"(?:```.*?```|~~~.*?~~~)", re.S)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.M)
_MD_LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_RESOURCE_TABLE_FQN_RE = re.compile(
    r"^(?:postgres(?:ql)?|snowflake|databricks|bigquery|duckdb|sqlite|table|warehouse)://"
    r"([A-Za-z_][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_-]*\.[A-Za-z_][A-Za-z0-9_-]*)/?$",
    re.I,
)
_OKF_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$"
)
_OKF_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_OKF_ACTOR_RE = re.compile(r"^([^\s/:]+/\S+|[A-Za-z][A-Za-z0-9+.-]*:\S+)$")
_OKF_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")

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
    domain_path: str = Field(
        default="",
        description="Optional enterprise domain or domain/subdomain path (e.g. 'finance', 'finance/treasury') applied as default domain scope.",
    )
    shared_across_tenants: bool = Field(
        default=False,
        description="When True (platform_admin only), publishes this OKF bundle into the cross-tenant '__shared__' KB scope.",
    )
    files: dict[str, str] | None = Field(
        default=None,
        description="Mapping of relative bundle POSIX paths (e.g. 'index.md', 'domains/finance/treasury/index.md') to UTF-8 Markdown.",
    )
    zip_base64: str | None = Field(
        default=None,
        description="Optional base64-encoded .zip archive containing an OKF Markdown bundle.",
    )
    builtin_bundle: str | None = Field(
        default=None,
        description="Optional built-in starter domain bundle name ('payments_sre', 'healthcare_clinical', 'financial_risk', 'enterprise_finance').",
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
    remove_missing: bool = Field(
        default=False,
        description=(
            "True when `files` is the whole bundle: files of an earlier version that are not in it are "
            "deleted with their facts. False only reports them, so a partial upload deletes nothing."
        ),
    )
    extract_prose_with_llm: bool = Field(
        default=False,
        description=(
            "When False (default), compiles structured OKF YAML frontmatter, relations, sources, "
            "resource URIs, and Markdown links deterministically with 0 LLM calls. Set True to "
            "additionally run live LLM open-domain extraction over Markdown prose bodies."
        ),
    )

    def model_post_init(self, __context: Any) -> None:
        if self.domain_path:
            self.domain_path = normalize_domain_path(self.domain_path)
        if self.shared_across_tenants:
            self.tenant_id = SHARED_TENANT_ID
        elif self.tenant_id == SHARED_TENANT_ID:
            self.shared_across_tenants = True


class OKFBundleIngestionReport(BaseModel):
    tenant_id: str
    kb_id: str
    bundle_id: str
    bundle_title: str
    okf_version: str = "0.3"
    staged_as_proposal: bool
    proposal_id: str | None = None
    domain_paths_discovered: list[str] = Field(default_factory=list)
    concept_files_parsed: int = 0
    ignored_non_okf_files: int = 0
    log_entries_parsed: int = 0
    files_not_in_bundle: list[str] = Field(
        default_factory=list, description="Files of an earlier version of this bundle that were not sent again."
    )
    documents_removed: int = 0
    domain_classes_induced: int = 0
    domain_relations_induced: int = 0
    subclass_relations_induced: int = 0
    entities_staged: int = 0
    relationships_resolved: int = 0
    cross_bundle_links_resolved: int = 0
    cross_plane_resource_bridges: int = 0
    unresolved_links: list[str] = Field(default_factory=list)
    documents_ingested: int = 0
    chunks_created: int = 0


class OKFBundleExportResponse(BaseModel):
    okf_version: str = "0.3"
    tenant_id: str
    tbox_version: str
    domain_prefix: str = ""
    kb_ids: list[str] = Field(default_factory=list)
    domain_paths: list[str] = Field(default_factory=list)
    file_count: int
    files: dict[str, str]


# ---------------------------------------------------------------------------
# Built-in Starter OKF v0.2 Domain Bundles
# ---------------------------------------------------------------------------


BUILTIN_OKF_BUNDLES: dict[str, dict[str, str]] = {
    "payments_sre": {
        "index.md": """---
okf_version: "0.3"
---

# Payments & Cloud SRE Knowledge Bundle

- [payment-router-01](services/payment-router-01.md) — Primary card authorization router.
- [aurora-ledger-primary](ledgers/aurora-ledger-primary.md) — Multi-AZ settlement ledger cluster.
- [playbook-ledger-failover](playbooks/playbook-ledger-failover.md) — Automated RTO < 5m failover runbook.
""",
        "tbox.yaml": """id: okf_payments_sre
title: Payments & Cloud SRE Domain Bundle
description: Core payment services, settlement ledgers, compliance policies, and incident playbooks.
types:
  PaymentService:
    upper_category: p:SystemOrAsset
    description: Tier-1 payment routing, authorization, or settlement microservice.
    synonyms: [PaymentMicroservice, PaymentWorkload]
    required_properties: [service_tier]
    status: stable
  SettlementLedger:
    upper_category: p:SystemOrAsset
    description: ACID database cluster storing double-entry payment ledger entries.
    synonyms: [LedgerDatabase]
    status: stable
  IncidentPlaybook:
    upper_category: p:PolicyOrStandard
    description: Operational SRE runbook governing failover and incident mitigation.
    status: stable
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
""",
        "log.md": """# Knowledge Bundle Change Log

## 2026-12-10
- Certified `payment-router-01`, `aurora-ledger-primary`, and `playbook-ledger-failover`.
""",
        "services/payment-router-01.md": """---
type: PaymentService
title: payment-router-01
description: Tier-1 card authorization and settlement router handling global checkout traffic.
status: stable
generated:
  by: team:payments-architecture
  at: "2026-12-10T00:00:00Z"
verified:
  - by: team:payments-sre-leads
    at: "2026-12-10T01:00:00Z"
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
status: stable
generated:
  by: team:dba-architecture
  at: "2026-12-10T00:00:00Z"
verified:
  - by: team:dba-platform-team
    at: "2026-12-10T01:00:00Z"
---

# aurora-ledger-primary

Multi-AZ cluster backing `payment-router-01` with synchronous replication and PCI-DSS-4.0 encryption.
""",
        "playbooks/playbook-ledger-failover.md": """---
type: IncidentPlaybook
title: playbook-ledger-failover
description: Runbook for promoting read-replica settlement ledger within a 5-minute RTO window.
status: stable
generated:
  by: team:sre-oncall
  at: "2026-12-10T00:00:00Z"
verified:
  - by: team:sre-architecture-board
    at: "2026-12-10T01:00:00Z"
---

# playbook-ledger-failover

1. Drain in-flight settlements on [payment-router-01](../services/payment-router-01.md).
2. Promote regional replica for [aurora-ledger-primary](../ledgers/aurora-ledger-primary.md).
""",
    },
    "healthcare_clinical": {
        "index.md": """---
okf_version: "0.3"
---

# Clinical Pathways & Care Quality

- [sepsis-early-intervention](protocols/sepsis-early-intervention.md)
- [icu-sepsis-admissions](cohorts/icu-sepsis-admissions.md)
- [30d-sepsis-mortality-rate](metrics/30d-sepsis-mortality-rate.md)
""",
        "tbox.yaml": """id: okf_healthcare_clinical
title: Clinical Pathways & Care Quality Bundle
description: Clinical care protocols, diagnostic cohorts, and quality outcome measures.
types:
  ClinicalProtocol:
    upper_category: p:PolicyOrStandard
    description: Evidence-based clinical treatment pathway or care guideline.
    synonyms: [CarePathway, TreatmentGuideline]
    status: stable
  PatientCohort:
    upper_category: p:ActorOrOrg
    description: Defined clinical population segment sharing diagnostic criteria.
    status: stable
  ClinicalQualityMetric:
    upper_category: p:MetricOrFinancial
    description: Standardized care outcome or readmission quality indicator.
    status: stable
relations:
  APPLIES_TO_COHORT:
    domain_classes: [ClinicalProtocol]
    range_classes: [PatientCohort]
    description: Clinical cohort eligible for a care protocol.
  TRACKED_BY_QUALITY_METRIC:
    domain_classes: [ClinicalProtocol]
    range_classes: [ClinicalQualityMetric]
    description: Outcome metric used to evaluate protocol effectiveness.
""",
        "log.md": """# Knowledge Bundle Change Log

## 2026-12-10
- Published initial clinical sepsis care pathway bundle.
""",
        "protocols/sepsis-early-intervention.md": """---
type: ClinicalProtocol
title: sepsis-early-intervention
description: Three-hour sepsis bundle requiring lactate screening, blood cultures, and broad-spectrum antibiotics.
status: stable
generated:
  by: team:clinical-pathways-authors
  at: "2026-12-10T00:00:00Z"
verified:
  - by: team:clinical-governance-committee
    at: "2026-12-10T01:00:00Z"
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
status: stable
generated:
  by: team:ehr-analytics
  at: "2026-12-10T00:00:00Z"
verified:
  - by: team:clinical-informatics
    at: "2026-12-10T01:00:00Z"
---

# icu-sepsis-admissions

Inpatient cohort identified from EHR vitals and lab panels under HIPAA de-identification rules.
""",
        "metrics/30d-sepsis-mortality-rate.md": """---
type: ClinicalQualityMetric
title: 30d-sepsis-mortality-rate
description: Risk-adjusted 30-day in-hospital mortality rate for Sepsis-3 cohort patients.
status: stable
generated:
  by: team:quality-outcomes-team
  at: "2026-12-10T00:00:00Z"
verified:
  - by: team:clinical-governance-committee
    at: "2026-12-10T01:00:00Z"
sources:
  - id: sepsis-cohort
    resource: ../cohorts/icu-sepsis-admissions.md
    title: ICU Sepsis Admissions Cohort
---

# 30d-sepsis-mortality-rate

Derived from [icu-sepsis-admissions](../cohorts/icu-sepsis-admissions.md) discharge outcomes.
""",
    },
    "financial_risk": {
        "index.md": """---
okf_version: "0.3"
---

# Institutional Credit & Liquidity Risk

- [sovereign-cva-limit](limits/sovereign-cva-limit.md)
- [net-counterparty-ead](metrics/net-counterparty-ead.md)
- [global-rates-desk](desks/global-rates-desk.md)
""",
        "tbox.yaml": """id: okf_financial_risk
title: Institutional Credit & Liquidity Risk Bundle
description: Risk limits, counterparty exposures, and regulatory capital metrics.
types:
  RiskPolicyLimit:
    upper_category: p:PolicyOrStandard
    description: Board-approved risk limit or regulatory threshold.
    status: stable
  ExposureMetric:
    upper_category: p:MetricOrFinancial
    description: Quantitative counterparty, VaR, or liquidity exposure calculation.
    status: stable
  TradingDesk:
    upper_category: p:ActorOrOrg
    description: Regulated institutional trading or treasury desk.
    status: stable
relations:
  CONSTRAINS_DESK:
    domain_classes: [RiskPolicyLimit]
    range_classes: [TradingDesk]
    description: Enforces risk limit thresholds on a trading desk.
  MONITORED_VIA_EXPOSURE:
    domain_classes: [RiskPolicyLimit]
    range_classes: [ExposureMetric]
    description: Quantitative exposure metric evaluated against the policy limit.
""",
        "log.md": """# Knowledge Bundle Change Log

## 2026-12-10
- Initialized Basel III counterparty credit risk OKF bundle.
""",
        "limits/sovereign-cva-limit.md": """---
type: RiskPolicyLimit
title: sovereign-cva-limit
description: Intraday Credit Valuation Adjustment cap for sovereign interest-rate swap counterparties.
status: stable
generated:
  by: team:risk-policy-office
  at: "2026-12-10T00:00:00Z"
verified:
  - by: team:market-risk-committee
    at: "2026-12-10T01:00:00Z"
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
status: stable
generated:
  by: team:quant-model-dev
  at: "2026-12-10T00:00:00Z"
verified:
  - by: team:quant-risk-analytics
    at: "2026-12-10T01:00:00Z"
---

# net-counterparty-ead

Computed across ISDA master netting sets under Basel III SA-CCR rules.
""",
        "desks/global-rates-desk.md": """---
type: TradingDesk
title: global-rates-desk
description: G10 sovereign bonds and interest-rate derivatives market-making desk.
status: stable
generated:
  by: team:rates-coo
  at: "2026-12-10T00:00:00Z"
verified:
  - by: team:treasury-compliance
    at: "2026-12-10T01:00:00Z"
---

# global-rates-desk

Operates under [sovereign-cva-limit](../limits/sovereign-cva-limit.md).
""",
    },
    "enterprise_finance": {
        "index.md": """---
okf_version: "0.3"
---

# Enterprise Finance Knowledge Bundle

- [Finance Core Domain](domains/finance/index.md)
- [Finance / Billing Subdomain](domains/finance/billing/index.md)
- [Finance / Treasury Subdomain](domains/finance/treasury/index.md)
""",
        "tbox.yaml": """id: okf_enterprise_finance
title: Enterprise Finance Multi-Subdomain Bundle
description: Hierarchical Finance domain ontology spanning Billing and Treasury subdomains.
types:
  Customer:
    upper_category: p:ActorOrOrg
    domain: finance
    description: Legal corporate or institutional customer entity transacting with the enterprise.
    required_properties: [legal_country]
    status: stable
  SettlementAccount:
    upper_category: p:SystemOrAsset
    domain: finance
    description: Regulated cash or clearing account receiving settled funds.
    status: stable
  CommercialInvoice:
    upper_category: p:DataOrArtifact
    domain: finance/billing
    description: Issued commercial receivable invoice governed by payment terms.
    status: stable
  SovereignCounterparty:
    extends: Customer
    domain: finance/treasury
    description: Central bank or sovereign wealth counterparty eligible for repo liquidity facilities.
    required_properties: [sovereign_rating]
    status: stable
  LiquidityFacility:
    upper_category: p:PolicyOrStandard
    domain: finance/treasury
    description: Committed intraday repo or central-bank collateralized liquidity line.
    status: stable
relations:
  SETTLES_TO_ACCOUNT:
    domain: finance
    domain_classes: [Customer]
    range_classes: [SettlementAccount]
    description: Default cash clearing account assigned to a customer or counterparty.
  BILLED_TO_CUSTOMER:
    domain: finance/billing
    domain_classes: [CommercialInvoice]
    range_classes: [Customer]
    description: Links a commercial invoice to the billed customer account.
    is_functional: true
  BACKED_BY_FACILITY:
    domain: finance/treasury
    domain_classes: [SovereignCounterparty]
    range_classes: [LiquidityFacility]
    description: Intraday liquidity facility backing sovereign settlement obligations.
""",
        "domains/finance/index.md": """# Finance Core Domain

Parent domain for [billing](billing/index.md) and [treasury](treasury/index.md).
- [euroclear-main-account](accounts/euroclear-main-account.md)
""",
        "domains/finance/accounts/euroclear-main-account.md": """---
type: SettlementAccount
domain: finance
title: euroclear-main-account
description: Primary EUR institutional clearing account at Euroclear Brussels.
status: stable
generated:
  by: team:treasury-ops
  at: "2026-12-11T00:00:00Z"
verified:
  - by: team:corporate-finance-ops
    at: "2026-12-11T01:00:00Z"
---

# euroclear-main-account

Primary EUR settlement account shared across enterprise billing and sovereign treasury operations.
""",
        "domains/finance/billing/index.md": """# Commercial Billing Subdomain

- [acme-emea-corp](customers/acme-emea-corp.md)
- [inv-2026-8840](invoices/inv-2026-8840.md)
""",
        "domains/finance/billing/customers/acme-emea-corp.md": """---
type: Customer
domain: finance/billing
title: acme-emea-corp
description: Commercial EMEA enterprise SaaS customer billed quarterly in EUR.
legal_country: "DE"
status: stable
generated:
  by: team:ar-specialist
  at: "2026-12-11T00:00:00Z"
verified:
  - by: team:billing-operations
    at: "2026-12-11T01:00:00Z"
relations:
  - type: settles_to_account
    target: ../../accounts/euroclear-main-account.md
---

# acme-emea-corp

Settles EUR commercial receivables into [euroclear-main-account](../../accounts/euroclear-main-account.md).
""",
        "domains/finance/billing/invoices/inv-2026-8840.md": """---
type: CommercialInvoice
domain: finance/billing
title: inv-2026-8840
description: Q4 enterprise platform subscription invoice for acme-emea-corp.
status: stable
generated:
  by: team:ar-specialist
  at: "2026-12-11T00:00:00Z"
verified:
  - by: team:billing-operations
    at: "2026-12-11T01:00:00Z"
relations:
  - type: billed_to_customer
    target: ../customers/acme-emea-corp.md
---

# inv-2026-8840

Issued to [acme-emea-corp](../customers/acme-emea-corp.md) on Net-30 terms.
""",
        "domains/finance/treasury/index.md": """# Institutional Treasury & Liquidity Subdomain

- [nordic-sovereign-fund](counterparties/nordic-sovereign-fund.md)
- [ecb-intraday-repo-line](facilities/ecb-intraday-repo-line.md)
""",
        "domains/finance/treasury/counterparties/nordic-sovereign-fund.md": """---
type: SovereignCounterparty
domain: finance/treasury
title: nordic-sovereign-fund
description: AAA-rated sovereign wealth counterparty settling repo trades in EUR.
legal_country: "NO"
sovereign_rating: AAA
status: stable
generated:
  by: team:repo-desk
  at: "2026-12-11T00:00:00Z"
verified:
  - by: team:treasury-risk-committee
    at: "2026-12-11T01:00:00Z"
relations:
  - type: settles_to_account
    target: ../../accounts/euroclear-main-account.md
  - type: backed_by_facility
    target: ../facilities/ecb-intraday-repo-line.md
---

# nordic-sovereign-fund

Clears through [euroclear-main-account](../../accounts/euroclear-main-account.md) under
[ecb-intraday-repo-line](../facilities/ecb-intraday-repo-line.md).
""",
        "domains/finance/treasury/facilities/ecb-intraday-repo-line.md": """---
type: LiquidityFacility
domain: finance/treasury
title: ecb-intraday-repo-line
description: EUR 500M collateralized intraday repo liquidity line with Eurosystem counterparties.
status: stable
generated:
  by: team:liquidity-management
  at: "2026-12-11T00:00:00Z"
verified:
  - by: team:group-treasurer
    at: "2026-12-11T01:00:00Z"
---

# ecb-intraday-repo-line

Provides intraday collateralized liquidity for [nordic-sovereign-fund](../counterparties/nordic-sovereign-fund.md).
""",
        "log.md": """# Knowledge Bundle Change Log

## 2026-12-11
- Added hierarchical `finance`, `finance/billing`, and `finance/treasury` OKF domain bundle.
""",
    },
    "fibo_iso20022_payments": {
        "index.md": """---
okf_version: "0.3"
---

# FIBO & ISO 20022 Enterprise Payments Standard Seed Bundle

- [sepa-instant-credit-transfer](messages/sepa-instant-credit-transfer.md)
- [clearing-settlement-mechanism](clearing/clearing-settlement-mechanism.md)
- [beneficiary-financial-institution](institutions/beneficiary-financial-institution.md)
""",
        "tbox.yaml": """id: okf_fibo_iso20022_payments
domain: finance/payments
title: FIBO & ISO 20022 Enterprise Payments Ontology Seed
description: Standard ISO 20022 & FIBO financial entities, payment instructions, clearing systems, and accounts.
types:
  FinancialInstitution:
    upper_category: p:ActorOrOrg
    domain: finance/payments
    description: Regulated credit institution, BIC/LEI participant, or clearing member (FIBO FinancialInstitution / ISO 20022 Agent).
    synonyms: [DepositoryInstitution, ClearingAgent, CreditorAgent, DebtorAgent]
    required_properties: [bic_or_lei]
    status: stable
  PaymentInstruction:
    upper_category: p:ProcessOrEvent
    domain: finance/payments
    description: ISO 20022 payment initiation or interbank credit transfer message (pacs.008 / pain.001).
    synonyms: [CreditTransferInstruction, Iso20022Message, WireTransfer]
    status: stable
  ClearingSystem:
    upper_category: p:SystemOrAsset
    domain: finance/payments
    description: Real-time gross settlement (RTGS) or ACH clearing and settlement mechanism (ISO 20022 ClearingSystemIdentification).
    synonyms: [SettlementNetwork, RtgsSystem, ClearingHouse]
    status: stable
  CashAccount:
    upper_category: p:SystemOrAsset
    domain: finance/payments
    description: IBAN/BBAN deposit, settlement, or nostro/vostro cash account (FIBO DepositAccount / ISO 20022 CashAccount).
    synonyms: [DepositAccount, NostroAccount, IbanAccount]
    status: stable
  PartyRole:
    upper_category: p:ActorOrOrg
    domain: finance/payments
    description: Legal debtor, ultimate debtor, creditor, or counterparty role in a financial contract (FIBO PartyInRole).
    synonyms: [Debtor, Creditor, CounterpartyRole]
    status: stable
relations:
  CLEARED_THROUGH:
    domain: finance/payments
    domain_classes: [PaymentInstruction]
    range_classes: [ClearingSystem]
    description: Routes an ISO 20022 payment instruction through a clearing and settlement mechanism.
    is_functional: true
  SETTLED_BY_AGENT:
    domain: finance/payments
    domain_classes: [PaymentInstruction]
    range_classes: [FinancialInstitution]
    description: Links a payment instruction to the instructing or instructed financial institution.
  CREDITS_ACCOUNT:
    domain: finance/payments
    domain_classes: [PaymentInstruction]
    range_classes: [CashAccount]
    description: Target beneficiary cash account credited upon settlement.
""",
        "log.md": """# Knowledge Bundle Change Log

## 2026-12-23
- Published standard FIBO + ISO 20022 payments ontology seed bundle (OKF v0.3).
""",
        "messages/sepa-instant-credit-transfer.md": """---
type: PaymentInstruction
domain: finance/payments
title: sepa-instant-credit-transfer
description: ISO 20022 pacs.008 SCT Inst EUR real-time credit transfer settled within 10 seconds.
status: stable
generated:
  by: team:iso20022-standards-council
  at: "2026-12-23T00:00:00Z"
verified:
  - by: team:payments-architecture-board
    at: "2026-12-23T01:00:00Z"
relations:
  - type: cleared_through
    target: ../clearing/clearing-settlement-mechanism.md
  - type: settled_by_agent
    target: ../institutions/beneficiary-financial-institution.md
---

# sepa-instant-credit-transfer

ISO 20022 `pacs.008.001.08` credit transfer cleared via
[clearing-settlement-mechanism](../clearing/clearing-settlement-mechanism.md) to
[beneficiary-financial-institution](../institutions/beneficiary-financial-institution.md).
""",
        "clearing/clearing-settlement-mechanism.md": """---
type: ClearingSystem
domain: finance/payments
title: clearing-settlement-mechanism
description: Eurosystem TIPS / EBA RT1 instant clearing and settlement mechanism.
status: stable
generated:
  by: team:iso20022-standards-council
  at: "2026-12-23T00:00:00Z"
verified:
  - by: team:payments-architecture-board
    at: "2026-12-23T01:00:00Z"
---

# clearing-settlement-mechanism

Provides 24/7/365 central-bank money finality for [sepa-instant-credit-transfer](../messages/sepa-instant-credit-transfer.md).
""",
        "institutions/beneficiary-financial-institution.md": """---
type: FinancialInstitution
domain: finance/payments
title: beneficiary-financial-institution
description: Regulated Eurozone creditor agent participating in SEPA Instant clearing.
bic_or_lei: DEUTDEFFXXX
status: stable
generated:
  by: team:iso20022-standards-council
  at: "2026-12-23T00:00:00Z"
verified:
  - by: team:payments-architecture-board
    at: "2026-12-23T01:00:00Z"
---

# beneficiary-financial-institution

Receives settled funds via [clearing-settlement-mechanism](../clearing/clearing-settlement-mechanism.md).
""",
    },
}


def list_builtin_okf_bundles() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for b_id, files in sorted(BUILTIN_OKF_BUNDLES.items()):
        fm, body = _split_frontmatter(files.get("index.md", ""), "index.md")
        tbox_meta: dict[str, Any] = {}
        if "tbox.yaml" in files:
            loaded_tb = yaml.load(files["tbox.yaml"], Loader=_NoAliasSafeLoader)  # noqa: S506
            if isinstance(loaded_tb, dict):
                tbox_meta = loaded_tb
        heading_match = _MD_HEADING_RE.search(body or "")
        fallback_title = heading_match.group(2).strip() if heading_match else b_id
        out.append(
            {
                "bundle_id": b_id,
                "okf_version": str((fm or {}).get("okf_version", "0.3")),
                "title": str(tbox_meta.get("title") or (fm or {}).get("title") or fallback_title),
                "description": str(tbox_meta.get("description") or (fm or {}).get("description") or ""),
                "file_count": sum(1 for k in files if k.lower().endswith(".md")),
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
            if not (
                norm.lower().endswith(".md")
                or posixpath.basename(norm).lower() == "tbox.yaml"
            ):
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
    normed = {
        _normalize_bundle_path(k): v
        for k, v in files.items()
        if k.lower().endswith(".md") or posixpath.basename(k).lower() == "tbox.yaml"
    }
    if not normed or "index.md" in normed:
        return normed
    top_prefixes = {p.split("/", 1)[0] for p in normed if "/" in p}
    if len(top_prefixes) == 1 and all("/" in p for p in normed):
        prefix = next(iter(top_prefixes)) + "/"
        if f"{prefix}index.md" in normed or f"{prefix}log.md" in normed:
            return {p[len(prefix) :]: v for p, v in normed.items()}
    return normed


class _OkfLoader(_NoAliasSafeLoader):
    """Dates stay the text that the author wrote: they are stored as JSON and exported again."""


_OkfLoader.yaml_implicit_resolvers = {
    ch: [r for r in rules if r[0] != "tag:yaml.org,2002:timestamp"]
    for ch, rules in _NoAliasSafeLoader.yaml_implicit_resolvers.items()
}


def _split_frontmatter(md_text: str, file_path: str) -> tuple[dict[str, Any] | None, str]:
    m = _FRONTMATTER_RE.match(md_text)
    if not m:
        return None, md_text
    yaml_block, body = m.group(1), m.group(2)
    try:
        loaded = yaml.load(yaml_block, Loader=_OkfLoader)  # noqa: S506 - SafeLoader subclass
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
    return base in {"index.md", "log.md", "tbox.yaml"}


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


def _resolve_cross_bundle_okf_target(
    raw_target: str,
    current_bundle_id: str,
    concepts_by_key: dict[str, dict[str, Any]],
    name_to_key: dict[str, str],
    existing_by_bundle_path: dict[tuple[str, str], KGEntityNode],
    existing_by_name: dict[str, KGEntityNode],
    draft: EnterpriseCompiledTBox,
    kb_id: str,
    explicit_target_type: str = "",
    explicit_target_title: str = "",
) -> dict[str, Any] | None:
    m = _OKF_CROSS_BUNDLE_URI_RE.match(raw_target.strip())
    if not m:
        return None
    tgt_bundle = m.group(1).strip()
    tgt_rel_raw = m.group(2).split("#", 1)[0].split("?", 1)[0].strip()
    if not tgt_rel_raw:
        return None
    norm_rel = _normalize_bundle_path(tgt_rel_raw)
    tgt_key = _concept_key_from_path(norm_rel)
    tgt_stem = posixpath.basename(tgt_key)

    if tgt_bundle.lower() == current_bundle_id.lower():
        if tgt_key in concepts_by_key:
            return concepts_by_key[tgt_key]
        by_n = name_to_key.get(tgt_stem.lower())
        if by_n and by_n in concepts_by_key:
            return concepts_by_key[by_n]

    ex_ent = (
        existing_by_bundle_path.get((tgt_bundle.lower(), tgt_key.lower()))
        or existing_by_bundle_path.get((tgt_bundle.lower(), tgt_stem.lower()))
        or existing_by_name.get(explicit_target_title.strip().lower() if explicit_target_title.strip() else "")
        or existing_by_name.get(tgt_stem.lower())
    )
    if ex_ent is not None:
        return {
            "entity_name": ex_ent.canonical_name,
            "class_name": ex_ent.ontology_class,
            "acl_groups": list(ex_ent.acl_groups),
            "concept_key": f"okf://{tgt_bundle}/{tgt_key}",
            "is_cross_bundle": True,
        }

    if explicit_target_type.strip():
        cls_name = draft.resolve_class(_normalize_okf_type_name(explicit_target_type))
        if cls_name not in draft.classes and cls_name not in CORE_META_CLASSES:
            draft.classes[cls_name] = OntologyClassDef(
                class_name=cls_name,
                upper_category=_resolve_upper_category(None, cls_name),
                description=f"Referenced via cross-bundle OKF link '{raw_target.strip()}'.",
                source_kb_ids=[kb_id],
            )
        return {
            "entity_name": explicit_target_title.strip() or tgt_stem,
            "class_name": cls_name,
            "acl_groups": None,
            "concept_key": f"okf://{tgt_bundle}/{tgt_key}",
            "is_cross_bundle": True,
        }
    return None


def _infer_concept_domain_path(
    rel_path: str,
    fm: dict[str, Any],
    cls_name: str,
    dir_to_domain: dict[str, str],
    root_domain: str,
    draft: EnterpriseCompiledTBox,
) -> str:
    explicit_dom = fm.get("domain") or fm.get("domain_path")
    if isinstance(explicit_dom, str) and explicit_dom.strip():
        return normalize_domain_path(explicit_dom)

    cls_slug = re.sub(r"[^a-z0-9._-]+", "-", cls_name.strip().lower()).strip("-")
    cls_norm = re.sub(r"[^a-z0-9]+", "", cls_name.strip().lower())

    def _is_structural_seg(seg: str) -> bool:
        s_low = seg.strip().lower()
        s_flat = re.sub(r"[^a-z0-9]+", "", s_low)
        return (
            s_low in _STRUCTURAL_OKF_DIRS
            or s_low == cls_slug
            or s_flat == cls_norm
            or s_flat == f"{cls_norm}s"
        )

    parent_dir = posixpath.dirname(rel_path)
    probe = parent_dir
    while probe:
        if probe in dir_to_domain:
            base_dom = dir_to_domain[probe]
            rem = parent_dir[len(probe) :].lstrip("/")
            extra_segs = [s for s in rem.split("/") if s and not _is_structural_seg(s)]
            joined = "/".join([p for p in [base_dom, *extra_segs] if p])
            return normalize_domain_path(joined)
        probe = posixpath.dirname(probe)

    if rel_path.startswith("domains/"):
        rem_dir = posixpath.dirname(rel_path[len("domains/") :])
        dom_segs: list[str] = []
        for seg in rem_dir.split("/"):
            if not seg or _is_structural_seg(seg):
                break
            dom_segs.append(seg)
        if dom_segs:
            return normalize_domain_path("/".join(dom_segs))

    if root_domain:
        return root_domain
    if cls_name in draft.classes and draft.classes[cls_name].domain_path:
        return draft.classes[cls_name].domain_path
    return ""


def compile_okf_bundle(
    files: dict[str, str],
    base_tbox: EnterpriseCompiledTBox,
    tenant_id: str,
    kb_id: str,
    bundle_id_override: str = "",
    domain_path_override: str = "",
    default_acl_groups: Sequence[str] = ("public",),
    quarantine_unverified_generated: bool = True,
    existing_entities: dict[str, KGEntityNode] | None = None,
    extract_prose_with_llm: bool = False,
) -> tuple[
    EnterpriseCompiledTBox,
    list[RawDocumentInput],
    dict[str, Any],
]:
    """
    Compiles a validated map of `{rel_posix_path: markdown}` into:
      1. `draft_tbox`: cloned `EnterpriseCompiledTBox` enriched with root & nested domain/subdomain
         `index.md` `types` (including `extends:` class specialization), `relations`, and emergent concepts.
      2. `docs`: `RawDocumentInput` records stamped with hierarchical `domain_tag` / `domain_path`,
         full Markdown prose, and deterministic `structured_entities` + `structured_triples`.
      3. `stats`: counts & metadata for `OKFBundleIngestionReport`.
    """
    base_acls = [str(g).strip() for g in (default_acl_groups or ["public"]) if str(g).strip()] or ["public"]
    norm_domain_override = normalize_domain_path(domain_path_override)
    draft = base_tbox.model_copy(deep=True)
    cat_classes, cat_relations = DataPlatformCatalogIngestor.get_catalog_tbox_definitions()
    for cname, cdef in cat_classes.items():
        draft.classes.setdefault(cname, cdef.model_copy(deep=True))
    for rname, rdef in cat_relations.items():
        draft.relations.setdefault(rname, rdef.model_copy(deep=True))

    existing_by_bundle_path: dict[tuple[str, str], KGEntityNode] = {}
    existing_by_name: dict[str, KGEntityNode] = {}
    for ex_ent in (existing_entities or {}).values():
        if ex_ent.governance_bucket == OntologyStatus.DEPRECATED:
            continue
        existing_by_name.setdefault(ex_ent.canonical_name.lower(), ex_ent)
        b_id_prop = str(ex_ent.properties.get("okf_bundle_id") or "").strip().lower()
        p_prop = str(ex_ent.properties.get("okf_path") or "").strip().lower()
        if b_id_prop and p_prop:
            p_key = _concept_key_from_path(p_prop)
            existing_by_bundle_path[(b_id_prop, p_key)] = ex_ent
            existing_by_bundle_path.setdefault((b_id_prop, posixpath.basename(p_key)), ex_ent)

    # 1. Inspect root `index.md`, optional `tbox.yaml` sidecar, nested `<domain>/<subdomain>/index.md` maps, and `log.md`
    index_paths = sorted(
        [p for p in files if posixpath.basename(p).lower() == "index.md"],
        key=lambda p: (0 if p == "index.md" else 1, p.count("/"), p),
    )
    root_index_fm: dict[str, Any] = {}
    if "index.md" in files:
        parsed_idx, _ = _split_frontmatter(files["index.md"], "index.md")
        root_index_fm = parsed_idx or {}

    tbox_sidecar: dict[str, Any] = {}
    if "tbox.yaml" in files:
        try:
            loaded_tb = yaml.load(files["tbox.yaml"], Loader=_NoAliasSafeLoader)  # noqa: S506
        except (yaml.YAMLError, RecursionError, ValueError) as exc:
            raise ValueError(f"Invalid YAML in 'tbox.yaml': {str(exc)[:200]}") from exc
        if loaded_tb is not None and not isinstance(loaded_tb, dict):
            raise ValueError("'tbox.yaml' must be a YAML mapping/object.")
        tbox_sidecar = loaded_tb or {}

    okf_version = str(
        root_index_fm.get("okf_version")
        or root_index_fm.get("version")
        or tbox_sidecar.get("okf_version")
        or "0.3"
    ).strip()
    bundle_id = (
        bundle_id_override.strip()
        or str(
            tbox_sidecar.get("id")
            or tbox_sidecar.get("bundle_id")
            or root_index_fm.get("id")
            or root_index_fm.get("bundle_id")
            or ""
        ).strip()
        or f"okf_{kb_id}"
    )
    bundle_title = str(
        tbox_sidecar.get("title") or root_index_fm.get("title") or bundle_id
    ).strip()
    root_domain = normalize_domain_path(
        str(
            tbox_sidecar.get("domain")
            or tbox_sidecar.get("domain_path")
            or root_index_fm.get("domain")
            or root_index_fm.get("domain_path")
            or norm_domain_override
        )
    )

    log_entries = 0
    for lpath in [p for p in files if posixpath.basename(p).lower() == "log.md"]:
        log_entries += len(re.findall(r"^##\s+\S+", files[lpath], flags=re.M))

    induced_classes: set[str] = set()
    induced_relations: set[str] = set()
    discovered_domains: set[str] = {root_domain} if root_domain else set()
    dir_to_domain: dict[str, str] = {}
    parsed_indexes: list[tuple[str, str, dict[str, Any]]] = []
    if tbox_sidecar:
        parsed_indexes.append(("tbox.yaml", root_domain, tbox_sidecar))
    pending_extends: list[tuple[str, str, bool]] = []
    subclass_relations_induced = 0

    for idx_path in index_paths:
        fm_i, _ = _split_frontmatter(files[idx_path], idx_path)
        idx_fm = fm_i or {}
        idx_dir = posixpath.dirname(idx_path)
        raw_idx_dom = idx_fm.get("domain") or idx_fm.get("domain_path")
        if isinstance(raw_idx_dom, str) and raw_idx_dom.strip():
            idx_dom = normalize_domain_path(raw_idx_dom)
        elif idx_dir:
            rel_dom_dir = idx_dir[len("domains/") :] if idx_dir.startswith("domains/") else idx_dir
            idx_dom = normalize_domain_path(rel_dom_dir)
        else:
            idx_dom = root_domain
        if idx_dir and idx_dom:
            dir_to_domain[idx_dir] = idx_dom
        if idx_dom:
            discovered_domains.add(idx_dom)
        parsed_indexes.append((idx_path, idx_dom, idx_fm))

    for _decl_path, idx_dom, idx_fm in parsed_indexes:
        raw_types_decl = idx_fm.get("types")
        if isinstance(raw_types_decl, dict):
            for raw_tname, tspec in raw_types_decl.items():
                cls_name = _normalize_okf_type_name(str(raw_tname))
                if cls_name in CORE_META_CLASSES:
                    raise ValueError(f"OKF bundle `types` cannot redefine core catalog class '{cls_name}'.")
                spec = tspec if isinstance(tspec, dict) else {}
                syns = [
                    str(s).strip()
                    for s in (spec.get("synonyms") or [])
                    if isinstance(spec.get("synonyms"), list) and str(s).strip()
                ]
                req_props = [
                    str(p).strip()
                    for p in (spec.get("required_properties") or [])
                    if isinstance(spec.get("required_properties"), list) and str(p).strip()
                ]
                raw_extends = str(
                    spec.get("extends") or spec.get("parent_class") or spec.get("subclass_of") or ""
                ).strip()
                parent_cls: str | None = None
                explicit_cat = spec.get("upper_category")
                if raw_extends:
                    parent_cls = draft.resolve_class(_normalize_okf_type_name(raw_extends))
                    pending_extends.append((cls_name, parent_cls, explicit_cat is not None))
                cls_dom = normalize_domain_path(str(spec.get("domain") or idx_dom or ""))
                if cls_dom:
                    discovered_domains.add(cls_dom)
                raw_stat = str(spec.get("status", "stable")).strip().lower()
                c_status = (
                    OntologyStatus.DEPRECATED
                    if raw_stat == "deprecated"
                    else (
                        OntologyStatus.QUARANTINED_CANDIDATE
                        if raw_stat in {"draft", "candidate", "review", "experimental"}
                        else OntologyStatus.APPROVED
                    )
                )
                upper_cat = (
                    draft.classes[parent_cls].upper_category
                    if (explicit_cat is None and parent_cls and parent_cls in draft.classes)
                    else _resolve_upper_category(explicit_cat, cls_name)
                )
                cdef = OntologyClassDef(
                    class_name=cls_name,
                    upper_category=upper_cat,
                    domain_path=cls_dom,
                    parent_class=parent_cls,
                    description=str(
                        spec.get("description")
                        or f"OKF domain class '{cls_name}' from bundle '{bundle_title}'."
                    ),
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

    # Second pass on `extends:` specializations so parent required_properties & upper_category propagate regardless of file order
    for child_cls, raw_parent, had_explicit_cat in pending_extends:
        parent_cls = draft.resolve_class(raw_parent)
        child_def = draft.classes[child_cls]
        child_def.parent_class = parent_cls
        if parent_cls not in draft.classes and parent_cls not in CORE_META_CLASSES:
            draft.classes[parent_cls] = OntologyClassDef(
                class_name=parent_cls,
                upper_category=child_def.upper_category,
                description=f"Parent class of '{child_cls}' referenced via OKF `extends`.",
                source_kb_ids=[kb_id],
            )
            induced_classes.add(parent_cls)
        parent_def = draft.classes.get(parent_cls)
        if parent_def is not None:
            if not had_explicit_cat:
                child_def.upper_category = parent_def.upper_category
            for p_req in parent_def.required_properties:
                if p_req not in child_def.required_properties:
                    child_def.required_properties.append(p_req)
        if "SUBCLASS_OF" not in draft.relations:
            draft.relations["SUBCLASS_OF"] = OntologyRelationDef(
                predicate="SUBCLASS_OF",
                domain_classes=[child_cls],
                range_classes=[parent_cls],
                description="Subdomain ontology class specialization (`rdfs:subClassOf` / OKF `extends`).",
                is_transitive=True,
                source_kb_ids=[kb_id],
                confidence=1.0,
                status=OntologyStatus.APPROVED,
            )
            draft.relation_alias_to_canonical["SUBCLASS_OF"] = "SUBCLASS_OF"
            induced_relations.add("SUBCLASS_OF")
        else:
            sub_rel = draft.relations["SUBCLASS_OF"]
            if child_cls not in sub_rel.domain_classes:
                sub_rel.domain_classes.append(child_cls)
            if parent_cls not in sub_rel.range_classes:
                sub_rel.range_classes.append(parent_cls)
        subclass_relations_induced += 1

    # 1b. Files that define a class or a relation are schema, not things in the graph
    from .ontology_files import compile_ontology_files, ontology_file_type

    onto = compile_ontology_files(files, draft, kb_id, bundle_id)
    for name, cdef in onto.classes.items():
        cdef.domain_path = cdef.domain_path or normalize_domain_path(root_domain)
        discovered_domains.add(cdef.domain_path)
        induced_classes.add(name)
        subclass_relations_induced += bool(cdef.parent_class)
    induced_relations.update(onto.relations)

    # 2. First pass over non-reserved `.md` files: validate frontmatter `type`, resolve `domain_path`, & index concept paths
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
        if ontology_file_type(fm) is not None:
            continue

        cls_name = _normalize_okf_type_name(raw_type)
        raw_type_norm = raw_type.strip().lower().replace(" ", "").replace("_", "").replace("-", "")
        if cls_name not in draft.classes and raw_type_norm in draft.class_alias_to_canonical:
            cls_name = draft.class_alias_to_canonical[raw_type_norm]

        concept_domain = _infer_concept_domain_path(
            rel_path=rel_path,
            fm=fm,
            cls_name=cls_name,
            dir_to_domain=dir_to_domain,
            root_domain=root_domain,
            draft=draft,
        )
        if concept_domain:
            discovered_domains.add(concept_domain)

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

        raw_status = str(fm.get("status", "stable")).strip().lower()
        gen_block = fm.get("generated")
        gen_by = str(gen_block.get("by") or "").strip() if isinstance(gen_block, dict) else ""
        gen_at = str(gen_block.get("at") or "").strip() if isinstance(gen_block, dict) else ""
        raw_ver = fm.get("verified")
        ver_entries = (
            raw_ver
            if isinstance(raw_ver, list)
            else ([raw_ver] if isinstance(raw_ver, dict) else [])
        )
        has_verified = False
        gen_ts_i = _parse_okf_utc_timestamp(gen_at) if gen_at else None
        for ve in ver_entries:
            if not isinstance(ve, dict):
                continue
            v_by = str(ve.get("by") or "").strip()
            v_at = str(ve.get("at") or "").strip()
            if not v_by:
                continue
            if gen_by and (not v_at or _parse_okf_utc_timestamp(v_at) is None):
                continue
            # OKF v0.3 rule: self-verification by the same generator or stale verification (< generated.at) does not count
            if gen_by and v_by == gen_by:
                continue
            if gen_ts_i is not None and v_at:
                v_ts_i = _parse_okf_utc_timestamp(v_at)
                if v_ts_i is None or v_ts_i < gen_ts_i:
                    continue
            has_verified = True
            break
        has_generated = bool(gen_block)
        if raw_status == "deprecated":
            ent_status = OntologyStatus.DEPRECATED
            conf = 0.90
        elif raw_status in {"draft", "candidate", "review", "experimental"} or (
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
                domain_path=concept_domain,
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
            if (
                draft.classes[cls_name].status == OntologyStatus.QUARANTINED_CANDIDATE
                and ent_status == OntologyStatus.APPROVED
            ):
                draft.classes[cls_name].status = OntologyStatus.APPROVED
            if concept_domain and not draft.classes[cls_name].domain_path:
                draft.classes[cls_name].domain_path = concept_domain

        ckey = _concept_key_from_path(rel_path)
        stem = posixpath.basename(ckey)
        entity_name = str(fm.get("title") or fm.get("name") or fm.get("id") or stem).strip()
        desc = str(fm.get("description") or "").strip()

        concepts_by_key[ckey] = {
            "rel_path": rel_path,
            "concept_key": ckey,
            "entity_name": entity_name,
            "class_name": cls_name,
            "domain_path": concept_domain,
            "description": desc,
            "frontmatter": fm,
            "body": body,
            "acl_groups": file_acls,
            "confidence": conf,
            "status": ent_status,
        }
        name_to_key.setdefault(entity_name.lower(), ckey)
        name_to_key.setdefault(stem.lower(), ckey)

    # Register explicit `relations:` from root & nested `index.md` files AFTER all concept classes exist
    for _idx_path, idx_dom, idx_fm in parsed_indexes:
        raw_rels_decl = idx_fm.get("relations")
        if not isinstance(raw_rels_decl, dict):
            continue
        for raw_pname, rspec in raw_rels_decl.items():
            pred = _normalize_predicate_name(str(raw_pname))
            spec = rspec if isinstance(rspec, dict) else {}
            doms = [
                draft.resolve_class(_normalize_okf_type_name(str(c)))
                for c in (spec.get("domain_classes") or [])
                if isinstance(spec.get("domain_classes"), list) and str(c).strip()
            ]
            rngs = [
                draft.resolve_class(_normalize_okf_type_name(str(c)))
                for c in (spec.get("range_classes") or [])
                if isinstance(spec.get("range_classes"), list) and str(c).strip()
            ]
            for ref_c in [*doms, *rngs]:
                if ref_c not in draft.classes:
                    draft.classes[ref_c] = OntologyClassDef(
                        class_name=ref_c,
                        upper_category=_resolve_upper_category(None, ref_c),
                        domain_path=idx_dom,
                        description=f"Referenced by OKF relation '{pred}' in bundle '{bundle_title}'.",
                        source_kb_ids=[kb_id],
                    )
                    induced_classes.add(ref_c)
            syns = [
                str(s).strip()
                for s in (spec.get("synonyms") or [])
                if isinstance(spec.get("synonyms"), list) and str(s).strip()
            ]
            rel_dom = normalize_domain_path(str(spec.get("domain") or idx_dom or ""))
            draft.relations[pred] = OntologyRelationDef(
                predicate=pred,
                domain_path=rel_dom,
                domain_classes=doms,
                range_classes=rngs,
                description=str(
                    spec.get("description") or f"OKF relation '{pred}' from bundle '{bundle_title}'."
                ),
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

    def _ensure_relation(
        pred: str, subj_cls: str, obj_cls: str, conf: float, desc: str, dom_path: str = ""
    ) -> None:
        if pred not in draft.relations:
            draft.relations[pred] = OntologyRelationDef(
                predicate=pred,
                domain_path=dom_path,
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
            if rdef.defined_in:
                return  # its own file says where it may start and end
            if subj_cls not in rdef.domain_classes and rdef.domain_classes:
                rdef.domain_classes.append(subj_cls)
            if obj_cls not in rdef.range_classes and rdef.range_classes:
                rdef.range_classes.append(obj_cls)

    # 3. Second pass: resolve `relations:`, `sources:`, `resource:` bridges, cross-bundle `okf://`, and prose Markdown links
    docs: list[RawDocumentInput] = []
    relationships_resolved = 0
    cross_bundle_links = 0
    cross_plane_bridges = 0
    unresolved_links: list[str] = []

    reserved_fm_keys = {
        "type",
        "title",
        "name",
        "id",
        "domain",
        "domain_path",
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
        c_dom = cinfo["domain_path"]
        conf = float(cinfo["confidence"])

        attrs: dict[str, Any] = {"okf_path": ckey, "okf_bundle_id": bundle_id}
        if c_dom:
            attrs["domain_path"] = c_dom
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
                if r_tgt.lower().startswith("okf://"):
                    resolved = _resolve_cross_bundle_okf_target(
                        raw_target=r_tgt,
                        current_bundle_id=bundle_id,
                        concepts_by_key=concepts_by_key,
                        name_to_key=name_to_key,
                        existing_by_bundle_path=existing_by_bundle_path,
                        existing_by_name=existing_by_name,
                        draft=draft,
                        kb_id=kb_id,
                        explicit_target_type=str(item.get("target_type") or item.get("object_class") or ""),
                        explicit_target_title=str(item.get("target_title") or item.get("object") or ""),
                    )
                else:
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
                    dom_path=c_dom,
                )
                quals = dict(item.get("qualifiers")) if isinstance(item.get("qualifiers"), dict) else {}
                quals.setdefault(
                    "provenance",
                    "okf_cross_bundle_relation" if resolved.get("is_cross_bundle") else "okf_frontmatter_relation",
                )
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
                if resolved.get("is_cross_bundle"):
                    cross_bundle_links += 1

        # 3b. OKF v0.2 / v0.3 `sources:` lineage list (strings or `{id, resource, title}` mappings)
        raw_sources = fm.get("sources")
        if isinstance(raw_sources, list):
            for src_entry in raw_sources:
                if isinstance(src_entry, dict):
                    src_ref = str(
                        src_entry.get("resource")
                        or src_entry.get("path")
                        or src_entry.get("target")
                        or ""
                    ).strip()
                elif isinstance(src_entry, str):
                    src_ref = src_entry.strip()
                else:
                    continue
                if not src_ref:
                    continue
                if src_ref.lower().startswith("okf://"):
                    resolved_src = _resolve_cross_bundle_okf_target(
                        raw_target=src_ref,
                        current_bundle_id=bundle_id,
                        concepts_by_key=concepts_by_key,
                        name_to_key=name_to_key,
                        existing_by_bundle_path=existing_by_bundle_path,
                        existing_by_name=existing_by_name,
                        draft=draft,
                        kb_id=kb_id,
                    )
                else:
                    resolved_src = _resolve_relative_okf_target(rel_path, src_ref, concepts_by_key, name_to_key)
                if resolved_src is not None:
                    _ensure_relation(
                        "DERIVED_FROM",
                        subj_cls,
                        resolved_src["class_name"],
                        conf,
                        "OKF v0.3 `sources` lineage dependency.",
                        dom_path=c_dom,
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
                    if resolved_src.get("is_cross_bundle"):
                        cross_bundle_links += 1
                else:
                    m_res = _RESOURCE_TABLE_FQN_RE.match(src_ref)
                    if m_res:
                        tbl_fqn = m_res.group(1)
                        _ensure_relation(
                            "DERIVED_FROM",
                            subj_cls,
                            "DataTable",
                            conf,
                            "OKF v0.3 `sources` physical table lineage.",
                            dom_path=c_dom,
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
                    elif src_ref.lower().startswith("okf://") or not re.match(
                        r"^[a-z][a-z0-9+.-]*://", src_ref, re.I
                    ):
                        unresolved_links.append(f"{rel_path} -> {src_ref}")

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
                        dom_path=c_dom,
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

        # 3d. Relative Markdown links and `okf://` cross-bundle links in prose body
        for heading_low, href in _extract_prose_links_with_headings(cinfo["body"]):
            if href.startswith("#") or href.startswith("mailto:"):
                continue
            is_okf_uri = href.lower().startswith("okf://")
            if not is_okf_uri and re.match(r"^[a-z][a-z0-9+.-]*://", href, re.I):
                continue
            clean_href = href.split("#", 1)[0].split("?", 1)[0].strip()
            if not clean_href or (not is_okf_uri and _is_reserved_okf_file(clean_href)):
                continue
            if is_okf_uri:
                resolved_link = _resolve_cross_bundle_okf_target(
                    raw_target=clean_href,
                    current_bundle_id=bundle_id,
                    concepts_by_key=concepts_by_key,
                    name_to_key=name_to_key,
                    existing_by_bundle_path=existing_by_bundle_path,
                    existing_by_name=existing_by_name,
                    draft=draft,
                    kb_id=kb_id,
                )
            else:
                resolved_link = _resolve_relative_okf_target(rel_path, clean_href, concepts_by_key, name_to_key)
            if resolved_link is None:
                if is_okf_uri or clean_href.lower().endswith(".md"):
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
                dom_path=c_dom,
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
            if resolved_link.get("is_cross_bundle"):
                cross_bundle_links += 1

        prose_header = f"# {subj_name} ({subj_cls})\n"
        if cinfo["description"]:
            prose_header += f"{cinfo['description']}\n\n"
        body_text = cinfo["body"].strip()
        full_content = (
            body_text
            if body_text.startswith("#") and cinfo["description"] in body_text
            else f"{prose_header}{body_text}".strip()
        )

        doc_domain_tag = c_dom or norm_domain_override or "okf_bundle"
        doc_slug = re.sub(r"[^A-Za-z0-9_]+", "_", f"{bundle_id}_{ckey}").strip("_")
        successor = _resolve_relative_okf_target(rel_path, str(fm.get("superseded_by") or ""), concepts_by_key, name_to_key)
        concept = concept_from_okf(
            bundle_id=bundle_id, concept_key=ckey, frontmatter=fm, body=cinfo["body"], title=subj_name,
            domain_path=doc_domain_tag, acl_groups=cinfo["acl_groups"],
            status={OntologyStatus.APPROVED: "stable", OntologyStatus.DEPRECATED: "deprecated"}.get(cinfo["status"], "draft")
            if str(fm.get("status") or "stable").strip().lower() in {"stable", "draft", "deprecated"} else "draft",
            superseded_by_key=successor["concept_key"] if successor else None,
            tenant_id=tenant_id, kb_id=kb_id, doc_id=f"okf_{doc_slug}"[:120], source_uri=f"okf://{bundle_id}/{rel_path}",
        )
        docs.append(
            RawDocumentInput(
                okf_concept=concept.model_dump(mode="json") if concept is not None else None,
                doc_id=f"okf_{doc_slug}"[:120],
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag=doc_domain_tag,
                title=f"{subj_name} [{subj_cls}]",
                source_uri=f"okf://{bundle_id}/{rel_path}",
                acl_groups=cinfo["acl_groups"],
                content=full_content,
                metadata={
                    "okf_bundle_id": bundle_id,
                    "okf_version": okf_version,
                    "okf_path": rel_path,
                    "okf_type": subj_cls,
                    "domain_path": c_dom,
                    "zero_model_parsed": not extract_prose_with_llm,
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
                    domain_tag=doc_domain_tag,
                    title=f"{subj_name} restricted links",
                    source_uri=f"okf://{bundle_id}/{rel_path}#restricted-{acl_idx}",
                    acl_groups=list(narrow_acls),
                    content=f"Restricted OKF relationships from {subj_name} ({subj_cls}).",
                    metadata={
                        "okf_bundle_id": bundle_id,
                        "okf_version": okf_version,
                        "okf_path": rel_path,
                        "domain_path": c_dom,
                        "zero_model_parsed": not extract_prose_with_llm,
                        "structured_triples": narrow_triples,
                    },
                )
            )

    # The wording of a definition stays searchable, without turning the class into a thing in the graph.
    for rel_path, name in onto.paths.items():
        doc_slug = re.sub(r"[^A-Za-z0-9_]+", "_", f"{bundle_id}_{_concept_key_from_path(rel_path)}").strip("_")
        docs.append(
            RawDocumentInput(
                doc_id=f"okf_{doc_slug}"[:120],
                kb_id=kb_id,
                tenant_id=tenant_id,
                domain_tag=root_domain or "okf_bundle",
                title=name,
                source_uri=f"okf://{bundle_id}/{rel_path}",
                acl_groups=list(base_acls),
                content=_split_frontmatter(files[rel_path], rel_path)[1].strip() or name,
                metadata={
                    "okf_bundle_id": bundle_id,
                    "okf_version": okf_version,
                    "okf_path": rel_path,
                    "domain_path": root_domain,
                    "zero_model_parsed": True,
                    "ontology_definition": True,
                    "structured_entities": [],
                    "structured_triples": [],
                },
            )
        )
    schema_links = set()
    for link in unresolved_links:
        src, _, tgt = link.partition(" -> ")
        base = "" if tgt.startswith("/") else posixpath.dirname(src)
        if posixpath.normpath(posixpath.join(base, tgt.lstrip("/"))) in onto.paths:
            schema_links.add(link)
    unresolved_links = [x for x in unresolved_links if x not in schema_links]

    draft.updated_at = utc_now_iso()
    stats = {
        "bundle_id": bundle_id,
        "bundle_title": bundle_title,
        "okf_version": okf_version,
        "domain_paths_discovered": sorted(d for d in discovered_domains if d),
        "concept_files_parsed": len(concepts_by_key) + len(onto.paths),
        "ontology_names": sorted({*onto.classes, *onto.relations}),
        "ignored_non_okf_files": ignored_non_okf,
        "log_entries_parsed": log_entries,
        "domain_classes_induced": len(induced_classes),
        "domain_relations_induced": len(induced_relations),
        "subclass_relations_induced": subclass_relations_induced,
        "entities_staged": len(concepts_by_key),
        "relationships_resolved": relationships_resolved,
        "cross_bundle_links_resolved": cross_bundle_links,
        "cross_plane_resource_bridges": cross_plane_bridges,
        "unresolved_links": sorted(set(unresolved_links)),
    }
    return draft, docs, stats


# ---------------------------------------------------------------------------
# ABAC-Filtered & Domain/KB-Scoped OKF v0.2 Bundle Exporter (JSON Map + ZIP)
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


def _parse_okf_utc_timestamp(raw: Any) -> float | None:
    """Parses ISO-8601 timestamps (with timezone offsets, 'Z', or date-only YYYY-MM-DD) into UTC epoch seconds."""
    from datetime import date, datetime, timezone

    if isinstance(raw, datetime):
        dt = raw if raw.tzinfo is not None else raw.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    if isinstance(raw, date):
        return datetime(raw.year, raw.month, raw.day, tzinfo=timezone.utc).timestamp()
    s = str(raw or "").strip()
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            d = date.fromisoformat(s)
            return datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp()
        except ValueError:
            return None
    iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def _extract_current_verification(
    ent: KGEntityNode,
    generated_by: str,
    generated_at: str,
    hidden_names: set[str],
) -> list[dict[str, str]]:
    """
    Returns independent OKF v0.3 `verified` records ONLY when stored entries carry BOTH non-empty
    `by` and `at`, copying actors verbatim (never rewriting tool actors to `human:`), never filling
    missing `at`, and comparing parsed UTC timestamps (`verified.at >= generated.at`).
    """
    self_actors = {
        "enterprise-kg-ontology-fabric",
        "agent:enterprise-kg-ontology-fabric",
        generated_by,
    }
    raw_ver = ent.properties.get("verified")
    candidates: list[dict[str, Any]] = []
    if isinstance(raw_ver, list):
        candidates.extend(x for x in raw_ver if isinstance(x, dict))
    elif isinstance(raw_ver, dict):
        candidates.append(raw_ver)

    gen_ts = _parse_okf_utc_timestamp(generated_at)
    out: list[dict[str, str]] = []
    seen_by: set[tuple[str, str]] = set()
    for item in candidates:
        v_by = str(item.get("by") or "").strip()
        v_at = str(item.get("at") or "").strip()
        if not v_by or not v_at:
            continue
        if not _OKF_ACTOR_RE.match(v_by):
            continue
        if not (_OKF_DATETIME_RE.match(v_at) or _OKF_DATE_RE.match(v_at)):
            continue
        if v_by in self_actors or v_by.startswith("enterprise-kg-ontology-fabric/") or any(
            h in v_by for h in hidden_names
        ):
            continue
        v_ts = _parse_okf_utc_timestamp(v_at)
        if v_ts is None:
            continue
        if gen_ts is not None and v_ts < gen_ts:
            continue
        dedup_k = (v_by, v_at)
        if dedup_k in seen_by:
            continue
        seen_by.add(dedup_k)
        out.append({"by": v_by, "at": v_at})
    return out


def _make_unique_source_id(base_label: str, resource_uri: str, used_ids: set[str]) -> str:
    sha8 = hashlib.sha256(resource_uri.encode("utf-8")).hexdigest()[:8]
    stem = _slugify_segment(base_label)[:36]
    cand = f"{stem}-{sha8}"
    suffix = 2
    while cand in used_ids:
        cand = f"{stem}-{sha8}-{suffix}"
        suffix += 1
    used_ids.add(cand)
    return cand


def _build_concept_sources(
    tenant_id: str,
    ent: KGEntityNode,
    evidence_chunks_by_id: dict[str, RetrievedChunkContext] | None,
    kb_allow: set[str] | None,
    hidden_names: set[str],
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """
    Builds OKF v0.3 `sources:` provenance entries (`[{id, resource, title, last_modified?}]`)
    and a `{chunk_id: source_id}` map for inline `[^source_id]` footnotes.
    """
    sources: list[dict[str, str]] = []
    seen_res: dict[str, str] = {}
    used_ids: set[str] = set()
    chunk_to_source_id: dict[str, str] = {}

    raw_res = str(ent.properties.get("resource") or "").strip()
    if (
        raw_res
        and _OKF_SCHEME_RE.match(raw_res)
        and not re.search(r"\s", raw_res)
        and not any(h in raw_res for h in hidden_names)
    ):
        src_id = _make_unique_source_id(f"{ent.canonical_name}-resource", raw_res, used_ids)
        seen_res[raw_res] = src_id
        sources.append(
            {
                "id": src_id,
                "resource": raw_res,
                "title": f"Physical resource for {ent.canonical_name}",
            }
        )

    if evidence_chunks_by_id:
        for cid in ent.source_chunk_ids:
            chk = evidence_chunks_by_id.get(cid)
            if chk is None:
                continue
            if kb_allow is not None and chk.kb_id not in kb_allow:
                continue
            meta = chk.metadata if isinstance(chk.metadata, dict) else {}
            raw_uri = str(meta.get("source_uri") or meta.get("url") or "").strip()
            if (
                raw_uri
                and _OKF_SCHEME_RE.match(raw_uri)
                and not raw_uri.lower().startswith("okf://")
                and not re.search(r"\s", raw_uri)
                and not any(h in raw_uri for h in hidden_names)
            ):
                res_uri = raw_uri
            else:
                res_uri = f"kg-fabric://{tenant_id}/{chk.kb_id}/{chk.doc_id}"
            if any(h in res_uri for h in hidden_names):
                continue
            if res_uri in seen_res:
                chunk_to_source_id[cid] = seen_res[res_uri]
                continue
            if len(sources) >= 24:
                continue
            src_id = _make_unique_source_id(f"{chk.kb_id}-{chk.doc_id}", res_uri, used_ids)
            seen_res[res_uri] = src_id
            chunk_to_source_id[cid] = src_id
            raw_title = str(meta.get("title") or "").strip()
            clean_title = (
                _scrub_hidden_fqns(raw_title, hidden_names)
                if raw_title
                else _scrub_hidden_fqns(f"{chk.kb_id} document {chk.doc_id}", hidden_names)
            )
            entry: dict[str, str] = {
                "id": src_id,
                "resource": res_uri,
                "title": clean_title or f"{chk.kb_id} document {chk.doc_id}",
            }
            raw_lm = str(meta.get("last_modified") or meta.get("updated_at") or "").strip()
            if raw_lm and (_OKF_DATETIME_RE.match(raw_lm) or _OKF_DATE_RE.match(raw_lm)):
                entry["last_modified"] = raw_lm
            sources.append(entry)

    if not sources:
        for kid in ent.source_kb_ids:
            if kb_allow is not None and kid not in kb_allow:
                continue
            res_uri = f"kg-fabric://{tenant_id}/{kid}"
            if res_uri in seen_res or any(h in res_uri for h in hidden_names):
                continue
            src_id = _make_unique_source_id(f"kb-{kid}", res_uri, used_ids)
            seen_res[res_uri] = src_id
            sources.append(
                {
                    "id": src_id,
                    "resource": res_uri,
                    "title": f"Knowledge base {kid}",
                }
            )
            if len(sources) >= 12:
                break
    return sources, chunk_to_source_id


def export_okf_bundle_files(
    tenant_id: str,
    tbox: EnterpriseCompiledTBox,
    entities: dict[str, KGEntityNode],
    active_edges: Sequence[KGRelationEdge],
    caller_acl_groups: Sequence[str] | None = None,
    *,
    kb_ids: Sequence[str] | None = None,
    domain_prefix: str | None = None,
    kb_domain_by_id: dict[str, str] | None = None,
    evidence_chunks_by_id: dict[str, RetrievedChunkContext] | None = None,
    topic_clusters: Sequence[Any] | None = None,
    concepts: Sequence[Any] | None = None,
    concept_conflicts: Sequence[Any] | None = None,
    include_column_pages: bool = False,
    include_columns_as_files: bool = False,
    include_deprecated: bool = False,
) -> dict[str, str]:
    """
    Exports a tenant's ABAC-visible TBox classes/relations, Knowledge Graph business concepts,
    active relationships, optional `pgvector` evidence passages + topic clusters, and
    governance audit trail into a strict **OKF v0.3** compliant Markdown bundle.

    OKF v0.3 compliance guarantees:
      - Root `index.md` carries ONLY `okf_version: "0.3"` frontmatter; nested `domains/.../index.md`
        and `log.md` carry zero YAML frontmatter.
      - Concept `status` uses `stable | draft | deprecated` (never non-standard `active`).
      - Provenance emits `generated: {by, at}` and `sources: [{id, resource, title, last_modified?}]`,
        and NEVER self-stamps `verified:` (emitting `verified:` strictly for valid independent stamps).
      - By default (`include_column_pages=False`), `DataColumn` nodes are folded into a `# Schema`
        section inside their parent `DataTable` concept file, and links to a column point to its table page.
    """
    fold_columns = not (include_column_pages or include_columns_as_files)
    all_entities = entities
    entities, active_edges = graph_for(entities, active_edges, caller_acl_groups)

    def _is_exportable_entity(ent: KGEntityNode) -> bool:
        if ent.governance_bucket == OntologyStatus.DEPRECATED:
            return include_deprecated or bool(str(ent.properties.get("superseded_by") or "").strip())
        return True

    acl_visible_entities = {
        eid: ent for eid, ent in entities.items() if _is_exportable_entity(ent)
    }
    # Only scrub names hidden by ABAC that do NOT also belong to an entity/concept visible to the caller
    visible_surface_low: set[str] = set()
    for v_ent in acl_visible_entities.values():
        if v_ent.canonical_name:
            visible_surface_low.add(v_ent.canonical_name.lower())
        for v_al in v_ent.aliases:
            if v_al:
                visible_surface_low.add(v_al.lower())

    all_concepts_list = list(concepts or [])
    all_caller_visible_cids: set[str] = set()
    for c_item in all_concepts_list:
        if _is_acl_visible(c_item.acl_groups, caller_acl_groups):
            all_caller_visible_cids.add(c_item.concept_id)
            if c_item.title:
                visible_surface_low.add(c_item.title.lower())
            if c_item.concept_id:
                visible_surface_low.add(c_item.concept_id.lower())
            for al in getattr(c_item, "aliases", ()) or ():
                if al:
                    visible_surface_low.add(al.lower())

    # also the names that only hidden pages give to a visible entity
    shown_names = {eid: {n.lower() for n in (e.canonical_name, *e.aliases)} for eid, e in entities.items()}
    hidden_names = {
        name
        for eid, ent in (all_entities.items() if caller_acl_groups is not None else ())
        for name in (ent.canonical_name, *(ent.aliases if eid in entities else ()))
        if name and name.lower() not in shown_names.get(eid, ()) and name.lower() not in visible_surface_low
    }
    for c_item in all_concepts_list:
        if not _is_acl_visible(c_item.acl_groups, caller_acl_groups):
            if c_item.title and c_item.title.lower() not in visible_surface_low:
                hidden_names.add(c_item.title)
            if c_item.concept_id and c_item.concept_id.lower() not in visible_surface_low:
                hidden_names.add(c_item.concept_id)
            for al in getattr(c_item, "aliases", ()) or ():
                if al and al.lower() not in visible_surface_low:
                    hidden_names.add(al)

    kb_map = kb_domain_by_id or {}
    kb_allow = {str(k).strip() for k in kb_ids if str(k).strip()} if kb_ids else None
    norm_dom_prefix = normalize_domain_path(domain_prefix) if domain_prefix else ""

    # Fold `DataColumn` entities attached via `HAS_COLUMN` into parent `DataTable` `# Schema` sections
    columns_by_table_eid: dict[str, list[tuple[KGEntityNode, dict[str, Any]]]] = {}
    table_eid_by_column_eid: dict[str, str] = {}
    if fold_columns:
        for edge in active_edges:
            if (
                edge.t_invalid == "ACTIVE"
                and edge.predicate == "HAS_COLUMN"
                and edge.source_entity_id in acl_visible_entities
                and edge.target_entity_id in acl_visible_entities
            ):
                tgt_col = acl_visible_entities[edge.target_entity_id]
                if tgt_col.ontology_class == "DataColumn":
                    columns_by_table_eid.setdefault(edge.source_entity_id, []).append(
                        (tgt_col, dict(edge.qualifiers or {}))
                    )
                    table_eid_by_column_eid.setdefault(edge.target_entity_id, edge.source_entity_id)

    def _effective_entity_domain(ent: KGEntityNode) -> str:
        if ent.domain_path and ent.domain_path not in {"general", "okf_bundle"}:
            return ent.domain_path
        cdef = tbox.classes.get(ent.ontology_class)
        if cdef and cdef.domain_path and cdef.domain_path not in {"general", "okf_bundle"}:
            return cdef.domain_path
        for kid in ent.source_kb_ids:
            k_dom = normalize_domain_path(kb_map.get(kid, ""))
            if k_dom and k_dom not in {"general", "okf_bundle"}:
                return k_dom
        return ""

    eff_domain_by_eid: dict[str, str] = {}
    visible_entities: dict[str, KGEntityNode] = {}
    for eid, ent in acl_visible_entities.items():
        if fold_columns and ent.ontology_class == "DataColumn":
            continue
        if kb_allow is not None and not (set(ent.source_kb_ids) & kb_allow):
            continue
        edom = _effective_entity_domain(ent)
        if norm_dom_prefix and not domain_matches_filter(edom, [norm_dom_prefix]):
            continue
        eff_domain_by_eid[eid] = edom
        visible_entities[eid] = ent

    def _resolve_visible_endpoint(raw_eid: str) -> str | None:
        if raw_eid in visible_entities:
            return raw_eid
        if fold_columns and raw_eid in table_eid_by_column_eid:
            parent_tbl_eid = table_eid_by_column_eid[raw_eid]
            if parent_tbl_eid in visible_entities:
                return parent_tbl_eid
        return None

    visible_edges: list[tuple[KGRelationEdge, str, str]] = []
    for e in active_edges:
        if e.t_invalid != "ACTIVE" or e.governance_bucket == OntologyStatus.DEPRECATED:
            continue
        if fold_columns and e.predicate == "HAS_COLUMN":
            continue
        if kb_allow is not None and e.source_kb_ids and not bool(set(e.source_kb_ids) & kb_allow):
            continue
        eff_src = _resolve_visible_endpoint(e.source_entity_id)
        eff_tgt = _resolve_visible_endpoint(e.target_entity_id)
        if eff_src is None or eff_tgt is None:
            continue
        if eff_src == eff_tgt and e.source_entity_id != e.target_entity_id:
            continue
        visible_edges.append((e, eff_src, eff_tgt))

    # Assign unique deterministic relative paths (`domains/<domain_path>/<class>/<entity>.md` or `concepts/<class>/<entity>.md`)
    path_by_eid: dict[str, str] = {}
    used_paths: set[str] = set()
    for eid, ent in sorted(
        visible_entities.items(),
        key=lambda kv: (eff_domain_by_eid[kv[0]], kv[1].ontology_class, kv[1].canonical_name, kv[0]),
    ):
        edom = eff_domain_by_eid[eid]
        c_slug = _slugify_segment(ent.ontology_class)
        e_slug = _slugify_segment(ent.canonical_name)
        folder = f"domains/{edom}/{c_slug}" if edom else f"concepts/{c_slug}"
        candidate = f"{folder}/{e_slug}.md"
        suffix = 2
        while candidate in used_paths:
            candidate = f"{folder}/{e_slug}-{suffix}.md"
            suffix += 1
        used_paths.add(candidate)
        path_by_eid[eid] = candidate

    # Match visible `ConceptRecord`s to graph entities sharing `concept_id` (or domain + title slug),
    # replacing auto-generated entity stubs while keeping related graph links, and stage standalone concepts.
    from .concept_models import build_concept_id, slugify_concept_title

    export_concepts: list[Any] = []
    for c_item in sorted(all_concepts_list, key=lambda x: x.concept_id):
        if c_item.concept_id not in all_caller_visible_cids:
            continue
        if getattr(c_item, "origin", ""):
            continue  # its file is written from the graph entity of the same bundle
        if c_item.status == "deprecated" and not (
            include_deprecated or bool(getattr(c_item, "superseded_by", None))
        ):
            continue
        if kb_allow is not None and not any(s.kb_id in kb_allow for s in c_item.sources):
            continue
        if norm_dom_prefix and not domain_matches_filter(c_item.domain_path, [norm_dom_prefix]):
            continue
        export_concepts.append(c_item)

    visible_conflicts_by_cid: dict[str, list[Any]] = {}
    for conf in concept_conflicts or ():
        if getattr(conf, "status", "open") == "resolved":
            continue
        cids_in_conf = list(getattr(conf, "concept_ids", ()) or ())
        if len(cids_in_conf) >= 2 and all(cid in all_caller_visible_cids for cid in cids_in_conf):
            for cid in cids_in_conf:
                visible_conflicts_by_cid.setdefault(cid, []).append(conf)

    eid_by_concept_match: dict[str, str] = {}
    eid_by_dom_slug: dict[tuple[str, str], str] = {}
    for v_eid, v_ent in visible_entities.items():
        v_edom = eff_domain_by_eid[v_eid]
        prop_cid = str(v_ent.properties.get("concept_id") or "").strip()
        if prop_cid:
            eid_by_concept_match.setdefault(prop_cid, v_eid)
        derived_cid = build_concept_id(v_edom or "general", v_ent.ontology_class, v_ent.canonical_name)
        eid_by_concept_match.setdefault(derived_cid, v_eid)
        eid_by_dom_slug.setdefault((v_edom or "general", slugify_concept_title(v_ent.canonical_name)), v_eid)

    concept_by_eid: dict[str, Any] = {}
    standalone_concepts: list[tuple[Any, str]] = []
    concept_path_by_cid: dict[str, str] = {}
    for c_item in export_concepts:
        c_path = f"domains/{c_item.concept_id}.md"
        matched_eid = eid_by_concept_match.get(c_item.concept_id) or eid_by_dom_slug.get(
            (c_item.domain_path, slugify_concept_title(c_item.title))
        )
        if matched_eid is not None and matched_eid not in concept_by_eid:
            old_p = path_by_eid[matched_eid]
            used_paths.discard(old_p)
            if c_path in used_paths:
                suf = 2
                base_no_ext = c_path[:-3]
                while f"{base_no_ext}-{suf}.md" in used_paths:
                    suf += 1
                c_path = f"{base_no_ext}-{suf}.md"
            used_paths.add(c_path)
            path_by_eid[matched_eid] = c_path
            concept_by_eid[matched_eid] = c_item
            concept_path_by_cid[c_item.concept_id] = c_path
        else:
            if c_path in used_paths:
                suf = 2
                base_no_ext = c_path[:-3]
                while f"{base_no_ext}-{suf}.md" in used_paths:
                    suf += 1
                c_path = f"{base_no_ext}-{suf}.md"
            used_paths.add(c_path)
            standalone_concepts.append((c_item, c_path))
            concept_path_by_cid[c_item.concept_id] = c_path

    visible_eid_by_lookup: dict[str, str] = {}
    for v_eid, v_ent in visible_entities.items():
        visible_eid_by_lookup.setdefault(v_eid.lower(), v_eid)
        visible_eid_by_lookup.setdefault(v_ent.canonical_name.lower(), v_eid)
        v_okf_p = str(v_ent.properties.get("okf_path") or "").strip().lower()
        if v_okf_p:
            visible_eid_by_lookup.setdefault(_concept_key_from_path(v_okf_p), v_eid)
            visible_eid_by_lookup.setdefault(posixpath.basename(_concept_key_from_path(v_okf_p)), v_eid)

    edges_by_src: dict[str, list[tuple[KGRelationEdge, str]]] = {}
    for edge, eff_src, eff_tgt in visible_edges:
        edges_by_src.setdefault(eff_src, []).append((edge, eff_tgt))

    files: dict[str, str] = {}
    entries_by_class: dict[str, list[tuple[str, str, str]]] = {}
    entries_by_domain: dict[str, dict[str, list[tuple[str, str, str]]]] = {}
    internal_prop_keys = {
        "okf_path",
        "okf_bundle_id",
        "domain_path",
        "status",
        "verified",
        "generated",
        "sources",
        "resource",
        "superseded_by",
        "tags",
        "stale_after",
        "usage_window",
        "steward_verified_by",
        "steward_verified_at",
    }

    table_nodes = {
        eid: e for eid, e in visible_entities.items() if e.ontology_class == "DataTable" and eid in path_by_eid
    }

    def _tables_for(names: Sequence[str]) -> list[tuple[str, Any]]:
        """Visible tables that the pages name. A short name that fits several tables is left out."""
        found: dict[str, Any] = {}
        for name in names:
            fits = [
                eid
                for eid, e in table_nodes.items()
                if e.canonical_name.lower() == name or e.canonical_name.lower().endswith(f".{name}")
            ]
            if len(fits) == 1:
                found[fits[0]] = table_nodes[fits[0]]
        return sorted(found.items(), key=lambda kv: kv[1].canonical_name)

    def _render_synthesized_concept_file(
        c_rec: Any,
        rel_path: str,
        type_name: str,
        fm_relations: list[dict[str, Any]],
        prose_rel_lines: list[str],
    ) -> tuple[str, str]:
        src_dir = posixpath.dirname(rel_path)
        clean_title = _scrub_hidden_fqns(c_rec.title, hidden_names) or c_rec.concept_id.rsplit("/", 1)[-1]
        clean_desc = _scrub_hidden_fqns(c_rec.description, hidden_names) or f"{type_name} concept '{clean_title}'."

        used_sids: list[str] = []
        seen_s: set[str] = set()
        for sec in c_rec.sections:
            for clm in sec.claims:
                if clm.source_id not in seen_s:
                    seen_s.add(clm.source_id)
                    used_sids.append(clm.source_id)
        src_by_id = {s.source_id: s for s in c_rec.sources}
        act_sources = [src_by_id[sid] for sid in used_sids if sid in src_by_id] or list(c_rec.sources)

        fm_c: dict[str, Any] = {
            "type": type_name,
            "domain": c_rec.domain_path,
            "title": clean_title,
            "description": clean_desc,
            "status": c_rec.status,
        }
        safe_als = [
            a for a in c_rec.aliases if a != clean_title and not any(h in a for h in hidden_names)
        ]
        if safe_als:
            fm_c["aliases"] = safe_als
        if c_rec.status == "deprecated" and c_rec.superseded_by:
            sup_target = concept_path_by_cid.get(c_rec.superseded_by)
            if sup_target and sup_target != rel_path:
                fm_c["superseded_by"] = posixpath.relpath(sup_target, src_dir)
        if c_rec.stale_after and (_OKF_DATETIME_RE.match(c_rec.stale_after) or _OKF_DATE_RE.match(c_rec.stale_after)):
            fm_c["stale_after"] = c_rec.stale_after

        from . import __version__

        gen_by = c_rec.generated_by if _OKF_ACTOR_RE.match(str(c_rec.generated_by or "")) else f"enterprise-kg-ontology-fabric/{__version__}"
        gen_at = c_rec.generated_at if _OKF_DATETIME_RE.match(str(c_rec.generated_at or "")) else utc_now_iso()
        fm_c["generated"] = {"by": gen_by, "at": gen_at}

        if act_sources:
            src_items: list[dict[str, Any]] = []
            for s in act_sources:
                res_u = s.url if (s.url and _OKF_SCHEME_RE.match(s.url) and not s.url.lower().startswith("okf://")) else f"kg-fabric://{tenant_id}/{s.kb_id}/{s.page_id}"
                s_item: dict[str, Any] = {
                    "id": s.source_id,
                    "resource": res_u,
                    "title": _scrub_hidden_fqns(s.title or s.page_id, hidden_names) or s.page_id,
                }
                if s.last_modified and (_OKF_DATETIME_RE.match(s.last_modified) or _OKF_DATE_RE.match(s.last_modified)):
                    s_item["last_modified"] = s.last_modified
                src_items.append(s_item)
            fm_c["sources"] = src_items

        ver_items = [
            {"by": v.by.strip(), "at": v.at.strip()}
            for v in c_rec.verified
            if _OKF_ACTOR_RE.match(str(v.by or "").strip())
            and (_OKF_DATETIME_RE.match(str(v.at or "").strip()) or _OKF_DATE_RE.match(str(v.at or "").strip()))
            and not any(h in str(v.by or "") for h in hidden_names)
        ]
        if ver_items:
            fm_c["verified"] = ver_items
        tables = _tables_for(c_rec.data_refs)
        if len(tables) == 1 and _RESOURCE_TABLE_FQN_RE.match(str(tables[0][1].properties.get("resource") or "")):
            fm_c["resource"] = str(tables[0][1].properties["resource"])
        fm_relations, prose_rel_lines = list(fm_relations), list(prose_rel_lines)
        for t_eid, t_ent in tables:
            href = posixpath.relpath(path_by_eid[t_eid], src_dir)
            fm_relations.append({"type": "describes_asset", "target": href})
            prose_rel_lines.append(f"- **DESCRIBES_ASSET**: [{t_ent.canonical_name}]({href})")
        if fm_relations:
            fm_c["relations"] = fm_relations

        fm_yaml_c = yaml.safe_dump(fm_c, sort_keys=False, allow_unicode=True).strip()
        b_lines: list[str] = [f"# {clean_title}", "", clean_desc]
        for sec in c_rec.sections:
            if not sec.claims:
                continue
            b_lines.extend(["", f"## {_scrub_hidden_fqns(sec.heading, hidden_names) or 'Details'}", ""])
            for idx_c, clm in enumerate(sec.claims, 1):
                prefix_b = f"{idx_c}." if sec.ordered else "-"
                c_txt = _scrub_hidden_fqns(clm.text.strip(), hidden_names)
                fn_tag = f" [^{clm.source_id}]" if clm.source_id in {s.source_id for s in act_sources} else ""
                b_lines.append(f"{prefix_b} {c_txt}{fn_tag}")

        if prose_rel_lines:
            b_lines.extend(["", "## Relationships", "", *prose_rel_lines])

        vis_confs = visible_conflicts_by_cid.get(c_rec.concept_id, [])
        if vis_confs:
            b_lines.extend(["", "# Known differences", ""])
            for conf in vis_confs:
                b_lines.append(f"- **{_scrub_hidden_fqns(conf.summary, hidden_names)}**")
                for other_cid, qt in sorted(conf.quotes.items()):
                    other_path = concept_path_by_cid.get(other_cid)
                    if other_path and other_path != rel_path:
                        rel_h = posixpath.relpath(other_path, src_dir)
                        b_lines.append(f'  - [`{other_cid}`]({rel_h}): "{_scrub_hidden_fqns(qt, hidden_names)}"')
                    else:
                        b_lines.append(f'  - `{other_cid}`: "{_scrub_hidden_fqns(qt, hidden_names)}"')

        if act_sources:
            b_lines.append("")
            for s in act_sources:
                res_u = s.url if (s.url and _OKF_SCHEME_RE.match(s.url) and not s.url.lower().startswith("okf://")) else f"kg-fabric://{tenant_id}/{s.kb_id}/{s.page_id}"
                b_lines.append(f"[^{s.source_id}]: {_scrub_hidden_fqns(s.title or s.page_id, hidden_names) or s.page_id} ({res_u})")

        return f"---\n{fm_yaml_c}\n---\n\n" + "\n".join(b_lines).strip() + "\n", clean_desc

    for eid, ent in sorted(
        visible_entities.items(), key=lambda kv: (kv[1].ontology_class, kv[1].canonical_name)
    ):
        rel_path = path_by_eid[eid]
        src_dir = posixpath.dirname(rel_path)
        edom = eff_domain_by_eid[eid]
        clean_desc = _scrub_hidden_fqns(ent.summary, hidden_names)

        out_edges = sorted(
            edges_by_src.get(eid, []),
            key=lambda pair: (pair[0].predicate, visible_entities[pair[1]].canonical_name),
        )
        fm_relations: list[dict[str, Any]] = []
        prose_rel_lines: list[str] = []
        seen_rel_targets: set[tuple[str, str]] = set()
        for edge, eff_tgt_eid in out_edges:
            tgt_ent = visible_entities[eff_tgt_eid]
            orig_tgt_ent = acl_visible_entities.get(edge.target_entity_id, tgt_ent)
            tgt_rel_href = posixpath.relpath(path_by_eid[eff_tgt_eid], src_dir)
            rel_key = (edge.predicate.lower(), tgt_rel_href)
            rel_item: dict[str, Any] = {
                "type": edge.predicate.lower(),
                "target": tgt_rel_href,
            }
            safe_q: dict[str, Any] = {}
            if edge.qualifiers:
                safe_q = {
                    k: v
                    for k, v in edge.qualifiers.items()
                    if not (isinstance(v, str) and any(h in v for h in hidden_names))
                }
            if eff_tgt_eid != edge.target_entity_id and orig_tgt_ent.canonical_name:
                safe_q.setdefault("target_column", orig_tgt_ent.canonical_name)
            if safe_q:
                rel_item["qualifiers"] = safe_q
            if rel_key not in seen_rel_targets:
                seen_rel_targets.add(rel_key)
                fm_relations.append(rel_item)
            link_label = orig_tgt_ent.canonical_name if eff_tgt_eid != edge.target_entity_id else tgt_ent.canonical_name
            prose_line = f"- **{edge.predicate}**: [{link_label}]({tgt_rel_href})"
            if prose_line not in prose_rel_lines:
                prose_rel_lines.append(prose_line)

        if eid in concept_by_eid:
            c_rep = concept_by_eid[eid]
            rendered_md, c_clean_desc = _render_synthesized_concept_file(
                c_rep, rel_path, ent.ontology_class, fm_relations, prose_rel_lines
            )
            files[rel_path] = rendered_md
            entries_by_class.setdefault(ent.ontology_class, []).append(
                (c_rep.title, rel_path, c_clean_desc)
            )
            c_dom = c_rep.domain_path or edom
            if c_dom:
                entries_by_domain.setdefault(c_dom, {}).setdefault(ent.ontology_class, []).append(
                    (c_rep.title, rel_path, c_clean_desc)
                )
            continue

        raw_superseded = str(ent.properties.get("superseded_by") or "").strip()
        is_deprecated = (
            ent.governance_bucket == OntologyStatus.DEPRECATED
            or bool(raw_superseded)
        )
        fm_dict: dict[str, Any] = {
            "type": str(ent.ontology_class),
        }
        if edom:
            fm_dict["domain"] = edom
        fm_dict["title"] = str(ent.canonical_name)
        fm_dict["description"] = str(
            clean_desc or f"{ent.ontology_class} concept '{ent.canonical_name}'."
        )
        fm_dict["status"] = (
            "deprecated"
            if is_deprecated
            else ("stable" if ent.governance_bucket == OntologyStatus.APPROVED else "draft")
        )
        if is_deprecated and raw_superseded:
            sup_clean = _concept_key_from_path(raw_superseded.lstrip("/")).lower()
            rep_eid = (
                visible_eid_by_lookup.get(raw_superseded.lower())
                or visible_eid_by_lookup.get(sup_clean)
                or visible_eid_by_lookup.get(posixpath.basename(sup_clean))
            )
            if rep_eid and rep_eid != eid:
                fm_dict["superseded_by"] = posixpath.relpath(path_by_eid[rep_eid], src_dir)

        raw_res_prop = str(ent.properties.get("resource") or "").strip()
        if (
            raw_res_prop
            and _OKF_SCHEME_RE.match(raw_res_prop)
            and not re.search(r"\s", raw_res_prop)
            and not any(h in raw_res_prop for h in hidden_names)
        ):
            fm_dict["resource"] = raw_res_prop

        raw_tags = ent.properties.get("tags")
        if isinstance(raw_tags, list):
            clean_tags = [
                str(t).strip()
                for t in raw_tags
                if str(t).strip() and not any(h in str(t) for h in hidden_names)
            ]
            if clean_tags:
                fm_dict["tags"] = clean_tags
        elif isinstance(raw_tags, str) and raw_tags.strip() and not any(h in raw_tags for h in hidden_names):
            fm_dict["tags"] = [raw_tags.strip()]

        raw_stale = str(ent.properties.get("stale_after") or "").strip()
        if raw_stale and (_OKF_DATETIME_RE.match(raw_stale) or _OKF_DATE_RE.match(raw_stale)):
            fm_dict["stale_after"] = raw_stale

        safe_aliases = [
            a
            for a in ent.aliases
            if a != ent.canonical_name and not any(h in a for h in hidden_names)
        ]
        if safe_aliases:
            fm_dict["aliases"] = safe_aliases
        for pk, pv in sorted(ent.properties.items()):
            if pk in internal_prop_keys or pk in fm_dict:
                continue
            if isinstance(pv, str) and any(h in pv for h in hidden_names):
                continue
            if isinstance(pv, (str, int, float, bool, list, dict)):
                fm_dict[pk] = pv

        from . import __version__

        raw_gen = ent.properties.get("generated")
        if (
            isinstance(raw_gen, dict)
            and _OKF_ACTOR_RE.match(str(raw_gen.get("by") or "").strip())
            and _OKF_DATETIME_RE.match(str(raw_gen.get("at") or "").strip())
            and not any(h in str(raw_gen.get("by") or "") for h in hidden_names)
        ):
            gen_by = str(raw_gen["by"]).strip()
            gen_at = str(raw_gen["at"]).strip()
        else:
            gen_by = f"enterprise-kg-ontology-fabric/{__version__}"
            cand_at = str(ent.updated_at or "").strip()
            gen_at = cand_at if _OKF_DATETIME_RE.match(cand_at) else utc_now_iso()
        fm_dict["generated"] = {"by": gen_by, "at": gen_at}

        sources_list, chunk_to_source_id = _build_concept_sources(
            tenant_id, ent, evidence_chunks_by_id, kb_allow, hidden_names
        )
        if sources_list:
            fm_dict["sources"] = sources_list

        current_ver = _extract_current_verification(ent, gen_by, gen_at, hidden_names)
        if current_ver:
            fm_dict["verified"] = current_ver

        if fm_relations:
            fm_dict["relations"] = fm_relations

        fm_yaml = yaml.safe_dump(fm_dict, sort_keys=False, allow_unicode=True).strip()
        body_sections = [
            f"# {ent.canonical_name}",
            "",
            clean_desc or f"`{ent.canonical_name}` is a `{ent.ontology_class}` ({ent.upper_category.value}).",
        ]
        col_items = columns_by_table_eid.get(eid)
        if col_items:
            col_table_lines = [
                "",
                "# Schema",
                "",
                "| Column | Data Type | Key / Notes |",
                "| --- | --- | --- |",
            ]
            for col_ent, col_q in sorted(col_items, key=lambda pair: pair[0].canonical_name):
                short_col = col_ent.canonical_name.rsplit(".", 1)[-1]
                dtype = str(
                    col_q.get("data_type") or col_ent.properties.get("data_type") or "STRING"
                )
                flags: list[str] = []
                if col_q.get("is_primary_key") or col_ent.properties.get("is_primary_key"):
                    flags.append("PK")
                if col_q.get("is_foreign_key") or col_ent.properties.get("is_foreign_key"):
                    flags.append("FK")
                col_note = _scrub_hidden_fqns(col_ent.summary, hidden_names)[:120]
                note_cell = ", ".join(flags + ([col_note] if col_note else [])) or "-"
                col_table_lines.append(f"| `{short_col}` | `{dtype}` | {note_cell} |")
            body_sections.extend(col_table_lines)

        if prose_rel_lines:
            body_sections.extend(["", "## Relationships", "", *prose_rel_lines])

        if evidence_chunks_by_id:
            default_src_id = sources_list[0]["id"] if sources_list else ""
            ev_lines: list[str] = []
            for edge, eff_tgt_eid in out_edges:
                raw_loc = edge.qualifiers.get("source_locator") if isinstance(edge.qualifiers, dict) else None
                loc_parts: list[str] = []
                if isinstance(raw_loc, dict):
                    if raw_loc.get("line_start") is not None:
                        loc_parts.append(f"L{raw_loc['line_start']}")
                    if raw_loc.get("char_start") is not None and raw_loc.get("char_end") is not None:
                        loc_parts.append(f"char {raw_loc['char_start']}..{raw_loc['char_end']}")
                    if raw_loc.get("cell_ref"):
                        loc_parts.append(f"cell {raw_loc['cell_ref']}")
                    if raw_loc.get("media_t_start_ms") is not None:
                        loc_parts.append(f"t={raw_loc['media_t_start_ms']}ms")
                if edge.evidence_snippets:
                    snip = _scrub_hidden_fqns(
                        _MD_LINK_RE.sub(r"\1", " ".join(edge.evidence_snippets[0].strip().split()))[:280],
                        hidden_names,
                    )
                    if snip:
                        loc_badge = f" ({', '.join(loc_parts)})" if loc_parts else ""
                        tgt_lbl = visible_entities[eff_tgt_eid].canonical_name
                        edge_src_id = next(
                            (chunk_to_source_id[c] for c in edge.source_chunk_ids if c in chunk_to_source_id),
                            default_src_id,
                        )
                        fn_ref = f" [^{edge_src_id}]" if edge_src_id else ""
                        ev_lines.append(
                            f"> **[Quote-Grounded `{edge.predicate}` -> `{tgt_lbl}`{loc_badge}]**: {snip}{fn_ref}"
                        )
                if len(ev_lines) >= 3:
                    break
            for cid in ent.source_chunk_ids:
                if len(ev_lines) >= 4:
                    break
                chk = evidence_chunks_by_id.get(cid)
                if chk is None or not chk.text.strip():
                    continue
                if kb_allow is not None and chk.kb_id not in kb_allow:
                    continue
                raw_flat = _MD_LINK_RE.sub(r"\1", " ".join(chk.text.strip().split()))[:420]
                passage = _scrub_hidden_fqns(raw_flat, hidden_names)
                if passage:
                    c_src_id = chunk_to_source_id.get(cid, default_src_id)
                    fn_ref = f" [^{c_src_id}]" if c_src_id else ""
                    ev_lines.append(f"> **[{chk.kb_id} | {chk.doc_id}]**: {passage}{fn_ref}")
            if ev_lines:
                body_sections.extend(["", "## Source Evidence Passages", "", *ev_lines])

        files[rel_path] = f"---\n{fm_yaml}\n---\n\n" + "\n".join(body_sections) + "\n"
        entries_by_class.setdefault(ent.ontology_class, []).append(
            (ent.canonical_name, rel_path, clean_desc)
        )
        if edom:
            entries_by_domain.setdefault(edom, {}).setdefault(ent.ontology_class, []).append(
                (ent.canonical_name, rel_path, clean_desc)
            )

    # Standalone cited `ConceptRecord`s (definitions, policies, metrics, runbooks without a graph entity stub)
    standalone_concept_types: set[str] = set()
    for c_rec, c_rel_path in standalone_concepts:
        c_type = c_rec.kind.value.capitalize() if hasattr(c_rec.kind, "value") else str(c_rec.kind).capitalize()
        standalone_concept_types.add(c_type)
        rendered_md, c_clean_desc = _render_synthesized_concept_file(
            c_rec, c_rel_path, c_type, [], []
        )
        files[c_rel_path] = rendered_md
        entries_by_class.setdefault(c_type, []).append((c_rec.title, c_rel_path, c_clean_desc))
        if c_rec.domain_path:
            entries_by_domain.setdefault(c_rec.domain_path, {}).setdefault(c_type, []).append(
                (c_rec.title, c_rel_path, c_clean_desc)
            )

    # Optional TopicCluster Markdown pages from `ChunkClusterRecord`s (`KB -> OKF` rich distillation)
    if topic_clusters:
        entities_by_chunk: dict[str, list[str]] = {}
        for eid, ent in visible_entities.items():
            for cid in ent.source_chunk_ids:
                entities_by_chunk.setdefault(cid, []).append(eid)
        for cl in topic_clusters:
            cl_acls = list(getattr(cl, "acl_groups", None) or ["public"])
            if not _is_acl_visible(cl_acls, caller_acl_groups):
                continue
            cl_kb = str(getattr(cl, "kb_id", "") or "")
            if kb_allow is not None and cl_kb not in kb_allow:
                continue
            cl_dom = normalize_domain_path(kb_map.get(cl_kb, ""))
            if cl_dom in {"general", "okf_bundle"}:
                cl_dom = ""
            if norm_dom_prefix and not domain_matches_filter(cl_dom, [norm_dom_prefix]):
                continue
            cl_label = _scrub_hidden_fqns(str(getattr(cl, "label", "") or getattr(cl, "cluster_id", "topic")), hidden_names)
            cl_summary = _scrub_hidden_fqns(str(getattr(cl, "summary", "") or ""), hidden_names)
            cl_slug = _slugify_segment(f"{cl_kb}-{cl_label}"[:64])
            folder = f"domains/{cl_dom}/topics" if cl_dom else "concepts/topiccluster"
            t_path = f"{folder}/{cl_slug}.md"
            suffix = 2
            while t_path in used_paths:
                t_path = f"{folder}/{cl_slug}-{suffix}.md"
                suffix += 1
            used_paths.add(t_path)
            t_dir = posixpath.dirname(t_path)

            mentioned_eids = sorted(
                {
                    eid
                    for cid in (getattr(cl, "member_chunk_ids", None) or [])
                    for eid in entities_by_chunk.get(cid, ())
                }
            )
            t_rels: list[dict[str, Any]] = []
            t_links: list[str] = []
            for meid in mentioned_eids[:12]:
                ment = visible_entities[meid]
                href = posixpath.relpath(path_by_eid[meid], t_dir)
                t_rels.append({"type": "mentions_concept", "target": href})
                t_links.append(f"- [{ment.canonical_name}]({href}) (`{ment.ontology_class}`)")

            t_fm: dict[str, Any] = {
                "type": "TopicCluster",
            }
            if cl_dom:
                t_fm["domain"] = cl_dom
            t_fm["title"] = f"Topic: {cl_label}"
            t_fm["description"] = cl_summary or f"Vector passage topic cluster from KB '{cl_kb}'."
            t_fm["status"] = "draft"
            t_fm["source_kb_id"] = cl_kb
            t_fm["cluster_size"] = int(getattr(cl, "size", 0) or 0)
            from . import __version__

            t_fm["generated"] = {"by": f"enterprise-kg-ontology-fabric/{__version__}", "at": utc_now_iso()}
            if cl_kb:
                t_res = f"kg-fabric://{tenant_id}/{cl_kb}"
                t_fm["sources"] = [
                    {
                        "id": _make_unique_source_id(f"kb-{cl_kb}", t_res, set()),
                        "resource": t_res,
                        "title": f"Knowledge base {cl_kb}",
                    }
                ]
            if t_rels:
                t_fm["relations"] = t_rels
            t_yaml = yaml.safe_dump(t_fm, sort_keys=False, allow_unicode=True).strip()
            t_body = [f"# Topic: {cl_label}", "", t_fm["description"]]
            if t_links:
                t_body.extend(["", "## Related Concepts", "", *t_links])
            files[t_path] = f"---\n{t_yaml}\n---\n\n" + "\n".join(t_body) + "\n"
            entries_by_class.setdefault("TopicCluster", []).append((t_fm["title"], t_path, cl_summary))
            if cl_dom:
                entries_by_domain.setdefault(cl_dom, {}).setdefault("TopicCluster", []).append(
                    (t_fm["title"], t_path, cl_summary)
                )

    used_classes = {ent.ontology_class for ent in visible_entities.values()}

    def _class_in_scope(cname: str, cdef: OntologyClassDef) -> bool:
        if cname in CORE_META_CLASSES or cdef.status == OntologyStatus.DEPRECATED:
            return False
        if cname in used_classes:
            return True
        if kb_allow is not None and not (set(cdef.source_kb_ids) & kb_allow):
            return False
        if norm_dom_prefix and not domain_matches_filter(cdef.domain_path, [norm_dom_prefix]):
            return False
        return kb_allow is None and not norm_dom_prefix

    types_export: dict[str, Any] = {}
    for cname, cdef in sorted(tbox.classes.items()):
        if not _class_in_scope(cname, cdef):
            continue
        t_entry: dict[str, Any] = {
            "upper_category": cdef.upper_category.value,
            "description": _scrub_hidden_fqns(cdef.description, hidden_names),
            "synonyms": [s for s in cdef.synonyms if not any(h in s for h in hidden_names)],
            "required_properties": list(cdef.required_properties),
            "status": "stable" if cdef.status == OntologyStatus.APPROVED else "draft",
        }
        if cdef.domain_path:
            t_entry["domain"] = cdef.domain_path
        if cdef.parent_class and not any(h in cdef.parent_class for h in hidden_names):
            t_entry["extends"] = cdef.parent_class
        types_export[cname] = t_entry

    for st_type in sorted(standalone_concept_types):
        if st_type not in types_export:
            types_export[st_type] = {
                "upper_category": "p:PolicyOrStandard" if st_type in {"Policy", "Runbook"} else (
                    "p:MetricOrFinancial" if st_type == "Metric" else "p:DataOrArtifact"
                ),
                "description": f"Governed OKF {st_type.lower()} concept.",
                "synonyms": [],
                "required_properties": [],
                "status": "stable",
            }

    used_preds = {e.predicate for e, _, _ in visible_edges}
    exported_class_set = set(types_export.keys()) | CORE_META_CLASSES
    relations_export: dict[str, Any] = {}
    for rname, rdef in sorted(tbox.relations.items()):
        if rdef.status == OntologyStatus.DEPRECATED:
            continue
        if (kb_allow is not None or norm_dom_prefix) and rname not in used_preds:
            if kb_allow is not None and not (set(rdef.source_kb_ids) & kb_allow):
                continue
            if norm_dom_prefix and not domain_matches_filter(rdef.domain_path, [norm_dom_prefix]):
                continue
            if rdef.domain_classes and not (set(rdef.domain_classes) & exported_class_set):
                continue
        r_entry: dict[str, Any] = {
            "domain_classes": list(rdef.domain_classes),
            "range_classes": list(rdef.range_classes),
            "description": _scrub_hidden_fqns(rdef.description, hidden_names),
            "is_functional": rdef.is_functional,
            "is_transitive": rdef.is_transitive,
        }
        if rdef.domain_path:
            r_entry["domain"] = rdef.domain_path
        relations_export[rname] = r_entry

    # Build progressive-disclosure nested `domains/<domain_path>/index.md` maps (NO frontmatter per OKF v0.3!)
    all_domain_paths: set[str] = set(entries_by_domain.keys())
    for cname, t_entry in types_export.items():
        if t_entry.get("domain"):
            all_domain_paths.add(str(t_entry["domain"]))
    # Include ancestor domains (e.g. 'finance' for 'finance/treasury') unless scoped below them by `norm_dom_prefix`
    for dpath in list(all_domain_paths):
        parts = dpath.split("/")
        for idx in range(1, len(parts)):
            anc = "/".join(parts[:idx])
            if not norm_dom_prefix or domain_matches_filter(anc, [norm_dom_prefix]):
                all_domain_paths.add(anc)

    for dpath in sorted(all_domain_paths):
        d_idx_path = f"domains/{dpath}/index.md"
        d_idx_dir = posixpath.dirname(d_idx_path)
        child_domains = sorted(
            cand
            for cand in all_domain_paths
            if cand.startswith(f"{dpath}/") and "/" not in cand[len(dpath) + 1 :]
        )
        d_lines = [f"# Domain: `{dpath}`"]
        if child_domains:
            d_lines.extend(["", "## Subdomains"])
            for cdom in child_domains:
                c_href = posixpath.relpath(f"domains/{cdom}/index.md", d_idx_dir)
                d_lines.append(f"- [`{cdom}`]({c_href})")

        dom_cls_entries = entries_by_domain.get(dpath, {})
        for cname in sorted(dom_cls_entries.keys()):
            d_lines.extend(["", f"## {cname}"])
            for ename, rpath, edesc in dom_cls_entries[cname]:
                rel_href = posixpath.relpath(rpath, d_idx_dir)
                suffix = f" — {edesc}" if edesc else ""
                d_lines.append(f"- [{ename}]({rel_href}){suffix}")

        files[d_idx_path] = "\n".join(d_lines) + "\n"

    # Build optional `tbox.yaml` OWL/SHACL schema sidecar + strict OKF v0.3 root `index.md`
    scope_suffix = f" ({norm_dom_prefix})" if norm_dom_prefix else ""
    bundle_slug = _slugify_segment(f"{tenant_id}-{norm_dom_prefix.replace('/', '-')}" if norm_dom_prefix else tenant_id)
    tbox_sidecar_dict: dict[str, Any] = {
        "id": f"okf_{bundle_slug}",
        "title": f"{tenant_id}{scope_suffix} Knowledge Graph & Ontology Bundle",
        "description": f"Exported OKF v0.3 bundle for tenant '{tenant_id}'{scope_suffix} (TBox v{tbox.version}).",
        "tbox_version": tbox.version,
    }
    if norm_dom_prefix:
        tbox_sidecar_dict["domain"] = norm_dom_prefix
    if types_export:
        tbox_sidecar_dict["types"] = types_export
    if relations_export:
        tbox_sidecar_dict["relations"] = relations_export
    files["tbox.yaml"] = yaml.safe_dump(
        tbox_sidecar_dict, sort_keys=False, allow_unicode=True
    ).strip() + "\n"

    idx_lines = [
        f"# {tenant_id}{scope_suffix} Knowledge Bundle (TBox v{tbox.version})",
        "",
        f"Contains {len(visible_entities)} visible concepts across {len(entries_by_class)} types.",
    ]
    top_domains = sorted(
        d for d in all_domain_paths if not any(d.startswith(f"{other}/") for other in all_domain_paths)
    )
    if top_domains:
        idx_lines.extend(["", "## Domains & Subdomains"])
        for tdom in top_domains:
            idx_lines.append(f"- [`{tdom}`](domains/{tdom}/index.md)")
            for subdom in sorted(d for d in all_domain_paths if d.startswith(f"{tdom}/")):
                depth = subdom[len(tdom) :].count("/")
                indent = "  " * depth
                idx_lines.append(f"{indent}- [`{subdom}`](domains/{subdom}/index.md)")

    for cname in sorted(entries_by_class.keys()):
        idx_lines.extend(["", f"## {cname}"])
        for ename, rpath, edesc in entries_by_class[cname]:
            suffix = f" — {edesc}" if edesc else ""
            idx_lines.append(f"- [{ename}]({rpath}){suffix}")

    files["index.md"] = '---\nokf_version: "0.3"\n---\n\n' + "\n".join(idx_lines) + "\n"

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
        by_date[today] = [f"- Exported baseline OKF v0.3 bundle for TBox v{tbox.version}."]

    log_lines = ["# Knowledge Bundle Change Log"]
    for day in sorted(by_date.keys(), reverse=True):
        log_lines.extend(["", f"## {day}", *by_date[day]])
    files["log.md"] = "\n".join(log_lines) + "\n"

    return files


def validate_okf_v03_bundle(files: dict[str, str]) -> dict[str, Any]:
    """
    Official-rule OKF v0.3 bundle validator (`okf_validate` conformance checks):
      1. Root `index.md` exists; if frontmatter is present, it may ONLY carry `okf_version: "0.3"`.
      2. Subdirectory `*/index.md` and `log.md` files carry NO YAML frontmatter.
      3. Every concept `.md` file with frontmatter declares non-empty `type`, uses valid `status`
         (`draft | stable | deprecated`), never self-verifies (`verified.by != generated.by`),
         enforces current verification (`verified.at >= generated.at`), and has valid `sources`.
      4. All relative Markdown links and `relations[].target` references resolve inside the bundle.
    """
    norm_files = {_normalize_bundle_path(k): v for k, v in files.items()}
    errors: list[str] = []
    warnings: list[str] = []
    stable_concepts = 0
    draft_concepts = 0
    deprecated_concepts = 0
    human_verified_concepts = 0
    unverified_generated_concepts = 0
    concept_count = 0

    if "index.md" not in norm_files:
        errors.append("Missing required root 'index.md'.")
    else:
        root_fm, _ = _split_frontmatter(norm_files["index.md"], "index.md")
        if root_fm is not None:
            extra_keys = set(root_fm.keys()) - {"okf_version"}
            if extra_keys:
                errors.append(
                    f"index.md: root index.md may only carry 'okf_version' frontmatter; found extra keys {sorted(extra_keys)}."
                )
            if str(root_fm.get("okf_version") or "") != "0.3":
                errors.append(
                    f"index.md: expected okf_version '0.3', got '{root_fm.get('okf_version')}'."
                )

    allowed_statuses = {"draft", "stable", "deprecated"}
    for rel_path in sorted(norm_files.keys()):
        if not rel_path.lower().endswith(".md"):
            continue
        base_low = posixpath.basename(rel_path).lower()
        fm, body = _split_frontmatter(norm_files[rel_path], rel_path)

        # Check relative Markdown links in body across all `.md` files (including index.md)
        src_dir = posixpath.dirname(rel_path)
        for _heading, href in _extract_prose_links_with_headings(body):
            if href.startswith("#") or href.startswith("mailto:") or re.match(r"^[a-z][a-z0-9+.-]*://", href, re.I):
                continue
            clean_href = href.split("#", 1)[0].split("?", 1)[0].strip()
            if not clean_href:
                continue
            target_path = (
                posixpath.normpath(clean_href.lstrip("/"))
                if clean_href.startswith("/")
                else posixpath.normpath(posixpath.join(src_dir, clean_href) if src_dir else clean_href)
            )
            if target_path not in norm_files:
                errors.append(f"{rel_path}: broken relative link '{clean_href}' (resolved '{target_path}').")

        if rel_path != "index.md" and base_low in {"index.md", "log.md"}:
            if fm is not None:
                errors.append(f"{rel_path}: nested '{base_low}' must not contain YAML frontmatter in OKF v0.3.")
            continue
        if rel_path == "index.md" or base_low == "log.md":
            if rel_path == "log.md" and fm is not None:
                errors.append("log.md: reserved 'log.md' must not contain YAML frontmatter.")
            continue

        if fm is None:
            continue  # Non-OKF Markdown file (e.g. README.md) is ignored per OKF v0.3
        raw_type = fm.get("type")
        if not isinstance(raw_type, str) or not raw_type.strip():
            errors.append(f"{rel_path}: missing required non-empty string 'type' in frontmatter.")
            continue

        concept_count += 1
        if "status" in fm:
            st = str(fm.get("status") or "").strip()
            if st not in allowed_statuses:
                errors.append(
                    f"{rel_path}: invalid status '{st}'; OKF v0.3 requires one of {sorted(allowed_statuses)}."
                )
            elif st == "stable":
                stable_concepts += 1
            elif st == "draft":
                draft_concepts += 1
            elif st == "deprecated":
                deprecated_concepts += 1
        else:
            stable_concepts += 1

        gen_by = ""
        gen_at = ""
        if "generated" in fm:
            gen = fm["generated"]
            if not isinstance(gen, dict) or not str(gen.get("by") or "").strip():
                errors.append(f"{rel_path}: 'generated' must be a mapping with non-empty 'by'.")
            else:
                gen_by = str(gen["by"]).strip()
                gen_at = str(gen.get("at") or "").strip()

        current_ver = False
        current_human_ver = False
        gen_ts_v = _parse_okf_utc_timestamp(gen_at) if gen_at else None
        if "verified" in fm:
            raw_v = fm["verified"]
            v_list = raw_v if isinstance(raw_v, list) else ([raw_v] if isinstance(raw_v, dict) else None)
            if v_list is None or not v_list:
                errors.append(f"{rel_path}: 'verified' must be a non-empty list or mapping of verification stamps.")
            else:
                for v_item in v_list:
                    if not isinstance(v_item, dict) or not str(v_item.get("by") or "").strip():
                        errors.append(f"{rel_path}: each 'verified' entry must define non-empty 'by'.")
                        continue
                    v_by = str(v_item["by"]).strip()
                    v_at = str(v_item.get("at") or "").strip()
                    v_ts_v = _parse_okf_utc_timestamp(v_at) if v_at else None
                    if not v_at or v_ts_v is None:
                        errors.append(f"{rel_path}: each 'verified' entry must define a valid ISO-8601 'at' timestamp.")
                        continue
                    if gen_by and v_by == gen_by:
                        errors.append(
                            f"{rel_path}: self-verification forbidden ('verified.by' == 'generated.by' == '{v_by}')."
                        )
                    elif v_by in {"enterprise-kg-ontology-fabric", "agent:enterprise-kg-ontology-fabric"} or v_by.startswith("enterprise-kg-ontology-fabric/"):
                        errors.append(
                            f"{rel_path}: exporter self-verification forbidden ('{v_by}')."
                        )
                    elif gen_ts_v is not None and v_ts_v < gen_ts_v:
                        warnings.append(
                            f"{rel_path}: stale verification ({v_at} < generated.at {gen_at})."
                        )
                    else:
                        current_ver = True
                        if v_by.startswith("human:"):
                            current_human_ver = True

        if current_human_ver:
            human_verified_concepts += 1
        elif not current_ver and gen_by:
            unverified_generated_concepts += 1

        if "sources" in fm:
            raw_s = fm["sources"]
            if not isinstance(raw_s, list):
                errors.append(f"{rel_path}: 'sources' must be a list.")
            else:
                for s_item in raw_s:
                    if isinstance(s_item, dict):
                        if not str(s_item.get("id") or "").strip() or not str(s_item.get("resource") or "").strip():
                            errors.append(f"{rel_path}: OKF v0.3 'sources' mapping requires 'id' and 'resource'.")
                    elif not isinstance(s_item, str) or not s_item.strip():
                        errors.append(f"{rel_path}: invalid entry in 'sources'.")

        if "relations" in fm and isinstance(fm["relations"], list):
            for r_item in fm["relations"]:
                if not isinstance(r_item, dict):
                    continue
                tgt = str(r_item.get("target") or "").strip()
                if not tgt or re.match(r"^[a-z][a-z0-9+.-]*://", tgt, re.I):
                    continue
                clean_tgt = tgt.split("#", 1)[0].split("?", 1)[0].strip()
                res_tgt = (
                    posixpath.normpath(clean_tgt.lstrip("/"))
                    if clean_tgt.startswith("/")
                    else posixpath.normpath(posixpath.join(src_dir, clean_tgt) if src_dir else clean_tgt)
                )
                if res_tgt not in norm_files:
                    errors.append(f"{rel_path}: broken relation target '{tgt}' (resolved '{res_tgt}').")

    return {
        "valid": len(errors) == 0,
        "okf_version": "0.3",
        "concept_files": concept_count,
        "stable_concepts": stable_concepts,
        "draft_concepts": draft_concepts,
        "deprecated_concepts": deprecated_concepts,
        "human_verified_concepts": human_verified_concepts,
        "unverified_generated_concepts": unverified_generated_concepts,
        "errors": errors,
        "warnings": warnings,
    }


def pack_okf_bundle_zip_bytes(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path in sorted(files.keys()):
            norm = _normalize_bundle_path(rel_path)
            zf.writestr(norm, files[norm].encode("utf-8"))
    return buf.getvalue()
