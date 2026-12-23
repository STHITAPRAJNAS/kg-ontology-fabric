from __future__ import annotations

import re
from dataclasses import dataclass, field

from .models import (
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    UpperOntologyCategory,
)


@dataclass(frozen=True)
class DomainRulePack:
    """
    Pluggable domain starter & heuristic fallback pack.

    `seeded_classes` and `seeded_relations` anchor the enterprise TBox with pre-approved
    standard domain concepts (e.g. Retail, Finance, Payments). LLM induction can propose
    additive classes and relations alongside a starter pack, and cannot rename, demote, or
    remove seeded classes.
    """

    name: str
    description: str
    class_discovery_rules: list[tuple[re.Pattern[str], str, UpperOntologyCategory, str]] = field(
        default_factory=list
    )
    nl_relation_patterns: list[tuple[re.Pattern[str], str, str, str]] = field(
        default_factory=list
    )
    # (keywords_any, canonical_predicate, domain_class, range_class, description, is_functional, is_transitive)
    text_relation_triggers: list[tuple[tuple[str, ...], str, str, str, str, bool, bool]] = field(
        default_factory=list
    )
    seeded_classes: tuple[OntologyClassDef, ...] = ()
    seeded_relations: tuple[OntologyRelationDef, ...] = ()


CLOUD_SRE_DOMAIN_PACK = DomainRulePack(
    name="cloud_sre",
    description=(
        "Built-in enterprise Cloud Infrastructure, SRE, FinOps, SecOps, Compliance, "
        "and General Knowledge heuristic fallback pack."
    ),
    class_discovery_rules=[
        (
            re.compile(
                r"\b(microservice|cloud\s*service|backend\s*service|service\s*component|api\s*gateway|payment\s*router|workload)\b",
                re.I,
            ),
            "Microservice",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Deployable software microservice, API gateway, or backend workload",
        ),
        (
            re.compile(
                r"\b(database\s*cluster|aurora(?:[\-\s][a-z0-9]+)*|postgres(?:ql)?|pgvector|datastore|neptune|neo4j|redis|kafka|data\s*warehouse|graph\s*database|relational\s*database|vector\s*database|database\s*management\s*system)\b",
                re.I,
            ),
            "DatabaseCluster",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Stateful database, vector store, streaming platform, or graph storage cluster",
        ),
        (
            re.compile(
                r"\b(compliance\s*standard|regulatory\s*policy|pci[\-\s]*dss|gdpr[\-\s]*article|soc2[\-\s]*control|hipaa[\-\s]*rule|iso[\-\s]*27001)\b",
                re.I,
            ),
            "ComplianceStandard",
            UpperOntologyCategory.POLICY_OR_STANDARD,
            "Regulatory standard, compliance mandate, or security policy framework",
        ),
        (
            re.compile(
                r"\b(cost\s*center|budget\s*unit|finops\s*allocation|chargeback\s*code|cc[\-\s]*\d{3})\b",
                re.I,
            ),
            "CostCenter",
            UpperOntologyCategory.METRIC_OR_FINANCIAL,
            "Financial cost center or FinOps budget allocation unit",
        ),
        (
            re.compile(
                r"\b(cloud\s*region|availability\s*zone|us\-east\-\d|us\-west\-\d|eu\-central\-\d|eu\-west\-\d|ap\-northeast\-\d)\b",
                re.I,
            ),
            "CloudRegion",
            UpperOntologyCategory.LOCATION_OR_REGION,
            "Geographical cloud hosting region or datacenter zone",
        ),
        (
            re.compile(
                r"\b(engineering\s*team|sre\s*squad|platform\s*team|steward\s*org|owner\s*group|secops\s*team|finops\s*desk)\b",
                re.I,
            ),
            "EngineeringTeam",
            UpperOntologyCategory.ACTOR_OR_ORG,
            "Organizational team, squad, or operational owner",
        ),
        (
            re.compile(
                r"\b(security\s*incident|production\s*outage|sev[12]\s*incident|inc[\-\s]*\d{4}|failover\s*event)\b",
                re.I,
            ),
            "OperationalIncident",
            UpperOntologyCategory.PROCESS_OR_EVENT,
            "Production outage, security incident, or failover event",
        ),
        (
            re.compile(r"\b(cve[\-\s]*\d{4}[\-\s]*\d{3,6}|zero[\-\s]*day|vulnerability)\b", re.I),
            "SecurityVulnerability",
            UpperOntologyCategory.PROCESS_OR_EVENT,
            "Tracked security vulnerability or CVE advisory",
        ),
        (
            re.compile(
                r"\b(waf\s*rule|security\s*control|iam\s*policy|kms\s*key|firewall\s*rule|shield\s*rule)\b",
                re.I,
            ),
            "SecurityControl",
            UpperOntologyCategory.POLICY_OR_STANDARD,
            "Preventive or detective security mitigation control",
        ),
        (
            re.compile(r"\b(enterprise\s*customer|vip\s*account|client\s*tenant|strategic\s*account)\b", re.I),
            "EnterpriseCustomer",
            UpperOntologyCategory.ACTOR_OR_ORG,
            "External enterprise customer or strategic client account",
        ),
        (
            re.compile(r"\b(sla\s*tier|uptime\s*contract|service\s*level\s*agreement|rto\s*target)\b", re.I),
            "SLAContract",
            UpperOntologyCategory.POLICY_OR_STANDARD,
            "Contractual SLA availability or recovery obligation",
        ),
        (
            re.compile(
                r"\b(kubernetes|docker|prometheus|terraform|envoy|grpc|open\s*telemetry|apache\s+kafka|redis|langchain|llamaindex|cloud\s*native)\b",
                re.I,
            ),
            "SoftwarePlatform",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Open-source or cloud-native software platform, framework, or runtime",
        ),
        (
            re.compile(
                r"\b(python|go\s+programming|rust\s+programming|c\+\+|java\s+programming|typescript|programming\s+language)\b",
                re.I,
            ),
            "ProgrammingLanguage",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Programming language used to implement systems or SDKs",
        ),
        (
            re.compile(
                r"\b(cypher|sparql|graphql|sql|owl|shacl|rdf|model\s+context\s+protocol|query\s+language|semantic\s+web)\b",
                re.I,
            ),
            "QueryLanguageOrProtocol",
            UpperOntologyCategory.POLICY_OR_STANDARD,
            "Query language, ontology standard, or interoperability protocol",
        ),
        (
            re.compile(
                r"\b(large\s+language\s+model|retrieval[\-\s]augmented\s+generation|knowledge\s+graph|transformer|vector\s+embedding|word\s+embedding|ontology)\b",
                re.I,
            ),
            "AIConcept",
            UpperOntologyCategory.DATA_OR_ARTIFACT,
            "Artificial intelligence, knowledge representation, or retrieval concept",
        ),
        (
            re.compile(
                r"\b(google|amazon\s+web\s+services|microsoft|openai|anthropic|linux\s+foundation|cncf|w3c|apache\s+software\s+foundation|university\s+of\s+california|meta\s+ai)\b",
                re.I,
            ),
            "OrganizationOrFoundation",
            UpperOntologyCategory.ACTOR_OR_ORG,
            "Company, standards body, research lab, or open-source foundation",
        ),
    ],
    text_relation_triggers=[
        (
            ("depends on", "calls upstream", "requires service", "backed by", "connects to"),
            "DEPENDS_ON",
            "CloudService",
            "DatabaseCluster",
            "Runtime or storage dependency",
            False,
            True,
        ),
        (
            ("deployed in", "hosted in", "primary region", "runs in region", "failover to", "failed over to"),
            "DEPLOYED_IN_PRIMARY",
            "CloudService",
            "CloudRegion",
            "Active primary deployment region",
            True,
            False,
        ),
        (
            ("cost center", "allocated to", "owned by primary", "funded by", "cc-"),
            "OWNED_BY_PRIMARY",
            "CloudService",
            "CostCenter",
            "Primary financial cost center allocation",
            True,
            False,
        ),
        (
            ("maintained by", "operated by", "sre squad", "stewarded by"),
            "MAINTAINED_BY_TEAM",
            "CloudService",
            "EngineeringTeam",
            "Engineering squad maintaining the asset",
            False,
            False,
        ),
        (
            ("governed by", "complies with", "subject to", "regulated by", "audited under"),
            "GOVERNED_BY",
            "DatabaseCluster",
            "ComplianceStandard",
            "Regulatory or compliance governance relationship",
            False,
            False,
        ),
        (
            ("affects", "impacts", "exposes", "degrades"),
            "AFFECTS_ASSET",
            "SecurityVulnerability",
            "CloudService",
            "Vulnerability or incident blast-radius impact",
            False,
            False,
        ),
        (
            ("mitigated by", "remediated by", "blocked by", "shielded by"),
            "MITIGATED_BY_CONTROL",
            "SecurityVulnerability",
            "SecurityControl",
            "Security control mitigating a threat or CVE",
            False,
            False,
        ),
        (
            ("subscribes to", "contracted under", "sla", "vip account"),
            "SUBSCRIBES_TO_SLA",
            "EnterpriseCustomer",
            "CloudService",
            "Customer subscription or SLA dependency on service",
            False,
            False,
        ),
        (
            ("created by", "developed by", "designed by", "founded by", "maintained by", "standardized by", "introduced by", "published by"),
            "DEVELOPED_BY",
            "SoftwarePlatform",
            "OrganizationOrFoundation",
            "Creator, maintainer, or standards organization behind a technology",
            False,
            False,
        ),
        (
            ("written in", "implemented in", "built with", "programmed in"),
            "WRITTEN_IN",
            "SoftwarePlatform",
            "ProgrammingLanguage",
            "Implementation programming language of a system or platform",
            False,
            False,
        ),
        (
            ("supports", "uses", "integrates with", "queried using", "compatible with", "extends", "built on"),
            "USES_TECHNOLOGY",
            "SoftwarePlatform",
            "QueryLanguageOrProtocol",
            "Protocol, query language, standard, or technology dependency",
            False,
            False,
        ),
        (
            ("part of", "hosted by", "donated to", "graduated from", "incubated at"),
            "HOSTED_BY_ORG",
            "SoftwarePlatform",
            "OrganizationOrFoundation",
            "Foundation or umbrella organization stewarding a project",
            False,
            False,
        ),
    ],
)


GENERIC_DOMAIN_PACK = DomainRulePack(
    name="generic",
    description=(
        "Domain-neutral fallback pack (organizations, standards/policies, locations, concepts, "
        "and generic relationships). Ideal for Healthcare, Legal, Finance, or LLM-first deployments."
    ),
    class_discovery_rules=[
        (
            re.compile(r"\b(organization|company|institution|foundation|committee|department|agency|hospital|bank)\b", re.I),
            "Organization",
            UpperOntologyCategory.ACTOR_OR_ORG,
            "Organization, institution, company, or department",
        ),
        (
            re.compile(r"\b(policy|standard|regulation|statute|guideline|protocol|contract|agreement)\b", re.I),
            "PolicyOrStandard",
            UpperOntologyCategory.POLICY_OR_STANDARD,
            "Policy, regulation, guideline, or formal standard",
        ),
        (
            re.compile(r"\b(system|platform|application|device|instrument|repository|database)\b", re.I),
            "SystemAsset",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Technical system, application, device, or data repository",
        ),
        (
            re.compile(r"\b(region|country|facility|jurisdiction|site|campus|location)\b", re.I),
            "Location",
            UpperOntologyCategory.LOCATION_OR_REGION,
            "Geographical region, jurisdiction, or physical facility",
        ),
        (
            re.compile(r"\b(event|incident|audit|review|release|trial|milestone)\b", re.I),
            "Event",
            UpperOntologyCategory.PROCESS_OR_EVENT,
            "Discrete event, incident, audit, or milestone",
        ),
    ],
    text_relation_triggers=[
        (
            ("governed by", "regulated by", "complies with", "subject to"),
            "GOVERNED_BY",
            "SystemAsset",
            "PolicyOrStandard",
            "Governance or regulatory compliance relationship",
            False,
            False,
        ),
        (
            ("depends on", "requires", "uses", "integrates with"),
            "DEPENDS_ON",
            "SystemAsset",
            "SystemAsset",
            "Dependency relationship between assets or concepts",
            False,
            True,
        ),
        (
            ("developed by", "operated by", "owned by", "managed by", "maintained by"),
            "MANAGED_BY",
            "SystemAsset",
            "Organization",
            "Stewardship or operational ownership",
            False,
            False,
        ),
        (
            ("located in", "hosted in", "operates in", "deployed in"),
            "LOCATED_IN",
            "SystemAsset",
            "Location",
            "Geographical or jurisdictional location",
            False,
            False,
        ),
    ],
)


DATA_CATALOG_DOMAIN_PACK = DomainRulePack(
    name="data_catalog",
    description=(
        "Enterprise Data Platform & Semantic Layer pack for Databricks Unity Catalog, "
        "Snowflake INFORMATION_SCHEMA / ACCOUNT_USAGE, and dbt models (schemas, tables, "
        "columns, foreign-key joins, lineage, certified metrics, and business glossary terms)."
    ),
    class_discovery_rules=[
        (
            re.compile(r"\b(unity\s*catalog|data\s*catalog|snowflake\s*database|catalog)\b", re.I),
            "DataCatalog",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Top-level data platform catalog or database container (Databricks Unity Catalog / Snowflake DB)",
        ),
        (
            re.compile(r"\b(data\s*schema|database\s*schema|namespace|medallion\s*(?:bronze|silver|gold))\b", re.I),
            "DataSchema",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Logical database or lakehouse schema grouping tables and views",
        ),
        (
            re.compile(r"\b(delta\s*table|iceberg\s*table|data\s*table|materialized\s*view|dbt\s*model|fact\s*table|dimension\s*table)\b", re.I),
            "DataTable",
            UpperOntologyCategory.DATA_OR_ARTIFACT,
            "Structured table, view, Delta/Iceberg asset, or dbt model in a data platform",
        ),
        (
            re.compile(r"\b(data\s*column|table\s*column|primary\s*key|foreign\s*key|attribute\s*column)\b", re.I),
            "DataColumn",
            UpperOntologyCategory.DATA_OR_ARTIFACT,
            "Typed column or field belonging to a structured DataTable",
        ),
        (
            re.compile(r"\b(metric\s*definition|kpi|business\s*metric|revenue\s*metric|semantic\s*metric)\b", re.I),
            "MetricDefinition",
            UpperOntologyCategory.METRIC_OR_FINANCIAL,
            "Certified analytical KPI or semantic-layer metric formula",
        ),
        (
            re.compile(r"\b(business\s*term|glossary\s*term|canonical\s*concept|semantic\s*term)\b", re.I),
            "BusinessTerm",
            UpperOntologyCategory.DATA_OR_ARTIFACT,
            "Certified enterprise business glossary concept mapped to SQL tables/columns",
        ),
        (
            re.compile(r"\b(data\s*pipeline|etl\s*job|elt\s*pipeline|lakeflow\s*job|spark\s*job|dbt\s*run|snowflake\s*task)\b", re.I),
            "DataPipeline",
            UpperOntologyCategory.PROCESS_OR_EVENT,
            "Automated data transformation pipeline, Lakeflow job, or dbt DAG",
        ),
    ],
    text_relation_triggers=[
        (
            ("contains schema", "owns schema"),
            "CONTAINS_SCHEMA",
            "DataCatalog",
            "DataSchema",
            "Catalog-to-schema containment hierarchy",
            False,
            False,
        ),
        (
            ("contains table", "holds table", "defines model"),
            "CONTAINS_TABLE",
            "DataSchema",
            "DataTable",
            "Schema-to-table containment hierarchy",
            False,
            False,
        ),
        (
            ("has column", "includes column"),
            "HAS_COLUMN",
            "DataTable",
            "DataColumn",
            "Table-to-column schema membership",
            False,
            False,
        ),
        (
            ("joins with", "foreign key", "references table"),
            "JOINS_WITH",
            "DataTable",
            "DataTable",
            "Verified SQL foreign-key or semantic join relationship between tables",
            False,
            False,
        ),
        (
            ("derived from", "upstream table", "built from", "transforms from"),
            "DERIVED_FROM",
            "DataTable",
            "DataTable",
            "Transitive data lineage relationship from upstream source to downstream table",
            False,
            True,
        ),
        (
            ("measures metric", "computes kpi", "defines metric"),
            "MEASURES_METRIC",
            "DataTable",
            "MetricDefinition",
            "Table or view computing a certified business metric",
            False,
            False,
        ),
        (
            ("maps to term", "certified term", "glossary term"),
            "MAPS_TO_TERM",
            "DataColumn",
            "BusinessTerm",
            "Mapping from physical column/table to certified business glossary term",
            False,
            False,
        ),
        (
            ("sourced from service", "written by service", "populated by"),
            "SOURCED_FROM_SERVICE",
            "DataTable",
            "CloudService",
            "Cross-plane bridge linking a warehouse table to its upstream operational microservice",
            False,
            False,
        ),
    ],
)


UNIFIED_ENTERPRISE_DOMAIN_PACK = DomainRulePack(
    name="unified",
    description=(
        "One-stop enterprise pack unifying Cloud/SRE/SecOps/Compliance prose with "
        "Databricks Unity Catalog, Snowflake, and dbt structured metadata."
    ),
    class_discovery_rules=[
        *CLOUD_SRE_DOMAIN_PACK.class_discovery_rules,
        *DATA_CATALOG_DOMAIN_PACK.class_discovery_rules,
    ],
    nl_relation_patterns=[
        *CLOUD_SRE_DOMAIN_PACK.nl_relation_patterns,
        *DATA_CATALOG_DOMAIN_PACK.nl_relation_patterns,
    ],
    text_relation_triggers=[
        *CLOUD_SRE_DOMAIN_PACK.text_relation_triggers,
        *DATA_CATALOG_DOMAIN_PACK.text_relation_triggers,
    ],
)


def _seed_cls(
    class_name: str,
    upper_category: UpperOntologyCategory,
    description: str,
    *,
    domain_path: str,
    synonyms: list[str] | None = None,
    external_ref: str = "",
) -> OntologyClassDef:
    return OntologyClassDef(
        class_name=class_name,
        upper_category=upper_category,
        domain_path=domain_path,
        description=description,
        external_ref=external_ref,
        synonyms=list(synonyms or []),
        confidence=1.0,
        status=OntologyStatus.APPROVED,
    )


def _seed_rel(
    predicate: str,
    domain_classes: list[str],
    range_classes: list[str],
    description: str,
    *,
    domain_path: str,
    is_functional: bool = False,
    is_transitive: bool = False,
) -> OntologyRelationDef:
    return OntologyRelationDef(
        predicate=predicate,
        domain_path=domain_path,
        domain_classes=domain_classes,
        range_classes=range_classes,
        description=description,
        is_functional=is_functional,
        is_transitive=is_transitive,
        confidence=1.0,
        status=OntologyStatus.APPROVED,
    )


RETAIL_DOMAIN_PACK = DomainRulePack(
    name="retail",
    description=(
        "Enterprise Retail & Omnichannel Merchandising starter pack covering products, stores, "
        "fulfillment centers, suppliers, vendor rebates, promotions, returns, and retail KPIs."
    ),
    class_discovery_rules=[
        (
            re.compile(r"\b(sku|product\s*sku|merchandise\s*item|catalog\s*item)\b", re.I),
            "ProductSKU",
            UpperOntologyCategory.DATA_OR_ARTIFACT,
            "Sellable retail product SKU or catalog item",
        ),
        (
            re.compile(r"\b(retail\s*store|store\s*location|flagship\s*store|brick[\-\s]and[\-\s]mortar)\b", re.I),
            "StoreLocation",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Physical or omnichannel retail store location",
        ),
        (
            re.compile(r"\b(distribution\s*center|fulfillment\s*center|regional\s*warehouse)\b", re.I),
            "DistributionCenter",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Regional retail warehouse or fulfillment center",
        ),
        (
            re.compile(r"\b(vendor\s*rebate|rebate\s*agreement|co[\-\s]op\s*allowance)\b", re.I),
            "VendorRebateAgreement",
            UpperOntologyCategory.POLICY_OR_STANDARD,
            "Commercial supplier volume rebate or trade allowance agreement",
        ),
        (
            re.compile(r"\b(sell[\-\s]through|gross\s*margin|inventory\s*turnover|net\s*merchandise\s*revenue)\b", re.I),
            "RetailMetric",
            UpperOntologyCategory.METRIC_OR_FINANCIAL,
            "Governed retail merchandising or inventory KPI",
        ),
    ],
    text_relation_triggers=[
        (
            ("supplied by", "sourced from vendor", "manufactured by"),
            "SUPPLIED_BY",
            "ProductSKU",
            "Supplier",
            "Links a retail product SKU to its vendor or supplier",
            False,
            False,
        ),
        (
            ("stocked at", "replenished from", "fulfilled by"),
            "STOCKED_AT",
            "ProductSKU",
            "DistributionCenter",
            "Links a product SKU or store order to its stocking facility",
            False,
            False,
        ),
        (
            ("governed by", "eligible under", "subject to policy"),
            "GOVERNED_BY",
            "OrderFulfillment",
            "ReturnPolicy",
            "Links a retail process or system to a governing retail policy",
            False,
            False,
        ),
    ],
    seeded_classes=(
        _seed_cls("OrderFulfillment", UpperOntologyCategory.PROCESS_OR_EVENT, "Customer order picking, packing, and last-mile fulfillment process.", domain_path="retail"),
        _seed_cls("Replenishment", UpperOntologyCategory.PROCESS_OR_EVENT, "Automated store and distribution-center inventory replenishment cycle.", domain_path="retail"),
        _seed_cls("PromotionalCampaign", UpperOntologyCategory.PROCESS_OR_EVENT, "Time-bounded seasonal promotion or loyalty campaign.", domain_path="retail"),
        _seed_cls("MarkdownEvent", UpperOntologyCategory.PROCESS_OR_EVENT, "Clearance or promotional price markdown event.", domain_path="retail"),
        _seed_cls("CustomerReturn", UpperOntologyCategory.PROCESS_OR_EVENT, "Post-purchase merchandise return or exchange event.", domain_path="retail"),
        _seed_cls("InventoryAudit", UpperOntologyCategory.PROCESS_OR_EVENT, "Cycle count or physical inventory Shrinkage verification audit.", domain_path="retail"),
        _seed_cls("Supplier", UpperOntologyCategory.ACTOR_OR_ORG, "Wholesale vendor, brand manufacturer, or merchandise supplier.", domain_path="retail", synonyms=["Vendor"]),
        _seed_cls("RetailCustomer", UpperOntologyCategory.ACTOR_OR_ORG, "Consumer loyalty member or retail shopper.", domain_path="retail"),
        _seed_cls("MerchandisingTeam", UpperOntologyCategory.ACTOR_OR_ORG, "Category management, buying, or assortment planning team.", domain_path="retail"),
        _seed_cls("Carrier", UpperOntologyCategory.ACTOR_OR_ORG, "Freight or parcel logistics carrier.", domain_path="retail"),
        _seed_cls("StoreLocation", UpperOntologyCategory.SYSTEM_OR_ASSET, "Physical retail storefront or store fulfillment node.", domain_path="retail", external_ref="https://schema.org/Store"),
        _seed_cls("DistributionCenter", UpperOntologyCategory.SYSTEM_OR_ASSET, "Regional warehouse or e-commerce fulfillment center.", domain_path="retail", synonyms=["FulfillmentCenter"]),
        _seed_cls("OrderManagementSystem", UpperOntologyCategory.SYSTEM_OR_ASSET, "Distributed order management and inventory allocation platform.", domain_path="retail", synonyms=["OMS"]),
        _seed_cls("PointOfSaleSystem", UpperOntologyCategory.SYSTEM_OR_ASSET, "In-store checkout and register transaction system.", domain_path="retail", synonyms=["POS"]),
        _seed_cls("WarehouseManagementSystem", UpperOntologyCategory.SYSTEM_OR_ASSET, "Warehouse bin, receiving, and wave-picking execution system.", domain_path="retail", synonyms=["WMS"]),
        _seed_cls("AssortmentPolicy", UpperOntologyCategory.POLICY_OR_STANDARD, "Store cluster assortment and planogram allocation standard.", domain_path="retail"),
        _seed_cls("ReturnPolicy", UpperOntologyCategory.POLICY_OR_STANDARD, "Customer return window, restocking, and refund eligibility policy.", domain_path="retail"),
        _seed_cls("VendorRebateAgreement", UpperOntologyCategory.POLICY_OR_STANDARD, "Contractual supplier volume rebate or markdown allowance schedule.", domain_path="retail"),
        _seed_cls("PricingRule", UpperOntologyCategory.POLICY_OR_STANDARD, "Minimum advertised price, margin floor, or dynamic pricing rule.", domain_path="retail"),
        _seed_cls("ProductSKU", UpperOntologyCategory.DATA_OR_ARTIFACT, "Master product SKU record in the merchandise catalog.", domain_path="retail", external_ref="https://schema.org/Product", synonyms=["SKU"]),
        _seed_cls("ProductCategory", UpperOntologyCategory.DATA_OR_ARTIFACT, "Merchandise hierarchy department, class, or subclass.", domain_path="retail"),
        _seed_cls("PurchaseOrder", UpperOntologyCategory.DATA_OR_ARTIFACT, "Committed replenishment purchase order issued to a supplier.", domain_path="retail", external_ref="https://schema.org/Order"),
        _seed_cls("InventoryLedger", UpperOntologyCategory.DATA_OR_ARTIFACT, "Perpetual on-hand, in-transit, and reserved stock ledger.", domain_path="retail"),
        _seed_cls("RetailMetric", UpperOntologyCategory.METRIC_OR_FINANCIAL, "Governed retail KPI such as Net Merchandise Revenue, Gross Margin, or Sell-Through Rate.", domain_path="retail"),
    ),
    seeded_relations=(
        _seed_rel("SUPPLIED_BY", ["ProductSKU", "PurchaseOrder"], ["Supplier"], "Links a SKU or purchase order to its vendor.", domain_path="retail"),
        _seed_rel("STOCKED_AT", ["ProductSKU", "InventoryLedger"], ["StoreLocation", "DistributionCenter"], "Stocking or fulfillment location relationship.", domain_path="retail"),
        _seed_rel("DEPENDS_ON", ["OrderManagementSystem", "PointOfSaleSystem"], ["WarehouseManagementSystem", "InventoryLedger"], "Operational runtime dependency between retail systems.", domain_path="retail", is_transitive=True),
        _seed_rel("GOVERNED_BY", ["OrderFulfillment", "CustomerReturn", "PurchaseOrder"], ["ReturnPolicy", "VendorRebateAgreement", "PricingRule", "AssortmentPolicy"], "Governing retail policy or supplier agreement.", domain_path="retail"),
    ),
)


FINANCE_DOMAIN_PACK = DomainRulePack(
    name="finance",
    description=(
        "Enterprise Corporate Finance, Accounting & Treasury starter pack anchored on FIBO "
        "legal entities and accounts, general ledger close, revenue recognition, and financial metrics."
    ),
    class_discovery_rules=[
        (
            re.compile(r"\b(general\s*ledger|gl\s*system|subledger)\b", re.I),
            "GeneralLedger",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Core enterprise general ledger or accounting subledger",
        ),
        (
            re.compile(r"\b(journal\s*entry|accrual\s*entry|adjusting\s*entry)\b", re.I),
            "JournalEntry",
            UpperOntologyCategory.DATA_OR_ARTIFACT,
            "Double-entry accounting journal record posted to the general ledger",
        ),
        (
            re.compile(r"\b(accounting\s*policy|asc\s*606|ifrs\s*15|revenue\s*recognition\s*policy)\b", re.I),
            "AccountingPolicy",
            UpperOntologyCategory.POLICY_OR_STANDARD,
            "GAAP/IFRS accounting standard or corporate recognition policy",
        ),
        (
            re.compile(r"\b(ebitda|net\s*revenue|operating\s*margin|free\s*cash\s*flow)\b", re.I),
            "FinancialMetric",
            UpperOntologyCategory.METRIC_OR_FINANCIAL,
            "Governed financial reporting metric or KPI",
        ),
    ],
    text_relation_triggers=[
        (
            ("posts to", "recorded in ledger", "booked to"),
            "POSTS_TO_LEDGER",
            "JournalEntry",
            "GeneralLedger",
            "Posts an accounting entry into a general ledger or account",
            False,
            False,
        ),
        (
            ("governed by", "recognized under", "complies with"),
            "GOVERNED_BY",
            "RevenueRecognition",
            "AccountingPolicy",
            "Governing accounting standard or internal control",
            False,
            False,
        ),
    ],
    seeded_classes=(
        _seed_cls("FiscalClose", UpperOntologyCategory.PROCESS_OR_EVENT, "Monthly, quarterly, or annual financial period close process.", domain_path="finance"),
        _seed_cls("JournalPosting", UpperOntologyCategory.PROCESS_OR_EVENT, "Validation and posting of accounting journal entries.", domain_path="finance"),
        _seed_cls("RevenueRecognition", UpperOntologyCategory.PROCESS_OR_EVENT, "ASC 606 / IFRS 15 contract revenue recognition event.", domain_path="finance"),
        _seed_cls("BudgetForecast", UpperOntologyCategory.PROCESS_OR_EVENT, "FP&A rolling forecast or annual operating budget cycle.", domain_path="finance"),
        _seed_cls("ExternalAudit", UpperOntologyCategory.PROCESS_OR_EVENT, "Statutory financial statement or SOX internal control audit.", domain_path="finance"),
        _seed_cls("VarianceReconciliation", UpperOntologyCategory.PROCESS_OR_EVENT, "Subledger-to-general-ledger balance reconciliation process.", domain_path="finance"),
        _seed_cls(
            "LegalEntity",
            UpperOntologyCategory.ACTOR_OR_ORG,
            "Incorporated subsidiary or reporting legal entity.",
            domain_path="finance",
            external_ref="https://spec.edmcouncil.org/fibo/ontology/BE/LegalEntities/LegalPersons/LegalEntity",
        ),
        _seed_cls("Counterparty", UpperOntologyCategory.ACTOR_OR_ORG, "Contractual financial counterparty, debtor, or creditor.", domain_path="finance"),
        _seed_cls(
            "FinancialInstitution",
            UpperOntologyCategory.ACTOR_OR_ORG,
            "Regulated depository, custodial, or treasury banking institution.",
            domain_path="finance",
            external_ref="https://spec.edmcouncil.org/fibo/ontology/FBC/FunctionalEntities/FinancialServicesEntities/FinancialInstitution",
        ),
        _seed_cls("AccountingTeam", UpperOntologyCategory.ACTOR_OR_ORG, "Controllership, treasury, or FP&A stewardship team.", domain_path="finance"),
        _seed_cls("GeneralLedger", UpperOntologyCategory.SYSTEM_OR_ASSET, "Authoritative double-entry general ledger system of record.", domain_path="finance"),
        _seed_cls("ChartOfAccounts", UpperOntologyCategory.SYSTEM_OR_ASSET, "Structured hierarchy of general ledger accounts.", domain_path="finance"),
        _seed_cls(
            "FinancialAccount",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "General ledger, treasury, or custodial financial account.",
            domain_path="finance",
            external_ref="https://spec.edmcouncil.org/fibo/ontology/FBC/ProductsAndServices/ClientsAndAccounts/Account",
        ),
        _seed_cls("ERPSystem", UpperOntologyCategory.SYSTEM_OR_ASSET, "Enterprise resource planning and financial accounting platform.", domain_path="finance"),
        _seed_cls("TreasuryWorkstation", UpperOntologyCategory.SYSTEM_OR_ASSET, "Cash positioning, liquidity, and FX management system.", domain_path="finance"),
        _seed_cls("AccountingPolicy", UpperOntologyCategory.POLICY_OR_STANDARD, "Authoritative GAAP/IFRS accounting or revenue recognition policy.", domain_path="finance"),
        _seed_cls("InternalControl", UpperOntologyCategory.POLICY_OR_STANDARD, "SOX financial reporting control or segregation-of-duties rule.", domain_path="finance"),
        _seed_cls("TaxRegulation", UpperOntologyCategory.POLICY_OR_STANDARD, "Direct, indirect, or withholding tax statutory rule.", domain_path="finance"),
        _seed_cls("ApprovalMatrix", UpperOntologyCategory.POLICY_OR_STANDARD, "Delegation-of-authority and expenditure sign-off threshold matrix.", domain_path="finance"),
        _seed_cls("JournalEntry", UpperOntologyCategory.DATA_OR_ARTIFACT, "Balanced debit/credit accounting journal voucher.", domain_path="finance"),
        _seed_cls("FinancialStatement", UpperOntologyCategory.DATA_OR_ARTIFACT, "Balance sheet, income statement, or cash-flow report.", domain_path="finance"),
        _seed_cls("InvoiceDocument", UpperOntologyCategory.DATA_OR_ARTIFACT, "Accounts receivable or accounts payable commercial invoice.", domain_path="finance"),
        _seed_cls("TrialBalance", UpperOntologyCategory.DATA_OR_ARTIFACT, "Period-end unadjusted or adjusted account trial balance.", domain_path="finance"),
        _seed_cls("FinancialMetric", UpperOntologyCategory.METRIC_OR_FINANCIAL, "Certified financial KPI such as Net Revenue, EBITDA, or Operating Margin.", domain_path="finance"),
        _seed_cls("CostCenter", UpperOntologyCategory.METRIC_OR_FINANCIAL, "Organizational cost allocation and budget tracking unit.", domain_path="finance"),
    ),
    seeded_relations=(
        _seed_rel("POSTS_TO_LEDGER", ["JournalEntry", "InvoiceDocument"], ["GeneralLedger", "FinancialAccount"], "Posts accounting entries to a ledger or account.", domain_path="finance"),
        _seed_rel("OWNED_BY_ENTITY", ["FinancialAccount", "CostCenter"], ["LegalEntity"], "Legal entity ownership of an account or cost center.", domain_path="finance", is_functional=True),
        _seed_rel("DEPENDS_ON", ["GeneralLedger", "TreasuryWorkstation"], ["ERPSystem"], "System integration dependency across financial platforms.", domain_path="finance", is_transitive=True),
        _seed_rel("GOVERNED_BY", ["FiscalClose", "RevenueRecognition", "JournalPosting"], ["AccountingPolicy", "InternalControl", "TaxRegulation"], "Governing accounting standard or internal control.", domain_path="finance"),
    ),
)


PAYMENTS_DOMAIN_PACK = DomainRulePack(
    name="payments",
    description=(
        "ISO 20022 & FIBO starter pack for payment processing, clearing, settlement, "
        "refunds, reversals, chargebacks, disputes, schemes, and payment policies."
    ),
    seeded_classes=(
        _seed_cls("Payment", UpperOntologyCategory.PROCESS_OR_EVENT, "End-to-end transfer of monetary value between payer and payee.", domain_path="finance/payments"),
        _seed_cls(
            "PaymentInstruction",
            UpperOntologyCategory.PROCESS_OR_EVENT,
            "ISO 20022 payment initiation or interbank credit transfer instruction.",
            domain_path="finance/payments",
            external_ref="urn:iso:std:iso:20022:tech:xsd:pacs.008",
        ),
        _seed_cls("Clearing", UpperOntologyCategory.PROCESS_OR_EVENT, "Transmission, reconciliation, and netting of payment orders prior to settlement.", domain_path="finance/payments"),
        _seed_cls("Settlement", UpperOntologyCategory.PROCESS_OR_EVENT, "Discharge of monetary obligations between institutions across settlement accounts.", domain_path="finance/payments"),
        _seed_cls("Refund", UpperOntologyCategory.PROCESS_OR_EVENT, "Merchant-initiated return of settled funds to the payer.", domain_path="finance/payments"),
        _seed_cls("Reversal", UpperOntologyCategory.PROCESS_OR_EVENT, "Cancellation or voiding of an authorization or unsettled payment instruction.", domain_path="finance/payments"),
        _seed_cls("Chargeback", UpperOntologyCategory.PROCESS_OR_EVENT, "Issuer-initiated forced reversal of a disputed card or scheme transaction.", domain_path="finance/payments"),
        _seed_cls("Dispute", UpperOntologyCategory.PROCESS_OR_EVENT, "Formal claim challenging the validity, amount, or fulfillment of a payment.", domain_path="finance/payments"),
        _seed_cls("Party", UpperOntologyCategory.ACTOR_OR_ORG, "Debtor, creditor, or initiating party in a payment lifecycle.", domain_path="finance/payments"),
        _seed_cls(
            "FinancialInstitution",
            UpperOntologyCategory.ACTOR_OR_ORG,
            "Regulated acquiring, issuing, or clearing financial institution.",
            domain_path="finance/payments",
            external_ref="https://spec.edmcouncil.org/fibo/ontology/FBC/FunctionalEntities/FinancialServicesEntities/FinancialInstitution",
        ),
        _seed_cls("Merchant", UpperOntologyCategory.ACTOR_OR_ORG, "Commercial seller accepting payments under a scheme or acquirer agreement.", domain_path="finance/payments"),
        _seed_cls(
            "Account",
            UpperOntologyCategory.SYSTEM_OR_ASSET,
            "Deposit, settlement, merchant, or funding account.",
            domain_path="finance/payments",
            external_ref="https://spec.edmcouncil.org/fibo/ontology/FBC/ProductsAndServices/ClientsAndAccounts/Account",
        ),
        _seed_cls("PaymentScheme", UpperOntologyCategory.SYSTEM_OR_ASSET, "Card network, ACH, or instant payment rail rulebook and network.", domain_path="finance/payments"),
        _seed_cls("PaymentSystem", UpperOntologyCategory.SYSTEM_OR_ASSET, "Operational gateway, switch, or clearing and settlement platform.", domain_path="finance/payments"),
        _seed_cls("Mandate", UpperOntologyCategory.POLICY_OR_STANDARD, "Standing authorization granted by a debtor for recurring or direct-debit pulls.", domain_path="finance/payments"),
        _seed_cls("PaymentPolicy", UpperOntologyCategory.POLICY_OR_STANDARD, "Scheme rule, settlement cutoff, reserve, or dispute handling policy.", domain_path="finance/payments"),
        _seed_cls(
            "PaymentMessage",
            UpperOntologyCategory.DATA_OR_ARTIFACT,
            "Structured ISO 20022 or scheme clearing/settlement payload.",
            domain_path="finance/payments",
            external_ref="urn:iso:std:iso:20022:tech:xsd:pacs.008",
        ),
        _seed_cls("PaymentMetric", UpperOntologyCategory.METRIC_OR_FINANCIAL, "Governed payment KPI such as Authorization Rate, Chargeback Ratio, or Settled Volume.", domain_path="finance/payments"),
    ),
    seeded_relations=(
        _seed_rel("CLEARED_THROUGH", ["Payment", "PaymentInstruction"], ["PaymentScheme", "PaymentSystem"], "Routes a payment through a clearing scheme or system.", domain_path="finance/payments"),
        _seed_rel("SETTLES_INTO", ["Settlement", "Payment"], ["Account"], "Credits or debits a settlement or funding account.", domain_path="finance/payments"),
        _seed_rel("GOVERNED_BY", ["Payment", "Chargeback", "Refund"], ["PaymentPolicy", "Mandate"], "Governing payment policy or debtor mandate.", domain_path="finance/payments"),
    ),
)


BUILTIN_DOMAIN_PACKS: dict[str, DomainRulePack] = {
    "cloud_sre": CLOUD_SRE_DOMAIN_PACK,
    "generic": GENERIC_DOMAIN_PACK,
    "data_catalog": DATA_CATALOG_DOMAIN_PACK,
    "unified": UNIFIED_ENTERPRISE_DOMAIN_PACK,
    "retail": RETAIL_DOMAIN_PACK,
    "finance": FINANCE_DOMAIN_PACK,
    "payments": PAYMENTS_DOMAIN_PACK,
}


def resolve_domain_pack(pack: DomainRulePack | str | None = None) -> DomainRulePack:
    if isinstance(pack, DomainRulePack):
        return pack
    if isinstance(pack, str):
        key = pack.strip().lower()
        if key in BUILTIN_DOMAIN_PACKS:
            return BUILTIN_DOMAIN_PACKS[key]
        raise ValueError(
            f"Unknown domain pack '{pack}'. Available built-in packs: {sorted(BUILTIN_DOMAIN_PACKS.keys())}"
        )
    return CLOUD_SRE_DOMAIN_PACK
