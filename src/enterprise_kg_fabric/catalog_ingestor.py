"""
Unified Structured Data Platform Auto-Ontology Connector (`Databricks Unity Catalog`,
`Snowflake INFORMATION_SCHEMA / ACCOUNT_USAGE`, and `dbt manifest.json`).

Bridges structured warehouse metadata (catalogs, schemas, tables, typed columns, foreign-key
joins, table lineage, certified metrics, and business glossary terms) directly into the same
`EnterpriseCompiledTBox` (W3C OWL 2 / SHACL), PostgreSQL `pgvector` HNSW/GIN + RLS store,
and Neo4j / Amazon Neptune bi-temporal Knowledge Graph alongside unstructured `pgvector` KBs!
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

from pydantic import BaseModel, Field

from .models import (
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    RawDocumentInput,
    UpperOntologyCategory,
)


def in_plain_words(names: Iterable[str]) -> str:
    """`GenreId`, `customer_id` -> `genre id, customer id`. Keyword search sees the originals as one word each."""
    out = []
    for name in names:
        spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)
        out.append(" ".join(re.findall(r"[^\W_]+", spaced)).lower())
    return ", ".join(dict.fromkeys(w for w in out if w))


def values_text(values: Sequence[str], complete: bool) -> str:
    return ("Values: " if complete else "Such as: ") + ", ".join(f"'{v}'" for v in values) + "."


class CatalogColumnSpec(BaseModel):
    name: str
    data_type: str = "STRING"
    nullable: bool = True
    is_primary_key: bool = False
    comment: str = ""
    tags: dict[str, str] = Field(default_factory=dict)
    sample_values: list[str] = Field(default_factory=list, description="Values that stand in the column, the most frequent first.")
    all_values: bool = Field(default=False, description="True if `sample_values` holds every value of the column.")


class CatalogForeignKeySpec(BaseModel):
    from_column: str
    to_table: str = Field(..., description="Fully-qualified target table e.g. prod.payments.customers")
    to_column: str = "id"
    constraint_name: str = ""
    matching_values: float | None = Field(
        default=None, ge=0, le=1,
        description="Only for a join that is not declared: the share of values in `from_column` that stand in the other table too.",
    )


class CatalogTableSpec(BaseModel):
    catalog_name: str = "main"
    schema_name: str = "default"
    table_name: str
    table_type: str = "MANAGED"
    comment: str = ""
    owner: str = ""
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    tags: dict[str, str] = Field(default_factory=dict)
    columns: list[CatalogColumnSpec] = Field(default_factory=list)
    foreign_keys: list[CatalogForeignKeySpec] = Field(default_factory=list)
    upstream_tables: list[str] = Field(default_factory=list)
    downstream_tables: list[str] = Field(default_factory=list)
    business_terms: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    source_services: list[str] = Field(
        default_factory=list,
        description="Optional operational microservices/apps writing to this table (cross-plane bridge)",
    )
    compliance_tags: list[str] = Field(
        default_factory=list,
        description="Optional compliance frameworks governing this table e.g. ['PCI-DSS-4.0', 'GDPR-Article-32']",
    )

    @property
    def fqn(self) -> str:
        return f"{self.catalog_name}.{self.schema_name}.{self.table_name}"


class CatalogIngestionRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_id: str = "kb_data_catalog"
    platform: str = Field(
        default="databricks",
        description="Source data platform: 'databricks', 'snowflake', 'dbt', or 'generic_sql'",
    )
    tables: list[CatalogTableSpec] = Field(default_factory=list)
    default_acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    auto_build_graph: bool = True
    native_kb_dim: int = Field(default=384, ge=64, le=3072)
    column_graph_mode: Literal["all", "key_and_tagged", "none"] = Field(
        default="all",
        description=(
            "Controls DataColumn graph vertex emission (all columns remain searchable in vector/BM25 text): "
            "'all' indexes every column as a graph node; 'key_and_tagged' prunes non-key/untagged columns "
            "(recommended for 10K+ table warehouses); 'none' emits table-level graph nodes only."
        ),
    )


class CatalogIngestionReport(BaseModel):
    tenant_id: str
    kb_id: str
    platform: str
    tables_ingested: int
    columns_indexed: int
    columns_pruned_from_graph: int = 0
    foreign_keys_linked: int
    lineage_edges_linked: int
    cross_plane_bridges_linked: int
    documents_created: int
    chunks_created: int
    tbox_classes_added: int
    tbox_relations_added: int
    graph_entities_total: int = 0
    graph_edges_total: int = 0


class SqlQueryHistoryRecord(BaseModel):
    query_text: str
    execution_count: int = Field(default=1, ge=1)
    default_catalog: str = "main"
    default_schema: str = "default"
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])


class SqlQueryMiningRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_id: str = "kb_sql_query_lineage"
    platform: str = "snowflake"
    queries: list[SqlQueryHistoryRecord] = Field(default_factory=list)
    default_acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    min_observed_count: int = Field(default=1, ge=1)
    auto_build_graph: bool = True


class SqlQueryMiningReport(BaseModel):
    tenant_id: str
    kb_id: str
    platform: str
    queries_analyzed: int
    implicit_joins_discovered: int
    lineage_edges_discovered: int
    parser_engine: str
    documents_created: int
    chunks_created: int
    graph_entities_total: int = 0
    graph_edges_total: int = 0


class WarehouseConnectorConfig(BaseModel):
    """
    Saved Data Platform Auto-Hydration Connector Config (zero plaintext credentials — stores
    env-var references only so secrets never touch DB rows or REST responses).
    """

    connector_id: str
    tenant_id: str = "enterprise_default"
    kb_id: str = "kb_warehouse_auto"
    platform: Literal["databricks", "snowflake", "postgres", "sqlite"] = "databricks"
    host_or_dsn_env: str = Field(
        default="",
        description="Env var holding Databricks https:// workspace URL or PostgreSQL DSN",
    )
    token_or_password_env: str = Field(
        default="",
        description="Env var holding Databricks PAT, Snowflake password/PEM key, or DB password",
    )
    client_id_env: str = ""
    client_secret_env: str = ""
    account: str = ""
    user: str = ""
    warehouse: str = "COMPUTE_WH"
    catalog_name: str = "main"
    schema_names: list[str] = Field(default_factory=list)
    sqlite_path: str = Field(
        default="",
        description="Local SQLite file path when platform='sqlite' (no '..' traversal allowed)",
    )
    induce_domain_ontology: bool = True
    include_staging_tables: bool = False
    read_example_values: bool = Field(
        default=False,
        description="Postgres and SQLite: also read a few values of each column, so that an agent knows how a value is "
        "written. Columns with a tag that contains 'pii' are skipped. Off by default, because it reads data and not only names.",
    )
    column_graph_mode: Literal["all", "key_and_tagged", "none"] = "key_and_tagged"
    default_acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    enabled: bool = True
    last_synced_at: str | None = None
    last_schema_snapshot: dict[str, list[str]] = Field(default_factory=dict)


CONNECTOR_ENV_PREFIX = "KG_FABRIC_CONN_"
_CONNECTOR_ENV_NAME = re.compile(r"^KG_FABRIC_CONN_[A-Z0-9_]{1,100}$")


def validate_connector_secret_refs(connector: WarehouseConnectorConfig) -> None:
    """
    A connector may only name env vars the operator set aside for connectors
    (`KG_FABRIC_CONN_*`). Without this, a caller could point a connector at the service's own
    secrets (`PGVECTOR_DSN`, `KG_FABRIC_JWT_SECRET`, LLM keys) and crawl or leak them.
    """
    for field_name in ("host_or_dsn_env", "token_or_password_env", "client_id_env", "client_secret_env"):
        env_name = getattr(connector, field_name)
        if env_name and not _CONNECTOR_ENV_NAME.match(env_name):
            raise ValueError(
                f"Connector field '{field_name}' must name an env var starting with "
                f"'{CONNECTOR_ENV_PREFIX}' (got '{env_name}')."
            )


class ConnectorSyncReport(BaseModel):
    connector_id: str
    tenant_id: str
    kb_id: str
    platform: str
    synced_at: str
    tables_crawled: int
    tables_added: list[str] = Field(default_factory=list)
    tables_dropped: list[str] = Field(default_factory=list)
    columns_added: dict[str, list[str]] = Field(default_factory=dict)
    columns_dropped: dict[str, list[str]] = Field(default_factory=dict)
    retracted_dropped_table_docs: int = 0
    domain_classes_induced: int = 0
    domain_relations_induced: int = 0
    implicit_fks_inferred: int = 0


MAX_EXAMPLES = 5
MAX_ALL_VALUES = 12  # a column with so few values is listed whole
MAX_VALUE_CHARS = 60
_ROWS_FOR_EXAMPLES = 100_000


MIN_MATCHING_VALUES = 0.95
_VALUES_TO_CHECK = 1000
_GENERAL_KEYS = {"id", "key", "code", "uuid", "no", "nr", "number", "name"}


def likely_joins(tables: Sequence[CatalogTableSpec]) -> list[tuple[CatalogTableSpec, CatalogColumnSpec, CatalogTableSpec, CatalogColumnSpec]]:
    """Columns that are named like the primary key of another table and have no declared reference. To be checked with values."""

    def plain(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", name.lower())

    def kind(c: CatalogColumnSpec) -> str:
        t = c.data_type.upper()
        return "number" if any(w in t for w in ("INT", "NUM", "DEC", "REAL", "FLOAT", "DOUBLE")) else "text"

    keys = [(t, pk[0]) for t in tables if len(pk := [c for c in t.columns if c.is_primary_key]) == 1]
    out = []
    for t in tables:
        declared = {fk.from_column.lower() for fk in t.foreign_keys}
        for c in t.columns:
            if c.name.lower() in declared:
                continue
            for other, key in keys:
                if other is t or kind(c) != kind(key):
                    continue
                k, name = plain(key.name), plain(other.table_name)
                names = {k} - _GENERAL_KEYS or {n + k for n in (name, name.removesuffix("s"), re.sub("ies$", "y", name))}
                if plain(c.name) in names:
                    out.append((t, c, other, key))
    return out


def add_checked_joins(found: Iterable[tuple[CatalogTableSpec, CatalogColumnSpec, CatalogTableSpec, CatalogColumnSpec, int, int]]) -> None:
    """Keep the likely joins whose values were found in the other table. Of a join and its reverse, the better one."""
    known = {frozenset((f"{t.fqn}.{fk.from_column}".lower(), f"{fk.to_table}.{fk.to_column}".lower())) for t, *_ in found for fk in t.foreign_keys}
    for t, c, other, key, asked, there in sorted(found, key=lambda x: -(x[5] / x[4] if x[4] else 0)):
        pair = frozenset((f"{t.fqn}.{c.name}".lower(), f"{other.fqn}.{key.name}".lower()))
        if asked and there / asked >= MIN_MATCHING_VALUES and pair not in known:
            known.add(pair)
            t.foreign_keys.append(
                CatalogForeignKeySpec(from_column=c.name, to_table=other.fqn, to_column=key.name, constraint_name=f"checked_{t.table_name}_{c.name}", matching_values=round(there / asked, 3))
            )


def pick_examples(col: CatalogColumnSpec, values: Sequence[Any], complete: bool) -> None:
    """Keep a few of `values` (the most frequent first) as examples of the column."""
    if any("pii" in f"{k} {v}".lower() for k, v in col.tags.items()):
        return
    if col.is_primary_key and "INT" in col.data_type.upper() and not complete:
        return  # running numbers tell nothing
    texts = list(dict.fromkeys(" ".join(str(v).split()) for v in values if v is not None and not isinstance(v, (bytes, memoryview))))
    short = [t for t in texts if t and len(t) <= MAX_VALUE_CHARS]
    col.all_values = bool(short) and complete and len(short) == len(texts) <= MAX_ALL_VALUES
    col.sample_values = short if col.all_values else short[:MAX_EXAMPLES]


_SAFE_SQL_IDENT = re.compile(r"^[A-Za-z0-9_.\-$]{1,128}$")


class DataPlatformCatalogIngestor:
    @staticmethod
    def platform_to_resource_scheme(platform: str) -> str:
        p = (platform or "warehouse").strip().lower()
        mapping = {
            "databricks": "databricks",
            "snowflake": "snowflake",
            "postgres": "postgresql",
            "postgresql": "postgresql",
            "sqlite": "sqlite",
            "bigquery": "bigquery",
            "duckdb": "duckdb",
        }
        return mapping.get(p, "warehouse")

    @staticmethod
    def _validate_databricks_base_url(
        host: str,
        *,
        allow_loopback_http: bool | None = None,
        has_custom_transport: bool = False,
    ) -> str:
        from urllib.parse import urlparse

        base = host.strip().rstrip("/")
        if base.startswith("https://"):
            return base
        eff_loopback = (
            allow_loopback_http
            if allow_loopback_http is not None
            else (
                os.getenv("KG_FABRIC_ALLOW_LOOPBACK_WAREHOUSE_HTTP", "").strip().lower()
                in {"1", "true", "yes"}
            )
        )
        parsed = urlparse(base)
        if (
            (eff_loopback or has_custom_transport)
            and parsed.scheme == "http"
            and parsed.hostname in {"127.0.0.1", "localhost", "::1"}
        ):
            return base
        raise ValueError("Databricks host URL must use https://")
    """
    Converts structured metadata from Databricks Unity Catalog, Snowflake INFORMATION_SCHEMA /
    ACCOUNT_USAGE, and dbt `manifest.json` into:
      1. Canonical Layer-0 anchored TBox classes & predicates (`DataCatalog`, `DataSchema`,
         `DataTable`, `DataColumn`, `MetricDefinition`, `BusinessTerm`, `JOINS_WITH`, `DERIVED_FROM`, ...)
      2. Contextual Retrieval `RawDocumentInput`s containing BOTH rich
         natural-language descriptions (for semantic vector/BM25 search by Text-to-SQL & RAG agents)
         AND deterministic `confidence=1.0` `structured_triples` with N-ary qualifiers (join keys,
         data types, lineage, and cross-plane links to microservices & compliance standards).
    """

    @staticmethod
    def get_catalog_tbox_definitions() -> tuple[dict[str, OntologyClassDef], dict[str, OntologyRelationDef]]:
        classes = {
            "DataCatalog": OntologyClassDef(
                class_name="DataCatalog",
                upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                description="Top-level data platform catalog or warehouse database (Unity Catalog / Snowflake DB)",
                synonyms=["UnityCatalog", "SnowflakeDatabase", "WarehouseCatalog"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "DataSchema": OntologyClassDef(
                class_name="DataSchema",
                upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                description="Logical database or lakehouse schema grouping tables and views",
                synonyms=["DatabaseSchema", "LakehouseSchema", "Namespace"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "DataTable": OntologyClassDef(
                class_name="DataTable",
                upper_category=UpperOntologyCategory.DATA_OR_ARTIFACT,
                description="Structured table, Delta/Iceberg asset, materialized view, or dbt model",
                synonyms=["DeltaTable", "SnowflakeTable", "DbtModel", "SqlView"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "DataColumn": OntologyClassDef(
                class_name="DataColumn",
                upper_category=UpperOntologyCategory.DATA_OR_ARTIFACT,
                description="Typed column or attribute belonging to a DataTable",
                synonyms=["TableColumn", "SqlColumn", "Field"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "MetricDefinition": OntologyClassDef(
                class_name="MetricDefinition",
                upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
                description="Certified analytical KPI or semantic-layer metric definition",
                synonyms=["BusinessMetric", "KPI", "SemanticMetric"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "BusinessTerm": OntologyClassDef(
                class_name="BusinessTerm",
                upper_category=UpperOntologyCategory.DATA_OR_ARTIFACT,
                description="Certified enterprise business glossary concept mapped to SQL assets",
                synonyms=["GlossaryTerm", "SemanticTerm"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "Microservice": OntologyClassDef(
                class_name="Microservice",
                upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                description="Operational microservice or application writing to or consuming warehouse tables",
                synonyms=["CloudService", "BackendService", "ApplicationService"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "ComplianceStandard": OntologyClassDef(
                class_name="ComplianceStandard",
                upper_category=UpperOntologyCategory.POLICY_OR_STANDARD,
                description="Regulatory compliance mandate or data governance classification",
                synonyms=["RegulatoryPolicy", "GovernanceTag"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "EngineeringTeam": OntologyClassDef(
                class_name="EngineeringTeam",
                upper_category=UpperOntologyCategory.ACTOR_OR_ORG,
                description="Data steward, platform owner, or engineering squad",
                synonyms=["DataOwner", "StewardTeam", "OwnerGroup"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
        }

        relations = {
            "CONTAINS_SCHEMA": OntologyRelationDef(
                predicate="CONTAINS_SCHEMA",
                domain_class="DataCatalog",
                range_class="DataSchema",
                description="Catalog-to-schema containment hierarchy",
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "CONTAINS_TABLE": OntologyRelationDef(
                predicate="CONTAINS_TABLE",
                domain_class="DataSchema",
                range_class="DataTable",
                description="Schema-to-table containment hierarchy",
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "HAS_COLUMN": OntologyRelationDef(
                predicate="HAS_COLUMN",
                domain_class="DataTable",
                range_class="DataColumn",
                description="Table-to-column schema definition",
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "JOINS_WITH": OntologyRelationDef(
                predicate="JOINS_WITH",
                domain_class="DataTable",
                range_class="DataTable",
                description="Verified SQL foreign-key or semantic join path between tables",
                synonyms=["REFERENCES_TABLE", "FOREIGN_KEY_TO"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "DERIVED_FROM": OntologyRelationDef(
                predicate="DERIVED_FROM",
                domain_class="DataTable",
                range_class="DataTable",
                description="Transitive table/view/dbt data lineage dependency",
                synonyms=["UPSTREAM_OF", "TRANSFORMS_FROM"],
                is_transitive=True,
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "MEASURES_METRIC": OntologyRelationDef(
                predicate="MEASURES_METRIC",
                domain_class="DataTable",
                range_class="MetricDefinition",
                description="Structured table or semantic model computing a certified KPI",
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "MAPS_TO_TERM": OntologyRelationDef(
                predicate="MAPS_TO_TERM",
                domain_class="DataTable",
                range_class="BusinessTerm",
                description="Mapping from physical data asset to certified business glossary term",
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "SOURCED_FROM_SERVICE": OntologyRelationDef(
                predicate="SOURCED_FROM_SERVICE",
                domain_class="DataTable",
                range_class="Microservice",
                description="Cross-plane link from warehouse table to upstream operational microservice",
                synonyms=["WRITTEN_BY_SERVICE", "INGESTED_FROM"],
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "GOVERNED_BY": OntologyRelationDef(
                predicate="GOVERNED_BY",
                domain_class="DataTable",
                range_class="ComplianceStandard",
                description="Regulatory or data governance policy governing a data asset",
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
            "MAINTAINED_BY_TEAM": OntologyRelationDef(
                predicate="MAINTAINED_BY_TEAM",
                domain_class="DataTable",
                range_class="EngineeringTeam",
                description="Data steward or engineering team owning a data asset",
                status=OntologyStatus.APPROVED,
                confidence=1.0,
            ),
        }
        return classes, relations

    @staticmethod
    def compile_catalog_to_raw_documents(
        request: CatalogIngestionRequest,
    ) -> tuple[list[RawDocumentInput], dict[str, int]]:
        """
        Compiles canonical `CatalogTableSpec` objects into `RawDocumentInput` records with
        rich natural-language prose (for vector/BM25 semantic search) AND deterministic
        `confidence=1.0` `structured_triples` (for exact Neo4j/Neptune graph edges + qualifiers).
        """
        docs: list[RawDocumentInput] = []
        counts = {
            "tables": len(request.tables),
            "columns": 0,
            "columns_pruned": 0,
            "foreign_keys": 0,
            "lineage_edges": 0,
            "cross_plane_bridges": 0,
        }

        for tbl in request.tables:
            fqn = tbl.fqn
            schema_fqn = f"{tbl.catalog_name}.{tbl.schema_name}"
            acls = list(tbl.acl_groups or request.default_acl_groups or ["public"])
            triples: list[dict[str, Any]] = [
                {
                    "subject": tbl.catalog_name,
                    "subject_class": "DataCatalog",
                    "predicate": "CONTAINS_SCHEMA",
                    "object": schema_fqn,
                    "object_class": "DataSchema",
                    "confidence": 1.0,
                    "qualifiers": {"platform": request.platform},
                },
                {
                    "subject": schema_fqn,
                    "subject_class": "DataSchema",
                    "predicate": "CONTAINS_TABLE",
                    "object": fqn,
                    "object_class": "DataTable",
                    "confidence": 1.0,
                    "qualifiers": {"table_type": tbl.table_type, "platform": request.platform},
                },
            ]

            fk_col_names = {fk.from_column.lower() for fk in tbl.foreign_keys}
            col_lines: list[str] = []
            for col in tbl.columns:
                col_fqn = f"{fqn}.{col.name}"
                pk_flag = " [PK]" if col.is_primary_key else ""
                tag_str = f" tags={col.tags}" if col.tags else ""
                values = f" {values_text(col.sample_values, col.all_values)}" if col.sample_values else ""
                col_lines.append(
                    f"- `{col.name}` (`{col.data_type}`{pk_flag}): {col.comment or 'No description'}{tag_str}{values}"
                )
                emit_col_node = (
                    request.column_graph_mode == "all"
                    or (
                        request.column_graph_mode == "key_and_tagged"
                        and (col.is_primary_key or col.name.lower() in fk_col_names or bool(col.tags))
                    )
                )
                if emit_col_node:
                    counts["columns"] += 1
                    triples.append(
                        {
                            "subject": fqn,
                            "subject_class": "DataTable",
                            "predicate": "HAS_COLUMN",
                            "object": col_fqn,
                            "object_class": "DataColumn",
                            "confidence": 1.0,
                            "qualifiers": {
                                "data_type": col.data_type,
                                "nullable": col.nullable,
                                "is_primary_key": col.is_primary_key,
                                "position": counts["columns"],
                                **({"comment": col.comment} if col.comment else {}),
                                **({"sample_values": col.sample_values, "all_values": col.all_values} if col.sample_values else {}),
                                **col.tags,
                            },
                        }
                    )
                else:
                    counts["columns_pruned"] += 1

            fk_lines: list[str] = []
            for fk in tbl.foreign_keys:
                counts["foreign_keys"] += 1
                note = "" if fk.matching_values is None else f" (not declared, {fk.matching_values:.0%} of the checked values match)"
                fk_lines.append(f"- `{fqn}.{fk.from_column}` -> `{fk.to_table}.{fk.to_column}`{note}")
                triples.append(
                    {
                        "subject": fqn,
                        "subject_class": "DataTable",
                        "predicate": "JOINS_WITH",
                        "object": fk.to_table,
                        "object_class": "DataTable",
                        "confidence": 1.0,
                        "qualifiers": {
                            "from_column": fk.from_column,
                            "to_column": fk.to_column,
                            "constraint_name": fk.constraint_name,
                            **({} if fk.matching_values is None else {"inferred": True, "matching_values": fk.matching_values}),
                        },
                    }
                )

            lineage_lines: list[str] = []
            for up in tbl.upstream_tables:
                counts["lineage_edges"] += 1
                lineage_lines.append(f"- Derived from upstream table `{up}`")
                triples.append(
                    {
                        "subject": fqn,
                        "subject_class": "DataTable",
                        "predicate": "DERIVED_FROM",
                        "object": up,
                        "object_class": "DataTable",
                        "confidence": 1.0,
                        "qualifiers": {"platform": request.platform},
                    }
                )
            for down in tbl.downstream_tables:
                counts["lineage_edges"] += 1
                lineage_lines.append(f"- Feeds downstream table `{down}`")
                triples.append(
                    {
                        "subject": down,
                        "subject_class": "DataTable",
                        "predicate": "DERIVED_FROM",
                        "object": fqn,
                        "object_class": "DataTable",
                        "confidence": 1.0,
                        "qualifiers": {"platform": request.platform},
                    }
                )

            for metric in tbl.metrics:
                triples.append(
                    {
                        "subject": fqn,
                        "subject_class": "DataTable",
                        "predicate": "MEASURES_METRIC",
                        "object": metric,
                        "object_class": "MetricDefinition",
                        "confidence": 1.0,
                    }
                )
            for term in tbl.business_terms:
                triples.append(
                    {
                        "subject": fqn,
                        "subject_class": "DataTable",
                        "predicate": "MAPS_TO_TERM",
                        "object": term,
                        "object_class": "BusinessTerm",
                        "confidence": 1.0,
                    }
                )
            for svc_name in tbl.source_services:
                counts["cross_plane_bridges"] += 1
                triples.append(
                    {
                        "subject": fqn,
                        "subject_class": "DataTable",
                        "predicate": "SOURCED_FROM_SERVICE",
                        "object": svc_name,
                        "object_class": "Microservice",
                        "confidence": 1.0,
                    }
                )
            for comp in tbl.compliance_tags:
                counts["cross_plane_bridges"] += 1
                triples.append(
                    {
                        "subject": fqn,
                        "subject_class": "DataTable",
                        "predicate": "GOVERNED_BY",
                        "object": comp,
                        "object_class": "ComplianceStandard",
                        "confidence": 1.0,
                    }
                )
            if tbl.owner:
                triples.append(
                    {
                        "subject": fqn,
                        "subject_class": "DataTable",
                        "predicate": "MAINTAINED_BY_TEAM",
                        "object": tbl.owner,
                        "object_class": "EngineeringTeam",
                        "confidence": 1.0,
                    }
                )

            sections = [
                (
                    f"# {request.platform.upper()} Table `{fqn}` ({tbl.table_type})\n"
                    f"Description: {tbl.comment or 'Enterprise structured table'}.\n"
                    f"Owner: {tbl.owner or 'unassigned'} | Compliance: {', '.join(tbl.compliance_tags) or 'none'} | "
                    f"Source Services: {', '.join(tbl.source_services) or 'none'} | "
                    f"Metrics: {', '.join(tbl.metrics) or 'none'} | Business Terms: {', '.join(tbl.business_terms) or 'none'}.\n"
                    f"In words: {in_plain_words([fqn])}"
                )
            ]
            if col_lines:
                sections.append("# Columns & Types\n" + "\n".join(col_lines) + f"\nIn words: {in_plain_words(c.name for c in tbl.columns)}")
            if fk_lines or lineage_lines:
                sections.append("# Joins & Data Lineage\n" + "\n".join(fk_lines + lineage_lines))

            resource_scheme = DataPlatformCatalogIngestor.platform_to_resource_scheme(
                request.platform
            )
            resource_uri = f"{resource_scheme}://{fqn}"
            docs.append(
                RawDocumentInput(
                    doc_id=f"cat_{request.platform}_{fqn.replace('.', '_')}",
                    kb_id=request.kb_id,
                    tenant_id=request.tenant_id,
                    domain_tag="data_catalog",
                    title=f"{request.platform.title()} Table {fqn}",
                    source_uri=resource_uri,
                    acl_groups=acls,
                    content="\n\n".join(sections),
                    metadata={
                        "platform": request.platform,
                        "table_fqn": fqn,
                        "table_type": tbl.table_type,
                        "resource": resource_uri,
                        "tags": tbl.tags,
                        "zero_model_parsed": True,
                        "structured_entities": [
                            {
                                "name": fqn,
                                "class_name": "DataTable",
                                "confidence": 1.0,
                                "summary": (
                                    tbl.comment
                                    or f"{request.platform.title()} {tbl.table_type} table {fqn}."
                                ),
                                "attributes": {
                                    "resource": resource_uri,
                                    "platform": request.platform,
                                    "table_type": tbl.table_type,
                                },
                            }
                        ],
                        "structured_triples": triples,
                    },
                )
            )
        return docs, counts

    # -------------------------------------------------------------------------
    # Platform Parsers (Databricks Unity Catalog, Snowflake, dbt manifest.json)
    # -------------------------------------------------------------------------

    @classmethod
    def from_databricks_unity_catalog_payload(
        cls,
        tables_payload: Sequence[dict[str, Any]],
        lineage_payload: Sequence[dict[str, Any]] | None = None,
        default_acl_groups: list[str] | None = None,
    ) -> list[CatalogTableSpec]:
        """
        Parses Databricks Unity Catalog REST API `/api/2.1/unity-catalog/tables` JSON objects
        plus optional `system.access.table_lineage` rows into canonical `CatalogTableSpec`s.
        """
        upstream_map: dict[str, list[str]] = {}
        for lin in lineage_payload or []:
            src = str(lin.get("source_table_full_name") or "").strip()
            tgt = str(lin.get("target_table_full_name") or "").strip()
            if src and tgt and src != tgt:
                upstream_map.setdefault(tgt, [])
                if src not in upstream_map[tgt]:
                    upstream_map[tgt].append(src)

        specs: list[CatalogTableSpec] = []
        for raw in tables_payload:
            cat = str(raw.get("catalog_name") or "main").strip()
            sch = str(raw.get("schema_name") or "default").strip()
            name = str(raw.get("name") or raw.get("table_name") or "").strip()
            if not name:
                continue
            fqn = f"{cat}.{sch}.{name}"
            props = raw.get("properties") if isinstance(raw.get("properties"), dict) else {}
            pk_col_names: set[str] = set()
            fks: list[CatalogForeignKeySpec] = []
            for con in raw.get("table_constraints") or []:
                pk_def = con.get("primary_key_constraint") if isinstance(con, dict) else None
                if isinstance(pk_def, dict):
                    for pc in pk_def.get("child_columns") or []:
                        pk_col_names.add(str(pc).lower())
                fk_def = con.get("foreign_key_constraint") if isinstance(con, dict) else None
                if isinstance(fk_def, dict):
                    child_cols = fk_def.get("child_columns") or []
                    parent_cols = fk_def.get("parent_columns") or []
                    parent_tbl = str(fk_def.get("parent_table") or "").strip()
                    if child_cols and parent_tbl:
                        fks.append(
                            CatalogForeignKeySpec(
                                from_column=str(child_cols[0]),
                                to_table=parent_tbl,
                                to_column=str(parent_cols[0]) if parent_cols else "id",
                                constraint_name=str(fk_def.get("name") or ""),
                            )
                        )
            cols: list[CatalogColumnSpec] = []
            for c in raw.get("columns") or []:
                if not isinstance(c, dict) or not c.get("name"):
                    continue
                c_name = str(c["name"])
                cols.append(
                    CatalogColumnSpec(
                        name=c_name,
                        data_type=str(c.get("type_text") or c.get("type_name") or "STRING"),
                        nullable=bool(c.get("nullable", True)),
                        is_primary_key=c_name.lower() in pk_col_names or bool(c.get("is_primary_key", False)),
                        comment=str(c.get("comment") or ""),
                    )
                )
            comp_tags = [
                t.strip()
                for t in str(props.get("compliance") or props.get("compliance_tags") or "").split(",")
                if t.strip()
            ]
            src_svcs = [
                s.strip()
                for s in str(props.get("source_service") or props.get("source_services") or "").split(",")
                if s.strip()
            ]
            metrics = [
                m.strip()
                for m in str(props.get("metrics") or "").split(",")
                if m.strip()
            ]
            terms = [
                t.strip()
                for t in str(props.get("business_terms") or "").split(",")
                if t.strip()
            ]
            acls = (
                [g.strip() for g in str(props["acl_groups"]).split(",") if g.strip()]
                if props.get("acl_groups")
                else list(default_acl_groups or ["public"])
            )
            prop_upstreams = [
                u.strip()
                for u in str(props.get("upstream_tables") or "").split(",")
                if u.strip() and u.strip() != fqn
            ]
            merged_upstreams = list(dict.fromkeys([*upstream_map.get(fqn, []), *prop_upstreams]))
            specs.append(
                CatalogTableSpec(
                    catalog_name=cat,
                    schema_name=sch,
                    table_name=name,
                    table_type=str(raw.get("table_type") or "MANAGED"),
                    comment=str(raw.get("comment") or ""),
                    owner=str(raw.get("owner") or ""),
                    acl_groups=acls,
                    tags={str(k): str(v) for k, v in props.items()},
                    columns=cols,
                    foreign_keys=fks,
                    upstream_tables=merged_upstreams,
                    business_terms=terms,
                    metrics=metrics,
                    source_services=src_svcs,
                    compliance_tags=comp_tags,
                )
            )
        return specs

    @classmethod
    def from_snowflake_information_schema(
        cls,
        tables_rows: Sequence[dict[str, Any]],
        columns_rows: Sequence[dict[str, Any]] | None = None,
        fk_rows: Sequence[dict[str, Any]] | None = None,
        lineage_rows: Sequence[dict[str, Any]] | None = None,
        tag_rows: Sequence[dict[str, Any]] | None = None,
        default_acl_groups: list[str] | None = None,
        pk_rows: Sequence[dict[str, Any]] | None = None,
    ) -> list[CatalogTableSpec]:
        """
        Parses Snowflake `INFORMATION_SCHEMA` / `SNOWFLAKE.ACCOUNT_USAGE` query result dicts
        (case-insensitive column keys) into canonical `CatalogTableSpec`s.
        """
        def _g(row: dict[str, Any], key: str, default: Any = "") -> Any:
            return row.get(key) if key in row else row.get(key.lower(), row.get(key.upper(), default))

        pk_cols: set[tuple[str, str]] = {
            (str(_g(pr, "TABLE_FQN", "")), str(_g(pr, "COLUMN_NAME", ""))) for pr in pk_rows or []
        }

        cols_by_fqn: dict[str, list[CatalogColumnSpec]] = {}
        for cr in columns_rows or []:
            fqn = f"{_g(cr, 'TABLE_CATALOG', 'DB')}.{_g(cr, 'TABLE_SCHEMA', 'PUBLIC')}.{_g(cr, 'TABLE_NAME', '')}"
            col_name = str(_g(cr, "COLUMN_NAME", "")).strip()
            if not col_name:
                continue
            cols_by_fqn.setdefault(fqn, []).append(
                CatalogColumnSpec(
                    name=col_name,
                    data_type=str(_g(cr, "DATA_TYPE", "VARCHAR")),
                    nullable=str(_g(cr, "IS_NULLABLE", "YES")).upper() == "YES",
                    is_primary_key=(fqn, col_name) in pk_cols,
                    comment=str(_g(cr, "COMMENT", "") or ""),
                )
            )

        fks_by_fqn: dict[str, list[CatalogForeignKeySpec]] = {}
        for fr in fk_rows or []:
            src_fqn = str(_g(fr, "FROM_TABLE", "")).strip()
            tgt_fqn = str(_g(fr, "TO_TABLE", "")).strip()
            if src_fqn and tgt_fqn:
                fks_by_fqn.setdefault(src_fqn, []).append(
                    CatalogForeignKeySpec(
                        from_column=str(_g(fr, "FROM_COLUMN", "")),
                        to_table=tgt_fqn,
                        to_column=str(_g(fr, "TO_COLUMN", "id")),
                        constraint_name=str(_g(fr, "CONSTRAINT_NAME", "")),
                    )
                )

        up_by_fqn: dict[str, list[str]] = {}
        for lr in lineage_rows or []:
            src = str(_g(lr, "SOURCE_TABLE", "")).strip()
            tgt = str(_g(lr, "TARGET_TABLE", "")).strip()
            if src and tgt and src != tgt:
                up_by_fqn.setdefault(tgt, [])
                if src not in up_by_fqn[tgt]:
                    up_by_fqn[tgt].append(src)

        tags_by_fqn: dict[str, dict[str, str]] = {}
        for tr in tag_rows or []:
            fqn = str(_g(tr, "OBJECT_FQN", "")).strip()
            t_name = str(_g(tr, "TAG_NAME", "")).strip()
            t_val = str(_g(tr, "TAG_VALUE", "")).strip()
            if fqn and t_name:
                tags_by_fqn.setdefault(fqn, {})[t_name] = t_val

        specs: list[CatalogTableSpec] = []
        for tr in tables_rows:
            cat = str(_g(tr, "TABLE_CATALOG", "SNOWFLAKE_DB")).strip()
            sch = str(_g(tr, "TABLE_SCHEMA", "PUBLIC")).strip()
            name = str(_g(tr, "TABLE_NAME", "")).strip()
            if not name:
                continue
            fqn = f"{cat}.{sch}.{name}"
            t_tags = tags_by_fqn.get(fqn, {})
            comp = [c.strip() for c in t_tags.get("COMPLIANCE", t_tags.get("compliance", "")).split(",") if c.strip()]
            svcs = [s.strip() for s in t_tags.get("SOURCE_SERVICE", t_tags.get("source_service", "")).split(",") if s.strip()]
            acls = (
                [a.strip() for a in t_tags["ACL_GROUPS"].split(",") if a.strip()]
                if "ACL_GROUPS" in t_tags
                else list(default_acl_groups or ["public"])
            )
            specs.append(
                CatalogTableSpec(
                    catalog_name=cat,
                    schema_name=sch,
                    table_name=name,
                    table_type=str(_g(tr, "TABLE_TYPE", "BASE TABLE")),
                    comment=str(_g(tr, "COMMENT", "") or ""),
                    owner=str(_g(tr, "TABLE_OWNER", "") or ""),
                    acl_groups=acls,
                    tags=t_tags,
                    columns=cols_by_fqn.get(fqn, []),
                    foreign_keys=fks_by_fqn.get(fqn, []),
                    upstream_tables=up_by_fqn.get(fqn, []),
                    source_services=svcs,
                    compliance_tags=comp,
                )
            )
        return specs

    @classmethod
    def from_dbt_manifest(
        cls,
        manifest: dict[str, Any],
        default_acl_groups: list[str] | None = None,
    ) -> list[CatalogTableSpec]:
        """
        Parses a standard dbt `manifest.json` (`nodes`, `sources`, `metrics`) into canonical
        `CatalogTableSpec`s — works identically across Databricks and Snowflake dbt projects!
        """
        all_items: dict[str, dict[str, Any]] = {}
        for section in ("sources", "nodes"):
            sec_map = manifest.get(section)
            if isinstance(sec_map, dict):
                for uid, item in sec_map.items():
                    if not isinstance(item, dict):
                        continue
                    rtype = item.get("resource_type") or ("source" if section == "sources" else "")
                    if rtype in ("model", "source", "seed", "snapshot"):
                        all_items[uid] = item

        uid_to_fqn: dict[str, str] = {}
        for uid, item in all_items.items():
            db = str(item.get("database") or "analytics").strip()
            sch = str(item.get("schema") or "public").strip()
            alias = str(item.get("alias") or item.get("identifier") or item.get("name") or uid).strip()
            uid_to_fqn[uid] = f"{db}.{sch}.{alias}"

        metrics_by_uid: dict[str, list[str]] = {}
        raw_metrics = manifest.get("metrics")
        if isinstance(raw_metrics, dict):
            for m_item in raw_metrics.values():
                if not isinstance(m_item, dict):
                    continue
                m_name = str(m_item.get("name") or "").strip()
                dep_nodes = (m_item.get("depends_on") or {}).get("nodes") or []
                for dep in dep_nodes:
                    if m_name and dep in uid_to_fqn:
                        metrics_by_uid.setdefault(dep, []).append(m_name)

        specs: list[CatalogTableSpec] = []
        for uid, item in all_items.items():
            fqn = uid_to_fqn[uid]
            cat, sch, name = fqn.split(".", 2)
            meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
            cols: list[CatalogColumnSpec] = []
            raw_cols = item.get("columns") if isinstance(item.get("columns"), dict) else {}
            for col_name, cdef in raw_cols.items():
                if not isinstance(cdef, dict):
                    continue
                c_meta = cdef.get("meta") if isinstance(cdef.get("meta"), dict) else {}
                cols.append(
                    CatalogColumnSpec(
                        name=str(col_name),
                        data_type=str(cdef.get("data_type") or "STRING"),
                        comment=str(cdef.get("description") or ""),
                        tags={str(k): str(v) for k, v in c_meta.items()},
                    )
                )
            dep_nodes = (item.get("depends_on") or {}).get("nodes") or []
            upstreams = [uid_to_fqn[d] for d in dep_nodes if d in uid_to_fqn and uid_to_fqn[d] != fqn]
            comp = list(meta.get("compliance_tags") or []) if isinstance(meta.get("compliance_tags"), list) else []
            svcs = list(meta.get("source_services") or []) if isinstance(meta.get("source_services"), list) else []
            terms = list(meta.get("business_terms") or []) if isinstance(meta.get("business_terms"), list) else []
            acls = (
                list(meta["acl_groups"])
                if isinstance(meta.get("acl_groups"), list) and meta["acl_groups"]
                else list(default_acl_groups or ["public"])
            )
            specs.append(
                CatalogTableSpec(
                    catalog_name=cat,
                    schema_name=sch,
                    table_name=name,
                    table_type=str(item.get("resource_type") or "model").upper(),
                    comment=str(item.get("description") or ""),
                    owner=str(meta.get("owner") or ""),
                    acl_groups=acls,
                    tags={str(k): str(v) for k, v in meta.items() if isinstance(v, (str, int, float, bool))},
                    columns=cols,
                    upstream_tables=upstreams,
                    business_terms=[str(t) for t in terms],
                    metrics=metrics_by_uid.get(uid, []),
                    source_services=[str(s) for s in svcs],
                    compliance_tags=[str(c) for c in comp],
                )
            )
        return specs

    # -------------------------------------------------------------------------
    # SQL Query-Log Implicit-Join & Lineage Miner (sqlglot + regex fallback)
    # -------------------------------------------------------------------------

    @staticmethod
    def _qualify_table_name(raw_name: str, default_catalog: str, default_schema: str) -> str:
        clean = raw_name.strip().strip('"`[]')
        parts = [p.strip('"`[]') for p in clean.split(".") if p.strip('"`[]')]
        if len(parts) >= 3:
            return ".".join(parts[-3:])
        if len(parts) == 2:
            return f"{default_catalog}.{parts[0]}.{parts[1]}"
        if len(parts) == 1:
            return f"{default_catalog}.{default_schema}.{parts[0]}"
        return ""

    @classmethod
    def mine_sql_query_history(
        cls,
        request: SqlQueryMiningRequest,
    ) -> tuple[list[RawDocumentInput], dict[str, Any]]:
        """
        Mines warehouse SQL query logs (Snowflake `ACCOUNT_USAGE.QUERY_HISTORY`, Databricks
        `system.query.history`) to discover undeclared `JOINS_WITH` paths (`from_column`,
        `to_column`, `observed_query_count`) and CTAS / INSERT / MERGE `DERIVED_FROM` lineage.
        Uses `sqlglot` AST parsing when installed, with a zero-dependency alias-aware SQL fallback.
        """
        try:
            import sqlglot  # type: ignore[import-not-found]
            from sqlglot import exp as sql_exp  # type: ignore[import-not-found]

            use_sqlglot = True
            parser_engine = "sqlglot_ast"
        except ImportError:
            sqlglot = None
            sql_exp = None
            use_sqlglot = False
            parser_engine = "regex_sql_alias_parser"

        join_counts: dict[tuple[str, str, str, str], int] = {}
        lineage_counts: dict[tuple[str, str], int] = {}
        edge_acls: dict[str, set[str]] = {}

        _from_join_re = re.compile(
            r"\b(?:FROM|JOIN|USING)\s+([A-Za-z0-9_.\"`\[\]]+)(?:\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*))?",
            re.I,
        )
        _on_eq_re = re.compile(
            r"\b([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"
            r"([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)",
            re.I,
        )
        _write_target_re = re.compile(
            r"\b(?:CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+)?(?:TABLE|VIEW)\s+(?:IF\s+NOT\s+EXISTS\s+)?|"
            r"INSERT\s+(?:OVERWRITE\s+)?INTO\s+|MERGE\s+INTO\s+)([A-Za-z0-9_.\"`\[\]]+)",
            re.I,
        )
        _sql_keywords = {"ON", "WHERE", "INNER", "LEFT", "RIGHT", "FULL", "OUTER", "CROSS", "JOIN", "GROUP", "ORDER", "LIMIT", "SET", "USING", "SELECT", "AS", "UNION"}

        for rec in request.queries:
            sql_text = rec.query_text.strip()
            if not sql_text:
                continue
            weight = max(1, int(rec.execution_count))
            rec_acls = set(rec.acl_groups or request.default_acl_groups or ["public"])
            parsed_by_ast = False

            if use_sqlglot and sqlglot is not None and sql_exp is not None:
                try:
                    dialect = "snowflake" if request.platform == "snowflake" else "databricks"
                    ast = sqlglot.parse_one(sql_text, read=dialect)
                    alias_to_fqn: dict[str, str] = {}
                    # CTE names are query-local aliases, not physical tables
                    cte_names = {c.alias.lower() for c in ast.find_all(sql_exp.CTE) if c.alias}
                    for tbl_node in ast.find_all(sql_exp.Table):
                        if not tbl_node.db and tbl_node.name.lower() in cte_names:
                            continue
                        raw_t = ".".join(p for p in (tbl_node.catalog, tbl_node.db, tbl_node.name) if p)
                        fqn = cls._qualify_table_name(raw_t, rec.default_catalog, rec.default_schema)
                        if not fqn:
                            continue
                        alias = (tbl_node.alias or tbl_node.name).lower()
                        alias_to_fqn[alias] = fqn
                        alias_to_fqn[tbl_node.name.lower()] = fqn
                    for eq in ast.find_all(sql_exp.EQ):
                        if isinstance(eq.left, sql_exp.Column) and isinstance(eq.right, sql_exp.Column):
                            lt = alias_to_fqn.get((eq.left.table or "").lower())
                            rt = alias_to_fqn.get((eq.right.table or "").lower())
                            if lt and rt and lt != rt:
                                pair = (lt, eq.left.name, rt, eq.right.name) if lt < rt else (rt, eq.right.name, lt, eq.left.name)
                                join_counts[pair] = join_counts.get(pair, 0) + weight
                                edge_acls.setdefault(pair[0], set()).update(rec_acls)
                    target_tbl = None
                    if isinstance(ast, (sql_exp.Create, sql_exp.Insert, sql_exp.Merge)):
                        t_node = ast.this.this if isinstance(ast.this, sql_exp.Schema) else ast.this
                        if isinstance(t_node, sql_exp.Table):
                            raw_t = ".".join(p for p in (t_node.catalog, t_node.db, t_node.name) if p)
                            target_tbl = cls._qualify_table_name(raw_t, rec.default_catalog, rec.default_schema)
                    if target_tbl:
                        for fqn in set(alias_to_fqn.values()):
                            if fqn != target_tbl:
                                lineage_counts[(target_tbl, fqn)] = lineage_counts.get((target_tbl, fqn), 0) + weight
                                edge_acls.setdefault(target_tbl, set()).update(rec_acls)
                    parsed_by_ast = True
                except Exception:
                    parsed_by_ast = False

            if not parsed_by_ast:
                alias_to_fqn = {}
                # CTE names are query-local aliases, not physical tables
                cte_names = {
                    n.lower()
                    for n in re.findall(
                        r"(?:\bWITH(?:\s+RECURSIVE)?|,)\s+(\w+)\s*(?:\([^)]*\))?\s+AS\s*\(",
                        sql_text,
                        re.I,
                    )
                }
                for m in _from_join_re.finditer(sql_text):
                    raw_tbl = m.group(1)
                    raw_alias = m.group(2)
                    if raw_tbl.lower() in cte_names:
                        continue
                    fqn = cls._qualify_table_name(raw_tbl, rec.default_catalog, rec.default_schema)
                    if not fqn:
                        continue
                    short_name = fqn.rsplit(".", 1)[-1].lower()
                    alias_to_fqn[short_name] = fqn
                    if raw_alias and raw_alias.upper() not in _sql_keywords:
                        alias_to_fqn[raw_alias.lower()] = fqn
                for m in _on_eq_re.finditer(sql_text):
                    a1, c1, a2, c2 = m.group(1).lower(), m.group(2), m.group(3).lower(), m.group(4)
                    t1, t2 = alias_to_fqn.get(a1), alias_to_fqn.get(a2)
                    if t1 and t2 and t1 != t2:
                        pair = (t1, c1, t2, c2) if t1 < t2 else (t2, c2, t1, c1)
                        join_counts[pair] = join_counts.get(pair, 0) + weight
                        edge_acls.setdefault(pair[0], set()).update(rec_acls)
                wm = _write_target_re.search(sql_text)
                if wm:
                    target_tbl = cls._qualify_table_name(wm.group(1), rec.default_catalog, rec.default_schema)
                    if target_tbl:
                        for fqn in set(alias_to_fqn.values()):
                            if fqn != target_tbl:
                                lineage_counts[(target_tbl, fqn)] = lineage_counts.get((target_tbl, fqn), 0) + weight
                                edge_acls.setdefault(target_tbl, set()).update(rec_acls)

        triples_by_table: dict[str, list[dict[str, Any]]] = {}
        prose_by_table: dict[str, list[str]] = {}
        kept_joins = 0
        kept_lineage = 0

        for (t1, c1, t2, c2), cnt in sorted(join_counts.items()):
            if cnt < request.min_observed_count:
                continue
            kept_joins += 1
            conf = round(min(0.98, 0.72 + 0.04 * cnt), 3)
            triples_by_table.setdefault(t1, []).append(
                {
                    "subject": t1,
                    "subject_class": "DataTable",
                    "predicate": "JOINS_WITH",
                    "object": t2,
                    "object_class": "DataTable",
                    "confidence": conf,
                    "qualifiers": {
                        "from_column": c1,
                        "to_column": c2,
                        "discovered_from": "sql_query_history",
                        "observed_query_count": cnt,
                        "platform": request.platform,
                    },
                }
            )
            prose_by_table.setdefault(t1, []).append(
                f"- Observed SQL join ({cnt} executions): `{t1}.{c1}` = `{t2}.{c2}`"
            )

        for (tgt, src), cnt in sorted(lineage_counts.items()):
            if cnt < request.min_observed_count:
                continue
            kept_lineage += 1
            conf = round(min(0.98, 0.78 + 0.03 * cnt), 3)
            triples_by_table.setdefault(tgt, []).append(
                {
                    "subject": tgt,
                    "subject_class": "DataTable",
                    "predicate": "DERIVED_FROM",
                    "object": src,
                    "object_class": "DataTable",
                    "confidence": conf,
                    "qualifiers": {
                        "discovered_from": "sql_query_history",
                        "observed_query_count": cnt,
                        "platform": request.platform,
                    },
                }
            )
            prose_by_table.setdefault(tgt, []).append(
                f"- Observed SQL lineage ({cnt} executions): `{tgt}` derived from `{src}`"
            )

        docs: list[RawDocumentInput] = []
        for tbl_fqn, tbl_triples in triples_by_table.items():
            acls = sorted(edge_acls.get(tbl_fqn) or set(request.default_acl_groups or ["public"]))
            docs.append(
                RawDocumentInput(
                    doc_id=f"sqllog_{request.platform}_{tbl_fqn.replace('.', '_')}",
                    kb_id=request.kb_id,
                    tenant_id=request.tenant_id,
                    domain_tag="data_catalog",
                    title=f"SQL Query-History Lineage & Joins for {tbl_fqn}",
                    source_uri=f"{request.platform}://query_history/{tbl_fqn}",
                    acl_groups=acls,
                    content=(
                        f"# Observed SQL Joins & Lineage for `{tbl_fqn}`\n"
                        + "\n".join(prose_by_table.get(tbl_fqn, []))
                    ),
                    metadata={
                        "platform": request.platform,
                        "table_fqn": tbl_fqn,
                        "discovered_from": "sql_query_history",
                        "zero_model_parsed": True,
                        "structured_triples": tbl_triples,
                    },
                )
            )
        return docs, {
            "queries_analyzed": len(request.queries),
            "implicit_joins_discovered": kept_joins,
            "lineage_edges_discovered": kept_lineage,
            "parser_engine": parser_engine,
        }

    # -------------------------------------------------------------------------
    # Enterprise Warehouse Auth Helpers & Live Read-Only Remote Fetchers
    # -------------------------------------------------------------------------

    @classmethod
    async def exchange_databricks_oauth_m2m_token(
        cls,
        host: str,
        client_id: str,
        client_secret: str,
        scope: str = "all-apis",
        *,
        http_transport: Any | None = None,
        allow_loopback_http: bool | None = None,
    ) -> str:
        """
        Exchanges Databricks Service Principal OAuth 2.0 M2M credentials (`client_credentials`)
        for a short-lived Bearer access token via `POST {host}/oidc/v1/token`.
        """
        import httpx

        base = cls._validate_databricks_base_url(
            host,
            allow_loopback_http=allow_loopback_http,
            has_custom_transport=http_transport is not None,
        )
        client_kwargs: dict[str, Any] = {"timeout": 20.0}
        if http_transport is not None:
            client_kwargs["transport"] = http_transport
        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.post(
                f"{base}/oidc/v1/token",
                data={"grant_type": "client_credentials", "scope": scope},
                auth=(client_id.strip(), client_secret.strip()),
            )
            resp.raise_for_status()
            tok = str(resp.json().get("access_token") or "").strip()
            if not tok:
                raise RuntimeError("Databricks OIDC token endpoint returned no access_token.")
            return tok

    @staticmethod
    def generate_snowflake_keypair_jwt(
        account: str,
        user: str,
        private_key_pem: str | bytes,
        passphrase: str | bytes | None = None,
        ttl_seconds: int = 3540,
    ) -> str:
        """
        Generates an official Snowflake Key-Pair RS256 JWT (`iss: <ACCOUNT>.<USER>.SHA256:<fp>`,
        `sub: <ACCOUNT>.<USER>`) using `cryptography` and `PyJWT`.
        """
        import jwt
        from cryptography.hazmat.primitives import serialization

        pem_bytes = private_key_pem.encode("utf-8") if isinstance(private_key_pem, str) else private_key_pem
        pwd_bytes = passphrase.encode("utf-8") if isinstance(passphrase, str) else passphrase
        private_key = serialization.load_pem_private_key(pem_bytes, password=pwd_bytes)
        pub_der = private_key.public_key().public_bytes(
            encoding=serialization.Encoding.DER,
            format=serialization.PublicFormat.SubjectPublicKeyInfo,
        )
        fp = base64.b64encode(hashlib.sha256(pub_der).digest()).decode("ascii")
        acct_upper = account.strip().split(".")[0].upper()
        user_upper = user.strip().upper()
        qualified_user = f"{acct_upper}.{user_upper}"
        now = int(time.time())
        payload = {
            "iss": f"{qualified_user}.SHA256:{fp}",
            "sub": qualified_user,
            "iat": now,
            "exp": now + max(60, min(int(ttl_seconds), 3600)),
        }
        return str(jwt.encode(payload, private_key, algorithm="RS256"))

    @classmethod
    async def fetch_databricks_unity_catalog(
        cls,
        host: str,
        catalog_name: str,
        token: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        schema_names: Sequence[str] | None = None,
        updated_since_ms: int | None = None,
        default_acl_groups: list[str] | None = None,
        *,
        http_transport: Any | None = None,
        allow_loopback_http: bool | None = None,
    ) -> list[CatalogTableSpec]:
        """
        Read-only HTTPS client crawling Databricks Unity Catalog schemas & tables.
        Supports both OAuth 2.0 M2M (`client_id` + `client_secret`) and PAT `token`,
        plus incremental `updated_since_ms` catalog watermark filtering (`updated_at >= updated_since_ms`).
        """
        import httpx

        base = cls._validate_databricks_base_url(
            host,
            allow_loopback_http=allow_loopback_http,
            has_custom_transport=http_transport is not None,
        )
        bearer = (token or "").strip()
        if not bearer:
            if client_id and client_secret:
                bearer = await cls.exchange_databricks_oauth_m2m_token(
                    host=base,
                    client_id=client_id,
                    client_secret=client_secret,
                    http_transport=http_transport,
                    allow_loopback_http=allow_loopback_http,
                )
            else:
                raise ValueError("Provide either Databricks `token` or OAuth M2M (`client_id`, `client_secret`).")

        headers = {"Authorization": f"Bearer {bearer}"}
        tables_raw: list[dict[str, Any]] = []
        client_kwargs: dict[str, Any] = {"headers": headers, "timeout": 30.0}
        if http_transport is not None:
            client_kwargs["transport"] = http_transport
        async with httpx.AsyncClient(**client_kwargs) as client:

            async def _list_all(path: str, key: str, params: dict[str, str]) -> list[dict[str, Any]]:
                # Unity Catalog list APIs are paginated: keep following `next_page_token`
                items: list[dict[str, Any]] = []
                page_token = ""
                while True:
                    resp = await client.get(
                        f"{base}{path}",
                        params={**params, **({"page_token": page_token} if page_token else {})},
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    items.extend(i for i in (body.get(key) or []) if isinstance(i, dict))
                    page_token = str(body.get("next_page_token") or "")
                    if not page_token:
                        return items

            if schema_names:
                target_schemas = list(schema_names)
            else:
                target_schemas = [
                    str(s["name"])
                    for s in await _list_all(
                        "/api/2.1/unity-catalog/schemas", "schemas", {"catalog_name": catalog_name}
                    )
                    if s.get("name") and str(s["name"]) != "information_schema"
                ]
            for sch in target_schemas:
                for tbl in await _list_all(
                    "/api/2.1/unity-catalog/tables",
                    "tables",
                    {"catalog_name": catalog_name, "schema_name": sch},
                ):
                    if updated_since_ms is not None and int(tbl.get("updated_at") or 0) < updated_since_ms:
                        continue
                    tables_raw.append(tbl)
        return cls.from_databricks_unity_catalog_payload(
            tables_raw, default_acl_groups=default_acl_groups
        )

    @classmethod
    async def fetch_snowflake_catalog(
        cls,
        account: str,
        user: str,
        database: str,
        password: str | None = None,
        private_key_pem: str | bytes | None = None,
        private_key_passphrase: str | bytes | None = None,
        authenticator: str | None = None,
        warehouse: str = "COMPUTE_WH",
        schema_name: str | None = None,
        updated_since_iso: str | None = None,
        default_acl_groups: list[str] | None = None,
    ) -> list[CatalogTableSpec]:
        """
        Read-only Snowflake INFORMATION_SCHEMA crawler supporting Enterprise Key-Pair Auth
        (`private_key_pem`), SSO (`authenticator`), or password, plus incremental `LAST_ALTERED`
        watermark filtering (`updated_since_iso`).
        """
        if not _SAFE_SQL_IDENT.match(database):
            raise ValueError(f"Invalid Snowflake database identifier: {database}")
        if schema_name and not _SAFE_SQL_IDENT.match(schema_name):
            raise ValueError(f"Invalid Snowflake schema identifier: {schema_name}")
        if not (private_key_pem or password or authenticator):
            raise ValueError("Provide Snowflake `private_key_pem`, `authenticator`, or `password`.")

        def _sync_fetch() -> tuple[
            list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]
        ]:
            import snowflake.connector  # type: ignore[import-not-found]

            conn_kwargs: dict[str, Any] = {
                "account": account,
                "user": user,
                "database": database,
                "warehouse": warehouse,
            }
            if private_key_pem:
                from cryptography.hazmat.primitives import serialization

                pem_bytes = private_key_pem.encode("utf-8") if isinstance(private_key_pem, str) else private_key_pem
                pwd_bytes = (
                    private_key_passphrase.encode("utf-8")
                    if isinstance(private_key_passphrase, str)
                    else private_key_passphrase
                )
                pk = serialization.load_pem_private_key(pem_bytes, password=pwd_bytes)
                conn_kwargs["private_key"] = pk.private_bytes(
                    encoding=serialization.Encoding.DER,
                    format=serialization.PrivateFormat.PKCS8,
                    encryption_algorithm=serialization.NoEncryption(),
                )
            elif authenticator:
                conn_kwargs["authenticator"] = authenticator
            else:
                conn_kwargs["password"] = password

            conn = snowflake.connector.connect(**conn_kwargs)
            try:
                cur = conn.cursor(snowflake.connector.DictCursor)
                try:
                    t_clauses = ["1=1"]
                    t_params: list[Any] = []
                    if schema_name:
                        t_clauses.append("TABLE_SCHEMA = %s")
                        t_params.append(schema_name)
                    else:
                        t_clauses.append("TABLE_SCHEMA != 'INFORMATION_SCHEMA'")
                    if updated_since_iso:
                        t_clauses.append("LAST_ALTERED >= %s")
                        t_params.append(updated_since_iso)

                    cur.execute(
                        f"SELECT TABLE_CATALOG, TABLE_SCHEMA, TABLE_NAME, TABLE_TYPE, COMMENT, TABLE_OWNER "
                        f"FROM {database}.INFORMATION_SCHEMA.TABLES WHERE {' AND '.join(t_clauses)}",
                        tuple(t_params),
                    )
                    t_rows = list(cur.fetchall())
                    c_clauses = ["TABLE_SCHEMA = %s"] if schema_name else ["TABLE_SCHEMA != 'INFORMATION_SCHEMA'"]
                    c_params = (schema_name,) if schema_name else ()
                    cur.execute(
                        f"SELECT TABLE_CATALOG, TABLE_SCHEMA, TABLE_NAME, COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COMMENT "
                        f"FROM {database}.INFORMATION_SCHEMA.COLUMNS WHERE {' AND '.join(c_clauses)}",
                        c_params,
                    )
                    c_rows = list(cur.fetchall())
                    # Key columns only come from SHOW; a role without the privilege still gets tables/columns
                    pk_rows: list[dict[str, Any]] = []
                    fk_rows: list[dict[str, Any]] = []
                    try:
                        cur.execute(f"SHOW PRIMARY KEYS IN DATABASE {database}")
                        pk_rows = list(cur.fetchall())
                        cur.execute(f"SHOW IMPORTED KEYS IN DATABASE {database}")
                        fk_rows = list(cur.fetchall())
                    except Exception:
                        pass
                    return t_rows, c_rows, pk_rows, fk_rows
                finally:
                    cur.close()
            finally:
                conn.close()

        t_rows, c_rows, pk_rows, fk_rows = await asyncio.to_thread(_sync_fetch)

        def _k(row: dict[str, Any], key: str) -> str:
            return str(row.get(key, row.get(key.upper(), "")) or "").strip()

        return cls.from_snowflake_information_schema(
            tables_rows=t_rows,
            columns_rows=c_rows,
            pk_rows=[
                {
                    "TABLE_FQN": f"{_k(r, 'database_name')}.{_k(r, 'schema_name')}.{_k(r, 'table_name')}",
                    "COLUMN_NAME": _k(r, "column_name"),
                }
                for r in pk_rows
            ],
            fk_rows=[
                {
                    "FROM_TABLE": f"{_k(r, 'fk_database_name')}.{_k(r, 'fk_schema_name')}.{_k(r, 'fk_table_name')}",
                    "FROM_COLUMN": _k(r, "fk_column_name"),
                    "TO_TABLE": f"{_k(r, 'pk_database_name')}.{_k(r, 'pk_schema_name')}.{_k(r, 'pk_table_name')}",
                    "TO_COLUMN": _k(r, "pk_column_name"),
                    "CONSTRAINT_NAME": _k(r, "fk_name"),
                }
                for r in fk_rows
            ],
            default_acl_groups=default_acl_groups,
        )

    @staticmethod
    def extract_dbt_semantic_models(manifest: dict[str, Any]) -> list[dict[str, Any]]:
        """Extracts dbt MetricFlow `semantic_models` from `manifest.json` for semantic-first ontology induction."""
        raw_sm = manifest.get("semantic_models")
        if isinstance(raw_sm, dict):
            return [v for v in raw_sm.values() if isinstance(v, dict)]
        if isinstance(raw_sm, list):
            return [v for v in raw_sm if isinstance(v, dict)]
        return []

    @classmethod
    async def fetch_postgres_catalog(
        cls,
        dsn: str,
        catalog_name: str = "postgres",
        schema_names: Sequence[str] | None = None,
        default_acl_groups: list[str] | None = None,
        example_values: bool = False,
    ) -> list[CatalogTableSpec]:
        """
        Read-only PostgreSQL `information_schema` auto-hydrator: crawls tables, typed columns, comments,
        primary keys, and foreign keys while automatically excluding internal KG Fabric tables.
        `example_values` takes values from the statistics that ANALYZE keeps, and checks likely joins that are not
        declared with up to 1,000 values of the column.
        """
        import asyncpg  # type: ignore[import-not-found]

        from .adapters.pgvector_store import _FORBIDDEN_LEGACY_TABLES as internal_skip
        schemas = list(schema_names or ["public"])
        for s in schemas:
            if not _SAFE_SQL_IDENT.match(s):
                raise ValueError(f"Invalid PostgreSQL schema identifier: {s}")

        conn = await asyncpg.connect(dsn=dsn)
        try:
            t_rows = await conn.fetch(
                """
                SELECT table_schema, table_name, table_type,
                       obj_description(format('%I.%I', table_schema, table_name)::regclass, 'pg_class') AS comment
                FROM information_schema.tables
                WHERE table_schema = ANY($1::text[])
                  AND table_type IN ('BASE TABLE', 'VIEW')
                ORDER BY table_schema, table_name
                """,
                schemas,
            )
            c_rows = await conn.fetch(
                """
                SELECT table_schema, table_name, column_name, data_type, is_nullable,
                       col_description(format('%I.%I', table_schema, table_name)::regclass, ordinal_position::int) AS comment
                FROM information_schema.columns
                WHERE table_schema = ANY($1::text[])
                ORDER BY table_schema, table_name, ordinal_position
                """,
                schemas,
            )
            pk_rows = await conn.fetch(
                """
                SELECT tc.table_schema, tc.table_name, kcu.column_name
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                  ON tc.constraint_name = kcu.constraint_name
                 AND tc.table_schema = kcu.table_schema
                WHERE tc.constraint_type = 'PRIMARY KEY'
                  AND tc.table_schema = ANY($1::text[])
                """,
                schemas,
            )
            fk_rows = await conn.fetch(
                """
                SELECT tc.constraint_name,
                       tc.table_schema AS from_schema,
                       tc.table_name AS from_table,
                       kcu.column_name AS from_column,
                       ccu.table_schema AS to_schema,
                       ccu.table_name AS to_table,
                       ccu.column_name AS to_column
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                  ON tc.constraint_name = kcu.constraint_name
                 AND tc.table_schema = kcu.table_schema
                JOIN information_schema.constraint_column_usage ccu
                  ON ccu.constraint_name = tc.constraint_name
                WHERE tc.constraint_type = 'FOREIGN KEY'
                  AND tc.table_schema = ANY($1::text[])
                """,
                schemas,
            )
            stats = await conn.fetch(
                """
                SELECT schemaname, tablename, attname, n_distinct,
                       most_common_vals::text::text[] AS common, histogram_bounds::text::text[] AS others
                FROM pg_stats WHERE schemaname = ANY($1::text[])
                """,
                schemas,
            ) if example_values else []
            specs = cls._postgres_specs(catalog_name, t_rows, c_rows, pk_rows, fk_rows, stats, default_acl_groups, internal_skip)
            checked = []
            for t, c, other, key in likely_joins(specs) if example_values else []:
                a, b, x, y = (n.replace('"', '""') for n in (c.name, t.table_name, key.name, other.table_name))
                row = await conn.fetchrow(
                    f'SELECT count(*) AS asked, count(*) FILTER (WHERE EXISTS (SELECT 1 FROM "{other.schema_name}"."{y}" o WHERE o."{x}" = s.v)) AS there '
                    f'FROM (SELECT DISTINCT "{a}" AS v FROM "{t.schema_name}"."{b}" WHERE "{a}" IS NOT NULL LIMIT {_VALUES_TO_CHECK}) s'
                )
                checked.append((t, c, other, key, row["asked"], row["there"]))
            add_checked_joins(checked)
            return specs
        finally:
            await conn.close()

    @staticmethod
    def _postgres_specs(
        catalog_name: str, t_rows: Sequence[Any], c_rows: Sequence[Any], pk_rows: Sequence[Any], fk_rows: Sequence[Any], stats: Sequence[Any],
        default_acl_groups: list[str] | None, internal_skip: Iterable[str],
    ) -> list[CatalogTableSpec]:
        values_of = {(s["schemaname"], s["tablename"], s["attname"]): s for s in stats}
        pk_set = {(str(r["table_schema"]), str(r["table_name"]), str(r["column_name"])) for r in pk_rows}
        cols_map: dict[tuple[str, str], list[CatalogColumnSpec]] = {}
        for r in c_rows:
            key = (str(r["table_schema"]), str(r["table_name"]))
            cname = str(r["column_name"])
            cols_map.setdefault(key, []).append(
                CatalogColumnSpec(
                    name=cname,
                    data_type=str(r["data_type"]).upper(),
                    nullable=str(r["is_nullable"]).upper() == "YES",
                    is_primary_key=(key[0], key[1], cname) in pk_set,
                    comment=str(r["comment"] or ""),
                )
            )
            if s := values_of.get((*key, cname)):
                common, others = s["common"] or [], s["others"] or []
                pick_examples(cols_map[key][-1], [*common, *others], complete=not others and s["n_distinct"] == len(common))
        fks_map: dict[tuple[str, str], list[CatalogForeignKeySpec]] = {}
        for r in fk_rows:
            key = (str(r["from_schema"]), str(r["from_table"]))
            fks_map.setdefault(key, []).append(
                CatalogForeignKeySpec(
                    from_column=str(r["from_column"]),
                    to_table=f"{catalog_name}.{r['to_schema']}.{r['to_table']}",
                    to_column=str(r["to_column"]),
                    constraint_name=str(r["constraint_name"]),
                )
            )

        specs: list[CatalogTableSpec] = []
        for r in t_rows:
            sch = str(r["table_schema"])
            tname = str(r["table_name"])
            if tname.lower() in internal_skip:
                continue
            specs.append(
                CatalogTableSpec(
                    catalog_name=catalog_name,
                    schema_name=sch,
                    table_name=tname,
                    table_type=str(r["table_type"]),
                    comment=str(r["comment"] or ""),
                    acl_groups=list(default_acl_groups or ["public"]),
                    columns=cols_map.get((sch, tname), []),
                    foreign_keys=fks_map.get((sch, tname), []),
                )
            )
        return specs

    @classmethod
    async def fetch_sqlite_catalog(
        cls,
        sqlite_path: str | Path,
        catalog_name: str = "sqlite_db",
        schema_name: str = "main",
        default_acl_groups: list[str] | None = None,
        example_values: bool = False,
    ) -> list[CatalogTableSpec]:
        """
        Read-only SQLite `PRAGMA` auto-hydrator: inspects live tables, column types,
        `pk` flags, and `PRAGMA foreign_key_list` relationships with zero external dependencies.
        `example_values` also reads the values of the first 100,000 rows, and checks likely joins that are not declared.
        """
        raw_str = str(sqlite_path).strip()
        if not raw_str or ".." in Path(raw_str).parts:
            raise ValueError("Invalid SQLite path (path traversal '..' is forbidden).")
        db_file = Path(raw_str)
        if not db_file.exists():
            raise FileNotFoundError(f"SQLite database file not found: {db_file}")

        def _sync_introspect() -> list[CatalogTableSpec]:
            conn = sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True)

            def keys_of(table: str, nth: int) -> str:
                """A reference without a column means the primary key of the other table."""
                quoted = table.replace('"', '""')
                keys = sorted((r[5], r[1]) for r in conn.execute(f'PRAGMA table_info("{quoted}")') if r[5])
                return str(keys[nth][1]) if nth < len(keys) else "id"

            try:
                cur = conn.cursor()
                try:
                    cur.execute(
                        "SELECT name, type FROM sqlite_master "
                        "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
                    )
                except sqlite3.DatabaseError as exc:
                    raise ValueError("sqlite_path is not a readable SQLite database.") from exc
                tables = cur.fetchall()
                out: list[CatalogTableSpec] = []
                for tname, ttype in tables:
                    if not _SAFE_SQL_IDENT.match(str(tname)):
                        continue
                    cur.execute(f'PRAGMA table_info("{tname}")')
                    cols: list[CatalogColumnSpec] = []
                    for _cid, cname, ctype, notnull, _dflt, pk_idx in cur.fetchall():
                        cols.append(
                            CatalogColumnSpec(
                                name=str(cname),
                                data_type=str(ctype or "TEXT").upper(),
                                nullable=(int(notnull or 0) == 0 and int(pk_idx or 0) == 0),
                                is_primary_key=int(pk_idx or 0) > 0,
                            )
                        )
                        if example_values:
                            c, t = (str(n).replace('"', '""') for n in (cname, tname))
                            found = cur.connection.execute(
                                f'SELECT v FROM (SELECT "{c}" AS v FROM "{t}" LIMIT {_ROWS_FOR_EXAMPLES}) '
                                f"WHERE v IS NOT NULL GROUP BY v ORDER BY COUNT(*) DESC, v LIMIT {MAX_ALL_VALUES + 1}"
                            ).fetchall()
                            more = cur.connection.execute(f'SELECT 1 FROM "{t}" LIMIT 1 OFFSET {_ROWS_FOR_EXAMPLES}').fetchone()
                            pick_examples(cols[-1], [v[0] for v in found], complete=len(found) <= MAX_ALL_VALUES and not more)
                    fks: list[CatalogForeignKeySpec] = []
                    if str(ttype).lower() == "table":
                        cur.execute(f'PRAGMA foreign_key_list("{tname}")')
                        for fk_row in cur.fetchall():
                            # (id, seq, table, from, to, on_update, on_delete, match)
                            ref_tbl = str(fk_row[2])
                            from_col = str(fk_row[3])
                            to_col = str(fk_row[4] or keys_of(ref_tbl, int(fk_row[1])))
                            fks.append(
                                CatalogForeignKeySpec(
                                    from_column=from_col,
                                    to_table=f"{catalog_name}.{schema_name}.{ref_tbl}",
                                    to_column=to_col,
                                    constraint_name=f"fk_{tname}_{from_col}",
                                )
                            )
                    out.append(
                        CatalogTableSpec(
                            catalog_name=catalog_name,
                            schema_name=schema_name,
                            table_name=str(tname),
                            table_type=str(ttype).upper(),
                            acl_groups=list(default_acl_groups or ["public"]),
                            columns=cols,
                            foreign_keys=fks,
                        )
                    )
                checked = []
                for t, c, other, key in likely_joins(out) if example_values else []:
                    a, b, x, y = (n.replace('"', '""') for n in (c.name, t.table_name, key.name, other.table_name))
                    asked, there = conn.execute(
                        f'SELECT COUNT(*), COALESCE(SUM(EXISTS (SELECT 1 FROM "{y}" o WHERE o."{x}" = s.v)), 0) '
                        f'FROM (SELECT DISTINCT "{a}" AS v FROM "{b}" WHERE "{a}" IS NOT NULL LIMIT {_VALUES_TO_CHECK}) s'
                    ).fetchone()
                    checked.append((t, c, other, key, asked, there))
                add_checked_joins(checked)
                return out
            finally:
                conn.close()

        return await asyncio.to_thread(_sync_introspect)

    @classmethod
    async def crawl_connector(cls, connector: WarehouseConnectorConfig) -> list[CatalogTableSpec]:
        """Dispatches a saved `WarehouseConnectorConfig` to its platform crawler using env-var secrets."""
        validate_connector_secret_refs(connector)
        host_or_dsn =os.getenv(connector.host_or_dsn_env, "").strip() if connector.host_or_dsn_env else ""
        secret = os.getenv(connector.token_or_password_env, "").strip() if connector.token_or_password_env else ""
        cid = os.getenv(connector.client_id_env, "").strip() if connector.client_id_env else ""
        csec = os.getenv(connector.client_secret_env, "").strip() if connector.client_secret_env else ""

        if connector.platform == "databricks":
            return await cls.fetch_databricks_unity_catalog(
                host=host_or_dsn,
                catalog_name=connector.catalog_name,
                token=secret or None,
                client_id=cid or None,
                client_secret=csec or None,
                schema_names=connector.schema_names or None,
                default_acl_groups=connector.default_acl_groups,
            )
        if connector.platform == "snowflake":
            is_pem = "BEGIN PRIVATE KEY" in secret or "BEGIN RSA PRIVATE KEY" in secret
            return await cls.fetch_snowflake_catalog(
                account=connector.account,
                user=connector.user,
                database=connector.catalog_name,
                password=None if is_pem else (secret or None),
                private_key_pem=secret if is_pem else None,
                warehouse=connector.warehouse,
                schema_name=connector.schema_names[0] if connector.schema_names else None,
                default_acl_groups=connector.default_acl_groups,
            )
        if connector.platform == "postgres":
            if not host_or_dsn:
                raise ValueError(f"Env var '{connector.host_or_dsn_env}' for Postgres DSN is empty.")
            return await cls.fetch_postgres_catalog(
                dsn=host_or_dsn,
                catalog_name=connector.catalog_name,
                schema_names=connector.schema_names or ["public"],
                default_acl_groups=connector.default_acl_groups,
                example_values=connector.read_example_values,
            )
        if connector.platform == "sqlite":
            return await cls.fetch_sqlite_catalog(
                sqlite_path=connector.sqlite_path,
                catalog_name=connector.catalog_name,
                schema_name=connector.schema_names[0] if connector.schema_names else "main",
                default_acl_groups=connector.default_acl_groups,
                example_values=connector.read_example_values,
            )
        raise ValueError(f"Unsupported connector platform: {connector.platform}")
