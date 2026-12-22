"""
Relational Schema-to-Domain-Ontology Inducer (`schema_ontology_inducer.py`).

Implements W3C Direct Mapping / R2RML, BootOX / Ontop relational-to-OWL bootstrapping,
and dbt / Snowflake Cortex / Databricks Metric View semantic-first ontology induction:

  1. Classifies physical tables by structural archetype:
     - `SKIPPED_STAGING`: `stg_*`, `tmp_*`, `bronze.*`, `scratch_*` (excluded from domain TBox)
     - `ASSOCIATIVE_JOIN_RELATION`: composite PK of >=2 FKs with minimal payload -> M:N OWL ObjectProperty
     - `FACT_EVENT`: >=2 FKs + numeric measures -> Process/Event or Financial Class + MetricDefinitions
     - `SCD_ENTITY`: tables with `valid_from`/`valid_to`/`dbt_valid_from`/`is_current` -> Bi-Temporal Entity Class
     - `DOMAIN_ENTITY`: primary-keyed business entity table -> Domain OWL Class (`Customer`, `Invoice`, ...)
  2. Normalizes table/column identifiers (strips `dim_`/`fct_`/`tbl_`, expands enterprise abbreviations
     like `cust`->`Customer`, `inv`->`Invoice`, `txn`->`Transaction`, singularizes, PascalCases).
  3. Merges duplicate/equivalent tables across platforms (Databricks `dim_customers` + Snowflake `CUST_MASTER`
     + Postgres `customers` -> single `Customer` class with physical table bindings).
  4. Infers undeclared FKs (`customer_id` -> `Customer`) and promotes FKs into semantic OWL ObjectProperties
     (`BILLED_TO_CUSTOMER`, `HAS_CUSTOMER` with `is_functional=True` on N:1 keys, `SUBCLASS_OF` on shared PKs).
  5. Prioritizes rich semantic layer declarations (dbt `semantic_models` & Snowflake/OSI semantic YAML/dicts)
     and aligns induced concepts with existing unstructured document TBox classes (`EnterpriseCustomer`, etc.).
"""
from __future__ import annotations

import re
from enum import Enum
from typing import Any, Sequence

from pydantic import BaseModel, Field

from .catalog_ingestor import (
    CatalogForeignKeySpec,
    CatalogTableSpec,
    DataPlatformCatalogIngestor,
)
from .models import (
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    RawDocumentInput,
    UpperOntologyCategory,
    normalize_domain_path,
)


class TableArchetype(str, Enum):
    DOMAIN_ENTITY = "DOMAIN_ENTITY"
    FACT_EVENT = "FACT_EVENT"
    SCD_ENTITY = "SCD_ENTITY"
    ASSOCIATIVE_JOIN_RELATION = "ASSOCIATIVE_JOIN_RELATION"
    SKIPPED_STAGING = "SKIPPED_STAGING"


class InducedTableMapping(BaseModel):
    table_fqn: str
    platform: str = "generic_sql"
    archetype: TableArchetype
    induced_class_name: str | None = None
    induced_predicate_name: str | None = None
    parent_class_name: str | None = None
    inferred_foreign_keys: list[CatalogForeignKeySpec] = Field(default_factory=list)
    measure_columns: list[str] = Field(default_factory=list)
    discriminator_columns: list[str] = Field(default_factory=list)


class SchemaOntologyInductionRequest(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_id: str = "kb_schema_ontology"
    platform: str = "databricks"
    tables: list[CatalogTableSpec] = Field(default_factory=list)
    semantic_models: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional dbt semantic_models or Snowflake Cortex / Databricks semantic model dicts",
    )
    include_staging_tables: bool = False
    infer_implicit_foreign_keys: bool = True
    quarantine_novel_concepts: bool = False
    auto_build_graph: bool = True
    domain_path: str = ""
    default_acl_groups: list[str] = Field(default_factory=lambda: ["public"])


class SchemaOntologyInductionResult(BaseModel):
    tenant_id: str
    kb_id: str
    platform: str
    tables_analyzed: int
    staging_tables_skipped: int
    domain_classes_induced: int
    domain_relations_induced: int
    associative_join_tables_promoted: int
    implicit_fks_inferred: int
    cross_platform_tables_merged: int
    aligned_with_existing_tbox_classes: list[str] = Field(default_factory=list)
    table_mappings: list[InducedTableMapping] = Field(default_factory=list)
    chunks_created: int = 0
    graph_entities_total: int = 0
    graph_edges_total: int = 0


_STAGING_PREFIXES = ("stg_", "tmp_", "temp_", "scratch_", "raw_", "wrk_", "bak_", "zz_", "_tmp")
_STAGING_SCHEMAS = {"staging", "stg", "bronze", "raw_landing", "scratch", "tmp", "temp"}
_STRIP_PREFIXES = (
    "dim_",
    "fct_",
    "fact_",
    "d_",
    "f_",
    "tbl_",
    "tb_",
    "vw_",
    "v_",
    "mv_",
    "gold_",
    "silver_",
    "mart_",
    "core_",
    "ent_",
)
_STRIP_SUFFIXES = ("_dim", "_fact", "_fct", "_tbl", "_table", "_vw", "_view", "_master", "_base", "_all")

_TOKEN_ABBREVS: dict[str, str] = {
    "cust": "customer",
    "custs": "customers",
    "acct": "account",
    "accts": "accounts",
    "inv": "invoice",
    "invs": "invoices",
    "txn": "transaction",
    "txns": "transactions",
    "trx": "transaction",
    "sub": "subscription",
    "subs": "subscriptions",
    "emp": "employee",
    "emps": "employees",
    "dept": "department",
    "depts": "departments",
    "org": "organization",
    "orgs": "organizations",
    "prd": "product",
    "prod": "product",
    "prods": "products",
    "ord": "order",
    "ords": "orders",
    "pmt": "payment",
    "pmts": "payments",
    "pay": "payment",
    "merch": "merchant",
    "vend": "vendor",
    "sup": "supplier",
    "cat": "category",
    "addr": "address",
    "loc": "location",
    "reg": "region",
    "curr": "currency",
    "pkg": "package",
    "pol": "policy",
    "cntr": "contract",
}

_IRREGULAR_SINGULARS: dict[str, str] = {
    "people": "person",
    "men": "man",
    "women": "woman",
    "children": "child",
    "indices": "index",
    "matrices": "matrix",
    "vertices": "vertex",
    "analyses": "analysis",
    "statuses": "status",
    "addresses": "address",
    "taxes": "tax",
    "branches": "branch",
    "batches": "batch",
    "matches": "match",
    "classes": "class",
    "processes": "process",
    "currencies": "currency",
    "categories": "category",
    "companies": "company",
    "policies": "policy",
    "entities": "entity",
    "inventories": "inventory",
    "opportunities": "opportunity",
    "facilities": "facility",
    "hierarchies": "hierarchy",
    "countries": "country",
    "cities": "city",
    "parties": "party",
    "deliveries": "delivery",
    "entries": "entry",
    "ledgers": "ledger",
}

_NUMERIC_TYPE_CUE = re.compile(
    r"\b(int|bigint|smallint|decimal|numeric|number|float|double|real|money|currency)\b",
    re.I,
)
_MEASURE_NAME_CUE = re.compile(
    r"(?:^|_)(amount|amt|total|revenue|rev|cost|price|fee|balance|qty|quantity|count|score|rate|mrr|arr|gmv|usd|eur)(?:$|_)",
    re.I,
)
_SCD_COLS = {
    "valid_from",
    "valid_to",
    "effective_from",
    "effective_to",
    "dbt_valid_from",
    "dbt_valid_to",
    "is_current",
    "row_effective_ts",
    "row_expiration_ts",
}
_AUDIT_NOISE_COLS = {
    "created_at",
    "updated_at",
    "inserted_at",
    "modified_at",
    "deleted_at",
    "created_by",
    "updated_by",
    "_fivetran_synced",
    "_fivetran_deleted",
    "_etl_loaded_at",
    "load_ts",
    "dw_insert_ts",
    "dw_update_ts",
}


class RelationalSchemaOntologyInducer:
    """
    Bootstraps rich W3C OWL 2 / SHACL domain ontologies (TBox) and physical-to-semantic
    bridge triples directly from Databricks, Snowflake, PostgreSQL, SQLite, and dbt schemas.
    """

    @staticmethod
    def _singularize_word(word: str) -> str:
        w = word.lower().strip()
        if not w or len(w) <= 2:
            return w
        if w in _IRREGULAR_SINGULARS:
            return _IRREGULAR_SINGULARS[w]
        if w.endswith(("ss", "us", "is", "os")):
            return w
        if w.endswith("ies") and len(w) > 4:
            return w[:-3] + "y"
        if w.endswith(("xes", "ches", "shes", "zes")) and len(w) > 4:
            return w[:-2]
        # only "-lves" is reliably f-plural (shelves, halves); "archives", "drives" just drop the s
        if w.endswith("lves") and len(w) > 4:
            return w[:-3] + "f"
        if w.endswith("s") and not w.endswith(("ss", "us", "is")):
            return w[:-1]
        return w

    @classmethod
    def normalize_table_to_class_name(cls, raw_table_name: str) -> str:
        name = raw_table_name.strip().lower()
        for p in _STRIP_PREFIXES:
            if name.startswith(p) and len(name) > len(p) + 1:
                name = name[len(p) :]
                break
        for s in _STRIP_SUFFIXES:
            if name.endswith(s) and len(name) > len(s) + 1:
                name = name[: -len(s)]
                break

        raw_tokens = [t for t in re.split(r"[_\-\s\.]+", name) if t]
        if not raw_tokens:
            return "DomainRecord"

        expanded: list[str] = []
        for idx, tok in enumerate(raw_tokens):
            mapped = _TOKEN_ABBREVS.get(tok, tok)
            if idx == len(raw_tokens) - 1:
                mapped = cls._singularize_word(mapped)
            else:
                mapped = cls._singularize_word(mapped) if mapped.endswith("s") and mapped in _IRREGULAR_SINGULARS else mapped
            expanded.append(mapped)

        return "".join(part.capitalize() for part in expanded if part) or "DomainRecord"

    @staticmethod
    def infer_upper_category(class_name: str, archetype: TableArchetype) -> UpperOntologyCategory:
        low = class_name.lower()
        if archetype == TableArchetype.FACT_EVENT:
            if any(k in low for k in ("invoice", "payment", "ledger", "revenue", "charge", "cost", "budget", "billing")):
                return UpperOntologyCategory.METRIC_OR_FINANCIAL
            return UpperOntologyCategory.PROCESS_OR_EVENT
        if any(k in low for k in ("customer", "client", "user", "person", "employee", "vendor", "supplier", "merchant", "partner", "team", "organization", "company", "party")):
            return UpperOntologyCategory.ACTOR_OR_ORG
        if any(k in low for k in ("region", "country", "city", "location", "address", "site", "store", "warehouse", "zone")):
            return UpperOntologyCategory.LOCATION_OR_REGION
        if any(k in low for k in ("policy", "contract", "sla", "standard", "regulation", "rule", "control", "consent", "license")):
            return UpperOntologyCategory.POLICY_OR_STANDARD
        if any(k in low for k in ("account", "plan", "price", "tier", "budget", "costcenter", "fund", "tax")):
            return UpperOntologyCategory.METRIC_OR_FINANCIAL
        if any(k in low for k in ("service", "cluster", "server", "host", "device", "pipeline", "application", "platform")):
            return UpperOntologyCategory.SYSTEM_OR_ASSET
        return UpperOntologyCategory.DATA_OR_ARTIFACT

    @staticmethod
    def is_staging_or_temp_table(tbl: CatalogTableSpec) -> bool:
        t_low = tbl.table_name.lower().strip()
        s_low = tbl.schema_name.lower().strip()
        c_low = tbl.catalog_name.lower().strip()
        if s_low in _STAGING_SCHEMAS or c_low in {"bronze", "staging", "scratch"}:
            return True
        if any(t_low.startswith(p) for p in _STAGING_PREFIXES):
            return True
        if t_low.endswith(("_tmp", "_temp", "_staging", "_stg", "_bak")):
            return True
        return False

    @classmethod
    def infer_implicit_fks(
        cls,
        tables: Sequence[CatalogTableSpec],
        class_to_primary_table: dict[str, tuple[str, str]],
    ) -> dict[str, list[CatalogForeignKeySpec]]:
        """
        Discovers undeclared foreign keys in warehouses (Databricks/Snowflake) where
        `<role>_<entity>_id` or `<entity>_id` matches an induced entity table's PK!
        """
        inferred: dict[str, list[CatalogForeignKeySpec]] = {}
        for tbl in tables:
            existing_fk_cols = {fk.from_column.lower() for fk in tbl.foreign_keys}
            pk_cols = {c.name.lower() for c in tbl.columns if c.is_primary_key}
            for col in tbl.columns:
                c_low = col.name.lower()
                if c_low in existing_fk_cols:
                    continue
                # Skip a table's sole primary key unless it's a composite key or subtype candidate
                if c_low in pk_cols and len(pk_cols) == 1:
                    own_cls = cls.normalize_table_to_class_name(tbl.table_name)
                    col_stem = re.sub(r"_(id|key|pk|sk|code|uuid)$", "", c_low)
                    if cls.normalize_table_to_class_name(col_stem) == own_cls:
                        continue
                m = re.match(r"^([a-z0-9_]+?)_(id|key|fk|sk|uuid)$", c_low)
                if not m:
                    continue
                stem = m.group(1)
                # Try full stem (e.g. `customer` -> `Customer`), then trailing token (`billed_to_customer` -> `Customer`)
                candidates = [stem]
                if "_" in stem:
                    parts = stem.split("_")
                    candidates.append("_".join(parts[-2:]))
                    candidates.append(parts[-1])
                for cand in candidates:
                    cand_cls = cls.normalize_table_to_class_name(cand)
                    target_info = class_to_primary_table.get(cand_cls)
                    if target_info and target_info[0] != tbl.fqn:
                        inferred.setdefault(tbl.fqn, []).append(
                            CatalogForeignKeySpec(
                                from_column=col.name,
                                to_table=target_info[0],
                                to_column=target_info[1],
                                constraint_name=f"inferred_fk_{tbl.table_name}_{col.name}",
                            )
                        )
                        break
                    # Self-referential hierarchy FK (`parent_account_id` on `accounts`)
                    if (
                        target_info
                        and target_info[0] == tbl.fqn
                        and stem.startswith(("parent_", "manager_", "root_", "super_"))
                    ):
                        inferred.setdefault(tbl.fqn, []).append(
                            CatalogForeignKeySpec(
                                from_column=col.name,
                                to_table=target_info[0],
                                to_column=target_info[1],
                                constraint_name=f"inferred_self_fk_{tbl.table_name}_{col.name}",
                            )
                        )
                        break
        return inferred

    @classmethod
    def classify_table_archetype(
        cls,
        tbl: CatalogTableSpec,
        all_fks: Sequence[CatalogForeignKeySpec],
        include_staging: bool = False,
    ) -> tuple[TableArchetype, list[str], list[str]]:
        if not include_staging and cls.is_staging_or_temp_table(tbl):
            return TableArchetype.SKIPPED_STAGING, [], []

        col_names_low = {c.name.lower() for c in tbl.columns}
        pk_cols = {c.name.lower() for c in tbl.columns if c.is_primary_key}
        fk_cols = {fk.from_column.lower() for fk in all_fks}

        measures: list[str] = []
        discriminators: list[str] = []
        non_key_payload_cols: list[str] = []

        for c in tbl.columns:
            cl = c.name.lower()
            if cl in _AUDIT_NOISE_COLS or cl in _SCD_COLS:
                continue
            if cl not in pk_cols and cl not in fk_cols:
                non_key_payload_cols.append(c.name)
            if cl not in pk_cols and cl not in fk_cols and _NUMERIC_TYPE_CUE.search(c.data_type) and _MEASURE_NAME_CUE.search(cl):
                measures.append(c.name)
            if cl.endswith(("_type", "_kind", "_category", "_tier")) and not _NUMERIC_TYPE_CUE.search(c.data_type):
                discriminators.append(c.name)

        # Associative M:N join table: >=2 FKs, no standalone non-FK PK, <=2 non-audit payload cols, 0 measures
        distinct_fk_targets = {fk.to_table for fk in all_fks}
        if (
            len(all_fks) >= 2
            and len(distinct_fk_targets) >= 2
            and (not pk_cols or pk_cols.issubset(fk_cols))
            and len(non_key_payload_cols) <= 2
            and len(measures) == 0
        ):
            return TableArchetype.ASSOCIATIVE_JOIN_RELATION, measures, discriminators

        # Fact / Event table: explicit fct_/event/txn/log cue OR (>=2 FKs and >=1 numeric measure)
        t_low = tbl.table_name.lower()
        if (
            t_low.startswith(("fct_", "fact_"))
            or any(w in t_low for w in ("_events", "_txns", "_transactions", "_ledger", "_logs", "invoices", "orders", "payments"))
            and (len(all_fks) >= 1 and len(measures) >= 1)
            or (len(all_fks) >= 2 and len(measures) >= 1)
        ):
            return TableArchetype.FACT_EVENT, measures, discriminators

        # Slowly Changing Dimension (Type 2 SCD)
        if len(col_names_low.intersection(_SCD_COLS)) >= 2 or "dbt_valid_from" in col_names_low:
            return TableArchetype.SCD_ENTITY, measures, discriminators

        return TableArchetype.DOMAIN_ENTITY, measures, discriminators

    @classmethod
    def _fk_to_semantic_predicate(
        cls,
        from_col: str,
        source_class: str,
        target_class: str,
    ) -> tuple[str, bool]:
        """
        Synthesizes a meaningful domain predicate from a foreign-key column name:
          - `billed_to_customer_id` -> `BILLED_TO_CUSTOMER`
          - `parent_account_id` (self-FK) -> `HAS_PARENT_ACCOUNT` (`is_transitive=True`)
          - `customer_id` -> `HAS_CUSTOMER`
        """
        stem = re.sub(r"_(id|key|fk|sk|uuid)$", "", from_col.lower().strip())
        tokens = [ _TOKEN_ABBREVS.get(t, t) for t in stem.split("_") if t ]
        if source_class == target_class and tokens and tokens[0] in {"parent", "manager", "root", "super"}:
            pred = f"HAS_{'_'.join(t.upper() for t in tokens)}"
            return pred, True
        target_snake = re.sub(r"(?<!^)(?=[A-Z])", "_", target_class).upper()
        joined_upper = "_".join(t.upper() for t in tokens)
        if joined_upper and joined_upper != target_snake:
            # Role-qualified FK e.g. `billed_to_customer` or `primary_owner`
            if joined_upper.startswith(("BILLED_", "SHIPPED_", "ASSIGNED_", "OWNED_", "CREATED_", "APPROVED_", "MANAGED_", "ISSUED_")):
                return joined_upper, False
            return f"HAS_{joined_upper}", False
        return f"HAS_{target_snake}", False

    @staticmethod
    def _align_with_existing_tbox(
        induced_name: str,
        existing_tbox: EnterpriseCompiledTBox,
    ) -> tuple[str, bool]:
        """
        Checks if `induced_name` (e.g. `Customer`) matches or is a suffix/synonym of an existing
        unstructured document TBox class (e.g. `EnterpriseCustomer`), returning `(canonical_name, aligned)`.
        """
        if induced_name in existing_tbox.classes:
            return induced_name, True
        ind_low = induced_name.lower()
        for cls_name, cls_def in existing_tbox.classes.items():
            if cls_name in {"DataCatalog", "DataSchema", "DataTable", "DataColumn", "MetricDefinition", "BusinessTerm", "DataPipeline"}:
                continue
            syns_low = {s.lower() for s in cls_def.synonyms}
            if ind_low == cls_name.lower() or ind_low in syns_low:
                return cls_name, True
            # Align `Customer` <-> `EnterpriseCustomer`, `Incident` <-> `OperationalIncident`, `Vulnerability` <-> `SecurityVulnerability`
            if cls_name.lower().endswith(ind_low) and len(ind_low) >= 6:
                return cls_name, True
        return induced_name, False

    @classmethod
    def induce_from_schema(
        cls,
        request: SchemaOntologyInductionRequest,
        existing_tbox: EnterpriseCompiledTBox,
    ) -> tuple[
        dict[str, OntologyClassDef],
        dict[str, OntologyRelationDef],
        list[RawDocumentInput],
        SchemaOntologyInductionResult,
    ]:
        """
        Main entry point: compiles relational table schemas + optional dbt/Cortex semantic models
        into domain `OntologyClassDef`s, semantic `OntologyRelationDef`s, and physical-to-domain
        bridge `RawDocumentInput`s.
        """
        target_status = (
            OntologyStatus.QUARANTINED_CANDIDATE
            if request.quarantine_novel_concepts
            else OntologyStatus.APPROVED
        )
        new_classes: dict[str, OntologyClassDef] = {}
        new_relations: dict[str, OntologyRelationDef] = {}
        aligned_existing: set[str] = set()

        # 0. Ensure `IMPLEMENTS_DOMAIN_CLASS` meta-bridge predicate exists
        new_relations["IMPLEMENTS_DOMAIN_CLASS"] = OntologyRelationDef(
            predicate="IMPLEMENTS_DOMAIN_CLASS",
            domain_classes=["DataTable"],
            range_classes=["DataArtifact"],
            description="Links a physical warehouse table to the canonical business ontology class it materializes",
            status=OntologyStatus.APPROVED,
            confidence=1.0,
            source_kb_ids=[request.kb_id],
        )

        # 1. Semantic-First Pass: ingest dbt `semantic_models` / Snowflake Cortex semantic YAML dicts at confidence=0.99
        semantic_table_overrides: dict[str, str] = {}
        for sm in request.semantic_models:
            sm_name = str(sm.get("name") or "").strip()
            raw_model_ref = str(sm.get("table") or sm.get("model") or sm_name).strip()
            entities = sm.get("entities") or []
            measures = sm.get("measures") or []
            primary_ent = next(
                (e for e in entities if isinstance(e, dict) and str(e.get("type", "")).lower() == "primary"),
                entities[0] if entities and isinstance(entities[0], dict) else None,
            )
            raw_cls = str((primary_ent or {}).get("name") or sm_name)
            if not raw_cls:
                continue
            cand_cls = cls.normalize_table_to_class_name(raw_cls)
            canon_cls, was_aligned = cls._align_with_existing_tbox(cand_cls, existing_tbox)
            if was_aligned:
                aligned_existing.add(canon_cls)
            if raw_model_ref:
                semantic_table_overrides[raw_model_ref.lower()] = canon_cls

            m_names = [str(m.get("name")) for m in measures if isinstance(m, dict) and m.get("name")]
            desc = str(sm.get("description") or f"Certified semantic model class '{canon_cls}'").strip()
            new_classes[canon_cls] = OntologyClassDef(
                class_name=canon_cls,
                upper_category=cls.infer_upper_category(canon_cls, TableArchetype.DOMAIN_ENTITY),
                description=desc,
                synonyms=sorted({cand_cls, sm_name} - {canon_cls, ""}),
                required_properties=m_names[:10],
                source_kb_ids=[request.kb_id],
                confidence=0.99,
                status=OntologyStatus.APPROVED,
            )
            for ent in entities:
                if isinstance(ent, dict) and str(ent.get("type", "")).lower() == "foreign":
                    fk_name = str(ent.get("name") or "")
                    fk_expr = str(ent.get("expr") or f"{fk_name}_id")
                    tgt_cls, _ = cls._align_with_existing_tbox(
                        cls.normalize_table_to_class_name(fk_name), existing_tbox
                    )
                    pred, is_trans = cls._fk_to_semantic_predicate(fk_expr, canon_cls, tgt_cls)
                    new_relations[pred] = OntologyRelationDef(
                        predicate=pred,
                        domain_classes=[canon_cls],
                        range_classes=[tgt_cls],
                        description=f"Certified semantic model relation {canon_cls} -> {tgt_cls} via {fk_expr}",
                        is_functional=True,
                        is_transitive=is_trans,
                        source_kb_ids=[request.kb_id],
                        confidence=0.99,
                        status=OntologyStatus.APPROVED,
                    )

        # 2. Pre-index primary candidate tables per normalized class name (for implicit FK discovery & cross-platform merge)
        class_to_primary_table: dict[str, tuple[str, str]] = {}
        class_backing_tables: dict[str, list[CatalogTableSpec]] = {}

        for tbl in request.tables:
            if not request.include_staging_tables and cls.is_staging_or_temp_table(tbl):
                continue
            override = semantic_table_overrides.get(tbl.fqn.lower()) or semantic_table_overrides.get(tbl.table_name.lower())
            raw_cls = override or cls.normalize_table_to_class_name(tbl.table_name)
            canon_cls, _ = cls._align_with_existing_tbox(raw_cls, existing_tbox)
            pk_col = next(
                (c.name for c in tbl.columns if c.is_primary_key),
                next((c.name for c in tbl.columns if c.name.lower().endswith("_id")), "id"),
            )
            if canon_cls not in class_to_primary_table:
                class_to_primary_table[canon_cls] = (tbl.fqn, pk_col)
            # Also register under unaligned normalized name so `customer_id` still finds `EnterpriseCustomer`!
            if raw_cls not in class_to_primary_table:
                class_to_primary_table[raw_cls] = (tbl.fqn, pk_col)

        fqn_to_class: dict[str, str] = {}
        for tbl in request.tables:
            if not request.include_staging_tables and cls.is_staging_or_temp_table(tbl):
                continue
            override = semantic_table_overrides.get(tbl.fqn.lower()) or semantic_table_overrides.get(tbl.table_name.lower())
            raw_cls = override or cls.normalize_table_to_class_name(tbl.table_name)
            canon_cls, was_aligned = cls._align_with_existing_tbox(raw_cls, existing_tbox)
            if was_aligned:
                aligned_existing.add(canon_cls)
            fqn_to_class[tbl.fqn] = canon_cls

        # 3. Infer implicit FKs when enabled
        inferred_fks_map = (
            cls.infer_implicit_fks(request.tables, class_to_primary_table)
            if request.infer_implicit_foreign_keys
            else {}
        )
        total_implicit_fks = sum(len(v) for v in inferred_fks_map.values())

        # 4. Classify each table & induce classes, associative M:N relations, FK ObjectProperties, and subtype links
        mappings: list[InducedTableMapping] = []
        docs: list[RawDocumentInput] = []
        staging_skipped = 0
        assoc_promoted = 0

        for tbl in request.tables:
            inferred_fks = inferred_fks_map.get(tbl.fqn, [])
            combined_fks = list(tbl.foreign_keys) + inferred_fks
            archetype, measures, discriminators = cls.classify_table_archetype(
                tbl, combined_fks, include_staging=request.include_staging_tables
            )
            if archetype == TableArchetype.SKIPPED_STAGING:
                staging_skipped += 1
                mappings.append(
                    InducedTableMapping(
                        table_fqn=tbl.fqn,
                        platform=request.platform,
                        archetype=archetype,
                    )
                )
                continue

            if archetype == TableArchetype.ASSOCIATIVE_JOIN_RELATION and len(combined_fks) >= 2:
                assoc_promoted += 1
                fk_a, fk_b = combined_fks[0], combined_fks[1]
                cls_a = fqn_to_class.get(fk_a.to_table) or cls.normalize_table_to_class_name(fk_a.to_table.rsplit(".", 1)[-1])
                cls_b = fqn_to_class.get(fk_b.to_table) or cls.normalize_table_to_class_name(fk_b.to_table.rsplit(".", 1)[-1])
                cls_a, _ = cls._align_with_existing_tbox(cls_a, existing_tbox)
                cls_b, _ = cls._align_with_existing_tbox(cls_b, existing_tbox)
                assoc_stem = re.sub(r"^(bridge_|map_|rel_|lnk_|xref_)", "", tbl.table_name.lower())
                pred_name = f"ASSOCIATED_VIA_{assoc_stem.upper()}"
                new_relations[pred_name] = OntologyRelationDef(
                    predicate=pred_name,
                    domain_classes=[cls_a],
                    range_classes=[cls_b],
                    description=(
                        f"Many-to-many domain relation between {cls_a} and {cls_b} "
                        f"materialized by join table `{tbl.fqn}` ({fk_a.from_column} <-> {fk_b.from_column})"
                    ),
                    is_functional=False,
                    source_kb_ids=[request.kb_id],
                    confidence=0.92,
                    status=target_status,
                )
                mappings.append(
                    InducedTableMapping(
                        table_fqn=tbl.fqn,
                        platform=request.platform,
                        archetype=archetype,
                        induced_predicate_name=pred_name,
                        inferred_foreign_keys=inferred_fks,
                    )
                )
                continue

            canon_cls = fqn_to_class[tbl.fqn]
            class_backing_tables.setdefault(canon_cls, []).append(tbl)
            req_props = [
                c.name
                for c in tbl.columns
                if (c.is_primary_key or not c.nullable) and c.name.lower() not in _AUDIT_NOISE_COLS
            ][:10]
            scd_note = " [Bi-Temporal SCD Type-2]" if archetype == TableArchetype.SCD_ENTITY else ""
            existing_cls_def = new_classes.get(canon_cls) or existing_tbox.classes.get(canon_cls)
            syns = set(existing_cls_def.synonyms if existing_cls_def else [])
            raw_norm = cls.normalize_table_to_class_name(tbl.table_name)
            if raw_norm != canon_cls:
                syns.add(raw_norm)
            syns.add(tbl.table_name)

            eff_dom = normalize_domain_path(request.domain_path) if request.domain_path else ""
            new_classes[canon_cls] = OntologyClassDef(
                class_name=canon_cls,
                upper_category=(
                    existing_cls_def.upper_category
                    if existing_cls_def is not None and canon_cls in existing_tbox.classes
                    else cls.infer_upper_category(canon_cls, archetype)
                ),
                domain_path=(
                    existing_cls_def.domain_path
                    if existing_cls_def and existing_cls_def.domain_path
                    else eff_dom
                ),
                description=(
                    existing_cls_def.description
                    if existing_cls_def and existing_cls_def.description and canon_cls in existing_tbox.classes
                    else f"Domain {archetype.value} '{canon_cls}'{scd_note} backed by `{tbl.fqn}`. {tbl.comment}".strip()
                ),
                synonyms=sorted(syns - {canon_cls, ""}),
                required_properties=sorted(set((existing_cls_def.required_properties if existing_cls_def else []) + req_props))[:12],
                source_kb_ids=sorted(set((existing_cls_def.source_kb_ids if existing_cls_def else []) + [request.kb_id])),
                support_chunk_count=(existing_cls_def.support_chunk_count + 1) if existing_cls_def else 1,
                confidence=max(existing_cls_def.confidence if existing_cls_def else 0.0, 0.93),
                status=existing_cls_def.status if (existing_cls_def and canon_cls in existing_tbox.classes) else target_status,
            )

            # Check shared-PK subtype inheritance (`pk == single fk` to a different parent class)
            pk_names = [c.name for c in tbl.columns if c.is_primary_key]
            parent_cls: str | None = None
            if len(pk_names) == 1:
                pk_fk = next((fk for fk in combined_fks if fk.from_column.lower() == pk_names[0].lower()), None)
                if pk_fk:
                    cand_parent = fqn_to_class.get(pk_fk.to_table) or cls.normalize_table_to_class_name(pk_fk.to_table.rsplit(".", 1)[-1])
                    cand_parent, _ = cls._align_with_existing_tbox(cand_parent, existing_tbox)
                    if cand_parent != canon_cls:
                        parent_cls = cand_parent
                        new_relations["SUBCLASS_OF"] = OntologyRelationDef(
                            predicate="SUBCLASS_OF",
                            domain_classes=[canon_cls],
                            range_classes=[parent_cls],
                            description=f"Shared-PK subtype hierarchy: {canon_cls} rdfs:subClassOf {parent_cls}",
                            is_functional=True,
                            is_transitive=True,
                            source_kb_ids=[request.kb_id],
                            confidence=0.94,
                            status=target_status,
                        )

            # Induce semantic FK ObjectProperties (`HAS_CUSTOMER`, `BILLED_TO_CUSTOMER`, etc.)
            col_nullability = {c.name.lower(): c.nullable for c in tbl.columns}
            triples: list[dict[str, Any]] = [
                {
                    "subject": tbl.fqn,
                    "subject_class": "DataTable",
                    "predicate": "IMPLEMENTS_DOMAIN_CLASS",
                    "object": canon_cls,
                    "object_class": canon_cls,
                    "confidence": 0.96,
                    "qualifiers": {
                        "archetype": archetype.value,
                        "platform": request.platform,
                    },
                }
            ]
            fk_prose: list[str] = []
            for fk in combined_fks:
                tgt_cls = fqn_to_class.get(fk.to_table) or cls.normalize_table_to_class_name(fk.to_table.rsplit(".", 1)[-1])
                tgt_cls, _ = cls._align_with_existing_tbox(tgt_cls, existing_tbox)
                if parent_cls and tgt_cls == parent_cls and len(pk_names) == 1 and fk.from_column.lower() == pk_names[0].lower():
                    continue
                pred_name, is_trans = cls._fk_to_semantic_predicate(fk.from_column, canon_cls, tgt_cls)
                is_declared = not fk.constraint_name.startswith("inferred_")
                conf = 0.95 if is_declared else 0.86
                is_non_null = not col_nullability.get(fk.from_column.lower(), True)
                existing_rel = new_relations.get(pred_name)
                doms = sorted(set((existing_rel.domain_classes if existing_rel else []) + [canon_cls]))
                rngs = sorted(set((existing_rel.range_classes if existing_rel else []) + [tgt_cls]))
                new_relations[pred_name] = OntologyRelationDef(
                    predicate=pred_name,
                    domain_classes=doms,
                    range_classes=rngs,
                    description=(
                        f"Induced domain relation {canon_cls} --{pred_name}--> {tgt_cls} "
                        f"via `{tbl.fqn}.{fk.from_column}` -> `{fk.to_table}.{fk.to_column}`"
                    ),
                    is_functional=is_non_null or (existing_rel.is_functional if existing_rel else True),
                    is_transitive=is_trans,
                    source_kb_ids=[request.kb_id],
                    confidence=max(existing_rel.confidence if existing_rel else 0.0, conf),
                    status=target_status if conf >= 0.85 else OntologyStatus.QUARANTINED_CANDIDATE,
                )
                triples.append(
                    {
                        "subject": tbl.fqn,
                        "subject_class": "DataTable",
                        "predicate": "JOINS_WITH",
                        "object": fk.to_table,
                        "object_class": "DataTable",
                        "confidence": conf,
                        "qualifiers": {
                            "from_column": fk.from_column,
                            "to_column": fk.to_column,
                            "semantic_predicate": pred_name,
                            "inferred": not is_declared,
                        },
                    }
                )
                fk_prose.append(
                    f"- `{canon_cls}` --`{pred_name}`--> `{tgt_cls}` (join `{tbl.fqn}.{fk.from_column}` = `{fk.to_table}.{fk.to_column}`)"
                )

            for m_col in measures:
                metric_name = f"{canon_cls}_{cls.normalize_table_to_class_name(m_col)}"
                triples.append(
                    {
                        "subject": tbl.fqn,
                        "subject_class": "DataTable",
                        "predicate": "MEASURES_METRIC",
                        "object": metric_name,
                        "object_class": "MetricDefinition",
                        "confidence": 0.92,
                        "qualifiers": {"measure_column": m_col, "grain_class": canon_cls},
                    }
                )

            acls = list(tbl.acl_groups or request.default_acl_groups or ["public"])
            res_scheme = DataPlatformCatalogIngestor.platform_to_resource_scheme(request.platform)
            res_uri = f"{res_scheme}://{tbl.fqn}"
            docs.append(
                RawDocumentInput(
                    doc_id=f"schema_onto_{request.platform}_{tbl.fqn.replace('.', '_')}",
                    kb_id=request.kb_id,
                    tenant_id=request.tenant_id,
                    domain_tag=eff_dom or "schema_ontology",
                    title=f"Domain Concept {canon_cls} ({tbl.fqn})",
                    source_uri=res_uri,
                    acl_groups=acls,
                    content=(
                        f"# Domain Class `{canon_cls}` ({archetype.value})\n"
                        f"Physical Table: `{tbl.fqn}` ({request.platform}). {tbl.comment}\n"
                        f"Required Properties: {', '.join(req_props) or 'None'}\n"
                        f"Measures: {', '.join(measures) or 'None'}\n"
                        + ("\n".join(fk_prose) if fk_prose else "")
                    ),
                    metadata={
                        "platform": request.platform,
                        "table_fqn": tbl.fqn,
                        "induced_class": canon_cls,
                        "archetype": archetype.value,
                        "resource": res_uri,
                        "zero_model_parsed": True,
                        "structured_entities": [
                            {
                                "name": canon_cls,
                                "class_name": canon_cls,
                                "confidence": 0.96,
                                "summary": (
                                    f"Domain {archetype.value} '{canon_cls}' backed by "
                                    f"{request.platform} table {tbl.fqn}. {tbl.comment}".strip()
                                ),
                                "attributes": {
                                    "resource": res_uri,
                                    "platform": request.platform,
                                    "archetype": archetype.value,
                                },
                            }
                        ],
                        "structured_triples": triples,
                    },
                )
            )
            mappings.append(
                InducedTableMapping(
                    table_fqn=tbl.fqn,
                    platform=request.platform,
                    archetype=archetype,
                    induced_class_name=canon_cls,
                    parent_class_name=parent_cls,
                    inferred_foreign_keys=inferred_fks,
                    measure_columns=measures,
                    discriminator_columns=discriminators,
                )
            )

        cross_merged = sum(1 for tbls in class_backing_tables.values() if len(tbls) >= 2)
        result = SchemaOntologyInductionResult(
            tenant_id=request.tenant_id,
            kb_id=request.kb_id,
            platform=request.platform,
            tables_analyzed=len(request.tables),
            staging_tables_skipped=staging_skipped,
            domain_classes_induced=len(new_classes),
            domain_relations_induced=len([r for r in new_relations if r != "IMPLEMENTS_DOMAIN_CLASS"]),
            associative_join_tables_promoted=assoc_promoted,
            implicit_fks_inferred=total_implicit_fks,
            cross_platform_tables_merged=cross_merged,
            aligned_with_existing_tbox_classes=sorted(aligned_existing),
            table_mappings=mappings,
        )
        return new_classes, new_relations, docs, result
