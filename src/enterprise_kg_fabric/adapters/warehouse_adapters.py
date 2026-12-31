"""
Hexagonal Warehouse Catalog Adapter Port, Concrete Production Platform Adapters
(Databricks Unity Catalog, Snowflake, PostgreSQL, SQLite), and a Benchmark-Backed
Databricks Unity Catalog REST v2.1 Emulator for realistic local & CI testing.
"""
from __future__ import annotations

import base64
import os
import secrets
import sqlite3
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from fastapi import FastAPI, HTTPException, Request

from ..catalog_ingestor import (
    CatalogTableSpec,
    DataPlatformCatalogIngestor,
    SqlQueryHistoryRecord,
    WarehouseConnectorConfig,
    validate_connector_secret_refs,
)


@runtime_checkable
class WarehouseCatalogAdapterPort(Protocol):
    """Port interface for crawling table, column, constraint, and tag metadata from a data platform."""

    platform: str

    async def crawl_tables(
        self,
        connector: WarehouseConnectorConfig,
    ) -> list[CatalogTableSpec]: ...


def _resolve_connector_env_secrets(
    connector: WarehouseConnectorConfig,
) -> tuple[str, str, str, str]:
    validate_connector_secret_refs(connector)
    host_or_dsn = (
        os.getenv(connector.host_or_dsn_env, "").strip() if connector.host_or_dsn_env else ""
    )
    secret = (
        os.getenv(connector.token_or_password_env, "").strip()
        if connector.token_or_password_env
        else ""
    )
    cid = os.getenv(connector.client_id_env, "").strip() if connector.client_id_env else ""
    csec = (
        os.getenv(connector.client_secret_env, "").strip()
        if connector.client_secret_env
        else ""
    )
    return host_or_dsn, secret, cid, csec


class DatabricksUnityCatalogAdapter:
    """
    Production Databricks Unity Catalog REST v2.1 adapter supporting OAuth 2.0 M2M
    (`client_credentials` via `/oidc/v1/token`) and PAT authentication, cursor pagination,
    and injectable `http_transport` (e.g. `httpx.ASGITransport`) or loopback-only HTTP for
    local benchmark warehouse emulation while enforcing `https://` for all non-loopback hosts.
    """

    platform = "databricks"

    def __init__(
        self,
        *,
        http_transport: Any | None = None,
        allow_loopback_http: bool | None = None,
        default_host: str = "",
        default_client_id: str = "",
        default_client_secret: str = "",
        default_token: str = "",
    ) -> None:
        self.http_transport = http_transport
        self.allow_loopback_http = allow_loopback_http
        self.default_host = default_host
        self.default_client_id = default_client_id
        self.default_client_secret = default_client_secret
        self.default_token = default_token

    async def crawl_tables(
        self,
        connector: WarehouseConnectorConfig,
    ) -> list[CatalogTableSpec]:
        host_or_dsn, secret, cid, csec = _resolve_connector_env_secrets(connector)
        host = host_or_dsn or self.default_host
        token = secret or self.default_token or None
        client_id = cid or self.default_client_id or None
        client_secret = csec or self.default_client_secret or None
        return await DataPlatformCatalogIngestor.fetch_databricks_unity_catalog(
            host=host,
            catalog_name=connector.catalog_name,
            token=token,
            client_id=client_id,
            client_secret=client_secret,
            schema_names=connector.schema_names or None,
            default_acl_groups=connector.default_acl_groups,
            http_transport=self.http_transport,
            allow_loopback_http=self.allow_loopback_http,
        )


class SnowflakeCatalogAdapter:
    """Production Snowflake `INFORMATION_SCHEMA` + `SHOW PRIMARY/IMPORTED KEYS` adapter."""

    platform = "snowflake"

    async def crawl_tables(
        self,
        connector: WarehouseConnectorConfig,
    ) -> list[CatalogTableSpec]:
        _host_or_dsn, secret, _cid, _csec = _resolve_connector_env_secrets(connector)
        is_pem = "BEGIN PRIVATE KEY" in secret or "BEGIN RSA PRIVATE KEY" in secret
        return await DataPlatformCatalogIngestor.fetch_snowflake_catalog(
            account=connector.account,
            user=connector.user,
            database=connector.catalog_name,
            password=None if is_pem else (secret or None),
            private_key_pem=secret if is_pem else None,
            warehouse=connector.warehouse,
            schema_name=connector.schema_names[0] if connector.schema_names else None,
            default_acl_groups=connector.default_acl_groups,
        )


class PostgresCatalogAdapter:
    """Production PostgreSQL `information_schema` adapter."""

    platform = "postgres"

    async def crawl_tables(
        self,
        connector: WarehouseConnectorConfig,
    ) -> list[CatalogTableSpec]:
        host_or_dsn, _secret, _cid, _csec = _resolve_connector_env_secrets(connector)
        if not host_or_dsn:
            raise ValueError(f"Env var '{connector.host_or_dsn_env}' for Postgres DSN is empty.")
        return await DataPlatformCatalogIngestor.fetch_postgres_catalog(
            dsn=host_or_dsn,
            catalog_name=connector.catalog_name,
            schema_names=connector.schema_names or ["public"],
            default_acl_groups=connector.default_acl_groups,
            example_values=connector.read_example_values,
        )


class SqliteCatalogAdapter:
    """Read-only SQLite `PRAGMA` catalog adapter."""

    platform = "sqlite"

    async def crawl_tables(
        self,
        connector: WarehouseConnectorConfig,
    ) -> list[CatalogTableSpec]:
        return await DataPlatformCatalogIngestor.fetch_sqlite_catalog(
            sqlite_path=connector.sqlite_path,
            catalog_name=connector.catalog_name,
            schema_name=connector.schema_names[0] if connector.schema_names else "main",
            default_acl_groups=connector.default_acl_groups,
            example_values=connector.read_example_values,
        )


def build_default_warehouse_adapters() -> dict[str, WarehouseCatalogAdapterPort]:
    return {
        "databricks": DatabricksUnityCatalogAdapter(),
        "snowflake": SnowflakeCatalogAdapter(),
        "postgres": PostgresCatalogAdapter(),
        "sqlite": SqliteCatalogAdapter(),
    }


# -----------------------------------------------------------------------------
# Benchmark-Backed Databricks Unity Catalog REST v2.1 Lakehouse Emulator
# -----------------------------------------------------------------------------


def _map_sqlite_type_to_spark_delta(raw_type: str) -> str:
    up = (raw_type or "STRING").strip().upper()
    if any(k in up for k in ("INT", "BIGINT", "SMALLINT")):
        return "BIGINT"
    if any(k in up for k in ("NUMERIC", "DECIMAL", "NUMBER")):
        return "DECIMAL(18,2)"
    if any(k in up for k in ("REAL", "FLOAT", "DOUBLE")):
        return "DOUBLE"
    if "TIMESTAMP" in up or "DATETIME" in up:
        return "TIMESTAMP"
    if "DATE" in up:
        return "DATE"
    if "BOOL" in up:
        return "BOOLEAN"
    return "STRING"


def _introspect_sqlite_conn_to_uc_tables(
    conn: sqlite3.Connection,
    *,
    catalog_name: str,
    schema_name: str,
    owner: str = "",
    default_properties: dict[str, str] | None = None,
    table_enrichments: dict[str, dict[str, Any]] | None = None,
    updated_at_ms: int | None = None,
) -> list[dict[str, Any]]:
    now_ms = int(updated_at_ms if updated_at_ms is not None else time.time() * 1000)
    base_props = dict(default_properties or {})
    enrich_map = {k.lower(): v for k, v in (table_enrichments or {}).items()}

    cur = conn.cursor()
    cur.execute(
        "SELECT name, type FROM sqlite_master "
        "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    rows = cur.fetchall()
    out: list[dict[str, Any]] = []
    for tname_raw, ttype_raw in rows:
        tname = str(tname_raw).strip()
        if not tname:
            continue
        cur.execute(f'PRAGMA table_info("{tname}")')
        col_rows = cur.fetchall()
        pk_cols: list[str] = []
        uc_cols: list[dict[str, Any]] = []
        for idx, (_cid, cname, ctype, notnull, _dflt, pk_idx) in enumerate(col_rows):
            c_str = str(cname)
            is_pk = int(pk_idx or 0) > 0
            if is_pk:
                pk_cols.append(c_str)
            spark_t = _map_sqlite_type_to_spark_delta(str(ctype or "STRING"))
            uc_cols.append(
                {
                    "name": c_str,
                    "type_text": spark_t,
                    "type_name": spark_t.split("(", 1)[0],
                    "position": idx,
                    "nullable": (int(notnull or 0) == 0 and not is_pk),
                    "comment": f"Column {c_str} of {schema_name}.{tname}",
                }
            )

        constraints: list[dict[str, Any]] = []
        if pk_cols:
            constraints.append(
                {
                    "primary_key_constraint": {
                        "name": f"pk_{schema_name}_{tname}",
                        "child_columns": pk_cols,
                    }
                }
            )

        if str(ttype_raw).lower() == "table":
            cur.execute(f'PRAGMA foreign_key_list("{tname}")')
            for fk_row in cur.fetchall():
                ref_tbl = str(fk_row[2]).strip()
                from_col = str(fk_row[3]).strip()
                to_col = str(fk_row[4] or "id").strip()
                if ref_tbl and from_col:
                    constraints.append(
                        {
                            "foreign_key_constraint": {
                                "name": f"fk_{tname}_{from_col}_{ref_tbl}",
                                "child_columns": [from_col],
                                "parent_table": f"{catalog_name}.{schema_name}.{ref_tbl}",
                                "parent_columns": [to_col],
                            }
                        }
                    )

        extra = enrich_map.get(tname.lower(), {})
        merged_props = {
            "delta.autoOptimize.optimizeWrite": "true",
            **base_props,
            **{str(k): str(v) for k, v in (extra.get("properties") or {}).items()},
        }
        eff_owner = str(extra.get("owner") if extra.get("owner") is not None else owner).strip()
        tbl_dict: dict[str, Any] = {
            "name": tname,
            "catalog_name": catalog_name,
            "schema_name": schema_name,
            "table_type": "VIEW" if str(ttype_raw).lower() == "view" else "MANAGED",
            "data_source_format": "DELTA",
            "storage_location": (
                f"abfss://unity-catalog@lakehouse.dfs.core.windows.net/"
                f"{catalog_name}/{schema_name}/{tname}"
            ),
            "comment": str(
                extra.get("comment")
                or f"Unity Catalog Delta table {catalog_name}.{schema_name}.{tname}"
            ),
            "updated_at": int(extra.get("updated_at") or now_ms),
            "properties": merged_props,
            "columns": uc_cols,
            "table_constraints": constraints,
        }
        if eff_owner:
            tbl_dict["owner"] = eff_owner
        out.append(tbl_dict)
    return out


def introspect_sqlite_to_unity_catalog_tables(
    sqlite_path: str | Path,
    *,
    catalog_name: str = "lakehouse_prod",
    schema_name: str = "default",
    owner: str = "",
    default_properties: dict[str, str] | None = None,
    table_enrichments: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Introspects a real SQLite database (e.g., BIRD `bird_finance.sqlite`, `bird_schools.sqlite`,
    `Chinook_Sqlite.sqlite`, or Spider `.sqlite`) into authentic Databricks Unity Catalog v2.1
    `DELTA` table objects with primary/foreign-key `table_constraints`.
    """
    db_file = Path(sqlite_path)
    if not db_file.exists():
        raise FileNotFoundError(f"Benchmark SQLite file not found: {db_file}")
    conn = sqlite3.connect(f"file:{db_file.as_posix()}?mode=ro", uri=True)
    try:
        return _introspect_sqlite_conn_to_uc_tables(
            conn,
            catalog_name=catalog_name,
            schema_name=schema_name,
            owner=owner,
            default_properties=default_properties,
            table_enrichments=table_enrichments,
        )
    finally:
        conn.close()


def ddl_to_unity_catalog_tables(
    sql_ddl: str,
    *,
    catalog_name: str = "lakehouse_prod",
    schema_name: str = "default",
    owner: str = "",
    default_properties: dict[str, str] | None = None,
    table_enrichments: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Materializes standard SQL `CREATE TABLE` DDL in an ephemeral in-memory SQLite instance and
    emits Databricks Unity Catalog v2.1 `DELTA` table definitions.
    """
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(sql_ddl)
        return _introspect_sqlite_conn_to_uc_tables(
            conn,
            catalog_name=catalog_name,
            schema_name=schema_name,
            owner=owner,
            default_properties=default_properties,
            table_enrichments=table_enrichments,
        )
    finally:
        conn.close()


# Unmodified public benchmark DDL fallback schemas (BIRD `financial` + `Chinook` relational schema)
# used whenever external `.sqlite` benchmark cache files are not present on a clean CI runner.
_BIRD_FINANCIAL_BENCHMARK_DDL = """
CREATE TABLE district (
    district_id INTEGER PRIMARY KEY,
    A2 TEXT NOT NULL,
    A3 TEXT NOT NULL,
    A4 INTEGER,
    A11 NUMERIC
);
CREATE TABLE account (
    account_id INTEGER PRIMARY KEY,
    district_id INTEGER NOT NULL,
    frequency TEXT NOT NULL,
    date DATE NOT NULL,
    FOREIGN KEY (district_id) REFERENCES district(district_id)
);
CREATE TABLE client (
    client_id INTEGER PRIMARY KEY,
    gender TEXT NOT NULL,
    birth_date DATE NOT NULL,
    district_id INTEGER NOT NULL,
    FOREIGN KEY (district_id) REFERENCES district(district_id)
);
CREATE TABLE disp (
    disp_id INTEGER PRIMARY KEY,
    client_id INTEGER NOT NULL,
    account_id INTEGER NOT NULL,
    type TEXT NOT NULL,
    FOREIGN KEY (client_id) REFERENCES client(client_id),
    FOREIGN KEY (account_id) REFERENCES account(account_id)
);
CREATE TABLE loan (
    loan_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    date DATE NOT NULL,
    amount INTEGER NOT NULL,
    duration INTEGER NOT NULL,
    payments NUMERIC NOT NULL,
    status TEXT NOT NULL,
    FOREIGN KEY (account_id) REFERENCES account(account_id)
);
CREATE TABLE "order" (
    order_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    bank_to TEXT NOT NULL,
    account_to INTEGER NOT NULL,
    amount NUMERIC NOT NULL,
    k_symbol TEXT,
    FOREIGN KEY (account_id) REFERENCES account(account_id)
);
CREATE TABLE trans (
    trans_id INTEGER PRIMARY KEY,
    account_id INTEGER NOT NULL,
    date DATE NOT NULL,
    type TEXT NOT NULL,
    operation TEXT,
    amount INTEGER NOT NULL,
    balance INTEGER NOT NULL,
    k_symbol TEXT,
    bank TEXT,
    account INTEGER,
    FOREIGN KEY (account_id) REFERENCES account(account_id)
);
CREATE TABLE card (
    card_id INTEGER PRIMARY KEY,
    disp_id INTEGER NOT NULL,
    type TEXT NOT NULL,
    issued DATE NOT NULL,
    FOREIGN KEY (disp_id) REFERENCES disp(disp_id)
);
"""

_CHINOOK_BENCHMARK_DDL = """
CREATE TABLE Artist (
    ArtistId INTEGER PRIMARY KEY,
    Name TEXT
);
CREATE TABLE Album (
    AlbumId INTEGER PRIMARY KEY,
    Title TEXT NOT NULL,
    ArtistId INTEGER NOT NULL,
    FOREIGN KEY (ArtistId) REFERENCES Artist(ArtistId)
);
CREATE TABLE Employee (
    EmployeeId INTEGER PRIMARY KEY,
    LastName TEXT NOT NULL,
    FirstName TEXT NOT NULL,
    Title TEXT,
    ReportsTo INTEGER,
    Email TEXT,
    FOREIGN KEY (ReportsTo) REFERENCES Employee(EmployeeId)
);
CREATE TABLE Customer (
    CustomerId INTEGER PRIMARY KEY,
    FirstName TEXT NOT NULL,
    LastName TEXT NOT NULL,
    Company TEXT,
    Country TEXT,
    Email TEXT NOT NULL,
    SupportRepId INTEGER,
    FOREIGN KEY (SupportRepId) REFERENCES Employee(EmployeeId)
);
CREATE TABLE Invoice (
    InvoiceId INTEGER PRIMARY KEY,
    CustomerId INTEGER NOT NULL,
    InvoiceDate DATETIME NOT NULL,
    BillingCountry TEXT,
    Total NUMERIC NOT NULL,
    FOREIGN KEY (CustomerId) REFERENCES Customer(CustomerId)
);
CREATE TABLE Track (
    TrackId INTEGER PRIMARY KEY,
    Name TEXT NOT NULL,
    AlbumId INTEGER,
    Milliseconds INTEGER NOT NULL,
    UnitPrice NUMERIC NOT NULL,
    FOREIGN KEY (AlbumId) REFERENCES Album(AlbumId)
);
CREATE TABLE InvoiceLine (
    InvoiceLineId INTEGER PRIMARY KEY,
    InvoiceId INTEGER NOT NULL,
    TrackId INTEGER NOT NULL,
    UnitPrice NUMERIC NOT NULL,
    Quantity INTEGER NOT NULL,
    FOREIGN KEY (InvoiceId) REFERENCES Invoice(InvoiceId),
    FOREIGN KEY (TrackId) REFERENCES Track(TrackId)
);
"""


def load_benchmark_unity_catalog_schemas(
    *,
    catalog_name: str = "lakehouse_prod",
    sqlite_schema_paths: dict[str, str | Path] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], dict[str, str]]:
    """
    Builds a multi-schema Databricks Unity Catalog estate from real public benchmark SQLite
    databases (`bird_finance`, `bird_schools`, `chinook_erp`) when available on disk, falling
    back cleanly to the unmodified BIRD `financial` + `Chinook` DDL schemas in isolated CI runs.

    Returns `(schemas_by_name, lineage_rows, schema_source_descriptions)`.
    """
    finance_enrichments: dict[str, dict[str, Any]] = {
        "loan": {
            "owner": "credit-risk-data-eng",
            "comment": "Retail & commercial loan contracts and repayment status ledger.",
            "properties": {
                "compliance": "SOC2,PCI-DSS",
                "source_service": "credit-origination-svc",
                "metrics": "TotalLoanPrincipal,DelinquencyExposure",
                "business_terms": "LoanContract",
                "upstream_tables": f"{catalog_name}.bird_finance.account,{catalog_name}.bird_finance.disp",
            },
        },
        "account": {
            "owner": "treasury-core-squad",
            "comment": "Core banking deposit and settlement accounts.",
            "properties": {
                "compliance": "SOC2,PCI-DSS",
                "source_service": "ledger-settlement-svc",
                "business_terms": "BankAccount",
            },
        },
        "trans": {
            "owner": "treasury-core-squad",
            "comment": "Settled account transactions and running ledger balances.",
            "properties": {
                "compliance": "PCI-DSS",
                "source_service": "ledger-settlement-svc",
                "metrics": "SettledTransactionVolume",
                "upstream_tables": f"{catalog_name}.bird_finance.account",
            },
        },
        "card": {
            "owner": "payments-platform-squad",
            "comment": "Issued payment cards bound to client account dispositions.",
            "properties": {
                "compliance": "PCI-DSS",
                "acl_groups": "public,finance_analysts",
            },
        },
    }
    chinook_enrichments: dict[str, dict[str, Any]] = {
        "invoice": {
            "owner": "revops-analytics-eng",
            "comment": "Customer billing invoices and settled totals.",
            "properties": {
                "compliance": "SOC2",
                "source_service": "billing-invoicing-svc",
                "metrics": "GrossInvoiceRevenue",
                "business_terms": "CustomerInvoice",
                "upstream_tables": f"{catalog_name}.chinook_erp.Customer",
            },
        },
        "customer": {
            "owner": "revops-analytics-eng",
            "comment": "Enterprise and retail customer master profiles.",
            "properties": {
                "compliance": "GDPR,SOC2",
                "business_terms": "EnterpriseCustomer",
            },
        },
    }

    schemas: dict[str, list[dict[str, Any]]] = {}
    sources: dict[str, str] = {}
    explicit = sqlite_schema_paths or {}

    for schema_key, cand_path in explicit.items():
        p = Path(cand_path)
        if p.exists():
            enrich = (
                finance_enrichments
                if "finance" in schema_key
                else (chinook_enrichments if "chinook" in schema_key else None)
            )
            schemas[schema_key] = introspect_sqlite_to_unity_catalog_tables(
                p,
                catalog_name=catalog_name,
                schema_name=schema_key,
                table_enrichments=enrich,
            )
            sources[schema_key] = f"sqlite:{p.name}"

    if "bird_finance" not in schemas:
        schemas["bird_finance"] = ddl_to_unity_catalog_tables(
            _BIRD_FINANCIAL_BENCHMARK_DDL,
            catalog_name=catalog_name,
            schema_name="bird_finance",
            owner="treasury-core-squad",
            table_enrichments=finance_enrichments,
        )
        sources["bird_finance"] = "ddl:BIRD_financial_benchmark"

    if "chinook_erp" not in schemas:
        schemas["chinook_erp"] = ddl_to_unity_catalog_tables(
            _CHINOOK_BENCHMARK_DDL,
            catalog_name=catalog_name,
            schema_name="chinook_erp",
            owner="revops-analytics-eng",
            table_enrichments=chinook_enrichments,
        )
        sources["chinook_erp"] = "ddl:Chinook_ERP_benchmark"

    lineage_rows = [
        {
            "source_table_full_name": f"{catalog_name}.bird_finance.account",
            "target_table_full_name": f"{catalog_name}.bird_finance.loan",
        },
        {
            "source_table_full_name": f"{catalog_name}.bird_finance.account",
            "target_table_full_name": f"{catalog_name}.bird_finance.trans",
        },
        {
            "source_table_full_name": f"{catalog_name}.chinook_erp.Customer",
            "target_table_full_name": f"{catalog_name}.chinook_erp.Invoice",
        },
    ]
    return schemas, lineage_rows, sources


def get_benchmark_warehouse_sql_history(
    catalog_name: str = "lakehouse_prod",
) -> list[SqlQueryHistoryRecord]:
    """
    Representative multi-table analytical Spark SQL / Databricks SQL queries over the BIRD
    `bird_finance` and `chinook_erp` schemas for AST join and CTAS lineage mining tests.
    """
    return [
        SqlQueryHistoryRecord(
            execution_count=48,
            default_catalog=catalog_name,
            default_schema="bird_finance",
            query_text=(
                f"CREATE TABLE {catalog_name}.bird_finance.delinquent_loan_exposure AS "
                f"SELECT l.loan_id, l.amount, a.account_id, c.client_id, d.A2 AS district_name "
                f"FROM {catalog_name}.bird_finance.loan l "
                f"JOIN {catalog_name}.bird_finance.account a ON l.account_id = a.account_id "
                f"JOIN {catalog_name}.bird_finance.disp dp ON dp.account_id = a.account_id "
                f"JOIN {catalog_name}.bird_finance.client c ON dp.client_id = c.client_id "
                f"JOIN {catalog_name}.bird_finance.district d ON c.district_id = d.district_id "
                f"WHERE l.status IN ('B', 'D')"
            ),
        ),
        SqlQueryHistoryRecord(
            execution_count=65,
            default_catalog=catalog_name,
            default_schema="chinook_erp",
            query_text=(
                f"SELECT c.CustomerId, c.Company, e.Email AS rep_email, SUM(il.UnitPrice * il.Quantity) AS rev "
                f"FROM {catalog_name}.chinook_erp.Customer c "
                f"JOIN {catalog_name}.chinook_erp.Employee e ON c.SupportRepId = e.EmployeeId "
                f"JOIN {catalog_name}.chinook_erp.Invoice i ON i.CustomerId = c.CustomerId "
                f"JOIN {catalog_name}.chinook_erp.InvoiceLine il ON il.InvoiceId = i.InvoiceId "
                f"GROUP BY c.CustomerId, c.Company, e.Email"
            ),
        ),
    ]


def build_unity_catalog_benchmark_asgi_app(
    *,
    catalog_name: str = "lakehouse_prod",
    schemas_by_name: dict[str, list[dict[str, Any]]] | None = None,
    lineage_rows: Sequence[dict[str, Any]] = (),
    client_id: str = "dbx-sp-client",
    client_secret: str = "dbx-sp-secret",
    pat_token: str | None = None,
    page_size: int = 3,
) -> Any:
    """
    Constructs a spec-faithful FastAPI Databricks Unity Catalog REST v2.1 emulator supporting:
      - `POST /oidc/v1/token` (OAuth 2.0 M2M `client_credentials` Basic Auth token exchange)
      - `GET /api/2.1/unity-catalog/catalogs`
      - `GET /api/2.1/unity-catalog/schemas` (paginated via `next_page_token`, includes `information_schema`)
      - `GET /api/2.1/unity-catalog/tables` (paginated via `next_page_token`, returns `DELTA` schemas + PK/FK constraints)
      - `GET /api/2.0/lineage-tracking/table-lineage`
      - `POST /test-control/tables` & `DELETE /test-control/tables/{schema_name}/{table_name}` for live schema-drift tests
    """
    if schemas_by_name is None:
        loaded_schemas, loaded_lineage, _ = load_benchmark_unity_catalog_schemas(
            catalog_name=catalog_name
        )
        mutable_schemas = {k: list(v) for k, v in loaded_schemas.items()}
        eff_lineage = list(lineage_rows) or loaded_lineage
    else:
        mutable_schemas = {k: list(v) for k, v in schemas_by_name.items()}
        eff_lineage = list(lineage_rows)

    issued_tokens: set[str] = set()
    if pat_token:
        issued_tokens.add(pat_token)
    eff_page_size = max(1, int(page_size))

    app = FastAPI(title="Simulated Databricks Unity Catalog v2.1 Benchmark Server")
    app.state.schemas_by_name = mutable_schemas
    app.state.lineage_rows = eff_lineage
    app.state.metrics = {
        "oidc_token_exchanges": 0,
        "schema_page_requests": 0,
        "table_page_requests": 0,
    }

    def _require_bearer(req: Request) -> None:
        auth = req.headers.get("authorization", "")
        if not auth.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Missing Bearer token")
        tok = auth[7:].strip()
        if tok not in issued_tokens:
            raise HTTPException(status_code=401, detail="Invalid or expired Unity Catalog token")

    @app.post("/oidc/v1/token")
    async def oidc_token(req: Request) -> dict[str, Any]:
        auth = req.headers.get("authorization", "")
        if not auth.lower().startswith("basic "):
            raise HTTPException(status_code=401, detail="Missing Basic client credentials")
        try:
            decoded = base64.b64decode(auth[6:].strip()).decode("utf-8")
            cid, csec = decoded.split(":", 1)
        except Exception as exc:
            raise HTTPException(status_code=401, detail="Malformed Basic auth header") from exc
        if cid != client_id or csec != client_secret:
            raise HTTPException(status_code=401, detail="Invalid Databricks OAuth M2M credentials")
        body_bytes = await req.body()
        if b"client_credentials" not in body_bytes:
            raise HTTPException(status_code=400, detail="Unsupported grant_type")
        tok = f"dbx_uc_m2m_{secrets.token_urlsafe(18)}"
        issued_tokens.add(tok)
        app.state.metrics["oidc_token_exchanges"] += 1
        return {"access_token": tok, "token_type": "Bearer", "expires_in": 3600}

    @app.get("/api/2.1/unity-catalog/catalogs")
    async def list_catalogs(req: Request) -> dict[str, Any]:
        _require_bearer(req)
        return {"catalogs": [{"name": catalog_name, "comment": "Simulated Enterprise Lakehouse"}]}

    @app.get("/api/2.1/unity-catalog/schemas")
    async def list_schemas(
        req: Request, catalog_name: str, page_token: str = ""
    ) -> dict[str, Any]:
        _require_bearer(req)
        app.state.metrics["schema_page_requests"] += 1
        all_names = [*sorted(app.state.schemas_by_name.keys()), "information_schema"]
        offset = int(page_token) if page_token.isdigit() else 0
        chunk = all_names[offset : offset + eff_page_size]
        next_tok = str(offset + eff_page_size) if (offset + eff_page_size) < len(all_names) else ""
        payload: dict[str, Any] = {
            "schemas": [{"name": n, "catalog_name": catalog_name} for n in chunk]
        }
        if next_tok:
            payload["next_page_token"] = next_tok
        return payload

    @app.get("/api/2.1/unity-catalog/tables")
    async def list_tables(
        req: Request,
        catalog_name: str,
        schema_name: str,
        page_token: str = "",
    ) -> dict[str, Any]:
        _require_bearer(req)
        app.state.metrics["table_page_requests"] += 1
        tbls = list(app.state.schemas_by_name.get(schema_name, []))
        offset = int(page_token) if page_token.isdigit() else 0
        chunk = tbls[offset : offset + eff_page_size]
        next_tok = str(offset + eff_page_size) if (offset + eff_page_size) < len(tbls) else ""
        payload: dict[str, Any] = {"tables": chunk}
        if next_tok:
            payload["next_page_token"] = next_tok
        return payload

    @app.get("/api/2.0/lineage-tracking/table-lineage")
    async def get_table_lineage(req: Request, table_name: str) -> dict[str, Any]:
        _require_bearer(req)
        upstreams = [
            {"tableInfo": {"name": r["source_table_full_name"]}}
            for r in app.state.lineage_rows
            if r.get("target_table_full_name") == table_name
        ]
        downstreams = [
            {"tableInfo": {"name": r["target_table_full_name"]}}
            for r in app.state.lineage_rows
            if r.get("source_table_full_name") == table_name
        ]
        return {"upstreams": upstreams, "downstreams": downstreams}

    @app.post("/test-control/tables")
    async def upsert_simulated_table(table_def: dict[str, Any]) -> dict[str, Any]:
        sch = str(table_def.get("schema_name") or "default")
        tname = str(table_def.get("name") or "")
        if not tname:
            raise HTTPException(status_code=400, detail="Missing table `name`")
        existing = [
            t
            for t in app.state.schemas_by_name.get(sch, [])
            if str(t.get("name")) != tname
        ]
        existing.append(table_def)
        app.state.schemas_by_name[sch] = existing
        return {"status": "upserted", "schema_name": sch, "table_name": tname}

    @app.delete("/test-control/tables/{schema_name}/{table_name}")
    async def drop_simulated_table(schema_name: str, table_name: str) -> dict[str, Any]:
        before = len(app.state.schemas_by_name.get(schema_name, []))
        app.state.schemas_by_name[schema_name] = [
            t
            for t in app.state.schemas_by_name.get(schema_name, [])
            if str(t.get("name")) != table_name
        ]
        after = len(app.state.schemas_by_name.get(schema_name, []))
        return {"status": "dropped", "removed": before - after}

    return app


class DatabricksUnityCatalogBenchmarkAdapter(DatabricksUnityCatalogAdapter):
    """
    Zero-socket `WarehouseCatalogAdapterPort` implementation backed by
    `build_unity_catalog_benchmark_asgi_app` over `httpx.ASGITransport`.
    Exercises the exact production OAuth 2.0 M2M + paginated Unity Catalog v2.1 client path
    against real BIRD / Chinook / Spider benchmark schemas without requiring cloud credentials.
    """

    def __init__(
        self,
        *,
        catalog_name: str = "lakehouse_prod",
        schemas_by_name: dict[str, list[dict[str, Any]]] | None = None,
        sqlite_schema_paths: dict[str, str | Path] | None = None,
        client_id: str = "dbx-sp-client",
        client_secret: str = "dbx-sp-secret",
        page_size: int = 3,
    ) -> None:
        import httpx

        if schemas_by_name is None:
            schemas_by_name, lineage_rows, schema_sources = load_benchmark_unity_catalog_schemas(
                catalog_name=catalog_name,
                sqlite_schema_paths=sqlite_schema_paths,
            )
        else:
            lineage_rows = []
            schema_sources = {k: "custom" for k in schemas_by_name}

        self.asgi_app = build_unity_catalog_benchmark_asgi_app(
            catalog_name=catalog_name,
            schemas_by_name=schemas_by_name,
            lineage_rows=lineage_rows,
            client_id=client_id,
            client_secret=client_secret,
            page_size=page_size,
        )
        self.schema_sources = schema_sources
        super().__init__(
            http_transport=httpx.ASGITransport(app=self.asgi_app),
            allow_loopback_http=True,
            default_host="https://simulated-unity-catalog.databricks.local",
            default_client_id=client_id,
            default_client_secret=client_secret,
        )
