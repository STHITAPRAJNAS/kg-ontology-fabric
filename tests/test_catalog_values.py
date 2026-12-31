"""What an agent needs to write SQL: types, meaning and spelling of values, and joins, also those nobody declared."""
from __future__ import annotations

import os
import sqlite3
import uuid
from pathlib import Path

import pytest

from enterprise_kg_fabric.catalog_ingestor import CatalogColumnSpec, CatalogIngestionRequest, CatalogTableSpec, DataPlatformCatalogIngestor, pick_examples
from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.services.context_service import ContextRequest

ADMIN_DSN = os.getenv("KG_FABRIC_TEST_PG_ADMIN_DSN", "")
DDL = """
CREATE TABLE customers (CustomerID INTEGER PRIMARY KEY, Segment TEXT, Note TEXT);
CREATE TABLE stations (StationID INTEGER PRIMARY KEY, Country TEXT);
CREATE TABLE sales (SaleID INTEGER PRIMARY KEY, CustomerID INTEGER, StationID INTEGER, Month TEXT);
"""
ROWS = [
    *(("INSERT INTO customers VALUES (%d, '%s', 'note %d')" % (i, ["SME", "LAM", "KAM"][i % 3], i)) for i in range(1, 61)),
    *(("INSERT INTO stations VALUES (%d, 'CZE')" % i) for i in range(1, 11)),
    # The stations of sales are other numbers than those of the table: no join
    *(("INSERT INTO sales VALUES (%d, %d, %d, '2012%02d')" % (i, 1 + i % 60, 500 + i, 1 + i % 12)) for i in range(1, 201)),
]


def _sqlite(folder: Path) -> Path:
    file = folder / "shop.sqlite"
    with sqlite3.connect(file) as c:
        c.executescript(DDL + ";\n".join(ROWS))
        c.execute("CREATE TABLE cards (id INTEGER PRIMARY KEY, buyer INTEGER REFERENCES customers)")
    c.close()
    return file


def _check(tables: list[CatalogTableSpec]) -> None:
    by = {t.table_name: t for t in tables}
    segment = next(c for c in by["customers"].columns if c.name.lower() == "segment")
    assert segment.all_values and set(segment.sample_values) == {"SME", "LAM", "KAM"}
    note = next(c for c in by["customers"].columns if c.name.lower() == "note")
    assert len(note.sample_values) == 5 and not note.all_values
    joins = {(k.from_column.lower(), k.to_table.split(".")[-1], k.matching_values) for k in by["sales"].foreign_keys}
    assert joins == {("customerid", "customers", 1.0)}, "names alone are not enough"


async def test_values_and_checked_joins_of_sqlite(tmp_path: Path) -> None:
    file = _sqlite(tmp_path)
    tables = await DataPlatformCatalogIngestor.fetch_sqlite_catalog(file, catalog_name="shop", example_values=True)
    _check(tables)
    card = next(t for t in tables if t.table_name == "cards").foreign_keys[0]
    assert card.to_column == "CustomerID", "a reference without a column means the primary key"
    plain = await DataPlatformCatalogIngestor.fetch_sqlite_catalog(file, catalog_name="shop")
    assert not any(c.sample_values for t in plain for c in t.columns), "off by default"
    assert not next(t for t in plain if t.table_name == "sales").foreign_keys


@pytest.mark.skipif(not ADMIN_DSN, reason="KG_FABRIC_TEST_PG_ADMIN_DSN is not set")
async def test_values_comments_and_checked_joins_of_postgres() -> None:
    import asyncpg

    schema = f"kgf_test_{uuid.uuid4().hex[:10]}"
    conn = await asyncpg.connect(ADMIN_DSN)
    try:
        await conn.execute(f"CREATE SCHEMA {schema}; SET search_path TO {schema}; {DDL} {';'.join(ROWS)}; COMMENT ON COLUMN customers.Segment IS 'client segment'; COMMENT ON TABLE customers IS 'who buys'; ANALYZE")
        tables = await DataPlatformCatalogIngestor.fetch_postgres_catalog(ADMIN_DSN, schema_names=[schema], example_values=True)
        _check(tables)
        customers = next(t for t in tables if t.table_name == "customers")
        assert customers.comment == "who buys" and customers.columns[1].comment == "client segment"
        plain = await DataPlatformCatalogIngestor.fetch_postgres_catalog(ADMIN_DSN, schema_names=[schema])
        assert not any(c.sample_values for t in plain for c in t.columns)
    finally:
        await conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
        await conn.close()


def test_columns_marked_as_personal_give_no_values() -> None:
    c = CatalogColumnSpec(name="mail", tags={"class": "PII"})
    pick_examples(c, ["a@b.example"], complete=True)
    assert not c.sample_values


async def test_an_agent_gets_types_meaning_values_and_joins(tmp_path: Path) -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    tables = await DataPlatformCatalogIngestor.fetch_sqlite_catalog(_sqlite(tmp_path), catalog_name="shop", example_values=True)
    next(c for t in tables for c in t.columns if c.name == "Segment").comment = "client segment"
    wide = CatalogTableSpec(catalog_name="shop", schema_name="main", table_name="wide", columns=[CatalogColumnSpec(name=f"c{i}", comment=f"thing {i}") for i in range(80)])
    wide.columns[70].comment = "yearly turnover of the shop"
    await svc.ingest_data_platform_catalog(CatalogIngestionRequest(tenant_id="t", kb_id="shop", platform="sqlite", tables=[*tables, wide]))
    p = await svc.get_context(ContextRequest(tenant_id="t", query="Who bought most in 2012?", kb_filter=["shop"], caller_acl_groups=["public"]))
    assert p.answerable, "the knowledge base was named, so its tables are offered without a word of the question in their names"
    assert "`Segment` (TEXT): client segment Values: 'SME'" in p.text or "`Segment` (TEXT): client segment Values: 'KAM'" in p.text or "`Segment` (TEXT): client segment Values: 'LAM'" in p.text
    assert "shop.main.sales.CustomerID = shop.main.customers.CustomerID (not declared, 100% of the checked values match)" in p.text
    p = await svc.get_context(ContextRequest(tenant_id="t", query="What is the yearly turnover in table wide?", kb_filter=["shop"], caller_acl_groups=["public"]))
    t = next(t for t in p.tables if t.name == "shop.main.wide")
    assert len(t.columns) == 80 and len(t.column_details) == 30 and "c70" in {c.name for c in t.column_details}
    small = await svc.get_context(ContextRequest(tenant_id="t", query="What is the yearly turnover in table wide?", kb_filter=["shop"], max_tokens=300, caller_acl_groups=["public"]))
    assert not next(t for t in small.tables if t.name == "shop.main.wide").column_details, "little room: names only"
