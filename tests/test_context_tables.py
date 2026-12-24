"""get_context finds the tables for a question among documents, and says how to join them."""
from __future__ import annotations

from enterprise_kg_fabric.catalog_ingestor import CatalogColumnSpec, CatalogForeignKeySpec, CatalogIngestionRequest, CatalogTableSpec
from enterprise_kg_fabric.models import RawDocumentInput
from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.services.context_service import ContextPack, ContextRequest


def _table(name: str, cols: list[str], fks: list[CatalogForeignKeySpec] = [], acl: str = "public") -> CatalogTableSpec:  # noqa: B006
    return CatalogTableSpec(
        catalog_name="lake", schema_name="race", table_name=name, acl_groups=[acl], foreign_keys=fks,
        columns=[CatalogColumnSpec(name=c, is_primary_key=c == "id") for c in cols],
    )


async def _svc() -> EnterpriseKGOntologyService:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id=f"d{i}", kb_id="wiki", tenant_id="t", title=f"Drivers meeting {i}", content=f"The drivers of the team met in week {i}. Drivers talked about results of the race.") for i in range(30)]
    )
    await svc.ingest_data_platform_catalog(
        CatalogIngestionRequest(tenant_id="t", kb_id="lake", tables=[
            _table("drivers", ["id", "surname", "birthday"]),
            _table("results", ["id", "driver_id", "points"], [CatalogForeignKeySpec(from_column="driver_id", to_table="lake.race.drivers", to_column="id")]),
            _table("salaries", ["id", "driver_id", "salary"], acl="group:hr"),
        ])
    )  # fmt: skip
    return svc


async def _ask(svc: EnterpriseKGOntologyService, q: str, **kw: object) -> ContextPack:
    return await svc.get_context(ContextRequest(tenant_id="t", query=q, caller_acl_groups=["public"], **kw))


async def test_tables_are_found_beside_many_documents_and_come_with_their_joins() -> None:
    svc = await _svc()
    p = await _ask(svc, "Which drivers scored the most points in their results?")
    by_name = {t.name: t for t in p.tables}
    assert {"lake.race.drivers", "lake.race.results"} <= set(by_name)
    assert by_name["lake.race.results"].joins == ["lake.race.results.driver_id = lake.race.drivers.id"]
    assert "points" in by_name["lake.race.results"].columns and "Join: lake.race.results.driver_id" in p.text
    assert any(i.kind == "passage" for i in p.items), "documents stay"


async def test_hidden_and_unrelated_tables_are_not_offered() -> None:
    svc = await _svc()
    p = await _ask(svc, "What is the salary of the drivers?")
    assert "salaries" not in p.model_dump_json()
    assert not (await _ask(svc, "How do I bake sourdough bread?")).tables
    only = await _ask(svc, "Which surname and birthday do the drivers have?", kb_filter=["lake"])
    assert only.answerable and only.tables
