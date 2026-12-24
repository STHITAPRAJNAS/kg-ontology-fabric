"""Apache Ossie semantic models in and out."""
from __future__ import annotations

import yaml

from enterprise_kg_fabric.ontology_governance import DataContractIngestionRequest
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

MODEL = """
version: 0.3.0.dev0
name: sales
datasets:
  - name: orders
    source: shop.public.orders
    primary_key: [id]
    description: One row per order
    ai_context: {synonyms: [purchases]}
    fields:
      - {name: id, expression: {sql: order_id}, datatype: Integer}
      - {name: buyer, expression: {sql: customer_id}, datatype: Integer}
      - {name: amount, expression: {sql: amount}, datatype: Decimal}
    metrics:
      - {name: revenue, expression: {sql: SUM(amount)}, description: All money taken, ai_context: {synonyms: [turnover]}}
  - name: customers
    source: {kind: table, identifier: [shop, public, customers]}
    primary_key: [id]
    fields:
      - {name: id, expression: {sql: id}, datatype: Integer}
relationships:
  - {name: o_c, from: orders, to: customers, from_columns: [buyer], to_columns: [id]}
metrics:
  - {name: spend_per_customer, expression: {sql: SUM(orders.amount) / COUNT(DISTINCT customers.id)}}
"""


async def test_an_ossie_model_is_read_searched_and_written_again() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    r = await svc.ingest_data_contract(
        DataContractIngestionRequest(tenant_id="t", kb_id="k", yaml_text=MODEL, stage_as_proposal=False, default_acl_groups=["group:fin"])
    )
    assert r.tables_parsed == 2
    names = {e.source_entity_id: e for e in await svc.graph_store.get_all_edges("t", active_only=True) if e.predicate == "JOINS_WITH"}
    assert [e.qualifiers["from_column"] for e in names.values()] == ["customer_id"], "a join uses the real column, not the name in the model"
    hits = await svc.vector_store.hybrid_search_chunks("t", "what is turnover", [0.1] * 64, caller_acl_groups=["group:fin"])
    assert any("SUM(amount)" in h.text for h in hits)

    out = await svc.export_ossie_model("t", ["group:fin"])
    orders = next(d for d in out["datasets"] if d["name"] == "orders")
    assert out["version"] == "0.3.0.dev0" and orders["source"] == "shop.public.orders" and orders["primary_key"] == ["order_id"]
    assert orders["metrics"] == [{"name": "revenue", "expression": {"sql": "SUM(amount)"}, "description": "All money taken", "ai_context": {"synonyms": ["turnover"]}}]
    assert [(x["from"], x["from_columns"], x["to"], x["to_columns"]) for x in out["relationships"]] == [("orders", ["customer_id"], "customers", ["id"])]
    assert out["metrics"][0]["expression"] == {"sql": "SUM(orders.amount) / COUNT(DISTINCT customers.id)"}
    yaml.safe_dump(out)


async def test_the_older_shape_is_read_and_hidden_tables_are_not_written() -> None:
    import pytest

    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    old = {"version": "0.1.1", "semantic_model": [{k: v for k, v in yaml.safe_load(MODEL).items() if k != "version"}]}
    await svc.ingest_data_contract(DataContractIngestionRequest(tenant_id="t", kb_id="k", payload=old, stage_as_proposal=False, default_acl_groups=["group:fin"]))
    assert len((await svc.export_ossie_model("t", ["group:fin"]))["datasets"]) == 2
    with pytest.raises(ValueError, match="no table"):
        await svc.export_ossie_model("t", ["group:hr"])
