"""An OKF concept points to the pages its words come from and to the tables its data is in."""
from __future__ import annotations

import pytest
import yaml
from test_concept_updates import _FILL
from test_unfinished_work import T, _LLM, _svc

from enterprise_kg_fabric.concept_models import table_mentions
from enterprise_kg_fabric.models import KGEntityNode, OntologyStatus, RawDocumentInput, UpperOntologyCategory

RES = "databricks://sales.gold.refunds"


def test_only_dotted_names_count_as_table_mentions() -> None:
    text = "Rows come from `gold.refunds` and Sales.Gold.Refunds, e.g. daily. See wiki.example.com/x, v1.2 and a.b@corp.com."
    assert table_mentions(text) == ["gold.refunds", "sales.gold.refunds"]


async def _built(*tables: tuple[str, list[str]]):
    svc = await _svc(_LLM(), ["Gift Card Policy"])
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id="d9", kb_id="kb", tenant_id=T, domain_tag="retail/returns", title="Refund Window Policy", acl_groups=["public"],
                          content="# Refund Window Policy\nThe refund window requires approval within 9 days. The rows are in gold.refunds." + _FILL,
                          metadata={"page_id": "p9", "chunk_index": 0, "space": "RET", "author": "ann", "labels": ["policy", "approved"]})],
        native_kb_dim=64,
    )  # fmt: skip
    await svc.build_or_update_knowledge_graph(tenant_id=T, scope="okf")
    await svc.graph_store.upsert_entities_and_bitemporal_edges(
        T,
        [
            KGEntityNode(entity_id=f"t{i}", tenant_id=T, canonical_name=fqn, ontology_class="DataTable", upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                         governance_bucket=OntologyStatus.APPROVED, acl_groups=acl, properties={"resource": f"databricks://{fqn}"})
            for i, (fqn, acl) in enumerate(tables)
        ],
        [],
    )  # fmt: skip
    return svc


async def _front(svc, acls: list[str]) -> dict:
    files = (await svc.export_ontology_okf_bundle(tenant_id=T, caller_acl_groups=acls)).files
    assert okf_ok(files)
    return yaml.safe_load(next(v for k, v in files.items() if "refund-window" in k).split("---")[1])


def okf_ok(files: dict[str, str]) -> bool:
    from enterprise_kg_fabric.okf_bundles import validate_okf_v03_bundle

    return not validate_okf_v03_bundle(files).get("errors")


@pytest.mark.asyncio
async def test_export_points_to_the_page_and_to_the_table() -> None:
    fm = await _front(await _built(("sales.gold.refunds", ["public"])), ["public"])
    assert fm["resource"] == RES and fm["sources"][0]["resource"].endswith("/d9")
    assert [r["type"] for r in fm["relations"]] == ["describes_asset"]


@pytest.mark.asyncio
async def test_pointer_is_left_out_when_unclear_hidden_or_unknown() -> None:
    two = await _built(("sales.gold.refunds", ["public"]), ("emea.gold.refunds", ["public"]))
    assert "resource" not in await _front(two, ["public"]), "two tables fit, so do not guess"
    hidden = await _built(("sales.gold.refunds", ["finance"]))
    assert "resource" not in await _front(hidden, ["public"])
    assert (await _front(hidden, ["public", "finance"]))["resource"] == RES
    assert "resource" not in await _front(await _built(), ["public"])
