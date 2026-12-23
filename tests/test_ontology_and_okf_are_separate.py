"""
The ontology (which kinds of things and relations exist) and OKF concepts (what the pages say, packed for
people and agents) are made separately. Neither may change the other, and an export only reads.
"""
from __future__ import annotations

import pytest
from test_concept_first_flow import T as FT
from test_concept_first_flow import _service as concept_service
from test_unfinished_work import TITLES, T, _LLM, _svc, _titles

from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal

CID = "finance/risk/metric/settled-volume"


async def _ontology(svc) -> str:
    """What the ontology says, without the time an empty one was first loaded."""
    return (await svc.load_or_get_tbox(T)).model_dump_json(include={"version", "classes", "relations", "audit_trail", "covered_kb_ids"})


@pytest.mark.asyncio
async def test_okf_concepts_can_be_built_without_touching_ontology_or_graph() -> None:
    svc = await _svc(_LLM())
    before = await _ontology(svc)
    r = await svc.build_or_update_knowledge_graph(tenant_id=T, scope="okf")
    assert await _titles(svc) == sorted(TITLES)
    assert await _ontology(svc) == before and not await svc.graph_store.get_all_edges(T)
    assert r.llm_calls_by_stage["ONTOLOGY"] == r.llm_calls_by_stage["EXTRACTION"] == 0


@pytest.mark.asyncio
async def test_ontology_and_graph_can_be_built_without_okf_and_concepts_added_later() -> None:
    llm = _LLM()
    svc = await _svc(llm)
    r = await svc.build_or_update_knowledge_graph(tenant_id=T, scope="graph")
    assert await _titles(svc) == [] and r.llm_calls_by_stage["CONCEPT_WRITE"] == 0
    assert [e.predicate for e in await svc.graph_store.get_all_edges(T)] == ["DEPENDS_ON"]
    ontology, read = await _ontology(svc), len(llm.extracted)
    await svc.build_or_update_knowledge_graph(tenant_id=T, scope="okf")
    assert await _titles(svc) == sorted(TITLES)
    assert await _ontology(svc) == ontology and len(llm.extracted) == read


@pytest.mark.asyncio
async def test_unknown_scope_is_refused() -> None:
    with pytest.raises(ValueError, match="scope"):
        await (await _svc(_LLM())).build_or_update_knowledge_graph(tenant_id=T, scope="ontolgy")


@pytest.mark.asyncio
async def test_reviewing_a_concept_does_not_save_the_ontology_and_hides_its_name(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = await concept_service()
    saved: list[object] = []

    async def save(tbox: object) -> None:
        saved.append(tbox)

    monkeypatch.setattr(svc.governance, "save_and_publish_tbox", save)
    steward = AuthPrincipal(subject="ann", tenant_id=FT, roles={"reader", "steward"}, acl_groups=["risk", "public"], steward_domains=["finance/risk"])
    tok = set_current_principal(steward)
    try:
        await svc.concepts.review_concept(FT, CID, "approve", "checked")
        assert [e.concept_name for e in await svc.get_ontology_audit_trail(FT)] == [CID]
    finally:
        reset_current_principal(tok)
    assert not saved, "a review must not overwrite an ontology change made at the same moment"
    tok = set_current_principal(AuthPrincipal(subject="bob", tenant_id=FT, roles={"reader"}, acl_groups=["public"]))
    try:
        assert await svc.get_ontology_audit_trail(FT) == []
    finally:
        reset_current_principal(tok)


@pytest.mark.asyncio
async def test_okf_export_reads_and_changes_nothing() -> None:
    llm = _LLM()
    svc = await _svc(llm)
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    calls, ontology = llm.total_calls, await _ontology(svc)
    concepts = [c.model_dump_json() for c in await svc.vector_store.list_concepts(T)]
    await svc.export_ontology_okf_bundle(tenant_id=T)
    assert (llm.total_calls, await _ontology(svc)) == (calls, ontology)
    assert [c.model_dump_json() for c in await svc.vector_store.list_concepts(T)] == concepts
