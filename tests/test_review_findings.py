"""Defects that a second reviewer found on 2026-12-24, each with the case that shows it."""
from __future__ import annotations

import pytest
from test_unfinished_work import T, TITLES, _LLM, _svc

from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal
from enterprise_kg_fabric.concept_models import ConceptConflict
from enterprise_kg_fabric.concept_writer import ConceptWriter
from enterprise_kg_fabric.mcp_server import KGFabricMcpServer
from enterprise_kg_fabric.models import KBSourceType, OntologyClassDef, OntologyStatus, RawDocumentInput, UpperOntologyCategory, VectorKBRegistration


def _who(*groups: str) -> AuthPrincipal:
    return AuthPrincipal(subject="u", tenant_id=T, acl_groups=[*groups, "public"], roles={"reader", "writer"})


async def _two_kbs():
    svc = await _svc(_LLM())
    await svc.register_vector_kb(
        VectorKBRegistration(kb_id="mna", tenant_id=T, domain_tag="exec", source_type=KBSourceType.MANAGED_RAW_DOC_KB, table_name="m", embedding_dim=64)
    )
    await svc.ingest_raw_documents([RawDocumentInput(doc_id="x", kb_id="mna", tenant_id=T, domain_tag="exec", title="Deal", content="Project Falcon buys a rival.", acl_groups=["exec"])])
    tbox = (await svc.load_or_get_tbox(T)).model_copy(deep=True)
    for name, kbs in (("TakeoverTarget", ["mna"]), ("RefundRule", ["kb", "mna"])):
        tbox.classes[name] = OntologyClassDef(
            class_name=name, description=f"{name} text", upper_category=UpperOntologyCategory.BUSINESS_CONCEPT if hasattr(UpperOntologyCategory, "BUSINESS_CONCEPT") else next(iter(UpperOntologyCategory)),
            status=OntologyStatus.APPROVED, source_kb_ids=kbs, support_chunk_count=3,
        )
    await svc.governance.save_and_publish_tbox(tbox)
    return svc


@pytest.mark.asyncio
async def test_classes_found_only_in_a_hidden_knowledge_base_are_not_shown() -> None:
    svc = await _two_kbs()
    for groups, sees in ((("staff",), False), (("exec",), True)):
        token = set_current_principal(_who(*groups))
        try:
            tbox = await svc.visible_tbox(T)
            drafts = await svc.propose_ontology_files(T, {})
        finally:
            reset_current_principal(token)
        assert ("TakeoverTarget" in tbox.classes) is sees and "RefundRule" in tbox.classes
        assert ("TakeoverTarget" in str(drafts)) is sees and ("mna" in str(drafts)) is sees


@pytest.mark.asyncio
async def test_a_crash_leaves_no_conflict_about_a_concept_that_was_never_written(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = await _svc(_LLM())
    svc.concepts.save_every = 1
    import enterprise_kg_fabric.services.concept_service as cs

    match, write, n = cs.match_concepts, ConceptWriter.write, [0]

    def with_conflict(*a, **kw):
        groups, _ = match(*a, **kw)
        ids = [g.concept_id for g in groups]
        return groups, [
            ConceptConflict(conflict_id="first", tenant_id=T, concept_ids=ids[:2], summary="s"),
            ConceptConflict(conflict_id="last", tenant_id=T, concept_ids=[ids[0], ids[-1]], summary="s"),
        ]

    def dies(self, *a, **kw):
        n[0] += 1
        if n[0] == len(TITLES):
            raise RuntimeError("process died")
        return write(self, *a, **kw)

    monkeypatch.setattr(cs, "match_concepts", with_conflict)
    monkeypatch.setattr(ConceptWriter, "write", dies)
    with pytest.raises(RuntimeError):
        await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert [c.conflict_id for c in await svc.vector_store.list_concept_conflicts(T)] == ["first"]
    assert svc.ingestion.progress_of(T) == "", "a build that ended shows no progress"
    monkeypatch.setattr(ConceptWriter, "write", write)
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert {c.conflict_id for c in await svc.vector_store.list_concept_conflicts(T)} == {"first", "last"}


@pytest.mark.asyncio
async def test_a_settled_conflict_is_no_longer_shown_as_open_in_the_list() -> None:
    svc = await _svc(_LLM())
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    a, b = [c for c in await svc.vector_store.list_concepts(T)][:2]
    await svc.vector_store.save_concepts([c.model_copy(update={"conflict_ids": ["cf"]}) for c in (a, b)])
    mcp = KGFabricMcpServer(svc)
    for status, shown in (("open", 2), ("resolved", 0)):
        await svc.vector_store.save_concept_conflicts([ConceptConflict(conflict_id="cf", tenant_id=T, concept_ids=[a.concept_id, b.concept_id], summary="s", status=status)])
        from enterprise_kg_fabric.mcp_tools import ListConceptsArgs, _list_concepts

        out = await _list_concepts(mcp.service, ListConceptsArgs(tenant_id=T, caller_acl_groups=["public"]))
        assert sum(c["has_visible_conflict"] for c in out["concepts"]) == shown
