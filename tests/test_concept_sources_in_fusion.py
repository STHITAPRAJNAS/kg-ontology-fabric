"""OKF concepts explain and point to pages. Those pages take part in the search for passages."""
from __future__ import annotations

import pytest
from test_concept_first_flow import _concept

from enterprise_kg_fabric.concept_flow import add_concept_passages
from enterprise_kg_fabric.concept_models import ConceptSource
from enterprise_kg_fabric.models import KBSourceType, RawDocumentInput, RetrievedChunkContext, VectorKBRegistration
from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.services.context_service import ContextRequest

T = "acme"
Q = "How long may a merchant wait before money from chargebacks is returned?"


async def _svc(acl: str = "public") -> EnterpriseKGOntologyService:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await svc.register_vector_kb(
        VectorKBRegistration(kb_id="k", tenant_id=T, domain_tag="ops", source_type=KBSourceType.MANAGED_RAW_DOC_KB, table_name="x", embedding_dim=64)
    )
    docs = [(f"n{i}", f"A merchant may wait before money is returned, note {i} about how long chargebacks take.", "public") for i in range(80)]
    docs.append(("policy", "Dispute reserve: released after 45 business days.", acl))
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id=d, kb_id="k", tenant_id=T, domain_tag="ops", title=d, content=c, acl_groups=[g]) for d, c, g in docs], native_kb_dim=64
    )
    c = _concept("ops", "Chargebacks", "Chargebacks hold money of a merchant in a reserve.", ["public"])
    c = c.model_copy(update={"tenant_id": T, "sources": [ConceptSource(source_id=s.source_id, kb_id="k", page_id="policy", acl_groups=["public"]) for s in c.sources]})
    await svc.vector_store.save_concepts([c])
    return svc


async def _pages(svc: EnterpriseKGOntologyService, **kw: object) -> list[str]:
    p = await svc.get_context(ContextRequest(tenant_id=T, query=Q, caller_acl_groups=["public"], max_tokens=6000, **kw))
    return [i.sources[0].page_id for i in p.items if i.kind == "passage"]


@pytest.mark.asyncio
async def test_a_page_that_a_concept_points_to_is_found_though_its_words_differ(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = await _svc()
    monkeypatch.setenv("KG_FABRIC_CONCEPT_WEIGHT", "0")
    assert "policy" not in (await _pages(svc))[:5]
    monkeypatch.setenv("KG_FABRIC_CONCEPT_WEIGHT", "2")
    assert "policy" in (await _pages(svc))[:5]


@pytest.mark.asyncio
async def test_the_pointer_gives_no_access(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_CONCEPT_WEIGHT", "5")
    assert "policy" not in await _pages(await _svc(acl="hr"))


@pytest.mark.asyncio
async def test_a_definition_comes_with_the_passages_behind_it() -> None:
    p = await (await _svc()).get_context(ContextRequest(tenant_id=T, query="What are chargebacks?", caller_acl_groups=["public"]))
    kinds = [i.kind for i in p.items]
    assert kinds[0] == "definition" and "passage" in kinds and "45 business days" in p.text


def test_found_by_both_beats_found_by_one() -> None:
    a, b, c = (RetrievedChunkContext(chunk_id=i, kb_id="k", doc_id=i, text=i, rrf_score=s) for i, s in (("a", 0.030), ("b", 0.029), ("c", 0.0)))
    out = add_concept_passages([a, b], [b.model_copy(), c], 1.0)
    assert [x.chunk_id for x in out] == ["b", "a", "c"] and "okf_concept_source" in out[0].retrieval_channels
