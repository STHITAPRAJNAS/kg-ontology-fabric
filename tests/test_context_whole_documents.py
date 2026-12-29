"""A pack holds the best documents as a whole, not only the passage that the search found."""
from __future__ import annotations

import pytest

from enterprise_kg_fabric.models import KBSourceType, RawDocumentInput, VectorKBRegistration
from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.services.context_service import ContextRequest

T = "acme"
FILL = "The team reviews this page every quarter and keeps older notes in the archive folder for reference. " * 5


async def _svc(hidden: bool = False) -> EnterpriseKGOntologyService:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await svc.register_vector_kb(
        VectorKBRegistration(kb_id="k", tenant_id=T, domain_tag="ops", source_type=KBSourceType.MANAGED_RAW_DOC_KB, table_name="x", embedding_dim=64)
    )
    runbook = (
        f"# Falcon gateway restart\n\nFalcon gateway restart steps for operators. {FILL}\n\n"
        f"# Background\n\n{FILL}{FILL}{FILL}\n\n# Limits\n\nWait 47 minutes between two attempts. {FILL}"
    )
    docs = [("runbook", "Falcon runbook", runbook)] + [(f"d{i}", f"Note {i}", f"Falcon gateway note number {i}. {FILL}") for i in range(12)]
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id=d, kb_id="k", tenant_id=T, domain_tag="ops", title=t, content=c, acl_groups=["public"]) for d, t, c in docs],
        native_kb_dim=64,
    )
    if hidden:
        for chunk in svc.vector_store._kb_tables["k"].values():
            if "47 minutes" in chunk.text:
                chunk.acl_groups = ["secret"]
    return svc


async def _ask(svc: EnterpriseKGOntologyService, **kw: object):
    return await svc.get_context(ContextRequest(tenant_id=T, query="Falcon gateway restart steps", caller_acl_groups=["public"], **kw))


@pytest.mark.asyncio
@pytest.mark.parametrize("tokens", [2000, 6000])
async def test_the_answer_further_down_in_the_best_document_is_in_the_pack(tokens: int) -> None:
    p = await _ask(await _svc(), max_tokens=tokens)
    assert p.items[0].sources[0].page_id == "runbook" and "47 minutes" not in p.items[0].text
    assert "47 minutes" in p.text and p.approx_tokens <= tokens
    assert len({i.sources[0].page_id for i in p.items}) >= 3  # and other documents are still there
    texts = [i.text for i in p.items]
    assert len(texts) == len(set(texts))


@pytest.mark.asyncio
async def test_a_passage_of_that_document_the_caller_may_not_read_stays_out() -> None:
    p = await _ask(await _svc(hidden=True), max_tokens=6000)
    assert p.items[0].sources[0].page_id == "runbook" and "47 minutes" not in p.model_dump_json()


async def test_a_full_pack_says_that_more_room_finds_more() -> None:
    """The size decides how much of an answer from several documents arrives, so an agent must hear that it can ask for more."""
    from enterprise_kg_fabric.services.context_service import ContextPack, ContextService, EvidenceItem
    from enterprise_kg_fabric.models import EvidenceCitation

    def pack(pages: int, max_tokens: int) -> ContextPack:
        evidence = [
            EvidenceItem(kind="chunk", text=f"Passage {i}. " + "word " * 100, citations=[EvidenceCitation(kb_id="kb", page_id=f"p{i % pages}", chunk_id=f"c{i}")])
            for i in range(12)
        ]
        p = ContextPack(query="q", answerable=True)
        ContextService._fill(p, evidence, max_tokens)
        return p

    full = pack(12, 800)
    assert full.left_out and str(full.left_out) in full.hint and "max_tokens" in full.hint
    assert pack(12, 8000).hint == "", "everything fits"
    assert pack(1, 800).hint == "", "one document: what is left out is more of the same"
    assert ContextRequest(query="q").max_tokens == 6000
