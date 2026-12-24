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


class _CutsLongReplies(_LLM):
    """Like a local model at its output limit: no answer, unless the prompt asks for a short one."""

    def __init__(self, short_works: bool) -> None:
        super().__init__()
        self.short_works, self.prompts = short_works, []

    def generate_text_sync(self, prompt: str, system_prompt: str = "", *, json_format: object = None) -> str | None:
        if prompt.startswith("Write structured JSON sections"):
            self.prompts.append(prompt)
            if "Write at most" not in prompt or not self.short_works:
                return None
        return super().generate_text_sync(prompt, system_prompt, json_format=json_format)


@pytest.mark.asyncio
@pytest.mark.parametrize("short_works", [True, False])
async def test_a_reply_that_was_cut_off_is_asked_for_again_in_short(short_works: bool) -> None:
    llm = _CutsLongReplies(short_works)
    svc = await _svc(llm)
    report = await svc.build_or_update_knowledge_graph(tenant_id=T)
    concepts = await svc.vector_store.list_concepts(T)
    assert len(llm.prompts) % 2 == 0 and len(set(llm.prompts)) == len(llm.prompts) > 0, "never the same prompt twice"
    if short_works:
        assert len(concepts) == len(llm.prompts) // 2, "a second try that worked is a finished page"
        assert all("short_version" in (c.draft_reason or "") for c in concepts), "the steward can see it"
        before = len(llm.prompts)
        await svc.build_or_update_knowledge_graph(tenant_id=T)
        assert len(llm.prompts) == before, "nothing is left to do for the next build"
    else:
        assert not concepts, report


def test_the_choice_of_different_passages_is_the_same_as_comparing_with_every_pick() -> None:
    import random

    from enterprise_kg_fabric.adaptive_router import PluggableCrossEncoderReranker
    from enterprise_kg_fabric.models import RetrievedChunkContext

    rng = random.Random(3)
    words = [f"w{i}" for i in range(60)]
    chunks = [
        RetrievedChunkContext(chunk_id=str(i), kb_id="k", doc_id=str(i), text=" ".join(rng.sample(words, 20)), rrf_score=rng.random() / 30)
        for i in range(40)
    ]
    rr = PluggableCrossEncoderReranker()
    sets = [rr._tokenize(c.text) for c in chunks]
    q = rr._tokenize("w1 w2 w3")
    raw = [c.rrf_score + 0.004 * len(q & s) / len(q) + sum(0.012 for t in q & s if any(ch.isdigit() for ch in t)) for c, s in zip(chunks, sets)]
    lo, span = min(raw), max(raw) - min(raw)
    want: list[int] = []
    while len(want) < 15:
        left = [i for i in range(40) if i not in want]
        want.append(max(left, key=lambda i: rr.mmr_lambda * (raw[i] - lo) / span - (1 - rr.mmr_lambda) * max((len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for j in want), default=0.0)))
    assert [c.chunk_id for c in rr.rerank_chunks("w1 w2 w3", chunks, 15)] == [str(i) for i in want]


@pytest.mark.parametrize(("live", "calls", "env", "want"), [(True, 1, "", 200), (True, 32, "", 2000), (False, 1, "", 2000), (True, 1, "50", 50)])
def test_a_slow_llm_saves_its_facts_more_often(live: bool, calls: int, env: str, want: int, monkeypatch: pytest.MonkeyPatch) -> None:
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService

    monkeypatch.setenv("KG_FABRIC_BUILD_BATCH_CHUNKS", env)
    svc = EnterpriseKGOntologyService(llm_extractor=_LLM(), canonical_embedding_dim=64, use_live_llm=live, llm_concurrency=calls)
    assert svc.build_batch_chunks == want
