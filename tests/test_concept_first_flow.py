from __future__ import annotations

import pytest

from enterprise_kg_fabric.concept_flow import keep_cited_sentences
from enterprise_kg_fabric.concept_models import (
    ConceptClaim,
    ConceptConflict,
    ConceptRecord,
    ConceptSection,
    ConceptSource,
)
from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import (
    GraphRAGQueryRequest,
    KBSourceType,
    KGEntityNode,
    KGRelationEdge,
    OntologyStatus,
    QueryRouteDecision,
    RawDocumentInput,
    UpperOntologyCategory,
    VectorKBRegistration,
)
from enterprise_kg_fabric.page_scorer import PageKind
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

T = "t_flow"
PAY_TEXT = "Settled volume excludes reversals."
RISK_TEXT = "Settled volume includes reversals."


def _concept(domain: str, title: str, text: str, acl: list[str], kind: PageKind = PageKind.METRIC, **kw) -> ConceptRecord:
    slug = title.lower().replace(" ", "-")
    return ConceptRecord(
        concept_id=f"{domain}/{kind.value.lower()}/{slug}", tenant_id=T, domain_path=domain, kind=kind, title=title,
        description=text, acl_groups=acl, status=kw.pop("status", "stable"),
        sections=[ConceptSection(heading="Definition", claims=[ConceptClaim(text=text, source_id="s1", quote=text)])],
        sources=[ConceptSource(source_id="s1", kb_id="kb1", page_id=slug, title=title, url=f"https://wiki/{slug}", acl_groups=acl)],
        **kw,
    )  # fmt: skip


async def _service(with_concepts: bool = True, llm: object | None = None) -> EnterpriseKGOntologyService:
    kw = {"llm_extractor": llm, "use_live_llm": True} if llm else {}
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64, **kw)
    await svc.register_vector_kb(
        VectorKBRegistration(kb_id="kb1", tenant_id=T, domain_tag="finance/payments", source_type=KBSourceType.MANAGED_RAW_DOC_KB, table_name="x", embedding_dim=64)
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(doc_id=d, kb_id="kb1", tenant_id=T, domain_tag="finance/payments", title=t, content=c, acl_groups=["public"])
            for d, t, c in (
                ("parking", "Garage notes", "The visitor parking barrier code changes every Monday morning."),
                ("lunch", "Canteen", "The canteen serves soup on Tuesdays."),
            )
        ],
        native_kb_dim=64,
    )
    nodes = [
        KGEntityNode(entity_id=i, tenant_id=T, canonical_name=n, ontology_class="CloudService", upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET, domain_path="finance/payments", governance_bucket=OntologyStatus.APPROVED)
        for i, n in (("e1", "settlement-engine"), ("e2", "ledger-db"))
    ]
    edge = KGRelationEdge(edge_id="x1", tenant_id=T, source_entity_id="e1", target_entity_id="e2", predicate="DEPENDS_ON", source_kb_ids=["kb1"], governance_bucket=OntologyStatus.APPROVED)
    await svc.graph_store.upsert_entities_and_bitemporal_edges(T, nodes, [edge])
    if with_concepts:
        pay = _concept("finance/payments", "Settled Volume", PAY_TEXT, ["pay"], conflict_ids=["cf"], variant_concept_ids=["finance/risk/metric/settled-volume"])
        risk = _concept("finance/risk", "Settled Volume", RISK_TEXT, ["risk"], status="draft", conflict_ids=["cf"])
        eng = _concept("finance/payments", "Settlement Engine", "Settlement engine posts final entries.", ["public"], PageKind.SYSTEM)
        vol = _concept("finance/payments", "Volume", "Volume is a count of items.", ["public"])
        await svc.vector_store.save_concepts([pay, risk, eng, vol])
        await svc.vector_store.save_concept_conflicts(
            [ConceptConflict(conflict_id="cf", tenant_id=T, concept_ids=[pay.concept_id, risk.concept_id], summary="Reversals", quotes={pay.concept_id: PAY_TEXT, risk.concept_id: RISK_TEXT})]
        )
    return svc


async def _ask(svc: EnterpriseKGOntologyService, q: str, acl: tuple[str, ...] = ("pay", "risk", "public"), **kw):
    return await svc.query_graph_rag(GraphRAGQueryRequest(tenant_id=T, query=q, caller_acl_groups=list(acl), **kw))


@pytest.mark.asyncio
async def test_conflicting_definitions_are_both_returned() -> None:
    r = await _ask(await _service(), "What is settled volume?")
    assert r.route_taken == QueryRouteDecision.CONCEPT_LOOKUP and r.answerable
    assert {c.domain_path for c in r.concepts} == {"finance/payments", "finance/risk"}
    assert len(r.conflicts) == 1
    assert PAY_TEXT in r.synthesized_answer and RISK_TEXT in r.synthesized_answer
    assert "disagree" in r.synthesized_answer and "draft" in r.synthesized_answer
    assert {e.citations[0].quote for e in r.evidence} == {PAY_TEXT, RISK_TEXT}
    assert "count of items" not in r.synthesized_answer  # the broader concept "Volume" was not asked for


@pytest.mark.asyncio
async def test_domain_filter_leads_with_that_domain_and_mentions_the_other() -> None:
    r = await _ask(await _service(), "What is settled volume?", domain_filter=["finance/payments"])
    assert [c.domain_path for c in r.concepts] == ["finance/payments", "finance/risk"]
    assert r.synthesized_answer.index(PAY_TEXT) < r.synthesized_answer.index(RISK_TEXT)


@pytest.mark.asyncio
async def test_caller_who_sees_one_side_gets_no_hint_of_the_other() -> None:
    svc = await _service()
    r = await _ask(svc, "What is settled volume?", ("pay", "public"))
    assert [c.domain_path for c in r.concepts] == ["finance/payments"] and r.conflicts == []
    dump = r.model_dump_json()
    assert "risk" not in dump and "disagree" not in dump and "conflict\":true" not in dump
    rec = await svc.get_concept(T, "finance/payments/metric/settled-volume", caller_acl_groups=["pay"])
    assert rec is not None and "risk" not in rec.model_dump_json() and rec.conflict_ids == []
    recs = await svc.list_concepts(T, caller_acl_groups=["pay"])
    assert "risk" not in "".join(c.model_dump_json() for c in recs)


@pytest.mark.asyncio
async def test_relationship_question_uses_the_graph_seeded_by_the_concept() -> None:
    r = await _ask(await _service(), "What does settlement engine depend on?")
    assert r.route_taken == QueryRouteDecision.LOCAL_MULTIHOP_PPR and r.answerable
    assert "settlement-engine" in r.seed_entities_matched
    assert any(e.kind == "graph_fact" and "ledger-db" in e.text for e in r.evidence)
    assert r.fallback_reason == ""


@pytest.mark.asyncio
async def test_value_question_returns_the_definition_and_no_number() -> None:
    r = await _ask(await _service(), "What was settled volume in May?", ("pay",))
    assert r.route_taken == QueryRouteDecision.CONCEPT_LOOKUP
    assert PAY_TEXT in r.synthesized_answer and "system of record" in r.synthesized_answer
    body = r.synthesized_answer.split("Sources:")[0].replace("[1]", "")
    assert not any(ch.isdigit() for ch in body)


@pytest.mark.asyncio
async def test_fact_in_an_unselected_page_is_found_by_fallback() -> None:
    r = await _ask(await _service(), "When does the visitor parking barrier code change?")
    assert r.answerable and r.fallback_reason == "no_concept"
    assert any(e.kind == "chunk" and "every Monday" in e.text for e in r.evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize("q", ["What is the boiling point of tungsten?", "Who won the regatta in Valencia?"])
async def test_topic_outside_the_corpus_is_refused(q: str) -> None:
    r = await _ask(await _service(), q)
    assert r.answerable is False and r.synthesized_answer == "" and r.evidence == []
    assert r.fallback_reason == "insufficient_evidence"


@pytest.mark.asyncio
async def test_without_visible_concepts_results_match_the_old_flow() -> None:
    svc = await _service(with_concepts=False)
    for q in ("What does settlement-engine depend on?", "When does the canteen serve soup?"):
        old, new = await _ask(svc, q, use_concepts=False), await _ask(svc, q)
        skip = {"retrieval_latency_ms"}
        assert new.model_dump(exclude=skip) == old.model_dump(exclude=skip)


class _Synth(StructuredLLMExtractorAdapter):
    def __init__(self) -> None:
        super().__init__(provider="ollama", model_name="fake", use_live_llm=True)
        self.prompts: list[str] = []

    async def generate_text_async(self, prompt: str, system_prompt: str = "", **_: object) -> str:
        self.prompts.append(prompt)
        return "Settled volume excludes reversals [1]. The CFO approved it. It grew by 12% [9]."


@pytest.mark.asyncio
async def test_written_answer_keeps_only_cited_sentences() -> None:
    llm = _Synth()
    svc = await _service(llm=llm)
    r = await _ask(svc, "What is settled volume?", ("pay",), synthesize_with_llm=True)
    assert r.synthesized_answer == "Settled volume excludes reversals [1]."
    assert "<evidence id=" in llm.prompts[-1]


@pytest.mark.parametrize(
    "raw,kept",
    [
        ("A is B [1]. C is D.", "A is B [1]."),
        ("A is B. [1] C is D [2].", "A is B. [1] C is D [2]."),
        ("No citation at all.", ""),
        ("Bad id [7].", ""),
        ("- One [1]\n- Two\n- Three [2][1]", "- One [1]\n- Three [2][1]"),
    ],
)
def test_citation_filter(raw: str, kept: str) -> None:
    assert keep_cited_sentences(raw, 2) == kept


@pytest.mark.asyncio
async def test_disputed_sentence_is_evidence_even_when_the_writer_lost_it() -> None:
    svc = await _service()
    risk_id = "finance/risk/metric/settled-volume"
    rec = await svc.vector_store.get_concept(T, risk_id)
    filler = "The figure is refreshed at 2 in the morning."
    rec.sections = [ConceptSection(heading="Details", claims=[ConceptClaim(text=filler, source_id="s1", quote=filler)])]
    await svc.vector_store.save_concepts([rec])
    r = await _ask(svc, "What is settled volume?")
    ours = [e for e in r.evidence if e.concept_id == risk_id]
    assert ours[0].text == RISK_TEXT, "the answer model sees evidence only, so the rule must be in it"
    assert ours[0].citations[0].page_id == "settled-volume" and ours[0].domain_path == "finance/risk"
    pay = [e.text for e in r.evidence if e.concept_id != risk_id]
    assert pay.count(PAY_TEXT) == 1, "a sentence that is already a claim must not appear twice"
