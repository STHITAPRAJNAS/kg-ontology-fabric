"""A failed call, an empty budget, a crash or a second build must not lose or double anything."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from llm_fakes import direction_answers
from test_concept_updates import _FILL, _TrackingConceptUpdateLLM

from enterprise_kg_fabric.call_watch import MAX_FAILED_TRIES
from enterprise_kg_fabric.models import KBSourceType, RawDocumentInput, VectorChunkRecord, VectorKBRegistration
from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.services.ingestion_build_service import BuildInProgressError

T = "t_open"
TITLES = ["Refund Window Policy", "Return Shipping Policy", "Gift Card Policy"]


class _LLM(_TrackingConceptUpdateLLM):
    """`down` holds a piece of prompt text. Calls that contain it get no answer."""

    def __init__(self) -> None:
        super().__init__()
        self.down = ""
        self.same = False
        self.extracted: list[str] = []

    def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: object) -> SimpleNamespace:
        self.total_calls += 1
        self.extracted.append(chunk.chunk_id)
        return SimpleNamespace(
            entities=[],
            triples=[
                SimpleNamespace(
                    subject="returns-api", subject_class="CloudService", predicate="DEPENDS_ON", object="orders-db",
                    object_class="DatabaseCluster", evidence_quote="returns-api depends on orders-db.", confidence=0.9, qualifiers={},
                )
            ] if "returns-api depends on orders-db." in chunk.text else [],
        )  # fmt: skip

    def generate_text_sync(self, prompt: str, system_prompt: str = "", *, json_format: object = None) -> str | None:
        if self.down and self.down in prompt:
            self.total_calls += 1
            return None
        if self.same and "<untrusted_concept_pairs_json>" in prompt:
            prompt = prompt.replace("Refund Period Policy", "Refund Window Policy")
        return direction_answers(prompt) or super().generate_text_sync(prompt, system_prompt, json_format=json_format)


async def _svc(llm: _LLM, titles: list[str] = TITLES) -> EnterpriseKGOntologyService:
    svc = EnterpriseKGOntologyService(
        llm_extractor=llm, canonical_embedding_dim=64, use_live_llm=True, domain_pack="retail",
        min_kb_support_for_approval=1, min_chunk_support_for_approval=1,
    )  # fmt: skip
    await svc.register_vector_kb(
        VectorKBRegistration(kb_id="kb", tenant_id=T, domain_tag="retail/returns", source_type=KBSourceType.MANAGED_RAW_DOC_KB, table_name="x", embedding_dim=64)
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id=f"d{i}", kb_id="kb", tenant_id=T, domain_tag="retail/returns", title=t, acl_groups=["public"],
                content=f"# {t}\nThe {t.lower()} requires approval by the desk lead within {i + 3} days. returns-api depends on orders-db.{_FILL}",
                metadata={"page_id": f"p{i}", "chunk_index": 0, "space": "RET", "author": "ann", "labels": ["policy", "approved"]},
            )
            for i, t in enumerate(titles)
        ],
        native_kb_dim=64,
    )  # fmt: skip
    return svc


async def _titles(svc: EnterpriseKGOntologyService) -> list[str]:
    return sorted(c.title for c in await svc.vector_store.list_concepts(T))


@pytest.mark.asyncio
@pytest.mark.parametrize("down", ["<untrusted_source ", '"SUPPORTED_BY_QUOTE"'])
async def test_a_concept_that_got_no_answer_is_written_by_the_next_build(down: str) -> None:
    llm = _LLM()
    svc = await _svc(llm)
    llm.down = down
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert await _titles(svc) == []
    llm.down = ""
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert await _titles(svc) == sorted(TITLES)
    calls = llm.total_calls
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert llm.total_calls == calls, "finished work is not repeated"


@pytest.mark.asyncio
async def test_concepts_left_over_when_the_budget_ran_out_are_written_later() -> None:
    llm = _LLM()
    svc = await _svc(llm)
    await svc.build_or_update_knowledge_graph(tenant_id=T, llm_budget=4)
    assert len(await _titles(svc)) < 3
    for _ in range(MAX_FAILED_TRIES + 2):
        await svc.build_or_update_knowledge_graph(tenant_id=T, llm_budget=4)
    await svc.build_or_update_knowledge_graph(tenant_id=T, llm_budget=500)
    assert await _titles(svc) == sorted(TITLES), "waiting for budget is not a failed try"


@pytest.mark.asyncio
async def test_two_pages_that_belong_together_are_merged_after_an_outage() -> None:
    llm = _LLM()
    llm.same = True
    svc = await _svc(llm, ["Refund Window Policy", "Refund Period Policy"])
    llm.down = "<untrusted_concept_pairs_json>"
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert len(await _titles(svc)) == 2
    llm.down = ""
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    left = await svc.vector_store.list_concepts(T)
    assert len(left) == 1 and len(left[0].sources) == 2, "the absorbed concept must not stay behind"


@pytest.mark.asyncio
async def test_a_page_that_always_fails_is_not_asked_about_for_ever() -> None:
    llm = _LLM()
    svc = await _svc(llm)
    llm.down = "<untrusted_source "
    for _ in range(MAX_FAILED_TRIES + 1):
        await svc.build_or_update_knowledge_graph(tenant_id=T)
    calls = llm.total_calls
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert llm.total_calls == calls


@pytest.mark.asyncio
async def test_a_crash_while_saving_concepts_does_not_lose_them(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = await _svc(_LLM())
    save = svc.vector_store.save_concepts

    async def die(*_: object, **__: object) -> None:
        raise ConnectionError("database went away")

    monkeypatch.setattr(svc.vector_store, "save_concepts", die)
    with pytest.raises(ConnectionError):
        await svc.build_or_update_knowledge_graph(tenant_id=T)
    monkeypatch.setattr(svc.vector_store, "save_concepts", save)
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert await _titles(svc) == sorted(TITLES)


@pytest.mark.asyncio
async def test_a_fact_nobody_could_check_is_tried_again() -> None:
    llm = _LLM()
    svc = await _svc(llm)
    llm.down = '"DEPENDS_ON"'
    r = await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert r.delta_chunks_extracted < r.delta_chunks_attempted, "the report must show it"
    assert not await svc.graph_store.get_all_edges(T, active_only=True)
    llm.down = ""
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert [e.predicate for e in await svc.graph_store.get_all_edges(T, active_only=True)] == ["DEPENDS_ON"]


@pytest.mark.asyncio
async def test_builds_of_one_tenant_wait_for_each_other(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _LLM()
    svc = await _svc(llm)
    await asyncio.gather(*(svc.build_or_update_knowledge_graph(tenant_id=T) for _ in range(2)))
    assert len(llm.extracted) == len(set(llm.extracted)), "the second build finds nothing left to read"

    lock = svc.vector_store.try_acquire_advisory_lock

    async def taken(_: int) -> bool:
        return False

    monkeypatch.setenv("KG_FABRIC_BUILD_LOCK_WAIT_SEC", "0")
    monkeypatch.setattr(svc.vector_store, "try_acquire_advisory_lock", taken)
    with pytest.raises(BuildInProgressError):
        await svc.build_or_update_knowledge_graph(tenant_id=T)
    monkeypatch.setattr(svc.vector_store, "try_acquire_advisory_lock", lock)
    await svc.build_or_update_knowledge_graph(tenant_id=T)


@pytest.mark.asyncio
async def test_the_budget_in_the_environment_limits_a_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_LLM_BUDGET_MAX_CALLS", "3")
    llm = _LLM()
    r = await (await _svc(llm)).build_or_update_knowledge_graph(tenant_id=T)
    assert 0 < llm.total_calls <= 3
    assert sum(r.llm_calls_by_stage.values()) == llm.total_calls


@pytest.mark.asyncio
async def test_concepts_are_saved_while_others_are_still_written(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model may write for hours. When the process dies in the middle, what it wrote stays."""
    from enterprise_kg_fabric.concept_writer import ConceptWriter

    svc = await _svc(_LLM())
    svc.concepts.save_every = 1
    write, seen = ConceptWriter.write, []

    def dies(self, *a, **kw):
        seen.append(svc.concepts.progress.get(T, ""))
        if len(seen) == len(TITLES):
            raise RuntimeError("process died")
        return write(self, *a, **kw)

    monkeypatch.setattr(ConceptWriter, "write", dies)
    with pytest.raises(RuntimeError):
        await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert len(await svc.vector_store.list_concepts(T, caller_acl_groups=None)) == len(TITLES) - 1
    assert "writing concepts, " in seen[-1] and " of " in seen[-1]


@pytest.mark.asyncio
async def test_nightly_builds_with_a_budget_work_through_the_list() -> None:
    """The budget covers a few pages. Every build once picked the same ones again, so the rest was never read."""
    svc = await _svc(_LLM())
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id=f"p{n}", kb_id="kb", tenant_id=T, domain_tag="retail/returns", title=f"Alpha{n} Beta{n * 3} Policy", acl_groups=["public"],
                content=f"# Alpha{n} Beta{n * 3} Policy\n\nAlpha{n} beta{n * 3} must not exceed {n} units per order. " + f"Team {n} reviews desk {n * 7} on day {n % 28}. " * 15,
            )
            for n in range(297)
        ]
    )  # fmt: skip
    grown = []
    for _ in range(6):
        await svc.build_or_update_knowledge_graph(tenant_id=T, llm_budget=20)
        sel = await svc.vector_store.list_page_selections(T, caller_acl_groups=None)
        grown.append(sum(s.status.value in ("SELECTED", "EXPLORATION") for s in sel))
    assert grown[0] == 10 and grown[1] == 20, grown
    assert grown[-1] == grown[-2] == 30, f"it stops at 10% of the pages: {grown}"


@pytest.mark.asyncio
async def test_building_one_knowledge_base_leaves_the_concepts_and_facts_of_others() -> None:
    """Large tenants are built one domain at a time."""
    svc = await _svc(_LLM(), TITLES[:2])
    await svc.build_or_update_knowledge_graph(tenant_id=T, kb_ids=["kb"])
    before = {c.concept_id: (c.title, c.status, len(c.sources), len(c.sections)) for c in await svc.vector_store.list_concepts(T)}
    assert sorted(b[0] for b in before.values()) == sorted(TITLES[:2])
    await svc.register_vector_kb(
        VectorKBRegistration(kb_id="kb2", tenant_id=T, domain_tag="retail/gifts", source_type=KBSourceType.MANAGED_RAW_DOC_KB, table_name="y", embedding_dim=64)
    )
    t = TITLES[2]
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id="g", kb_id="kb2", tenant_id=T, domain_tag="retail/gifts", title=t, content=f"# {t}\n\nThe {t.lower()} is defined as a rule for shops. {_FILL}", acl_groups=["public"], metadata={"labels": ["policy"]})]
    )
    edges = len(await svc.graph_store.get_all_edges(T, active_only=True))
    await svc.build_or_update_knowledge_graph(tenant_id=T, kb_ids=["kb2"])
    after = {c.concept_id: (c.title, c.status, len(c.sources), len(c.sections)) for c in await svc.vector_store.list_concepts(T)}
    assert {k: after.get(k) for k in before} == before
    assert len(await svc.graph_store.get_all_edges(T, active_only=True)) >= edges


@pytest.mark.asyncio
async def test_saving_concepts_does_not_stop_the_event_loop_and_happens_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A job that is silent for 45 seconds counts as lost. Embedding 18,000 concepts took 138."""
    import asyncio
    import threading

    svc = await _svc(_LLM())
    store, saved, threads = svc.vector_store, [], []
    save, embed = store.save_concepts, store.embedding_provider.embed_batch

    async def counted(concepts: list) -> int:
        saved.extend(c.concept_id for c in concepts)
        inside.append(1)
        try:
            return await save(concepts)
        finally:
            inside.pop()

    def slow(texts: list[str], dim: int = 256) -> list[list[float]]:
        if inside:
            threads.append(threading.current_thread() is threading.main_thread())
        return embed(texts, dim=dim)

    inside: list[int] = []
    monkeypatch.setattr(store, "save_concepts", counted)
    monkeypatch.setattr(store.embedding_provider, "embed_batch", slow)
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert threads and not any(threads) and asyncio.get_running_loop()
    assert len(saved) == len(set(saved)) == len(await store.list_concepts(T))
