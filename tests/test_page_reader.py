"""Pages are read in parts. The selection must be the same as with all texts in memory, and nothing may get lost."""
from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from typing import Any

import pytest
from test_live_postgres import ADMIN_DSN, _Db
from test_unfinished_work import T, TITLES, _LLM, _svc, _titles

from enterprise_kg_fabric import page_reader, page_scorer
from enterprise_kg_fabric.adapters.pgvector_store import InMemoryPgVectorStoreEmulator
from enterprise_kg_fabric.models import KBSourceType, KBWatermarkState, VectorChunkRecord, VectorKBRegistration
from enterprise_kg_fabric.page_assembler import PageRecord, assemble_pages, page_text
from enterprise_kg_fabric.page_reader import KeptPages, PageReader
from enterprise_kg_fabric.page_scorer import PageFacts, read_page, score_pages
from enterprise_kg_fabric.page_selection import PageSelection, select_pages
from enterprise_kg_fabric.vector_clustering import SemanticFeatureHashEmbeddingProvider

WORDS = [f"{a}{b}{c}" for a in "bdfgklmnprst" for b in "aeiou" for c in ("n", "rin", "sta", "lo")]
NOW = "2026-12-24T00:00:00Z"
needs_pg = pytest.mark.skipif(not ADMIN_DSN, reason="KG_FABRIC_TEST_PG_ADMIN_DSN is not set")


def _corpus(n: int = 160, seed: int = 3, passages: int = 3) -> dict[str, list[VectorChunkRecord]]:
    """Two knowledge bases with copies (some with a changed number or other readers), templates and tables."""
    rng = random.Random(seed)
    template = rng.choices(WORDS, k=70)
    texts: list[list[str]] = []
    out: dict[str, list[VectorChunkRecord]] = {"k1": [], "k2": []}
    for i in range(n):
        dice = rng.random()
        if dice < 0.35 and texts:
            words = list(rng.choice(texts))
            for _ in range(rng.choice([0, 1, 1, 2, 4])):
                words[rng.randrange(len(words))] = rng.choice([*WORDS, "17", "not"])
        else:
            words = list(template) if dice < 0.5 else rng.choices(WORDS, k=rng.randrange(20, 90))
        texts.append(words)
        kb = rng.choice(["k1", "k2"])
        acl = rng.choice([["public"], ["public"], ["pay"]])
        size = -(-len(words) // passages)
        for c in range(passages):
            meta: dict[str, Any] = {
                "page_id": f"p{i}", "chunk_index": c, "title": f"Page {rng.choice(WORDS)} policy" if i % 3 else "Notes", "space": f"s{i % 7}",
                "labels": ["policy"] if i % 5 == 0 else [], "updated_at": f"202{i % 7}-05-01", "view_count": i, "inbound_links": i % 9, "author": "ann",
            }  # fmt: skip
            if i % 40 == 7:
                meta["zero_model_parsed"] = True
            readers = ["risk"] if i % 50 == 9 and c else acl  # passages with nobody in common: page left out
            text = " ".join(words[c * size : (c + 1) * size]) + " "
            out[kb].append(
                VectorChunkRecord(chunk_id=f"{kb}-{i}-{c}", kb_id=kb, tenant_id=T, doc_id=f"p{i}", domain_tag="retail", text=text, acl_groups=readers, metadata=meta, canonical_embedding=[0.1] * 64)
            )
    for chunks in out.values():
        rng.shuffle(chunks)
    return out


def _regs(kbs: Sequence[str]) -> dict[str, VectorKBRegistration]:
    return {
        kb: VectorKBRegistration(kb_id=kb, tenant_id=T, domain_tag="retail", source_type=KBSourceType.MANAGED_RAW_DOC_KB, table_name=f"t_{kb}", embedding_dim=64)
        for kb in kbs
    }


async def _filled(store: Any, corpus: dict[str, list[VectorChunkRecord]]) -> Any:
    for kb, reg in _regs(list(corpus)).items():
        await store.register_kb(reg)
        await store.upsert_kb_chunks(kb, corpus[kb])
    return store


def _memory_store() -> InMemoryPgVectorStoreEmulator:
    return InMemoryPgVectorStoreEmulator(embedding_provider=SemanticFeatureHashEmbeddingProvider(default_dim=64), canonical_dim=64)


def _copies_step_by_step(pages: Sequence[PageRecord], texts: Sequence[str]) -> dict[int, int]:
    """The way copies were found when all shingles were in memory. Slow, and easy to check by eye."""
    facts = [read_page(p, t)[0] for p, t in zip(pages, texts)]
    shingles = [page_scorer._shingle_hashes(page_scorer._body_words(p, t)) for p, t in zip(pages, texts)]
    readers = [tuple(sorted(p.acl_groups)) for p in pages]

    def rank(i: int) -> tuple[Any, ...]:
        when = page_scorer._parse_utc(pages[i].updated_at)
        authority = page_scorer._compute_authority_signal(pages[i])[0]
        return (-(authority if authority is not None else -1.0), -(when.timestamp() if when else 0.0), pages[i].kb_id, pages[i].page_id)

    order = sorted(range(len(pages)), key=rank)
    place = {i: n for n, i in enumerate(order)}
    buckets: dict[Any, list[int]] = {}
    for i in order:
        buckets.setdefault(facts[i].text_hash, []).append(i)
        for band in range(16):
            buckets.setdefault((band, facts[i].signature[band * 16 : band * 16 + 16]), []).append(i)
    pairs = {(a, b) for bucket in buckets.values() for a in bucket[:8] for b in bucket if place[a] < place[b]}
    copies: dict[int, int] = {}  # without the shortcut for signatures that hardly agree
    for a, b in sorted(pairs, key=lambda p: (place[p[0]], place[p[1]])):
        if a in copies or b in copies or readers[a] != readers[b] or facts[a].conflict != facts[b].conflict:
            continue
        if facts[a].text_hash == facts[b].text_hash or len(shingles[a] & shingles[b]) / len(shingles[a] | shingles[b]) >= 0.85:
            copies[b] = a
    return copies


def _selection(pages: Sequence[PageRecord], **kw: Any) -> list[dict[str, Any]]:
    scores = score_pages(pages, now=NOW, **kw)
    return [s.model_dump(exclude={"updated_at"}) for s in select_pages(scores, pages=pages)]


async def _same_as_in_memory(store: Any, corpus: dict[str, list[VectorChunkRecord]]) -> None:
    prose = [c for kb in corpus.values() for c in kb if not c.metadata.get("zero_model_parsed")]
    read = await PageReader(store, T, _regs(list(corpus))).read_all()
    place = {(p.kb_id, p.page_id): n for n, p in enumerate(read.pages)}  # a database stores them in its own order
    pages = sorted(assemble_pages(prose, _regs(list(corpus)))[0], key=lambda p: place[(p.kb_id, p.page_id)])
    texts = {f"{p.kb_id}::{p.page_id}": page_text(p, prose) for p in pages}

    assert [p.model_dump() for p in read.pages] == [p.model_dump() for p in pages]
    expected = _copies_step_by_step(pages, list(texts.values()))
    assert len(expected) > 20, "the corpus has to hold copies"
    assert read.copies == expected
    assert _selection(read.pages, facts=read.facts, copies=read.copies) == _selection(pages, texts=texts)
    assert read.passages == sum(len(c) for c in corpus.values())
    assert read.zero_model_docs == {
        kb: {c.doc_id for c in chunks if c.metadata.get("zero_model_parsed")} for kb, chunks in corpus.items()
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("seed, shingles_kept", [(3, 0), (4, 2000), (5, 10**6)])
async def test_reading_in_parts_gives_the_same_pages_copies_and_selection(
    monkeypatch: pytest.MonkeyPatch, seed: int, shingles_kept: int
) -> None:
    monkeypatch.setattr(page_reader, "PASSAGES_AT_ONCE", 10)
    monkeypatch.setattr(page_reader, "SHINGLES_KEPT", shingles_kept)
    corpus = _corpus(seed=seed)
    await _same_as_in_memory(await _filled(_memory_store(), corpus), corpus)


@pytest.mark.parametrize("at_once", [2, 7, 10_000])
def test_copies_do_not_depend_on_how_many_texts_are_read_at_once(at_once: int) -> None:
    prose = [c for kb in _corpus(400, seed=8).values() for c in kb]
    pages, _ = assemble_pages(prose)
    texts = [page_text(p, prose) for p in pages]
    read = [read_page(p, t) for p, t in zip(pages, texts)]
    near = page_scorer.NearCopies(pages, [facts for facts, _ in read])
    for batch in near.batches(at_once):
        need = near.pages_needed(batch)
        assert len(need) <= at_once + 1
        near.decide(batch, {i: read[i][1] for i in need})
    assert near.found == _copies_step_by_step(pages, texts)


def test_what_is_kept_of_a_page_does_not_grow_with_its_text() -> None:
    page = assemble_pages(_corpus(1)["k1"] or _corpus(1)["k2"])[0][0]

    def size(text: str) -> int:
        f: PageFacts = read_page(page, text)[0]
        return len(f.text_hash) + len(f.signature) + len(f.conflict) + len(f.kind_reason) + len(f.concept_reason)

    assert size("word 1 not " * 50_000) == size("word 1 not " * 50) < 1000


@pytest.mark.asyncio
async def test_a_page_that_changed_after_scoring_is_not_loaded() -> None:
    """Its new text may be for fewer people than the readers that were noted while scoring."""
    corpus = _corpus(20)
    store = await _filled(_memory_store(), corpus)
    reader = PageReader(store, T, _regs(list(corpus)))
    pages = (await reader.read_all()).pages
    assert len((await reader.load(pages)).texts) == len(pages)
    text, readers = pages[0], pages[1]
    changed = (await store.fetch_passages(text.kb_id, T, text.chunk_ids[:1]))[0]
    await store.upsert_kb_chunks(text.kb_id, [changed.model_copy(update={"text": "new words", "content_sha256": hashlib.sha256(b"new").hexdigest()})])
    await store.update_chunks_acls(T, readers.kb_id, ["board"], chunk_ids=readers.chunk_ids)
    left = await reader.load(pages)
    assert left.passages.keys() == {(p.kb_id, p.page_id) for p in pages[2:]}
    assert left.texts.keys() == {f"{p.kb_id}::{p.page_id}" for p in pages[2:]}


@pytest.mark.asyncio
async def test_a_job_reads_only_changed_knowledge_bases_again(monkeypatch: pytest.MonkeyPatch) -> None:
    corpus = _corpus(60)
    store = await _filled(_memory_store(), corpus)
    reader = PageReader(store, T, _regs(list(corpus)), kept=KeptPages())
    first = await reader.read_all()
    seen: list[str] = []
    real = page_reader.read_page
    monkeypatch.setattr(page_reader, "read_page", lambda page, *a: (seen.append(page.kb_id), real(page, *a))[1])
    again = await reader.read_all()
    assert not seen and (again.pages, again.copies) == (first.pages, first.copies)
    page = next(p for p in first.pages if p.kb_id == "k2")
    await store.update_chunks_acls(T, "k2", ["board"], chunk_ids=page.chunk_ids)  # not a word of text changes
    now = await reader.read_all()
    assert set(seen) == {"k2"}
    assert next(p for p in now.pages if (p.kb_id, p.page_id) == ("k2", page.page_id)).acl_groups == ["board"]
    fresh = await PageReader(store, T, _regs(list(corpus))).read_all()
    assert (now.pages, now.facts, now.copies) == (fresh.pages, fresh.facts, fresh.copies)


@pytest.mark.asyncio
async def test_the_batches_of_a_job_read_the_pages_once(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _LLM()
    svc = await _svc(llm)
    svc.ingestion.build_batch_chunks = 1
    seen: list[str] = []
    real = page_reader.read_page
    monkeypatch.setattr(page_reader, "read_page", lambda page, *a: (seen.append(page.page_id), real(page, *a))[1])
    asked: list[str] = []
    fetch = svc.vector_store.fetch_passages

    async def counted(kb_id: str, tenant_id: str, chunk_ids: Sequence[str], *a: Any) -> Any:
        asked.extend(chunk_ids)
        return await fetch(kb_id, tenant_id, chunk_ids, *a)

    monkeypatch.setattr(svc.vector_store, "fetch_passages", counted)
    job = await svc.execute_tracked_build_job(tenant_id=T)
    assert job.batches_done > 1 and sorted(seen) == ["p0", "p1", "p2"]
    assert {asked.count(c) for c in asked} == {2}, "once to score the page, once because it was picked"
    assert await _titles(svc) == sorted(TITLES)
    assert not svc.ingestion._kept_pages, "nothing is kept after the job"


@pytest.mark.asyncio
@pytest.mark.parametrize("only_readers", [True, False])
async def test_a_page_that_changes_during_a_build_waits_for_the_next_one(monkeypatch: pytest.MonkeyPatch, only_readers: bool) -> None:
    svc = await _svc(_LLM())
    store = svc.vector_store
    real = page_scorer.score_pages
    (old,) = [c for c in await store.fetch_kb_chunks("kb", tenant_id=T) if c.metadata["page_id"] == "p0"][:1]
    text = old.text if only_readers else old.text.replace("within 3 days", "within 99 days")
    assert only_readers or text != old.text

    def scored_then_changed(*a: Any, **kw: Any) -> Any:
        out = real(*a, **kw)
        for chk in store._kb_tables["kb"].values():
            if chk.metadata["page_id"] == "p0":
                chk.acl_groups = chk.metadata["acl_groups"] = ["board"]
                chk.text = text if chk.chunk_id == old.chunk_id else chk.text
                chk.content_sha256 = hashlib.sha256(chk.text.encode()).hexdigest()
        return out

    monkeypatch.setattr(page_scorer, "score_pages", scored_then_changed)
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert await _titles(svc) == sorted(TITLES[1:])
    monkeypatch.setattr(page_scorer, "score_pages", real)
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert await _titles(svc) == sorted(TITLES)
    (late,) = [c for c in await store.list_concepts(T, caller_acl_groups=None) if c.title == TITLES[0]]
    assert late.acl_groups == ["board"]


def test_all_redactors_share_one_language_model_and_threads_do_not_disturb_each_other() -> None:
    from concurrent.futures import ThreadPoolExecutor

    from enterprise_kg_fabric.pii_redaction import PIIRedactionMode, PresidioPIIRedactor

    tags, hashes = PresidioPIIRedactor(), PresidioPIIRedactor(mode=PIIRedactionMode.HMAC_PSEUDONYMIZE, hmac_secret_key="k")
    assert tags._presidio_analyzer is hashes._presidio_analyzer
    texts = [f"Use Bearer abcdefghijklmnopqrst{i} or call Maria Lopez about router-{i}. {'Fees are paid. ' * (i % 7)}" for i in range(60)]
    expected = [(tags.scrub(t), hashes.scrub(t)) for t in texts]
    assert "abcdefghijklmnopqrst1" not in expected[1][0] and expected[1][0] != expected[1][1]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(lambda t: (tags.scrub(t), hashes.scrub(t)), texts)) == expected


@pytest.mark.asyncio
async def test_a_build_does_not_fetch_whole_knowledge_bases(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = await _svc(_LLM())
    store = svc.vector_store
    whole, some, asked = store.fetch_kb_chunks, store.fetch_passages, []

    async def no_texts(kb_id: str, *a: Any, **kw: Any) -> Any:
        assert not kw.get("resolve_reference_text"), f"asked for all texts of {kb_id}"
        return await whole(kb_id, *a, **kw)

    async def counted(kb_id: str, tenant_id: str, chunk_ids: Sequence[str], *a: Any) -> Any:
        asked.append(len(chunk_ids))
        return await some(kb_id, tenant_id, chunk_ids, *a)

    monkeypatch.setattr(page_reader, "PASSAGES_AT_ONCE", 1)
    monkeypatch.setattr(store, "fetch_kb_chunks", no_texts)
    monkeypatch.setattr(store, "fetch_passages", counted)
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    assert await _titles(svc) == sorted(TITLES)
    assert len(asked) == 2 * len(TITLES) and max(asked) == 1  # once to score a page, once because it was picked


@needs_pg
@pytest.mark.asyncio
async def test_reading_in_parts_from_postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(page_reader, "PASSAGES_AT_ONCE", 25)
    monkeypatch.setattr(page_reader, "SHINGLES_KEPT", 2000)
    corpus = _corpus()
    async with _Db() as db:
        store = await _filled(await db.app_store(), corpus)
        await _same_as_in_memory(store, corpus)
        some = [c.chunk_id for c in corpus["k1"][5:0:-1]]
        got = await store.fetch_passages("k1", T, some)
        assert [c.chunk_id for c in got] == some and not any(c.canonical_embedding for c in got)

        # another tenant finds nothing, even with the right names
        assert await store.fetch_passages("k1", "other", some) == []
        assert [b async for b in store.iter_passage_heads("k1", "other")] == []
        assert await store.list_outdated_chunk_ids("k1", "other") == []
        assert await store.kb_fingerprint("k1", "other") == "0:0"

        before = await store.kb_fingerprint("k1", T)
        assert before == await store.kb_fingerprint("k1", T)
        await store.update_chunks_acls(T, "k1", ["board"], chunk_ids=some[:1])
        assert before != await store.kb_fingerprint("k1", T)

        await store.mark_chunks_watermarked(
            [KBWatermarkState(kb_id="k1", chunk_id=c.chunk_id, content_sha256=c.content_sha256 if n else "old", tbox_version="1", extraction_version="1") for n, c in enumerate(got)]
        )
        assert await store.list_outdated_chunk_ids("k1", T) == some[:1]


@needs_pg
@pytest.mark.asyncio
async def test_page_states_from_postgres() -> None:
    async with _Db() as db:
        store = await db.app_store()
        notes = {"resolved": {"kind": "METRIC", "term": "Net volume"}, "concept_open": 2}
        await store.save_page_selections(
            [
                PageSelection(tenant_id=T, kb_id="k", page_id="a", status="SELECTED", page_version="3", content_sha256="x", score_json={"score": 1, **notes}, acl_groups=["board"]),
                PageSelection(tenant_id=T, kb_id="k", page_id="b", status="DEFERRED", score_json={"score": 0.2}),
                PageSelection(tenant_id="other", kb_id="k", page_id="c", status="SELECTED"),
            ]
        )
        states = await store.list_page_states(T)
        assert states == {("k", "a"): ("SELECTED", "3", "x", notes), ("k", "b"): ("DEFERRED", "", "", {})}
        memory = _memory_store()
        await memory.save_page_selections(await store.list_page_selections(T))
        assert await memory.list_page_states(T) == states
