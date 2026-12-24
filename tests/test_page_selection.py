from __future__ import annotations

import pytest

from enterprise_kg_fabric.page_assembler import PageRecord
from enterprise_kg_fabric.page_scorer import PageKind, PageScore
from enterprise_kg_fabric.page_selection import SelectionStatus, select_pages
from enterprise_kg_fabric.service import EnterpriseKGOntologyService


def _make_page_and_score(
    kb_id: str,
    page_id: str,
    *,
    space: str,
    score: float,
    kind: PageKind = PageKind.DEFINITION,
    duplicate_of: str | None = None,
    acl_groups: list[str] | None = None,
) -> tuple[PageRecord, PageScore]:
    prec = PageRecord(
        tenant_id="t_sel",
        kb_id=kb_id,
        page_id=page_id,
        doc_id=page_id,
        domain_path="retail/merchandising",
        title=f"Page {page_id}",
        space=space,
        version="1",
        chunk_ids=[f"{page_id}_c0"],
        content_sha256=f"sha_{page_id}",
        acl_groups=acl_groups or ["retail"],
        order_reliable=True,
    )
    pscore = PageScore(
        page_id=page_id,
        kb_id=kb_id,
        kind=kind,
        score=score,
        signals={"concept": score},
        duplicate_of=duplicate_of,
        reasons=[f"score={score:.2f}"],
    )
    return prec, pscore


def test_selection_deterministic_seed_space_minimum_exploration_5pct_and_deferred() -> None:
    pages: list[PageRecord] = []
    scores: list[PageScore] = []

    # Space A has 180 high-scoring pages (0.50..0.95)
    for i in range(180):
        p, s = _make_page_and_score(
            "kb_a",
            f"a_{i:03d}",
            space="RETAIL_CORE",
            score=round(0.95 - (i * 0.002), 4),
        )
        pages.append(p)
        scores.append(s)

    # Space B has only 5 lower-scoring eligible pages (0.30..0.38) -> MUST still get min_per_space=3!
    for i in range(5):
        p, s = _make_page_and_score(
            "kb_b",
            f"b_{i:03d}",
            space="FINANCE_AUDIT",
            score=round(0.38 - (i * 0.02), 4),
        )
        pages.append(p)
        scores.append(s)

    # 10 SKIP pages (score 0.0) and 5 near-duplicates
    for i in range(10):
        p, s = _make_page_and_score(
            "kb_a",
            f"skip_{i:02d}",
            space="RETAIL_CORE",
            score=0.0,
            kind=PageKind.SKIP,
        )
        pages.append(p)
        scores.append(s)
    for i in range(5):
        p, s = _make_page_and_score(
            "kb_a",
            f"dup_{i:02d}",
            space="RETAIL_CORE",
            score=0.10,
            duplicate_of="a_000",
        )
        pages.append(p)
        scores.append(s)

    # Total = 200 pages; fraction=0.10 -> 20 total slots; exploration=0.05 -> 1 exploration slot (5%), 19 main slots
    sel_1 = select_pages(scores, pages=pages, fraction=0.10, min_per_space=3, exploration=0.05, seed=7)
    sel_2 = select_pages(list(reversed(scores)), pages=pages, fraction=0.10, min_per_space=3, exploration=0.05, seed=7)

    # Same seed gives identical selection regardless of input order
    assert [(x.kb_id, x.page_id, x.status) for x in sel_1] == [
        (x.kb_id, x.page_id, x.status) for x in sel_2
    ]

    selected = [x for x in sel_1 if x.status == SelectionStatus.SELECTED]
    explored = [x for x in sel_1 if x.status == SelectionStatus.EXPLORATION]
    deferred = [x for x in sel_1 if x.status == SelectionStatus.DEFERRED]
    rejected = [x for x in sel_1 if x.status == SelectionStatus.REJECTED]

    assert len(selected) == 19
    assert len(explored) == 1  # 5% of 20 slots
    # Every space gets its minimum of 3 where it has eligible pages
    assert sum(1 for x in selected if x.space == "FINANCE_AUDIT") >= 3
    assert sum(1 for x in selected if x.space == "RETAIL_CORE") >= 3
    # Running out of quota leaves remaining eligible pages DEFERRED, not REJECTED or failed
    assert len(deferred) >= 160
    assert all(x.kind != PageKind.SKIP and not x.score_json.get("duplicate_of") for x in deferred)
    # Near-duplicates are always REJECTED, never SELECTED or EXPLORATION
    dup_statuses = {x.status for x in sel_1 if x.page_id.startswith("dup_")}
    assert dup_statuses == {SelectionStatus.REJECTED}
    assert len(rejected) >= 5


@pytest.mark.asyncio
async def test_page_selection_store_persistence_abac_and_deletion_cascades() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    p_pub, s_pub = _make_page_and_score(
        "kb_sel", "p_pub", space="RET", score=0.91, acl_groups=["public"]
    )
    p_sec, s_sec = _make_page_and_score(
        "kb_sel", "p_sec", space="RET", score=0.88, acl_groups=["finance_exec"]
    )
    selections = select_pages([s_pub, s_sec], pages=[p_pub, p_sec], fraction=1.0, min_per_space=1, exploration=0.0)
    saved = await svc.vector_store.save_page_selections(selections)
    assert saved == 2

    pub_visible = await svc.vector_store.list_page_selections(
        "t_sel", kb_id="kb_sel", caller_acl_groups=["public"]
    )
    assert [x.page_id for x in pub_visible] == ["p_pub"]

    exec_visible = await svc.vector_store.list_page_selections(
        "t_sel", kb_id="kb_sel", caller_acl_groups=["public", "finance_exec"]
    )
    assert {x.page_id for x in exec_visible} == {"p_pub", "p_sec"}

    # Document delete cascades to kg_page_selection
    await svc.vector_store.delete_document_chunks("t_sel", "kb_sel", "p_pub")
    after_doc_del = await svc.vector_store.list_page_selections("t_sel", kb_id="kb_sel")
    assert [x.page_id for x in after_doc_del] == ["p_sec"]

    # Tenant purge cascades to kg_page_selection
    await svc.vector_store.purge_tenant("t_sel")
    assert await svc.vector_store.list_page_selections("t_sel") == []


def _titled(kb: str, pid: str, title: str, score: float, kind: PageKind = PageKind.POLICY) -> tuple[PageRecord, PageScore]:
    rec, sc = _make_page_and_score(kb, pid, space=kb, score=score, kind=kind)
    rec.title = title
    return rec, sc


def test_other_team_page_on_a_selected_topic_is_pulled_in_within_the_budget() -> None:
    rows = [_titled("kb_a", f"a{i}", f"Topic number{i} Policy", 0.9 - i / 1000) for i in range(100)]
    rows.append(_titled("kb_a", "refund", "Late Refund Window Policy", 0.95))
    rows.append(_titled("kb_a", "own", "Notes on the late refund window", 0.05, PageKind.OTHER))
    rows += [_titled("kb_b", f"b{i}", f"Subject label{i} Policy", 0.8 - i / 1000) for i in range(100)]
    rows.append(_titled("kb_b", "other", "Before you touch the late refund window", 0.05, PageKind.OTHER))
    pages, scores = [r for r, _ in rows], [s for _, s in rows]
    out = {s.page_id: s for s in select_pages(scores, pages=pages, fraction=0.10, exploration=0.0)}
    assert out["other"].status == SelectionStatus.SELECTED
    assert any("same topic as a selected page" in r for r in out["other"].reasons)
    assert out["own"].status == SelectionStatus.DEFERRED, "only pages of another source can disagree across teams"
    assert sum(s.status == SelectionStatus.SELECTED for s in out.values()) == 21, "the budget does not grow"


def test_common_title_words_do_not_pull_in_pages() -> None:
    rows = [_titled("kb_a", "g", "Release Notes", 0.95, PageKind.DEFINITION)]
    rows += [_titled("kb_a", f"a{i}", f"Topic number{i} Policy", 0.9 - i / 1000) for i in range(60)]
    rows += [_titled("kb_b", f"r{i}", f"Release notes week{i}", 0.05, PageKind.OTHER) for i in range(20)]
    out = select_pages([s for _, s in rows], pages=[r for r, _ in rows], fraction=0.2, exploration=0.0, min_per_space=0)
    assert not any(s.kb_id == "kb_b" and s.status == SelectionStatus.SELECTED for s in out)


def test_exploration_sample_barely_moves_when_a_few_pages_change() -> None:
    rows = [_make_page_and_score("kb", f"p{i}", space=f"s{i % 5}", score=1 - i / 3000) for i in range(2000)]

    def sample(rs: list[tuple[PageRecord, PageScore]]) -> set[str]:
        out = select_pages([s for _, s in rs], pages=[r for r, _ in rs])
        return {s.page_id for s in out if s.status == SelectionStatus.EXPLORATION}

    before, after = sample(rows), sample(rows[:1000] + rows[1003:])
    assert len(before) == 10 and len(before - after) <= 1, "a new sample means reading unchanged pages again"


def test_hundreds_of_tiny_spaces_do_not_use_up_the_budget() -> None:
    """One tracker made a space per project: 378 spaces took every slot, and no page was picked for its score."""
    scores = [PageScore(page_id=f"tiny{i}", kb_id="tracker", kind=PageKind.OTHER, score=0.35) for i in range(400)]
    scores += [PageScore(page_id=f"policy{i}", kb_id="wiki", kind=PageKind.POLICY, score=0.9) for i in range(300)]
    scores += [PageScore(page_id=f"note{i}", kb_id="chat", kind=PageKind.OTHER, score=0.3) for i in range(3300)]
    pages = [
        PageRecord(tenant_id="t", kb_id=s.kb_id, page_id=s.page_id, doc_id=s.page_id, title=s.page_id, space=s.page_id if s.kb_id == "tracker" else s.kb_id,
                   domain_path="d", version="1", chunk_ids=[s.page_id], content_sha256=s.page_id, acl_groups=["public"], order_reliable=True)
        for s in scores
    ]
    picked = [s for s in select_pages(scores, pages=pages) if s.status == SelectionStatus.SELECTED]
    kinds = [s.kb_id for s in picked]
    assert len(picked) <= 400, "the budget of 10% holds"
    assert kinds.count("wiki") >= len(picked) // 2, "at least half goes to the best pages"
    assert kinds.count("chat") >= 1 and kinds.count("tracker") >= 1, "small sources still get a look"
