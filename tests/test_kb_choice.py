"""Which knowledge bases does a question need? The choice before anything is searched."""
from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("numpy")

from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput
from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal
from enterprise_kg_fabric.kb_profiles import WordCounts, keyword_scores, merge_profiles, profile_passages, rank_by_words

T = "t_choice"


def _doc(kb: str, n: int, text: str, acl: list[str] | None = None) -> RawDocumentInput:
    return RawDocumentInput(doc_id=f"{kb}-{n}", kb_id=kb, tenant_id=T, domain_tag="x", title=f"{kb} {n}", content=text, **({"acl_groups": acl} if acl else {}))


def test_a_pair_of_words_points_to_the_kb_that_holds_it() -> None:
    a = profile_passages("kb_a", [("Proxima Bank asked for a refund.", ["public"]), ("Proxima Bank signed.", ["public"])])
    b = profile_passages("kb_b", [("The bank holiday is near Proxima station.", ["public"])] * 5)
    words, pairs, found = rank_by_words("What did Proxima Bank ask for?", {"kb_a": a, "kb_b": b})
    assert pairs["kb_a"] > 0 and "kb_b" not in pairs, "both hold the words, only one holds the name"
    assert found["kb_a"] == [("proxima bank", 2)]
    assert set(words) == {"kb_a", "kb_b"}


def test_a_pair_seen_once_is_not_kept_and_common_words_never_count() -> None:
    p = profile_passages("kb", [("alpha beta and the of", ["public"]), ("gamma delta", ["public"])])
    assert rank_by_words("alpha beta", {"kb": p})[1] == {}, "names seen once would make up three quarters of the size"
    assert rank_by_words("and the of", {"kb": p})[0] == {}


def test_profiles_of_two_parts_add_up_to_the_profile_of_the_whole() -> None:
    rows = [("order desk refund policy", ["public"]), ("order desk opening", ["public"]), ("refund policy of the order desk", ["public"])]
    parts = merge_profiles([*profile_passages("kb", rows[:2]), *profile_passages("kb", rows[2:])])
    whole = merge_profiles(profile_passages("kb", rows))
    assert parts.passages == whole.passages == 3 and parts.words == whole.words
    q = "order desk"
    assert rank_by_words(q, {"kb": [parts]})[2]["kb"][0][0] == "order desk"


async def _service() -> tuple[Any, list[Any]]:
    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    same = "The team keeps notes about systems, plans, reviews and meetings of the week number {n}."
    await svc.ingest_raw_documents(
        [_doc(f"kb_{k}", n, same.format(n=n)) for k in range(6) for n in range(6)]
        + [_doc("kb_4", 10 + n, f"Notes about systems and plans: the Zephyr Ledger was moved, step {n}.") for n in range(3)]
        + [_doc("kb_5", 20 + n, f"Notes: Project Nightjar is secret, item {n}.", ["board"]) for n in range(3)]
    )
    await svc.rebuild_chunk_clusters(T, target_cluster_size=50)
    return svc, await svc.vector_store.list_registered_kbs(T)


async def test_the_words_of_a_question_decide_where_topics_cannot() -> None:
    svc, kbs = await _service()
    svc.fanout_max_kbs = 1
    routed = [kb.kb_id for kb in await svc._route_existing_kbs(T, "Which systems and plans changed for the Zephyr Ledger?", kbs)]
    assert routed == ["kb_4"]


async def test_the_choice_uses_only_what_the_caller_may_read() -> None:
    svc, kbs = await _service()
    svc.fanout_max_kbs = 1
    q = "What is the state of Project Nightjar?"
    assert [kb.kb_id for kb in await svc._route_existing_kbs(T, q, kbs, ["board"])] == ["kb_5"]
    out = await svc.discover_knowledge(T, q, caller_acl_groups=["public"])
    assert "nightjar" not in str(out["knowledge_bases"]).lower(), "the reason would tell that the name exists"
    seen = await svc.discover_knowledge(T, q, caller_acl_groups=["board"])
    first = seen["knowledge_bases"][0]
    assert first["kb_id"] == "kb_5" and {"term": "project nightjar", "passages": 3} in first["matched_terms"]


async def test_new_passages_count_without_a_full_rebuild() -> None:
    svc, kbs = await _service()
    svc.fanout_max_kbs = 1
    await svc.ingest_raw_documents([_doc("kb_2", 30 + n, f"Notes about systems, plans and reviews of the Quokka Gateway, part {n}.") for n in range(2)])
    await svc.update_chunk_clusters(T)
    assert [kb.kb_id for kb in await svc._route_existing_kbs(T, "Who reviews the Quokka Gateway?", kbs)] == ["kb_2"]


async def test_narrowed_permissions_reach_the_choice() -> None:
    svc, _ = await _service()
    q = "Zephyr Ledger"
    await svc.sync_acl_grants(T, [{"kb_id": "kb_4", "acl_groups": ["board"]}])
    for _ in range(2):  # at once, and after the next update
        out = await svc.discover_knowledge(T, q, caller_acl_groups=["public"])
        assert all(not kb["matched_terms"] for kb in out["knowledge_bases"])
        await svc.update_chunk_clusters(T)
    seen = await svc.discover_knowledge(T, q, caller_acl_groups=["board"])
    assert seen["knowledge_bases"][0]["matched_terms"] == [{"term": "zephyr ledger", "passages": 3}]


async def test_topic_groups_made_before_this_version_still_work() -> None:
    svc, kbs = await _service()
    for kb in kbs:
        await svc.vector_store.replace_kb_profiles(T, kb.kb_id, [])
    svc.query.invalidate_cluster_cache(T)
    svc.fanout_max_kbs = 2
    assert len(await svc._route_existing_kbs(T, "Zephyr Ledger", kbs)) == 2
    await svc.update_chunk_clusters(T)  # the next update adds what is missing
    svc.fanout_max_kbs = 1
    assert [kb.kb_id for kb in await svc._route_existing_kbs(T, "Zephyr Ledger", kbs)] == ["kb_4"]


async def test_a_removed_kb_leaves_nothing_behind() -> None:
    svc, _ = await _service()
    token = set_current_principal(AuthPrincipal(subject="a", tenant_id=T, roles=["admin"], acl_groups=["public"]))
    try:
        await svc.vector_store.unregister_kb_chunks(T, "kb_4")
    finally:
        reset_current_principal(token)
    assert "kb_4" not in {p.kb_id for p in await svc.vector_store.list_kb_profiles(T)}


def test_rare_words_weigh_more_and_long_passages_do_not_win_by_length() -> None:
    texts = ["the job failed", "ZX4417 was slow", "job " + "filler " * 20 + "ZX4417"]
    scores = keyword_scores("job ZX4417", texts, WordCounts(passages=1000, avg_words=10, holding={"job": 400, "zx4417": 2}))
    assert scores[1] > scores[2] > scores[0] > 0
    assert keyword_scores("and the", texts, None) == [0.0, 0.0, 0.0]
    assert keyword_scores("job ZX4417", texts, None)[1] > 0, "works before any statistics exist"
