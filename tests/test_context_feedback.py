"""Agents say whether the context was enough, administrators see the gaps, and evaluation runs are compared."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_concept_first_flow import T, _service

from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal
from enterprise_kg_fabric.eval_context import compare_runs
from enterprise_kg_fabric.models import ChunkSearchRequest
from enterprise_kg_fabric.services.context_service import ContextFeedback


async def test_feedback_reaches_the_gap_list_and_counts_only_visible_passages() -> None:
    svc = await _service()
    hit = (await svc.search_vector_chunks(ChunkSearchRequest(tenant_id=T, query="visitor parking barrier code", top_k=1)))[0]
    for who in ("ana", "ben"):
        token = set_current_principal(AuthPrincipal(subject=who, tenant_id=T, roles={"reader"}, acl_groups=["public"]))
        try:
            await svc.record_context_feedback(ContextFeedback(tenant_id=T, query="Who fixes the barrier?", helpful=False, note="No owner. Mail ana@corp.com"))
        finally:
            reset_current_principal(token)
    r = await svc.record_context_feedback(ContextFeedback(tenant_id=T, query="Barrier code?", helpful=True, chunk_ids=[hit.chunk_id, "t::kb::made-up"]))
    assert r == {"recorded": True, "passages_counted": 1}
    hidden = await svc.record_context_feedback(ContextFeedback(tenant_id=T, query="x", helpful=True, chunk_ids=[hit.chunk_id], caller_acl_groups=["nobody-here"]))
    assert hidden["passages_counted"] == (1 if "public" in hit.acl_groups else 0)
    gaps = await svc.list_context_gaps(T)
    assert [(g.question, g.times, g.callers) for g in gaps] == [("Who fixes the barrier?", 2, 2)]
    assert "No owner" in gaps[0].notes[0] and "ana@corp.com" not in gaps[0].notes[0]


async def test_only_administrators_see_the_questions_of_others() -> None:
    svc = await _service()
    token = set_current_principal(AuthPrincipal(subject="r", tenant_id=T, roles={"reader"}, acl_groups=["public"]))
    try:
        with pytest.raises(Exception, match="admin"):
            await svc.list_context_gaps(T)
    finally:
        reset_current_principal(token)


def test_a_run_is_compared_with_an_earlier_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from enterprise_kg_fabric.cli import main

    before = {"rows": [{"q": "a", "ok": True}, {"q": "b", "ok": False}, {"q": "gone", "ok": True}]}
    d = compare_runs(before, {"rows": [{"q": "a", "ok": False}, {"q": "b", "ok": True}, {"q": "new", "ok": False}]})
    assert (d["questions"], d["before"], d["now"], d["broken"], d["fixed"]) == (2, 50.0, 50.0, ["a"], ["b"])
    (tmp_path / "q.jsonl").write_text(json.dumps({"q": "What is x?", "answer": "17:00"}), encoding="utf-8")
    (tmp_path / "old.json").write_text(json.dumps({"rows": [{"q": "What is x?", "ok": True}]}), encoding="utf-8")
    monkeypatch.delenv("PGVECTOR_DSN", raising=False)
    args = ["eval-context", "--tenant", "t", "--questions", str(tmp_path / "q.jsonl"), "--baseline", str(tmp_path / "old.json")]
    assert main(args) == 2
    assert main([*args, "--max-drop", "100"]) == 0
