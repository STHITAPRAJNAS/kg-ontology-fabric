"""What a question gets when a part of the system is gone. Found with examples/enterprise_rehearsal."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput
from enterprise_kg_fabric.services.context_service import ContextRequest


class ServiceUnavailable(Exception):
    """Named like the error of the Neo4j driver."""


async def _service() -> EnterpriseKGOntologyService:
    pytest.importorskip("numpy")
    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id=f"d{i}", kb_id="kb", tenant_id="t", domain_tag="x", title="", content=f"Unused products can be returned within {i + 25} days of delivery to store {i}.") for i in range(8)]
    )
    await svc.build_or_update_knowledge_graph(tenant_id="t", incremental=False)
    await svc.rebuild_chunk_clusters("t", target_cluster_size=5)
    return svc


def _break_graph(svc: EnterpriseKGOntologyService, error: Exception) -> list[str]:
    calls: list[str] = []
    for name in ("search_entities_indexed", "expand_k_hop_subgraph", "fetch_ego_subgraph", "get_entity_by_id", "list_chunk_clusters", "get_all_entities", "get_all_edges", "execute_opencypher"):

        async def gone(*_: Any, _name: str = name, **__: Any) -> Any:
            calls.append(_name)
            raise error

        setattr(svc.graph_store, name, gone)
    return calls


@pytest.mark.parametrize("error", [ServiceUnavailable("no route to graph:7687"), ConnectionRefusedError("refused"), asyncio.TimeoutError()])
async def test_without_the_graph_a_question_is_answered_from_passages(error: Exception) -> None:
    svc = await _service()
    whole = await svc.get_context(ContextRequest(tenant_id="t", query="How many days to return unused products to store 5?", caller_acl_groups=["public"]))
    assert "30 days" in whole.text and "cannot be reached" not in whole.hint
    calls = _break_graph(svc, error)
    for cached in (True, False):
        if not cached:
            svc.query.invalidate_cluster_cache("t")
        pack = await svc.get_context(ContextRequest(tenant_id="t", query="How many days to return unused products to store 5?", caller_acl_groups=["public"]))
        assert "30 days" in pack.text and pack.answerable
        assert "cannot be reached" in pack.hint and "cannot be reached" in pack.text, "the agent is told that facts may be missing"
    assert len(calls) <= 5, f"a graph that does not answer is not asked again and again: {calls}"
    assert svc.query._cluster_cache.get("t") is None, "an empty answer of a graph that is gone is not kept"


async def test_an_error_in_a_graph_query_is_not_hidden() -> None:
    svc = await _service()
    _break_graph(svc, ValueError("a bug"))
    with pytest.raises(ValueError):
        await svc.get_context(ContextRequest(tenant_id="t", query="How many days to return unused products?", caller_acl_groups=["public"]))


async def test_topics_and_words_are_renewed_after_a_change_of_readers() -> None:
    svc = await _service()
    ids = [i for c in await svc.graph_store.list_chunk_clusters("t") for i in c.member_chunk_ids]
    await svc.sync_acl_grants("t", [{"kb_id": "kb", "chunk_ids": ids[:1], "acl_groups": ["finance"]}])
    assert await svc.vector_store.list_kb_profiles("t") == []
    await svc.query.update_clusters_if_built("t", "kb")
    by_readers: dict[tuple[str, ...], set[str]] = {}
    for c in await svc.graph_store.list_chunk_clusters("t"):
        by_readers.setdefault(tuple(c.acl_groups), set()).update(c.member_chunk_ids)
    assert by_readers == {("public",): set(ids[1:]), ("finance",): {ids[0]}}
    assert {tuple(p.acl_groups) for p in await svc.vector_store.list_kb_profiles("t")} == {("public",), ("finance",)}


def test_the_api_says_what_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from enterprise_kg_fabric.api import create_kg_fabric_app

    svc = EnterpriseKGOntologyService()
    client = TestClient(create_kg_fabric_app(svc), raise_server_exceptions=False)
    asyncpg = pytest.importorskip("asyncpg")
    for error, status in (
        (ConnectionRefusedError("postgres:5432 secret-dsn"), 503),
        (asyncpg.CannotConnectNowError("shutting down"), 503),
        (asyncpg.CharacterNotInRepertoireError("0x00"), 400),
        (ValueError("a bug"), 500),
    ):

        async def fail(*_: Any, _error: Exception = error, **__: Any) -> Any:
            raise _error

        monkeypatch.setattr(svc.vector_store, "hybrid_search_chunks", fail)
        r = client.post("/v1/search/chunks", json={"tenant_id": "t", "query": "x"})
        assert r.status_code == status and "secret-dsn" not in r.text, r.text


def test_readiness_tells_which_database_is_gone() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from enterprise_kg_fabric.api import create_kg_fabric_app

    svc = EnterpriseKGOntologyService()
    svc.query._cluster_cache["secret-customer"] = (0.0, [], {}, set())
    client = TestClient(create_kg_fabric_app(svc))

    async def fine() -> None:
        return None

    async def gone() -> None:
        raise ConnectionRefusedError("postgres:5432 secret-dsn")

    async def hangs() -> None:
        await asyncio.sleep(60)

    svc.query.ping_timeout_sec = 0.05
    for postgres, graph, code, status in (
        (fine, fine, 200, "ready"), (fine, gone, 200, "degraded"), (fine, hangs, 200, "degraded"), (gone, fine, 503, "database_unreachable"), (hangs, gone, 503, "database_unreachable"),
    ):  # fmt: skip
        svc.vector_store.ping, svc.graph_store.ping = postgres, graph  # type: ignore[method-assign]
        svc.query._databases_seen = None
        r = client.get("/readyz")
        assert (r.status_code, r.json()["status"]) == (code, status), r.text
        assert r.json()["databases"] == {"postgres": postgres is fine, "graph": graph is fine}
        assert "secret" not in r.text, "the route needs no login: no tenant, no address"


def test_words_are_split_as_before_and_scores_stay_the_same() -> None:
    import math
    import re

    from enterprise_kg_fabric.kb_profiles import WordCounts, keyword_scores, split_words

    word = re.compile(r"[^\W_]+")
    texts = ["Zürich's ZX-4417_b failed; see job#12, naïve café — 3.5% of 1,000!", "日本語 テスト and Ελληνικά", "", "___", "a\u00a0b\tc\nd", "return return policy RETURN", "ſtraße İstanbul ²x"]
    for t in texts:
        assert split_words(t) == word.findall(t.lower()), t
    counts = WordCounts(1000, 12.0, {"return": 40, "policy": 9, "zx": 1})
    got = keyword_scores("Return policy ZX?", texts, counts)
    for t, g in zip(texts, got, strict=True):
        w = word.findall(t.lower())
        want = 0.0
        for q, n_with in counts.holding.items():
            n = w.count(q)
            if n:
                want += math.log(1 + (1000 - n_with + 0.5) / (n_with + 0.5)) * n * 2.2 / (n + 1.2 * (0.25 + 0.75 * len(w) / 12.0))
        assert math.isclose(g, want)


async def test_many_first_questions_load_the_topics_once() -> None:
    svc = await _service()
    svc.query.invalidate_cluster_cache("t")
    loads = {"topics": 0, "words": 0}
    topics, words = svc.graph_store.list_chunk_clusters, svc.vector_store.list_kb_profiles

    async def slow_topics(*a: Any, **k: Any) -> Any:
        loads["topics"] += 1
        await asyncio.sleep(0.05)
        return await topics(*a, **k)

    async def slow_words(*a: Any, **k: Any) -> Any:
        loads["words"] += 1
        await asyncio.sleep(0.05)
        return await words(*a, **k)

    svc.graph_store.list_chunk_clusters, svc.vector_store.list_kb_profiles = slow_topics, slow_words  # type: ignore[method-assign]
    await asyncio.gather(*(svc.search_chunk_clusters("t", f"unused products {i}") for i in range(20)), *(svc.query._load_profiles("t") for _ in range(20)))
    assert loads == {"topics": 1, "words": 1}
