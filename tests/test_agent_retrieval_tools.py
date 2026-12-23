from __future__ import annotations

import pytest

from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal
from enterprise_kg_fabric.concept_models import ConceptClaim, ConceptRecord, ConceptSection, ConceptSource
from enterprise_kg_fabric.mcp_server import KGFabricMcpServer
from enterprise_kg_fabric.models import GraphRAGQueryRequest, KBSourceType, RawDocumentInput, VectorKBRegistration
from enterprise_kg_fabric.page_scorer import PageKind
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

T = "t_tools"
QUESTION = "What is the chargeback evidence window?"
TARGET = (
    "Chargeback evidence window. The chargeback evidence window is defined as eighteen days from the notice date. "
    "Merchants send receipts through the dispute portal, and late files are not considered by the reviewers "
    "unless the acquirer has granted an extension in writing before the period ended for that merchant account."
)


def _seed_concept() -> ConceptRecord:
    text = "Interchange fee is paid to the issuer."
    return ConceptRecord(
        concept_id="finance/payments/metric/interchange-fee", tenant_id=T, domain_path="finance/payments",
        kind=PageKind.METRIC, title="Interchange Fee", description=text, status="stable", acl_groups=["pay"],
        sections=[ConceptSection(heading="Definition", claims=[ConceptClaim(text=text, source_id="s", quote=text)])],
        sources=[ConceptSource(source_id="s", kb_id="kb", page_id="seed", title="Interchange Fee", acl_groups=["pay"])],
    )  # fmt: skip


class _as_caller:
    def __init__(self, subject: str, *acls: str) -> None:
        self.p = AuthPrincipal(subject=subject, tenant_id=T, acl_groups=list(acls) or ["pay"], roles={"reader", "writer"})

    def __enter__(self) -> AuthPrincipal:
        self.tok = set_current_principal(self.p)
        return self.p

    def __exit__(self, *_: object) -> None:
        reset_current_principal(self.tok)


async def _service() -> EnterpriseKGOntologyService:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await svc.register_vector_kb(
        VectorKBRegistration(kb_id="kb", tenant_id=T, domain_tag="finance/payments", source_type=KBSourceType.MANAGED_RAW_DOC_KB, table_name="x", embedding_dim=64)
    )
    topics = ["terminal", "gateway", "tokens", "issuer", "ledger", "refund", "wallet", "acquirer", "batch", "audit"]
    docs = [
        RawDocumentInput(
            doc_id=f"p{i:02d}", kb_id="kb", tenant_id=T, domain_tag="finance/payments", title=f"{topics[i % 10].title()} standard {i}",
            content=(
                f"The {topics[i % 10]} standard number {i} is defined as the agreed baseline for region {i}. "
                f"Teams must review {topics[(i + 3) % 10]} records every {i + 2} weeks and report open items to the owner. "
                "Exceptions need a written approval, and the approval is stored with the yearly review file for that region."
            ),
            acl_groups=["pay"], metadata={"page_id": f"p{i:02d}", "chunk_index": 0, "labels": ["approved"], "author": "ann"},
        )
        for i in range(40)
    ]  # fmt: skip
    docs.append(
        RawDocumentInput(doc_id="late", kb_id="kb", tenant_id=T, domain_tag="finance/payments", title="Chargeback Evidence Window", content=TARGET, acl_groups=["pay"], metadata={"page_id": "late", "chunk_index": 0, "view_count": 0, "inbound_links": 0})
    )
    docs.append(
        RawDocumentInput(doc_id="seed", kb_id="kb", tenant_id=T, domain_tag="finance/payments", title="Interchange Fee", content="Interchange fee is paid to the issuer.", acl_groups=["pay"], metadata={"page_id": "seed", "chunk_index": 0})
    )
    await svc.ingest_raw_documents(docs, native_kb_dim=64)
    await svc.build_or_update_knowledge_graph(tenant_id=T, page_selection="scored")
    await svc.vector_store.save_concepts([_seed_concept()])
    return svc


async def _status(svc: EnterpriseKGOntologyService) -> tuple[str, float]:
    (sel,) = [s for s in await svc.vector_store.list_page_selections(T) if s.page_id == "late"]
    return sel.status.value, sel.score_json["signals"].get("demand", 0.0)


async def _ask(svc: EnterpriseKGOntologyService, subject: str, q: str = QUESTION):
    with _as_caller(subject):
        return await svc.query_graph_rag(GraphRAGQueryRequest(tenant_id=T, query=q))


@pytest.mark.asyncio
async def test_repeated_misses_from_three_people_promote_the_page_and_then_a_concept_answers() -> None:
    svc = await _service()
    assert (await _status(svc))[0] == "DEFERRED"

    for _ in range(5):  # one agent in a loop is one caller
        r = await _ask(svc, "bot-1")
    assert r.fallback_reason == "no_concept"
    assert {len(v) for v in (await svc.vector_store.list_miss_callers(T)).values()} == {1}

    await _ask(svc, "bot-2")
    await _ask(svc, "bot-3")
    assert {len(v) for v in (await svc.vector_store.list_miss_callers(T)).values()} == {3}

    await svc.build_or_update_knowledge_graph(tenant_id=T, page_selection="scored")
    status, demand = await _status(svc)
    assert status == "SELECTED" and demand == 1.0
    r = await _ask(svc, "bot-1")
    assert r.fallback_reason == "" and r.concepts[0].title == "Chargeback Evidence Window"


@pytest.mark.asyncio
async def test_miss_log_redacts_hashes_callers_and_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = await _service()
    await _ask(svc, "ann@example.com", "Chargeback evidence window days from the notice date, merchants send receipts to bob@example.com")
    (miss,) = await svc.vector_store.list_query_misses(T)
    assert "example.com" not in miss.model_dump_json()
    assert len(miss.chunk_keys) == 1 and miss.chunk_keys[0].startswith("kb::")
    monkeypatch.setenv("KG_FABRIC_LOG_QUERY_MISSES", "false")
    await _ask(svc, "carl")
    assert len(await svc.vector_store.list_query_misses(T)) == 1
    await svc.vector_store.prune_query_misses(T, max_age_days=0)
    assert await svc.vector_store.list_query_misses(T) == []


@pytest.mark.asyncio
async def test_a_failing_miss_log_does_not_fail_the_question_but_is_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = await _service()

    async def boom(_: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(svc.vector_store, "record_query_miss", boom)
    assert (await _ask(svc, "ann")).answerable
    assert svc.query.get_metrics_snapshot()["query_miss_log_failures_total"] == 1


@pytest.mark.asyncio
async def test_mcp_search_returns_cards_and_get_concept_returns_the_page() -> None:
    svc = await _service()
    mcp = KGFabricMcpServer(svc)
    with _as_caller("ann"):
        found = await mcp.call_tool("search_concepts", {"query": "interchange fee", "tenant_id": T})
        assert found["count"] >= 1 and found["concepts"][0]["title"] == "Interchange Fee"
        assert "sections" not in found["concepts"][0]
        full = await mcp.call_tool("get_concept", {"concept_id": found["concepts"][0]["concept_id"], "tenant_id": T})
        assert full["concept"]["sections"][0]["claims"][0]["quote"]
        assert full["markdown"].startswith("---")
    with _as_caller("eve", "sales"):
        assert (await mcp.call_tool("search_concepts", {"query": "interchange fee", "tenant_id": T}))["count"] == 0
        hidden = await mcp.call_tool("get_concept", {"concept_id": "finance/payments/metric/interchange-fee", "tenant_id": T})
        missing = await mcp.call_tool("get_concept", {"concept_id": "finance/payments/metric/none", "tenant_id": T})
        assert hidden["concept"] is None and set(hidden) == set(missing)
        assert hidden["error"] == missing["error"]
