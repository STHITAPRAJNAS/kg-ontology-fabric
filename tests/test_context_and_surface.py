"""get_context, and the promise that REST and MCP offer the same."""
from __future__ import annotations

import httpx
import pytest
from test_concept_data_pointers import _built
from test_concept_first_flow import PAY_TEXT, RISK_TEXT, T, _service
from test_unfinished_work import T as T2

from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.api import create_kg_fabric_app
from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal
from enterprise_kg_fabric.mcp_server import KGFabricMcpServer, create_fastmcp_server
from enterprise_kg_fabric.models import KGEntityNode, KGRelationEdge, OntologyStatus, UpperOntologyCategory
from enterprise_kg_fabric.services.context_service import ContextRequest
from enterprise_kg_fabric.surface import MCP_FOR_ROUTE, MCP_RESOURCE_FOR_ROUTE, REST_ONLY, REVIEW_TOOLS

ALL = ("pay", "risk", "public")


async def _ctx(svc, q: str, acl: tuple[str, ...] = ALL, tenant: str = T, **kw):
    return await svc.get_context(ContextRequest(tenant_id=tenant, query=q, caller_acl_groups=list(acl), **kw))


@pytest.mark.asyncio
async def test_a_question_about_a_concept_returns_cited_definitions_and_both_sides() -> None:
    svc = await _service()
    p = await _ctx(svc, "What is settled volume?")
    assert p.answerable and {i.text for i in p.items} == {PAY_TEXT, RISK_TEXT} and len(p.conflicts) == 1
    assert all(i.sources[0].url for i in p.items) and "disagree" in p.text and "[1]" in p.text
    mine = await _ctx(svc, "What is settled volume?", ("pay", "public"))
    assert [i.text for i in mine.items] == [PAY_TEXT] and not mine.conflicts
    assert "risk" not in mine.model_dump_json().lower().replace("reversals", "")


@pytest.mark.asyncio
async def test_drafts_can_be_left_out() -> None:
    p = await _ctx(await _service(), "What is settled volume?", include_drafts=False)
    assert [i.text for i in p.items] == [PAY_TEXT] and not p.conflicts and "disagree" not in p.text


@pytest.mark.asyncio
@pytest.mark.parametrize("concepts", [True, False])
async def test_too_little_evidence_is_said_and_not_filled_up(concepts: bool) -> None:
    p = await _ctx(await _service(concepts), "What is the dividend policy of the Oslo branch?")
    assert not p.answerable and p.reason == "insufficient_evidence" and not p.items and not p.tables
    assert "not enough evidence" in p.text


@pytest.mark.asyncio
@pytest.mark.parametrize("concepts", [True, False])
async def test_facts_are_returned_with_their_source(concepts: bool) -> None:
    p = await _ctx(await _service(concepts), "What does settlement-engine depend on?")
    fact = next(i for i in p.items if i.kind == "fact")
    assert fact.text == "settlement-engine DEPENDS_ON ledger-db" and fact.sources[0].kb_id == "kb1" and p.knowledge_bases == ["kb1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("concepts", [True, False])
@pytest.mark.parametrize("question", ["If ledger-db fails, what else breaks?", "Who looks after ledger-db?", "ledger-db"])
async def test_facts_do_not_need_a_word_that_the_router_knows(concepts: bool, question: str) -> None:
    """The router looks for words such as "depends". A question without one was never compared with the graph."""
    p = await _ctx(await _service(concepts), question)
    assert "settlement-engine DEPENDS_ON ledger-db" in [i.text for i in p.items if i.kind == "fact"]
    p = await _ctx(await _service(concepts), "Who looks after the ledger?")
    assert not [i for i in p.items if i.kind == "fact"], "a part of a name is not the name"


@pytest.mark.asyncio
async def test_wide_adds_related_facts_to_a_definition() -> None:
    svc = await _service()
    q = "What is the settlement engine?"
    assert {i.kind for i in (await _ctx(svc, q)).items} == {"definition"}
    assert {"definition", "fact"} <= {i.kind for i in (await _ctx(svc, q, depth="wide")).items}


@pytest.mark.asyncio
async def test_the_pack_stays_within_the_limit_and_says_what_it_dropped() -> None:
    from test_concept_first_flow import _concept

    svc = await _service()
    big = _concept("finance/payments", "Chargeback", "First rule.", ["public"])
    claim = big.sections[0].claims[0]
    big.sections[0].claims = [claim.model_copy(update={"text": f"Rule {i}: " + "word " * 40}) for i in range(60)]
    await svc.vector_store.save_concepts([big])
    p = await _ctx(svc, "What is chargeback?", max_tokens=500)
    assert p.approx_tokens <= 500 and len(p.items) + p.left_out == 60 and p.items and [i.ref for i in p.items] == list(range(1, len(p.items) + 1))


@pytest.mark.asyncio
async def test_tables_are_pointers_and_hidden_ones_are_not_mentioned() -> None:
    svc = await _built(("sales.gold.refunds", ["public"]))
    cat = UpperOntologyCategory.DATA_OR_ARTIFACT
    await svc.graph_store.upsert_entities_and_bitemporal_edges(
        T2,
        [KGEntityNode(entity_id=f"c{i}", tenant_id=T2, canonical_name=f"sales.gold.refunds.{c}", ontology_class="DataColumn", upper_category=cat, governance_bucket=OntologyStatus.APPROVED, acl_groups=a) for i, (c, a) in enumerate((("refund_id", ["public"]), ("card_no", ["secret"])))],
        [KGRelationEdge(edge_id=f"ce{i}", tenant_id=T2, source_entity_id="t0", target_entity_id=f"c{i}", predicate="HAS_COLUMN", governance_bucket=OntologyStatus.APPROVED, acl_groups=a) for i, a in enumerate((["public"], ["secret"]))],
    )
    p = await _ctx(svc, "What is the refund window policy?", ("public",), T2)
    assert [(t.name, t.resource, t.columns) for t in p.tables] == [("sales.gold.refunds", "databricks://sales.gold.refunds", ["refund_id"])]
    assert "nothing was queried" in p.text
    svc = await _built(("sales.gold.refunds", ["secret"]))
    p = await _ctx(svc, "What is the refund window policy?", ("public",), T2)
    assert p.items and not p.tables


@pytest.mark.asyncio
async def test_ontology_terms_bring_their_rules() -> None:
    from test_ontology_files import FILES
    from test_ontology_files import T as TO
    from test_ontology_files import _send, _svc

    svc = _svc()
    await _send(svc, FILES)
    p = await _ctx(svc, "Who may approve a payment order?", tenant=TO)
    term = next(t for t in p.ontology if t.name == "PaymentInstruction")
    assert "INITIATED_BY: exactly 1 AccountHolder" in term.rules and "APPROVED_BY must differ from CREATED_BY" in term.rules
    assert term.policies == ["Nacha Compliance"] and "must differ" in p.text


# ---- MCP ----------------------------------------------------------------------------


def _as(roles: set[str], tenant: str = T, **kw):
    return set_current_principal(AuthPrincipal(subject="ann", tenant_id=tenant, acl_groups=["pay", "public"], roles=roles, **kw))


@pytest.mark.asyncio
async def test_mcp_tools_use_the_callers_groups_role_and_tenant() -> None:
    svc = await _service()
    mcp = KGFabricMcpServer(svc)
    tok = _as({"reader"})
    try:
        out = await mcp.call_tool("get_context", {"query": "What is settled volume?", "caller_acl_groups": ["risk", "pay"]})
        assert [i["text"] for i in out["items"]] == [PAY_TEXT]
        cards = await mcp.call_tool("list_concepts", {})
        assert "finance/risk" not in str(cards) and not (await mcp.call_tool("list_concept_conflicts", {}))["conflicts"]
        for tool, args in (("start_build_job", {}), ("cancel_job", {"job_id": "x"}), ("propose_ontology_files", {"files": {}})):
            with pytest.raises(Exception, match="(?i)role|403|writer"):
                await mcp.call_tool(tool, args)
        with pytest.raises(Exception, match="(?i)tenant"):
            await mcp.call_tool("get_context", {"query": "x", "tenant_id": "other"})
    finally:
        reset_current_principal(tok)


@pytest.mark.asyncio
async def test_an_agent_can_start_and_follow_a_job_but_not_see_other_tenants() -> None:
    import asyncio

    svc = await _service()
    mcp = KGFabricMcpServer(svc)
    job = await mcp.call_tool("start_build_job", {"tenant_id": T, "scope": "graph", "llm_budget": 3})
    assert job["params"]["llm_budget"] == 3 and job["run_as"] is None
    for _ in range(100):
        now = await mcp.call_tool("get_job", {"tenant_id": T, "job_id": job["job_id"]})
        if now["status"] == "COMPLETED":
            break
        await asyncio.sleep(0.02)
    assert now["status"] == "COMPLETED" and (await mcp.call_tool("list_jobs", {"tenant_id": T}))["jobs"]
    for tool in ("get_job", "cancel_job"):
        with pytest.raises(KeyError):
            await mcp.call_tool(tool, {"tenant_id": "other", "job_id": job["job_id"]})


@pytest.mark.asyncio
async def test_agents_cannot_record_a_persons_review_unless_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    svc = await _service()
    mcp = KGFabricMcpServer(svc)
    args = {"concept_id": "finance/risk/metric/settled-volume", "action": "approve"}
    monkeypatch.delenv("KG_FABRIC_MCP_ALLOW_REVIEWS", raising=False)
    assert not set(REVIEW_TOOLS.values()) & {t["name"] for t in mcp.list_tools_metadata()}
    with pytest.raises(Exception, match="(?i)unknown|not found|unsupported"):
        await mcp.call_tool("review_concept", args)
    monkeypatch.setenv("KG_FABRIC_MCP_ALLOW_REVIEWS", "true")
    assert set(REVIEW_TOOLS.values()) <= {t["name"] for t in mcp.list_tools_metadata()}
    tok = _as({"reader"})
    try:
        with pytest.raises(PermissionError):
            await mcp.call_tool("review_concept", args)
    finally:
        reset_current_principal(tok)


@pytest.mark.asyncio
async def test_wrong_arguments_are_refused_by_name() -> None:
    with pytest.raises(ValueError, match="llm_buget"):
        await KGFabricMcpServer(await _service()).call_tool("start_build_job", {"llm_buget": 1})


# ---- both surfaces --------------------------------------------------------------------


@pytest.mark.asyncio
async def test_every_rest_route_has_an_mcp_tool_or_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KG_FABRIC_MCP_ALLOW_REVIEWS", raising=False)
    svc = await _service()
    app = create_kg_fabric_app(service=svc)
    framework = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    routes = {f"{m} {r.path}" for r in app.routes for m in getattr(r, "methods", None) or () if m not in {"HEAD", "OPTIONS"} and r.path not in framework}
    known = {*MCP_FOR_ROUTE, *MCP_RESOURCE_FOR_ROUTE, *REST_ONLY}
    assert routes - known == set(), "add the route to surface.py, with its MCP tool or the reason it has none"
    assert known - routes == set(), "surface.py names routes that do not exist"
    assert not set(MCP_FOR_ROUTE) & set(REST_ONLY)
    tools = {t["name"] for t in KGFabricMcpServer.list_tools_metadata()}
    mapped = {t for ts in MCP_FOR_ROUTE.values() for t in ts}
    assert mapped == tools
    resources = {r["name"] for r in KGFabricMcpServer.list_resources_metadata()} | {r["name"] for r in KGFabricMcpServer.list_resource_templates_metadata()}
    assert set(MCP_RESOURCE_FOR_ROUTE.values()) <= resources


@pytest.mark.asyncio
async def test_stdio_and_http_offer_the_same_tools_with_the_same_arguments() -> None:
    pytest.importorskip("mcp")
    svc = await _service()
    server = create_fastmcp_server(svc)
    stdio = {t.name: t for t in await server.list_tools()}
    http = {t["name"]: t for t in KGFabricMcpServer.list_tools_metadata()}
    assert set(stdio) == set(http)
    for name in ("get_context", "start_build_job", "check_ontology_files"):
        schema = getattr(stdio[name], "input_schema", None) or stdio[name].inputSchema
        assert set(schema["properties"]) == set(http[name]["inputSchema"]["properties"]), name
        assert set(schema.get("required", [])) == set(http[name]["inputSchema"].get("required", []))
    out = await server.call_tool("get_context", {"query": "What is settled volume?", "tenant_id": T})
    assert "excludes reversals" in str(out)


def test_the_steward_screen_calls_only_routes_that_exist_and_never_builds_html_from_text() -> None:
    import re

    from starlette.routing import Match

    from enterprise_kg_fabric.api_ui import GOVERNANCE_UI_HTML as ui

    app = create_kg_fabric_app(service=EnterpriseKGOntologyService(canonical_embedding_dim=64))
    urls = {re.sub(r"\$\{(?:[^{}]|\{[^{}]*\})*\}", "x", u).split("?")[0] for u in re.findall(r"[`'](/(?:v1|health)[^`']*)[`']", ui)}
    assert {"/v1/concepts", "/v1/concept-conflicts", "/v1/graph/held-facts", "/v1/ontology/files/propose", "/v1/sources"} <= urls
    for url in urls:
        scope = {"type": "http", "method": "GET", "path": url.rstrip("/") or "/", "headers": []}
        assert any(r.matches(scope)[0] != Match.NONE for r in app.routes) or url == "/v1/concepts/", url
    assert "innerHTML" not in ui and "insertAdjacentHTML" not in ui and "document.write" not in ui


@pytest.mark.asyncio
async def test_a_team_without_ontology_files_gets_drafts_for_everything() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_kg_fabric_app(service=svc)), base_url="http://t") as c:
        r = await c.post("/v1/ontology/files/propose", json={"tenant_id": "a", "files": {}})
        assert r.status_code == 200 and r.json()["files"] == {}
        assert (await c.post("/v1/ontology/files/propose", json={"tenant_id": "a"})).status_code == 400


@pytest.mark.asyncio
async def test_scoring_real_questions(tmp_path) -> None:
    from enterprise_kg_fabric.eval_context import read_questions, score_context
    from enterprise_kg_fabric.models import RawDocumentInput

    f = tmp_path / "q.jsonl"
    f.write_text(
        '{"q": "When does the wire cutoff happen?", "answer": ["17:00", "5 pm"], "page": "Wire guide"}\n\n'
        '{"q": "When does the wire cutoff happen?", "answer": "18:45", "page": "Other page"}\n'
        '{"q": "Which zebra won the regatta?", "answer": null}\n',
        encoding="utf-8",
    )
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id="d1", kb_id="kb", tenant_id="a", title="Wire guide", content="The wire cutoff happens at 17:00 Eastern on business days.")]
    )
    rep = await score_context(svc, "a", read_questions(f))
    assert rep["answer_found"] == "1 of 2" and rep["right_page_cited"] == "1 of 2" and rep["said_not_enough_when_right"] == "1 of 1", rep
    for bad in ('{"q": "x"}', '{"q": "x", "answer": ""}', "[]", ""):
        f.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            read_questions(f)


@pytest.mark.asyncio
async def test_get_context_never_calls_a_model() -> None:
    from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
    from enterprise_kg_fabric.models import GraphRAGQueryRequest

    asked: list[str] = []

    class Model(StructuredLLMExtractorAdapter):
        async def generate_text_async(self, prompt: str, *a, **k):  # type: ignore[no-untyped-def,override]
            asked.append(prompt)

        def generate_text_sync(self, prompt: str, *a, **k):  # type: ignore[no-untyped-def,override]
            asked.append(prompt)

    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64, llm_extractor=Model(provider="ollama", model_name="m", use_live_llm=True))
    from enterprise_kg_fabric.models import RawDocumentInput

    await svc.ingest_raw_documents([RawDocumentInput(doc_id="d", kb_id="kb", tenant_id="a", title="Teams", content="Each team owns a service. The ledger team owns the ledger service.")])
    for q in ("How many teams own a service?", "What is a wire?", "Summarize the main themes", "List all systems that depend on ledger"):
        for depth in ("focused", "wide"):
            await svc.get_context(ContextRequest(tenant_id="a", query=q, depth=depth))
    assert asked == []
    await svc.query_graph_rag(GraphRAGQueryRequest(tenant_id="a", query="How many teams own a service?", use_adaptive_routing=True))
    assert asked  # the same question through the older call does ask, so this test can fail


@pytest.mark.asyncio
async def test_many_facts_do_not_take_the_room_of_the_passages(monkeypatch: pytest.MonkeyPatch) -> None:
    from enterprise_kg_fabric.services.context_service import MAX_FACTS, ContextService

    real = ContextService._judge

    def with_many(self, query, resp, also_named=()):
        found = real(self, query, resp, also_named)
        fact = next(e for e in found if e.kind == "graph_fact")
        return [*(fact.model_copy(update={"text": f"settlement-engine DEPENDS_ON queue-{i}"}) for i in range(20)), *found]

    monkeypatch.setattr(ContextService, "_judge", with_many)
    svc, q = await _service(False), "What does settlement-engine depend on?"
    p = await _ctx(svc, q)
    assert sum(i.kind == "fact" for i in p.items) == MAX_FACTS and p.left_out >= 12
    assert sum(i.kind == "fact" for i in (await _ctx(svc, q, depth="wide")).items) > MAX_FACTS, "who asks for more gets more"
