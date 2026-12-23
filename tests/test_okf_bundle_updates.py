"""A team changes its own OKF bundle and sends it again. The graph has to follow."""
from __future__ import annotations

import pytest

from enterprise_kg_fabric.okf_bundles import OKFBundleIngestionRequest
from enterprise_kg_fabric.ontology_governance import MergeOntologyProposalRequest
from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.services.context_service import ContextRequest

T = "t"


def _md(title: str, *targets: str) -> str:
    rel = "relations:\n" + "".join(f"- type: depends_on\n  target: {t}\n" for t in targets) if targets else ""
    return f"---\ntype: System\ntitle: {title}\ndescription: {title} handles payments.\nstatus: stable\n{rel}---\n\n# {title}\n\n{title} handles payments.\n"


INDEX = {"index.md": '---\nokf_version: "0.3"\n---\n# Team bundle\n'}
V1 = {**INDEX, "a.md": _md("Alpha API", "b.md"), "b.md": _md("Beta DB"), "c.md": _md("Gamma Queue", "b.md")}


async def _send(svc: EnterpriseKGOntologyService, files: dict[str, str], **kw):
    kw.setdefault("stage_as_proposal", False)
    return await svc.ingest_okf_bundle(OKFBundleIngestionRequest(tenant_id=T, kb_id="team", bundle_id="b", files=files, **kw))


async def _facts(svc: EnterpriseKGOntologyService) -> set[tuple[str, str]]:
    names = {k: e.canonical_name for k, e in (await svc.graph_store.get_all_entities(T)).items()}
    return {(names[e.source_entity_id], names[e.target_entity_id]) for e in await svc.graph_store.get_all_edges(T, active_only=True)}


@pytest.mark.asyncio
async def test_a_changed_relation_replaces_the_old_fact_even_if_the_text_is_the_same() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await _send(svc, V1)
    assert await _facts(svc) == {("Alpha API", "Beta DB"), ("Gamma Queue", "Beta DB")}
    await _send(svc, {**V1, "a.md": _md("Alpha API", "c.md")})
    assert await _facts(svc) == {("Alpha API", "Gamma Queue"), ("Gamma Queue", "Beta DB")}
    r = await _send(svc, {**V1, "a.md": _md("Alpha API", "c.md")})
    assert r.chunks_created >= 3 and await _facts(svc) == {("Alpha API", "Gamma Queue"), ("Gamma Queue", "Beta DB")}


@pytest.mark.asyncio
async def test_a_removed_file_is_reported_and_removed_only_on_request() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await _send(svc, V1)
    await svc.ingest_okf_bundle(OKFBundleIngestionRequest(tenant_id=T, kb_id="team", bundle_id="other", files={**INDEX, "z.md": _md("Zeta Job")}, stage_as_proposal=False))
    smaller = {k: v for k, v in V1.items() if k != "c.md"}
    r = await _send(svc, smaller)
    assert r.files_not_in_bundle == ["c.md"] and r.documents_removed == 0
    assert ("Gamma Queue", "Beta DB") in await _facts(svc), "a partial bundle must not delete anything by itself"
    r = await _send(svc, smaller, remove_missing=True)
    assert r.files_not_in_bundle == ["c.md"] and r.documents_removed == 1
    assert await _facts(svc) == {("Alpha API", "Beta DB")}
    names = {e.canonical_name for e in (await svc.graph_store.get_all_entities(T)).values()}
    assert "Gamma Queue" not in names and "Zeta Job" in names, "another bundle is not touched"


@pytest.mark.asyncio
async def test_nothing_is_removed_before_the_proposal_is_merged() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await _send(svc, V1)
    r = await _send(svc, {k: v for k, v in V1.items() if k != "c.md"}, stage_as_proposal=True, remove_missing=True)
    assert r.files_not_in_bundle == ["c.md"] and r.documents_removed == 0
    assert ("Gamma Queue", "Beta DB") in await _facts(svc)
    await svc.merge_ontology_proposal(r.proposal_id, MergeOntologyProposalRequest(tenant_id=T))
    assert await _facts(svc) == {("Alpha API", "Beta DB")}


def _okf(title: str, text: str, **fm: str) -> str:
    head = "".join(f"{k}: {v}\n" for k, v in fm.items())
    return f"---\ntype: Metric\ntitle: {title}\n{head}---\n\n# {title}\n\n{text}\n"


REVIEWED = "\n  - by: human:ana\n    at: 2026-12-02T00:00:00Z"
TERMS = {
    **INDEX,
    "gross.md": _okf("Gross Takings", "Gross takings count every sale.", status="deprecated", superseded_by="net.md"),
    "net.md": _okf("Net Settled Sales", "Net settled sales leave out refunds.", status="stable", verified=REVIEWED),
    "odd.md": _okf("Odd Status", "Odd status text.", status="someday"),
}


@pytest.mark.asyncio
async def test_concepts_of_an_imported_bundle_are_served_like_any_other() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await _send(svc, TERMS, default_acl_groups=["group:fin"])
    card = (await svc.search_concepts(T, "What is Net Settled Sales?", caller_acl_groups=["group:fin"]))[0]
    assert (card.title, card.trust, card.status) == ("Net Settled Sales", "human-reviewed", "stable")
    full = await svc.get_concept(T, card.concept_id, caller_acl_groups=["group:fin"])
    assert "leave out refunds" in str(full)
    pack = await svc.get_context(ContextRequest(tenant_id=T, query="What is Net Settled Sales?", caller_acl_groups=["group:fin"]))
    assert pack.answerable and pack.items[0].kind == "definition" and pack.items[0].trust == "human-reviewed"
    assert not await svc.search_concepts(T, "What is Net Settled Sales?", caller_acl_groups=["group:hr"])
    # An unknown status is not "stable" (OKF v0.3 5.4)
    assert not [c for c in await svc.search_concepts(T, "Odd Status", caller_acl_groups=["group:fin"]) if c.title == "Odd Status"]


@pytest.mark.asyncio
async def test_a_question_about_a_retired_concept_gets_its_replacement() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    acl = {"default_acl_groups": ["group:fin", "group:hr"]}
    await _send(svc, TERMS, **acl)
    assert (await svc.search_concepts(T, "What are Gross Takings?", caller_acl_groups=["group:hr"]))[0].title == "Net Settled Sales"
    hidden = {**TERMS, "net.md": TERMS["net.md"].replace("type: Metric", "type: Metric\nacl_groups: [group:fin]")}
    await _send(svc, hidden, **acl)
    assert not await svc.search_concepts(T, "What are Gross Takings?", caller_acl_groups=["group:hr"]), "a replacement the caller may not see stays hidden"


@pytest.mark.asyncio
async def test_bundle_concepts_change_and_disappear_with_the_bundle_only() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    await _send(svc, TERMS)
    await svc.build_or_update_knowledge_graph(tenant_id=T)
    await svc.concepts.reconcile_concept_sources_and_acls(T)

    async def titles() -> set[str]:
        return {c.title for c in await svc.list_concepts(T, include_drafts=True)}

    assert "Net Settled Sales" in await titles(), "a build does not touch a team's own concept"
    await _send(svc, {**TERMS, "net.md": TERMS["net.md"].replace("leave out refunds", "leave out refunds and fees")})
    c = next(c for c in await svc.list_concepts(T) if c.title == "Net Settled Sales")
    assert "and fees" in c.sections[0].claims[0].text
    await _send(svc, {k: v for k, v in TERMS.items() if k != "net.md"}, remove_missing=True)
    assert "Net Settled Sales" not in await titles()


@pytest.mark.asyncio
async def test_a_staged_bundle_serves_its_concepts_only_after_the_merge() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    r = await _send(svc, TERMS, stage_as_proposal=True)
    assert not await svc.search_concepts(T, "Net Settled Sales")
    await svc.merge_ontology_proposal(r.proposal_id, MergeOntologyProposalRequest(tenant_id=T))
    assert (await svc.search_concepts(T, "Net Settled Sales"))[0].title == "Net Settled Sales"
