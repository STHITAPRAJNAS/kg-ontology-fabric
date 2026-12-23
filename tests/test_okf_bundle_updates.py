"""A team changes its own OKF bundle and sends it again. The graph has to follow."""
from __future__ import annotations

import pytest

from enterprise_kg_fabric.okf_bundles import OKFBundleIngestionRequest
from enterprise_kg_fabric.ontology_governance import MergeOntologyProposalRequest
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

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
