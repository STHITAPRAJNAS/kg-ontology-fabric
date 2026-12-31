"""
Two pages with different readers state the same fact. The graph holds it once, and each reader gets only what the
pages say that this person may open: names, quotes, attributes, summaries, qualifiers, page and knowledge base ids.
"""
from __future__ import annotations

import io
import json
import os
import time
import uuid
import zipfile
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput
from enterprise_kg_fabric.adapters.graph_stores import (
    InMemoryOpenCypherGraphEmulator,
    Neo4jOpenCypherGraphAdapter,
    NeptuneOpenCypherGraphAdapter,
)
from enterprise_kg_fabric.api import create_kg_fabric_app
from enterprise_kg_fabric.auth import AuthConfig, AuthMode, create_hs256_jwt
from enterprise_kg_fabric.models import (
    ChunkExtractionResult,
    ExtractedEntityMention,
    ExtractedRelationTriple,
    KGEntityNode,
    KGRelationEdge,
    OntologyClassDef,
    OntologyRelationDef,
    UpperOntologyCategory,
)
from enterprise_kg_fabric.source_records import entity_for

NEO4J = os.environ.get("KG_FABRIC_TEST_NEO4J_URI", "")
FORMATS = ("property_graph", "jsonld", "turtle", "graphml", "neo4j_csv", "mermaid", "okf", "okf_zip")
SECRET = "source-readers-test-secret-of-32-bytes!"
NAMES = {"staff": "Atlas Rollout", "hr": "Atlas Rollout Layoffs", "finance": "Atlas Rollout Writeoff"}
# What only one page says. A reader of another page must never see one of these words
WORDS = {"staff": ("staffword",), "hr": ("hrword", "layoffs"), "finance": ("finword", "writeoff")}


class SameVector:
    """Makes names that share most words one entity, as a real model does for these names."""

    def embed_text(self, text: str, dim: int = 8) -> list[float]:
        return [1.0] + [0.0] * (dim - 1)

    def embed_batch(self, texts: list[str], dim: int = 8) -> list[list[float]]:
        return [self.embed_text(t, dim) for t in texts]


class NeptuneOverNeo4j:
    """The Neptune client's one method, answered by a Neo4j. The Neptune adapter sends only openCypher that both know."""

    def __init__(self) -> None:
        from neo4j import GraphDatabase

        self.driver = GraphDatabase.driver(NEO4J, auth=("neo4j", os.environ["KG_FABRIC_TEST_NEO4J_PASS"]))

    def execute_open_cypher_query(self, openCypherQuery: str, parameters: str) -> dict[str, Any]:  # noqa: N803
        with self.driver.session() as s:
            return {"results": s.run(openCypherQuery, **json.loads(parameters)).data()}


@pytest.fixture(params=["memory", "neo4j", "neptune"])
async def store(request: pytest.FixtureRequest) -> AsyncIterator[Any]:
    if request.param == "memory":
        yield InMemoryOpenCypherGraphEmulator()
        return
    if not NEO4J:
        pytest.skip("KG_FABRIC_TEST_NEO4J_URI is not set")
    graph: Any = Neo4jOpenCypherGraphAdapter(NEO4J, password=os.environ["KG_FABRIC_TEST_NEO4J_PASS"])
    if request.param == "neptune":
        graph = NeptuneOpenCypherGraphAdapter("http://127.0.0.1:1")
        graph._client = NeptuneOverNeo4j()
    yield graph
    await graph.close()
    if request.param == "neptune":
        graph._client.driver.close()


def page(who: str, *, chunk: str = "", quote: str = "", when: str = "2026-01-01T00:00:00Z") -> ChunkExtractionResult:
    word = WORDS[who][0]
    return ChunkExtractionResult(
        chunk_id=chunk or f"{word}-page#0",
        kb_id=f"{word}-kb",
        acl_groups=[who],
        entities=[
            ExtractedEntityMention(
                surface_name=NAMES[who], proposed_class="Project", summary=f"{word} summary",
                attributes={f"{word}_key": f"{word} attribute", "budget": f"{word} budget"},
            )
        ],
        triples=[
            ExtractedRelationTriple(
                subject_name=NAMES[who], subject_class="Project", predicate="DEPENDS_ON", object_name="Payroll Hub",
                object_class="Application", evidence_snippet=quote or f"{word} quote", t_valid=when,
                qualifiers={f"{word}_condition": f"{word} condition"},
            )
        ],
    )


async def build(store: Any, *pages: ChunkExtractionResult, tenant: str = "", svc: Any = None) -> tuple[EnterpriseKGOntologyService, str]:
    """The steps of a build after the model has read the pages. A second call adds pages to the same graph."""
    tenant = tenant or f"t{uuid.uuid4().hex[:8]}"
    if svc is None:
        svc = EnterpriseKGOntologyService(graph_store=store)
        svc.entity_resolver.embedding_provider = SameVector()
        tbox = await svc.load_or_get_tbox(tenant)
        asset = UpperOntologyCategory.SYSTEM_OR_ASSET
        tbox.classes.update({n: OntologyClassDef(class_name=n, upper_category=asset) for n in ("Project", "Application")})
        tbox.relations["DEPENDS_ON"] = OntologyRelationDef(predicate="DEPENDS_ON", domain_classes=["Project"], range_classes=["Application"])
        await svc.governance.save_and_publish_tbox(tbox)
    tbox = await svc.load_or_get_tbox(tenant)
    known = await svc.graph_store.get_all_entities(tenant)
    for node in known.values():
        node.embedding = SameVector().embed_text("", svc.entity_resolver.canonical_embedding_dim)
    nodes, edges, _, _ = svc.entity_resolver.resolve_extractions(list(pages), tbox, existing_entities=known)
    await svc.graph_store.upsert_entities_and_bitemporal_edges(tenant, list(nodes.values()), edges)
    await svc.vector_store.upsert_canonical_entity_embeddings(list(nodes.values()))
    await svc.refresh_tenant_communities(tenant)
    return svc, tenant


def text_of(r: httpx.Response) -> str:
    assert r.status_code == 200, r.text
    if r.content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            return "\n".join([*z.namelist(), *(z.read(n).decode() for n in z.namelist())]).lower()
    return r.text.lower()


async def answers(svc: EnterpriseKGOntologyService, tenant: str, who: str) -> dict[str, str]:
    """Every route that shows something of the graph, asked by one person who is logged in."""
    q = {"tenant_id": tenant}
    app = create_kg_fabric_app(service=svc, auth_config=AuthConfig(mode=AuthMode.JWT, jwt_secret=SECRET))
    login = {"sub": who, "tenant_id": tenant, "roles": ["reader"], "acl_groups": [who], "exp": int(time.time()) + 3600}
    headers = {"Authorization": f"Bearer {create_hs256_jwt(login, SECRET)}"}
    out: dict[str, str] = {}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=headers) as api:
        for fmt in FORMATS:
            r = await api.get("/v1/graph/export", params={"tenant_id": tenant, "format": fmt})
            out[f"export {fmt}"] = text_of(r)
        found = await api.post("/v1/search/entities", json={**q, "query": "Atlas Rollout"})
        out["entities"] = text_of(found)
        for e in found.json():
            r = await api.get(f"/v1/entities/{e['entity_id']}", params={"tenant_id": tenant})
            out[f"entity {len(out)}"] = text_of(r)
        ask = {**q, "query": "Which systems does Atlas Rollout depend on?"}
        for name, path, body in (
            ("context", "/v1/context", ask),
            ("rag", "/v1/rag/query", ask),
            ("rag facts", "/v1/rag/query", {**q, "query": "Atlas Rollout"}),
            ("rag count", "/v1/rag/query", {**q, "query": "How many projects depend on Payroll Hub?", "use_adaptive_routing": False}),
            ("answerable", "/v1/rag/check-answerable", ask),
            ("subgraph", "/v1/search/subgraph", {**q, "seed_entities": ["Atlas Rollout"], "max_hops": 2}),
            ("ppr", "/v1/search/ppr", {**q, "seed_entities": ["Atlas Rollout"]}),
            ("global", "/v1/search/global", {**q, "query": "Which projects are there?"}),
            ("blast radius", "/v1/ontology/blast-radius", {**q, "concept_kind": "CLASS", "concept_name": "Project"}),
        ):
            out[name] = text_of(await api.post(path, json=body))
        for path in ("export.okf.json", "export.okf.zip", "export.osi.yaml"):
            out[path] = text_of(await api.get(f"/v1/ontology/{path}", params={"tenant_id": tenant}))
        for path in ("/v1/quality/report", "/v1/telemetry"):
            out[path] = text_of(await api.get(path, params={"tenant_id": tenant}))
    return out


@pytest.mark.asyncio
@pytest.mark.parametrize(("one", "other"), [("staff", "hr"), ("finance", "hr")])
@pytest.mark.parametrize("hr_first", [False, True])
@pytest.mark.parametrize("two_builds", [False, True])
async def test_a_reader_of_one_page_sees_nothing_of_the_other(store: Any, one: str, other: str, hr_first: bool, two_builds: bool) -> None:
    pages = [page(other), page(one)] if hr_first else [page(one), page(other)]
    if two_builds:
        svc, tenant = await build(store, pages[0])
        await build(store, pages[1], tenant=tenant, svc=svc)
    else:
        svc, tenant = await build(store, *pages)
    nodes = await store.get_all_entities(tenant)
    assert len(nodes) == 2 and len(await store.get_all_edges(tenant)) == 1, "both pages are about the same two things"

    for who, hidden in ((one, WORDS[other]), (other, WORDS[one])):
        shown = await answers(svc, tenant, who)
        for name, text in shown.items():
            assert not [w for w in hidden if w in text], f"{who} sees words of the other page in '{name}'"
        exported = shown["export property_graph"]
        word = WORDS[who][0]
        for own in ("summary", "attribute", "quote", "condition"):
            assert f"{word} {own}" in exported or own == "summary", f"{who} lost the own {own}"
        assert NAMES[who].lower() in exported and f"{word}-kb" in exported
        for name in ("rag", "rag facts", "subgraph", "ppr", "entities"):
            assert NAMES[who].lower() in shown[name], f"{who} lost the fact in '{name}'"
        found = json.loads(exported)
        assert len(found["nodes"]) == 2 and len(found["edges"]) == 1

    both = (await answers(svc, tenant, "nobody"))["export property_graph"]
    assert json.loads(both)["nodes"] == []
    for word in (*WORDS[one], *WORDS[other]):
        assert word in (await svc.export_knowledge_graph(tenant_id=tenant, caller_acl_groups=[one, other]))[0].lower()


@pytest.mark.asyncio
async def test_a_hidden_name_is_not_found_by_searching_for_it(store: Any) -> None:
    svc, tenant = await build(store, page("staff"), page("hr"))
    for query in ("Layoffs", "Atlas Rollout Layoffs"):
        hits = await svc.graph_store.search_entities_indexed(tenant, query, caller_acl_groups=["staff"])
        assert not [h for h in hits if query == "Layoffs"], "the search tells that the hidden name belongs to this project"
        assert "layoffs" not in json.dumps([h.model_dump(mode="json") for h in hits]).lower()
    assert await svc.graph_store.search_entities_indexed(tenant, "Layoffs", caller_acl_groups=["hr"])


@pytest.mark.asyncio
async def test_new_readers_deleted_pages_and_new_ids_change_only_their_own_part(store: Any) -> None:
    svc, tenant = await build(store, page("staff"), page("hr"), page("finance"))
    readers = {"staffword-page#0": ["staff"], "hrword-page#0": ["board"], "finword-page#0": ["finance"]}
    await store.update_provenance_acls(tenant, ["hrword-page#0"], readers)
    await svc.refresh_tenant_communities(tenant)

    async def seen(*who: str) -> str:
        return str((await svc.export_knowledge_graph(tenant_id=tenant, caller_acl_groups=list(who)))[0]).lower()

    assert "hrword" not in await seen("hr") and "hrword quote" in await seen("board") and "hrword" not in await seen("staff")

    await store.rekey_chunk_provenance(tenant, {"staffword-page#0": "staffword-page#9"})
    assert "staffword-page#9" in await seen("staff") and "staffword-page#0" not in await seen("staff")

    await store.delete_chunks_provenance(tenant, ["hrword-page#0"], remaining_chunk_acls=readers)
    everything = str((await svc.export_knowledge_graph(tenant_id=tenant))[0]).lower()
    assert "hrword" not in everything and "layoffs" not in everything, "nothing of a deleted page stays, for nobody"
    assert "staffword quote" in everything and "finword quote" in everything

    await store.clear_kb_evidence_snippets(tenant, "finword-kb")
    assert "finword quote" not in await seen("finance") and "staffword quote" in await seen("staff")


@pytest.mark.asyncio
async def test_a_page_read_again_replaces_what_it_said_before(store: Any) -> None:
    svc, tenant = await build(store, page("staff", quote="the old sentence"), page("hr"))
    await build(store, page("staff", quote="the new sentence"), tenant=tenant, svc=svc)
    shown = str((await svc.export_knowledge_graph(tenant_id=tenant, caller_acl_groups=["staff"]))[0])
    assert "the new sentence" in shown and "the old sentence" not in shown
    edge = (await store.get_all_edges(tenant))[0]
    assert sorted(edge.source_chunk_ids) == ["hrword-page#0", "staffword-page#0"], "the other page still counts"


@pytest.mark.asyncio
async def test_a_graph_from_before_shows_mixed_facts_only_to_people_who_may_read_all_of_it(store: Any) -> None:
    """Such a graph has one list of readers for several pages. Nobody can tell which quote is whose."""
    tenant = f"t{uuid.uuid4().hex[:8]}"
    asset = UpperOntologyCategory.SYSTEM_OR_ASSET
    old = {"tenant_id": tenant, "source_kb_ids": ["a", "b"], "source_chunk_ids": ["a1", "b1"], "acl_groups": ["public", "hr"]}
    nodes = [KGEntityNode(entity_id=i, canonical_name=f"Thing {i}", ontology_class="Project", upper_category=asset, **old) for i in "xy"]
    edge = KGRelationEdge(edge_id="e", source_entity_id="x", target_entity_id="y", predicate="DEPENDS_ON", evidence_snippets=["hrword quote"], **old)
    await store.upsert_entities_and_bitemporal_edges(tenant, nodes, [edge])
    svc = EnterpriseKGOntologyService(graph_store=store)
    for who, count in ((["public"], 0), (["staff"], 0), (["hr"], 2), (None, 2)):
        body = json.loads((await svc.export_knowledge_graph(tenant_id=tenant, caller_acl_groups=who))[0])
        assert len(body["nodes"]) == count and len(body["edges"]) == count // 2, who
        facts, _ = await store.expand_k_hop_subgraph(tenant, ["x"], caller_acl_groups=who)
        assert len(facts) == count // 2, who


@pytest.mark.asyncio
async def test_a_node_from_before_with_one_page_keeps_its_readers_when_a_page_is_added(store: Any) -> None:
    svc, tenant = await build(store, page("staff"))
    nodes = await store.get_all_entities(tenant)
    for node in nodes.values():
        node.sources = []
    await store._write(tenant, list(nodes.values()), [])
    assert not any(n.sources for n in (await store.get_all_entities(tenant)).values())
    await build(store, page("hr"), tenant=tenant, svc=svc)
    for who, hidden in (("staff", WORDS["hr"]), ("hr", WORDS["staff"])):
        shown = str((await svc.export_knowledge_graph(tenant_id=tenant, caller_acl_groups=[who]))[0]).lower()
        assert NAMES[who].lower() in shown and not [w for w in hidden if w in shown]


@pytest.mark.asyncio
async def test_reading_all_pages_again_repairs_a_graph_from_before(store: Any) -> None:
    svc, tenant = await build(store, page("staff"), page("hr"))
    nodes, edges = await store.get_all_entities(tenant), await store.get_all_edges(tenant)
    for item in (*nodes.values(), *edges):
        item.sources = []
    await store._write(tenant, list(nodes.values()), edges)

    async def seen(who: str) -> str:
        return str((await svc.export_knowledge_graph(tenant_id=tenant, caller_acl_groups=[who]))[0]).lower()

    assert "staffword" not in await seen("staff")
    await build(store, page("staff"), page("hr"), tenant=tenant, svc=svc)
    for who, hidden in (("staff", WORDS["hr"]), ("hr", WORDS["staff"])):
        assert f"{WORDS[who][0]} quote" in await seen(who) and not [w for w in hidden if w in await seen(who)]


@pytest.mark.asyncio
async def test_words_of_a_class_that_a_hidden_knowledge_base_helped_to_write_are_left_out() -> None:
    svc = EnterpriseKGOntologyService()
    for kb, who in (("open", "staff"), ("closed", "hr")):
        await svc.ingest_raw_documents([RawDocumentInput(doc_id=kb, kb_id=kb, tenant_id="t", title=kb, content="A page about projects.", acl_groups=[who])])
    tbox = await svc.load_or_get_tbox("t")
    words = {"upper_category": UpperOntologyCategory.SYSTEM_OR_ASSET, "description": "A plan, such as the hrword layoffs", "synonyms": ["Layoff Plan"]}
    tbox.classes["Shared"] = OntologyClassDef(class_name="Shared", source_kb_ids=["open", "closed"], **words)
    tbox.classes["Own"] = OntologyClassDef(class_name="Own", source_kb_ids=["open"], **words)
    await svc.governance.save_and_publish_tbox(tbox)
    seen = {c["class_name"]: c for c in json.loads((await svc.export_knowledge_graph(tenant_id="t", caller_acl_groups=["staff"]))[0])["schema"]["classes"]}
    assert seen["Shared"]["description"] == "" and seen["Own"]["description"].startswith("A plan")
    both = json.loads((await svc.export_knowledge_graph(tenant_id="t", caller_acl_groups=["staff", "hr"]))[0])["schema"]["classes"]
    assert next(c for c in both if c["class_name"] == "Shared")["description"].startswith("A plan")


def test_a_thing_that_thousands_of_pages_name_stays_small_and_quick() -> None:
    svc = EnterpriseKGOntologyService()
    tbox = svc.get_tbox("t")
    pages = [
        ChunkExtractionResult(chunk_id=f"c{n}", kb_id=f"kb{n % 3}", acl_groups=[("staff", "hr")[n % 2]], entities=[ExtractedEntityMention(surface_name="Payroll Hub", proposed_class="Application")])
        for n in range(4000)
    ]
    started = time.perf_counter()
    nodes, _, _, _ = svc.entity_resolver.resolve_extractions(pages, tbox)
    node = next(iter(nodes.values()))
    assert len(node.sources) == 6 and len(node.source_chunk_ids) == 4000
    assert len(entity_for(node, ["staff"]).source_chunk_ids) == 2000
    assert time.perf_counter() - started < 20
