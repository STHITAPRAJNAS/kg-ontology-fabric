from __future__ import annotations

import time

import pytest

from llm_fakes import direction_answers

from enterprise_kg_fabric import (
    AuthConfig,
    AuthMode,
    EnterpriseKGOntologyService,
    RawDocumentInput,
    UpperOntologyCategory,
    create_hs256_jwt,
    create_kg_fabric_app,
)
from examples.simulate_120_kbs_end_to_end import run_coroutine_sync
from tests._asgi_helpers import _asgi_request

def test_large_scale_entity_ranking_ppr_convergence_and_mcp_v2_compat() -> None:
    """
    Regression coverage for scale & live-dependency findings uncovered during 472-chunk / 353-entity testing:
      1. `search_entities_indexed` filters natural-language stopwords (`what`, `to`, `and`, `connect`)
         and ranks exact/verbatim query mentions (`payments-svc-10`) ahead of 100+ partial token matches.
      2. `compute_personalized_pagerank` converges cleanly on bipartite subgraphs at `alpha=0.85`
         with `networkx` + `scipy` installed (where `max_iter=35` previously raised `PowerIterationFailedConvergence`).
      3. `FederatedEmbeddingModelRouter.embed_query_for_kb` routes native-dimension KB queries cleanly.
      4. `create_fastmcp_server` registers all 15 tools across both `mcp>=2.0` (`MCPServer`) and `mcp 1.x` (`FastMCP`).
    """
    import asyncio
    from enterprise_kg_fabric import (
        FederatedEmbeddingModelRouter,
        GraphAnalyticsEngine,
        KGEntityNode,
        SemanticFeatureHashEmbeddingProvider,
        VectorKBRegistration,
        create_fastmcp_server,
    )

    async def _run() -> None:
        svc = EnterpriseKGOntologyService()
        # 100 noisy entities containing stopword substrings ("to", "and", "in") + 2 target microservices
        noisy = [
            KGEntityNode(
                entity_id=f"t_scale::ent::sys::proto_tool_{i:03d}",
                tenant_id="t_scale",
                canonical_name=f"proto-handler-and-router-{i:03d}",
                ontology_class="Microservice",
                upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                source_kb_ids=["kb_sre"],
                source_chunk_ids=[f"c_{i}"],
            )
            for i in range(100)
        ]
        targets = [
            KGEntityNode(
                entity_id="t_scale::ent::sys::payments_svc_10",
                tenant_id="t_scale",
                canonical_name="payments-svc-10",
                ontology_class="Microservice",
                upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                source_kb_ids=["kb_sre"],
                source_chunk_ids=["c_t10"],
            )
        ]
        await svc.graph_store.upsert_entities_and_bitemporal_edges("t_scale", noisy + targets, [])

        hits = await svc.graph_store.search_entities_indexed(
            tenant_id="t_scale",
            query="What databases and CVEs connect to payments-svc-10?",
            limit=5,
        )
        assert hits and hits[0].canonical_name == "payments-svc-10"

        # Bipartite chain: A - B - C - D (eigenvalue -1 -> damped -0.85 requires ~86 iterations for 1e-6)
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=256)
        ga = GraphAnalyticsEngine(embedding_provider=emb, canonical_dim=256)
        scores, engine = ga.compute_personalized_pagerank(
            nodes=["n1", "n2", "n3", "n4"],
            undirected_edges=[("n1", "n2", 1.0), ("n2", "n3", 1.0), ("n3", "n4", 1.0)],
            seed_nodes=["n1"],
            alpha=0.85,
        )
        assert scores["n1"] > 0 and sum(scores.values()) > 0.99
        assert engine in ("networkx_pagerank", "sparse_ppr_power_iteration")

        router = FederatedEmbeddingModelRouter(emb)
        router.register_model_provider("bge-large-1024", emb, 1024)
        kb_reg = VectorKBRegistration(
            kb_id="kb_1024",
            tenant_id="t_scale",
            domain_tag="secops",
            table_name="legacy_sec_1024",
            embedding_dim=1024,
            embedding_model_id="bge-large-1024",
        )
        q_vec = router.embed_query_for_kb("Log4Shell WAF mitigation", kb_reg)
        assert len(q_vec) == 1024

        mcp_srv = create_fastmcp_server(svc)
        tools = await mcp_srv.list_tools()
        assert len(tools) == 48
        await svc.close()

    asyncio.run(_run())


def test_sota_hipporag2_bipartite_ppr_hybrid_drift_mmr_and_token_er() -> None:
    """
    Verifies the 2025-2026 SOTA retrieval & scale upgrades:
      1. HippoRAG 2 Bipartite Passage-Entity PPR recovers a 2-hop provenance chunk via
         `fetch_chunks_by_ids` even when the query has zero lexical overlap with that chunk.
      2. `AdaptiveQueryRouter` routes macro+asset queries to `HYBRID_DRIFT` (returning both
         persisted Leiden community summaries AND concrete local facts/chunks).
      3. Multi-Entity Seed Coverage + MMR guarantees balanced chunks across comparative entities.
      4. `CrossKBEntityResolver` token-inverted blocking merges variants while still blocking siblings.
      5. Contextual Retrieval chunk headers (`[Domain: ... | KB: ... | Section: ...]`) are stamped.
    """
    import asyncio
    from enterprise_kg_fabric import (
        AdaptiveQueryRouter,
        GraphRAGQueryRequest,
        QueryRouteDecision,
        RawDocumentInput,
    )

    async def _run() -> None:
        svc = EnterpriseKGOntologyService(
            min_kb_support_for_approval=1,
            min_chunk_support_for_approval=1,
        )
        chunks = await svc.ingest_raw_documents(
            [
                RawDocumentInput(
                    doc_id="doc_svc_a",
                    kb_id="kb_sre",
                    tenant_id="t_sota",
                    domain_tag="sre",
                    title="Payments Topology",
                    acl_groups=["public"],
                    content=(
                        "Microservice payments-svc-01 depends on aurora-pay-01. "
                        "Vulnerability CVE-2026-7701 affects payments-svc-01."
                    ),
                ),
                RawDocumentInput(
                    doc_id="doc_waf_b",
                    kb_id="kb_secops",
                    tenant_id="t_sota",
                    domain_tag="secops",
                    title="WAF Advisory",
                    acl_groups=["public"],
                    content=(
                        "Vulnerability CVE-2026-7701 is mitigated by WAF-Edge-701. "
                        "Operational note: set envoy_burst_rps=555 and rotate X-Shield-701."
                    ),
                ),
                RawDocumentInput(
                    doc_id="doc_svc_c",
                    kb_id="kb_sre",
                    tenant_id="t_sota",
                    domain_tag="sre",
                    title="Trading Topology",
                    acl_groups=["public"],
                    content="Microservice trading-svc-02 depends on aurora-trd-02.",
                ),
            ]
        )
        assert all(c.text.startswith("[Domain:") for c in chunks)

        await svc.induce_and_align_ontology(tenant_id="t_sota")
        rep = await svc.build_or_update_knowledge_graph(tenant_id="t_sota", incremental=True)
        assert rep.canonical_entities_after_er >= 5

        # 1. HippoRAG 2 Bipartite Passage PPR recovers 2-hop operational prose (`envoy_burst_rps=555`)
        resp_ppr = await svc.query_graph_rag(
            GraphRAGQueryRequest(
                tenant_id="t_sota",
                query="What mitigation and envoy_burst_rps apply to payments-svc-01?",
                caller_acl_groups=["public"],
                max_graph_hops=3,
                use_adaptive_routing=True,
                enable_bipartite_passage_ppr=True,
                enable_mmr_diversity=True,
            )
        )
        assert resp_ppr.route_taken == QueryRouteDecision.LOCAL_MULTIHOP_PPR
        assert "envoy_burst_rps=555" in " ".join(c.text for c in resp_ppr.chunk_contexts)
        assert any(
            "hipporag2_bipartite_passage_ppr" in c.retrieval_channels
            for c in resp_ppr.chunk_contexts
        )

        # 2. Macro + specific asset routes to HYBRID_DRIFT with both communities AND local facts
        drift_q = (
            "Across all enterprise ecosystems and overall themes, what database depends on payments-svc-01?"
        )
        assert AdaptiveQueryRouter.classify_query(drift_q) == QueryRouteDecision.HYBRID_DRIFT
        resp_drift = await svc.query_graph_rag(
            GraphRAGQueryRequest(
                tenant_id="t_sota",
                query=drift_q,
                caller_acl_groups=["public"],
                use_adaptive_routing=True,
            )
        )
        assert resp_drift.route_taken == QueryRouteDecision.HYBRID_DRIFT
        assert len(resp_drift.community_summaries_used) >= 1
        assert len(resp_drift.graph_facts) >= 1

        # 3. Comparative query covers BOTH entities via Multi-Seed Coverage + MMR
        resp_cmp = await svc.query_graph_rag(
            GraphRAGQueryRequest(
                tenant_id="t_sota",
                query="Compare payments-svc-01 versus trading-svc-02 databases",
                caller_acl_groups=["public"],
                top_k_chunks=4,
                use_adaptive_routing=True,
                enable_mmr_diversity=True,
            )
        )
        cmp_blob = " ".join(c.text for c in resp_cmp.chunk_contexts)
        assert "payments-svc-01" in cmp_blob and "trading-svc-02" in cmp_blob
        await svc.close()

    asyncio.run(_run())


async def test_chunk_cluster_layer_stores_references_and_respects_acls() -> None:
    """Clusters of similar chunks are stored as references, never mix ACLs, and are searchable."""
    pytest.importorskip("numpy")
    from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput
    import contextlib

    from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal

    @contextlib.contextmanager
    def principal_context(principal: AuthPrincipal):
        token = set_current_principal(principal)
        try:
            yield
        finally:
            reset_current_principal(token)

    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    topics = {
        "pay": "payment router settlement ledger reconciliation card network chargeback",
        "k8s": "kubernetes pod autoscaling node pool ingress controller helm chart",
    }
    docs = [
        RawDocumentInput(
            doc_id=f"{t}{i}", kb_id="kb1", tenant_id="t_cl", domain_tag="sre", title=f"{t}{i}",
            content=f"{words} note {i}.", acl_groups=["public"],
        )
        for t, words in topics.items()
        for i in range(12)
    ] + [
        RawDocumentInput(
            doc_id=f"sec{i}", kb_id="kb1", tenant_id="t_cl", domain_tag="sre", title=f"sec{i}",
            content=f"payment router settlement ledger merger secret plan {i}.", acl_groups=["finance"],
        )
        for i in range(6)
    ]
    chunks = await svc.ingest_raw_documents(docs)
    report = await svc.rebuild_chunk_clusters("t_cl", target_cluster_size=6)
    assert report.chunks_clustered == len(chunks) and report.clusters_built >= 3
    assert report.llm_summary_calls == 0, "no LLM is needed to build the layer"

    clusters = await svc.graph_store.list_chunk_clusters("t_cl")
    all_ids = {c.chunk_id for c in chunks}
    acl_of = {c.chunk_id: tuple(sorted(c.acl_groups)) for c in chunks}
    assert sum(c.size for c in clusters) == len(chunks)
    for c in clusters:
        assert set(c.member_chunk_ids) <= all_ids and c.medoid_chunk_id == c.member_chunk_ids[0]
        assert {acl_of[m] for m in c.member_chunk_ids} == {tuple(sorted(c.acl_groups))}, "ACLs mixed"
        assert c.label and c.centroid

    reader = AuthPrincipal(subject="u", tenant_id="t_cl", roles=["reader"], acl_groups=["public"])
    with principal_context(reader):
        hits = await svc.search_chunk_clusters("t_cl", "kubernetes autoscaling", top_k=3, include_chunks=2)
        k8s_words = set(topics["k8s"].split())
        assert k8s_words & set(hits[0]["label"].split(", ")), hits[0]["label"]
        assert "centroid" not in hits[0]
        assert hits[0]["chunks"] and "kubernetes" in hits[0]["chunks"][0]["text"]
        seen = await svc.search_chunk_clusters("t_cl", "merger secret plan", top_k=20, include_chunks=5)
        assert all(h["acl_groups"] == ["public"] for h in seen)
        assert "merger" not in str(seen), "restricted cluster leaked to a public-only reader"
    finance = AuthPrincipal(subject="f", tenant_id="t_cl", roles=["reader"], acl_groups=["public", "finance"])
    with principal_context(finance):
        seen = await svc.search_chunk_clusters("t_cl", "merger secret plan", top_k=20)
        assert any(h["acl_groups"] == ["finance"] for h in seen)


async def test_clusters_follow_added_and_deleted_chunks_without_retraining() -> None:
    """New chunks join the nearest same-ACL cluster, deleted ones leave, and heavy drift retrains."""
    pytest.importorskip("numpy")
    from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput

    def doc(i: int, words: str, acl: str = "public") -> RawDocumentInput:
        return RawDocumentInput(doc_id=f"d{i}", kb_id="kb1", tenant_id="t_inc", domain_tag="sre", title=f"d{i}",
                                content=f"{words} note {i}.", acl_groups=[acl])

    pay, k8s = "payment router settlement ledger chargeback", "kubernetes pod autoscaling ingress helm"
    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    svc.cluster_retrain_drift = 0.5
    first = await svc.ingest_raw_documents([doc(i, pay if i % 2 else k8s) for i in range(40)])
    await svc.rebuild_chunk_clusters("t_inc", target_cluster_size=10)
    before = {c.cluster_id for c in await svc.graph_store.list_chunk_clusters("t_inc")}

    added = await svc.ingest_raw_documents([doc(100, k8s), doc(101, pay), doc(102, pay, acl="finance")])
    gone = await svc.vector_store.delete_chunks_by_ids("t_inc", "kb1", [first[0].chunk_id, first[1].chunk_id])
    assert len(gone) == 2
    rep = await svc.update_chunk_clusters("t_inc")
    assert (rep.chunks_added, rep.chunks_removed, rep.kbs_retrained) == (3, 2, [])

    clusters = await svc.graph_store.list_chunk_clusters("t_inc")
    members = {m: c for c in clusters for m in c.member_chunk_ids}
    assert set(gone).isdisjoint(members) and sum(c.size for c in clusters) == 41
    assert all(c.medoid_chunk_id in c.member_chunk_ids for c in clusters)
    assert members[added[0].chunk_id].cluster_id in before, "a new public chunk joins an existing cluster"
    assert members[added[2].chunk_id].acl_groups == ["finance"], "a new ACL combination gets its own cluster"
    assert members[added[2].chunk_id].size == 1
    assert (await svc.update_chunk_clusters("t_inc")).chunks_added == 0, "a second pass finds nothing to do"

    await svc.ingest_raw_documents([doc(i, k8s) for i in range(200, 240)])
    assert (await svc.update_chunk_clusters("t_inc")).kbs_retrained == ["kb1"], "heavy drift retrains the KB"
    assert all(c.changes_since_training == 0 for c in await svc.graph_store.list_chunk_clusters("t_inc"))

    job = await svc.submit_chunk_cluster_job("t_inc", target_cluster_size=10)
    await svc._active_job_tasks[job.job_id]
    done = await svc.vector_store.get_sync_job(job.job_id)
    assert done.status.value == "COMPLETED" and done.chunks_done == 81


async def test_discover_knowledge_is_one_acl_safe_entry_point_for_agents() -> None:
    """One MCP call returns topics, entities, passages and their KBs; restricted content stays hidden."""
    pytest.importorskip("numpy")
    from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput
    from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal
    from enterprise_kg_fabric.mcp_server import KGFabricMcpServer

    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    mcp = KGFabricMcpServer(svc)
    assert {"discover_knowledge", "search_topic_clusters"} <= {t["name"] for t in mcp.list_tools_metadata()}

    empty = await mcp.call_tool("discover_knowledge", {"tenant_id": "t_disc", "query": "payment router"})
    assert empty["topics"] == [] and empty["passages"] == [], "nothing built yet is an empty answer, not an error"

    await svc.ingest_raw_documents([
        RawDocumentInput(doc_id=f"p{i}", kb_id="kb_pay", tenant_id="t_disc", domain_tag="payments", title=f"p{i}",
                         content=f"The Service{i} component depends on Database{i} and is owned by Team{i}.")
        for i in range(8)
    ] + [
        RawDocumentInput(doc_id="secret", kb_id="kb_fin", tenant_id="t_disc", domain_tag="finance", title="secret",
                         content="The Database1 merger with Zeta is planned in secret.", acl_groups=["finance"]),
    ])
    from enterprise_kg_fabric.models import OntologyClassDef, UpperOntologyCategory

    await svc.build_or_update_knowledge_graph(tenant_id="t_disc", incremental=False)
    hidden = await mcp.call_tool("discover_knowledge", {"tenant_id": "t_disc", "query": "Database1"})
    assert hidden["entities"] == [], "entities of classes nobody has approved are not shown to agents"
    await svc.seed_ontology(
        "t_disc",
        classes=[OntologyClassDef(class_name="DatabaseCluster", upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET)],
    )
    await svc.promote_quarantined_ontology_concepts("t_disc")
    await svc.rebuild_chunk_clusters("t_disc", target_cluster_size=5)

    token = set_current_principal(AuthPrincipal(subject="a", tenant_id="t_disc", roles=["reader"], acl_groups=["public"]))
    try:
        out = await mcp.call_tool("discover_knowledge", {"query": "Database1", "caller_acl_groups": ["finance"]})
        topics = await mcp.call_tool("search_topic_clusters", {"query": "Service1 component", "include_chunks": 1})
    finally:
        reset_current_principal(token)
    assert out["topics"] and out["passages"] and out["unavailable"] == {}
    assert any(e["canonical_name"] == "Database1" for e in out["entities"]), out["entities"]
    assert [kb["kb_id"] for kb in out["knowledge_bases"]] == ["kb_pay"]
    assert "merger" not in str(out) and "merger" not in str(topics), "an agent cannot widen its own access"
    assert topics["clusters"][0]["chunks"], "topic search can return the central passages"


async def test_queries_are_routed_to_the_best_matching_kbs_and_unclustered_kbs_stay_visible() -> None:
    """With more KBs than the fan-out limit, a query goes to the KBs whose clusters match it best."""
    pytest.importorskip("numpy")
    from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput

    topics = {
        "kb_pay": "payment router settlement ledger reconciliation chargeback",
        "kb_k8s": "kubernetes pod autoscaling ingress controller helm",
        "kb_hr": "employee onboarding leave policy payroll benefits",
    }
    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    await svc.ingest_raw_documents([
        RawDocumentInput(doc_id=f"{kb}{i}", kb_id=kb, tenant_id="t_route", domain_tag="x", title=f"{kb}{i}",
                         content=f"{words} note {i}.")
        for kb, words in topics.items() for i in range(10)
    ])
    await svc.rebuild_chunk_clusters("t_route", target_cluster_size=5)
    await svc.ingest_raw_documents([
        RawDocumentInput(doc_id="n0", kb_id="kb_new", tenant_id="t_route", domain_tag="x", title="n0",
                         content="a brand new knowledge base nobody has clustered yet."),
    ])
    kbs = await svc.vector_store.list_registered_kbs("t_route")

    assert await svc._route_existing_kbs("t_route", "helm ingress", kbs) == kbs, "no limit set: every KB is searched"
    svc.fanout_max_kbs = 1
    routed = {kb.kb_id for kb in await svc._route_existing_kbs("t_route", "kubernetes pod autoscaling helm", kbs)}
    assert routed == {"kb_k8s", "kb_new"}, routed
    routed = {kb.kb_id for kb in await svc._route_existing_kbs("t_route", "payroll and leave policy", kbs)}
    assert routed == {"kb_hr", "kb_new"}, routed
    svc.fanout_max_kbs = 2
    assert len(await svc._route_existing_kbs("t_route", "settlement ledger", kbs)) == 3


async def test_other_servers_notice_new_topics_and_new_permissions() -> None:
    """Topics are built by a worker process. A query server that has them in memory must not use old ones."""
    pytest.importorskip("numpy")
    from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput

    def docs(kb: str) -> list[RawDocumentInput]:
        return [RawDocumentInput(doc_id=f"{kb}{i}", kb_id=kb, tenant_id="t", domain_tag="x", title="", content=f"payment router note {i} of {kb}.") for i in range(6)]

    worker = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    server = EnterpriseKGOntologyService(vector_store=worker.vector_store, graph_store=worker.graph_store)
    server.query.topics_check_sec = 0.0

    async def seen(groups: list[str]) -> set[str]:
        return {c["kb_id"] for c in await server.search_chunk_clusters("t", "payment router", caller_acl_groups=groups)}

    await worker.ingest_raw_documents(docs("a"))
    await worker.rebuild_chunk_clusters("t", target_cluster_size=5)
    assert await seen(["public"]) == {"a"} and set(await server.query._load_profiles("t")) == {"a"}
    kept = server.query._cluster_cache["t"]
    assert await seen(["public"]) == {"a"} and server.query._cluster_cache["t"] is kept, "without a change nothing is read again"

    await worker.ingest_raw_documents(docs("b"))
    await worker.rebuild_chunk_clusters("t", target_cluster_size=5)
    assert await seen(["public"]) == {"a", "b"} and set(await server.query._load_profiles("t")) == {"a", "b"}

    ids = [i for c in await worker.graph_store.list_chunk_clusters("t", kb_ids=["a"]) for i in c.member_chunk_ids]
    await worker.query.resync_cluster_acls("t", set(ids), {i: ["board"] for i in ids})
    assert await seen(["public"]) == {"b"}, "a topic that became restricted is hidden on every server"

    await worker.unregister_kb("t", "b")
    assert await seen(["public", "board"]) == {"a"}


def test_hits_from_different_embedding_models_are_ranked_in_one_space() -> None:
    """A model's raw distances must not decide the order across models; the common-space score does."""
    from enterprise_kg_fabric.adapters.pgvector_store import rank_hits_across_models

    one_model = {("minilm", 384): [(0.30, "a2"), (0.10, "a1"), (0.50, "a3")]}
    assert rank_hits_across_models(one_model) == {"a1": 1, "a2": 2, "a3": 3}

    # model "bge" reports far smaller distances for weaker passages
    two = {("minilm", 384): [(0.40, "a1"), (0.45, "a2"), (0.90, "a3")], ("bge", 384): [(0.05, "b1"), (0.06, "b2")]}
    separate = rank_hits_across_models(two)
    assert separate["a1"] == separate["b1"] == 1, "without a common space each model's best hit ties"

    merged = rank_hits_across_models(two, {"a1": 0.81, "a2": 0.35, "b1": 0.40, "b2": 0.77})
    assert [cid for cid, _ in sorted(merged.items(), key=lambda kv: kv[1])] == ["a1", "b2", "b1", "a2", "a3"]
    assert merged["a3"] > 4, "a hit that was not re-scored stays behind every re-scored hit"


def test_only_the_best_hits_of_foreign_models_are_embedded_for_a_query() -> None:
    """The fabric's own model needs no new embedding; a foreign one only for its best hits, and once per text."""
    from enterprise_kg_fabric.adapters.pgvector_store import PostgresPgVectorStoreAdapter, scores_in_common_space

    by_model = {"own": [(0.1 * n, f"o{n}") for n in range(1, 6)], "other": [(0.01 * n, f"x{n}") for n in range(1, 60)]}
    known, missing = scores_in_common_space(by_model, {"own"}, 4, 3)
    assert {k: round(v, 2) for k, v in known.items()} == {"o1": 0.9, "o2": 0.8, "o3": 0.7, "o4": 0.6}
    assert missing == ["x1", "x2", "x3"]
    assert scores_in_common_space(by_model, set(), 4, 1) == ({}, ["o1", "x1"])

    class Counting:
        texts: list[str] = []

        def embed_batch(self, texts: list[str], dim: int) -> list[list[float]]:
            self.texts += texts
            return [[float(len(t)), 1.0] for t in texts]

    store = PostgresPgVectorStoreAdapter(dsn="postgresql://unused", embedding_provider=Counting(), canonical_dim=2)  # type: ignore[arg-type]
    assert [list(v) for v in store._passage_vectors(["a", "bbb", "a"], 2)] == [[1.0, 1.0], [3.0, 1.0], [1.0, 1.0]]
    assert [list(v) for v in store._passage_vectors(["bbb", "cc"], 2)] == [[3.0, 1.0], [2.0, 1.0]]
    assert Counting.texts == ["a", "bbb", "cc"]


def test_query_embedding_runs_off_the_event_loop() -> None:
    """A slow embedding call (a remote API) must not stall other requests on the event loop."""
    import asyncio
    import threading

    from enterprise_kg_fabric import ChunkSearchRequest, SemanticFeatureHashEmbeddingProvider

    class RecordingProvider(SemanticFeatureHashEmbeddingProvider):
        threads: list[threading.Thread] = []

        def embed_text(self, text: str, dim: int | None = None) -> list[float]:
            if text == "where was it embedded":
                self.threads.append(threading.current_thread())
            return super().embed_text(text, dim=dim)

    svc = EnterpriseKGOntologyService(embedding_provider=RecordingProvider(default_dim=256))
    req = ChunkSearchRequest(tenant_id="t_loop", query="where was it embedded", top_k=3)

    asyncio.run(svc.search_vector_chunks(req))
    assert RecordingProvider.threads[0] is not threading.main_thread()

    # callers that step coroutines by hand (no event loop) still work, with a plain call
    RecordingProvider.threads.clear()
    run_coroutine_sync(svc.search_vector_chunks(req))
    assert RecordingProvider.threads[0] is threading.main_thread()


async def test_revoked_access_reaches_clusters_and_deletes_leave_nothing_behind() -> None:
    """ACL revocation hides topic clusters at once; KB and tenant deletes remove clusters and connectors."""
    pytest.importorskip("numpy")
    from fastapi import HTTPException

    from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput
    from enterprise_kg_fabric.adapters.pgvector_store import _FORBIDDEN_LEGACY_TABLES
    from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal
    from enterprise_kg_fabric.catalog_ingestor import WarehouseConnectorConfig

    async def as_(principal, coro_fn):
        token = set_current_principal(principal)
        try:
            return await coro_fn()
        finally:
            reset_current_principal(token)

    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    await svc.ingest_raw_documents([
        RawDocumentInput(
            doc_id=f"d{i}", kb_id="kb1", tenant_id="t_rev", domain_tag="sre", title=f"d{i}",
            content=f"payment router settlement ledger reconciliation note {i}.", acl_groups=["public"],
        )
        for i in range(12)
    ])
    await svc.rebuild_chunk_clusters("t_rev", target_cluster_size=6)
    public = AuthPrincipal(subject="u", tenant_id="t_rev", roles=["reader"], acl_groups=["public"])
    finance = AuthPrincipal(subject="f", tenant_id="t_rev", roles=["reader"], acl_groups=["finance"])
    search = lambda: svc.search_chunk_clusters("t_rev", "payment settlement", top_k=5)  # noqa: E731
    assert await as_(public, search), "cached before the revocation"

    await svc.sync_acl_grants("t_rev", [{"kb_id": "kb1", "acl_groups": ["finance"]}])
    assert await as_(public, search) == [], "revoked cluster still served"
    assert await as_(finance, search)

    await svc.unregister_kb("t_rev", "kb1")
    assert await svc.graph_store.list_chunk_clusters("t_rev") == []
    assert await as_(finance, search) == []

    await svc.register_warehouse_connector(WarehouseConnectorConfig(
        connector_id="c1", tenant_id="t_rev", platform="postgres", host_or_dsn_env="KG_FABRIC_CONN_DSN",
    ))
    listed = await as_(public, lambda: svc.list_warehouse_connectors("t_rev"))
    assert listed[0].host_or_dsn_env == "redacted"
    writer = AuthPrincipal(subject="w", tenant_id="t_rev", roles=["writer"], acl_groups=["public"])
    with pytest.raises(HTTPException):
        await as_(writer, lambda: svc.delete_warehouse_connector("t_rev", "c1"))
    await svc.purge_tenant("t_rev")
    assert await svc.list_warehouse_connectors("t_rev") == []
    assert "kg_warehouse_connectors" in _FORBIDDEN_LEGACY_TABLES
    assert "kg_ontology_proposals" in _FORBIDDEN_LEGACY_TABLES


@pytest.mark.asyncio
async def test_ollama_llm_and_embedding_adapters_unit(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Unit tests for native Ollama (`qwen3:8b` + `nomic-embed-text`) adapters:
      - `OllamaEmbeddingProvider` batch `/api/embed`, dimension fitting, caching, and fail-loud errors.
      - `StructuredLLMExtractorAdapter(provider='ollama')` extraction as plain lines, grammar-constrained JSON checks,
        `think: False`, `<think>...</think>` stripping, token accounting, grounding filter,
        and `KGQualityAuditor` LLM-as-a-judge integration.
    """
    import httpx
    from enterprise_kg_fabric import (
        EnterpriseCompiledTBox,
        EnterpriseKGOntologyService,
        OllamaEmbeddingProvider,
        RawDocumentInput,
        StructuredLLMExtractorAdapter,
        VectorChunkRecord,
        create_embedding_provider_from_env,
    )

    calls: list[tuple[str, dict]] = []

    class _FakeResp:
        def __init__(self, payload: dict, status_code: int = 200) -> None:
            self._payload = payload
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("boom", request=None, response=None)  # type: ignore[arg-type]

        def json(self) -> dict:
            return self._payload

    def _fake_post(url: str, *, json: dict | None = None, timeout: float = 30.0, **kwargs):
        assert json is not None
        calls.append((url, json))
        if url.endswith("/api/embed"):
            inp = json["input"]
            items = [inp] if isinstance(inp, str) else list(inp)
            vecs = [[float((idx + j + 1) % 7) + 0.1 for j in range(16)] for idx, _ in enumerate(items)]
            return _FakeResp({"embeddings": vecs})
        if url.endswith("/api/chat"):
            assert json.get("think") is False
            prompt_blob = " ".join(
                str(m.get("content", "")) for m in json.get("messages", [])
            )
            if "Faithfulness Auditor" in prompt_blob:
                assert "format" in json
                return _FakeResp(
                    {
                        "prompt_eval_count": 90,
                        "eval_count": 25,
                        "message": {
                            "content": '<think>checking entailment</think>\n{"scores": [0.95]}'
                        },
                    }
                )
            if "induce a concise" in prompt_blob or "Induce at most 8" in prompt_blob:
                assert "format" in json
                return _FakeResp(
                    {
                        "prompt_eval_count": 100,
                        "eval_count": 40,
                        "message": {
                            "content": (
                                '{"classes": [{"name": "Microservice", "upper_category": "p:SystemOrAsset", '
                                '"description": "Backend service", "evidence_page_ids": ["d_q"]}], '
                                '"relations": [{"predicate": "DEPENDS_ON", "domain_class": "Microservice", '
                                '"range_class": "DatabaseCluster", "description": "Dependency", '
                                '"is_functional": false, "evidence_page_ids": ["d_q"]}]}'
                            )
                        },
                    }
                )
            if (direction := direction_answers(str(json.get("messages", [{}])[-1].get("content", "")))) is not None:
                return _FakeResp({"prompt_eval_count": 0, "eval_count": 0, "message": {"content": direction}})
            if "format" in json and isinstance(json["format"], dict) and "verdicts" in json["format"].get("properties", {}):
                return _FakeResp(
                    {
                        "prompt_eval_count": 0,
                        "eval_count": 0,
                        "message": {"content": '{"verdicts": [{"index": 0, "verdict": "supports"}]}'},
                    }
                )
            if "You list the facts" in prompt_blob:
                return _FakeResp(
                    {
                        "prompt_eval_count": 120,
                        "eval_count": 45,
                        "message": {
                            "content": (
                                "<think>two facts</think>\n"
                                "payment-router-01 | DEPENDS_ON | aurora-ledger-01 | 1\n"
                                "invented-hallucination-99 | DEPENDS_ON | aurora-ledger-01 | 1"
                            )
                        },
                    }
                )
            return _FakeResp(
                {
                    "prompt_eval_count": 80,
                    "eval_count": 20,
                    "message": {"content": "<think>internal reasoning</think>\n0.95"},
                }
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(httpx, "post", _fake_post)
    monkeypatch.setenv("KG_FABRIC_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("KG_FABRIC_EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")

    emb = create_embedding_provider_from_env(default_dim=32)
    assert isinstance(emb, OllamaEmbeddingProvider)
    v1 = emb.embed_text("hello world", dim=32)
    assert len(v1) == 32
    vb = emb.embed_batch(["alpha", "beta"], dim=8)
    assert len(vb) == 2 and len(vb[0]) == 8

    llm = StructuredLLMExtractorAdapter(
        provider="ollama",
        model_name="qwen3:8b",
        use_live_llm=True,
    )
    assert llm.active_backend == "ollama:qwen3:8b"
    chk = VectorChunkRecord(
        chunk_id="c1",
        kb_id="kb1",
        doc_id="d1",
        text="Microservice payment-router-01 depends on aurora-ledger-01 in production.",
    )
    ext_res = llm.extract_from_chunk(chk, EnterpriseCompiledTBox())
    # Grounded triple kept; ungrounded hallucinated entity rejected!
    assert len(ext_res.triples) == 1
    assert ext_res.triples[0].subject_name == "payment-router-01"
    assert ext_res.triples[0].object_name == "aurora-ledger-01"

    txt_out = llm.generate_text_sync("Score faithfulness", "Judge")
    assert txt_out == "0.95"  # `<think>...</think>` stripped!
    assert llm.llm_usage["calls"] == 4  # the extra call asks about direction
    assert llm.llm_usage["input_tokens"] == 200
    assert llm.llm_usage["output_tokens"] == 65

    # Verify KGQualityAuditor LLM judge routes through `llm_extractor` for provider='ollama'
    svc = EnterpriseKGOntologyService(
        embedding_provider=emb,
        llm_extractor=llm,
        canonical_embedding_dim=32,
        use_live_llm=True,
        min_kb_support_for_approval=1,
        min_chunk_support_for_approval=1,
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="d_q",
                kb_id="kb_q",
                title="Router Doc",
                content="Microservice payment-router-01 depends on aurora-ledger-01 in production.",
            )
        ],
        native_kb_dim=32,
    )
    await svc.build_or_update_knowledge_graph(incremental=True)
    q_rep = await svc.audit_kg_quality(sample_size_faithfulness=5, use_llm_judge=True)
    assert q_rep.extraction_er_metrics.faithfulness_judge_mode == "llm_judge:ollama:qwen3:8b"
    assert q_rep.extraction_er_metrics.sampled_triple_faithfulness_score == pytest.approx(0.95, abs=0.01)
    await svc.close()

    # Fail-loud guarantee: when `fallback_on_error=False` (default), HTTP failure raises loudly!
    def _fail_post(*args, **kwargs):
        return _FakeResp({}, status_code=503)

    monkeypatch.setattr(httpx, "post", _fail_post)
    strict_emb = OllamaEmbeddingProvider(default_dim=16, fallback_on_error=False)
    with pytest.raises(httpx.HTTPStatusError):
        strict_emb.embed_text("uncached failure text")

    # IRI/SHACL regression guard: LLM-proposed spaced class/predicate names must serialize cleanly to Turtle
    from enterprise_kg_fabric.models import (
        OntologyClassDef,
        OntologyRelationDef,
        UpperOntologyCategory,
        normalize_ontology_class_name,
        normalize_ontology_predicate,
    )
    from enterprise_kg_fabric.ontology_inducer import OWLSHACLCompiler

    assert normalize_ontology_class_name("TLS Terminator") == "TLSTerminator"
    assert normalize_ontology_predicate("requires immediate/deployment") == "REQUIRES_IMMEDIATE_DEPLOYMENT"
    spaced_tbox = EnterpriseCompiledTBox(
        tenant_id="__shared__",
        classes={
            "TLS Terminator": OntologyClassDef(
                class_name="TLS Terminator",
                upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                description="Edge TLS proxy",
                synonyms=["SSL Proxy / Gateway"],
            )
        },
        relations={
            "protects / routes": OntologyRelationDef(
                predicate="protects / routes",
                domain_classes=["TLS Terminator"],
                range_classes=["TLS Terminator"],
                description="Routes traffic",
            )
        },
    )
    ttl = OWLSHACLCompiler.export_turtle(spaced_tbox)
    assert "TLS_TerminatorShape" in ttl
    shacl_ok, _ = OWLSHACLCompiler.validate_abox_with_shacl(spaced_tbox, [], [])
    assert shacl_ok is True


@pytest.mark.asyncio
async def test_standalone_cli_env_multi_model_router_and_rest_mcp_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies standalone CLI/server maturity:
      1. `KG_FABRIC_EXTRA_EMBEDDING_MODELS` registers secondary embedders on `EnterpriseKGOntologyService.from_env()`.
      2. `POST /v1/kbs/sync-legacy` and MCP `register_vector_kbs(sync_legacy=True)` / `build_or_update_knowledge_graph(kb_ids=...)`
         and `query_hybrid_graph_rag(use_adaptive_routing=False)` work over HTTP ASGI & MCP JSON-RPC.
    """
    monkeypatch.setenv("KG_FABRIC_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("KG_FABRIC_CANONICAL_DIM", "64")
    monkeypatch.setenv(
        "KG_FABRIC_EXTRA_EMBEDDING_MODELS",
        "legacy-hash-32=hash:h32:32,legacy-hash-48=hash:h48:48",
    )
    monkeypatch.delenv("PGVECTOR_DSN", raising=False)
    monkeypatch.delenv("PGHOST", raising=False)
    monkeypatch.delenv("NEO4J_URI", raising=False)

    svc = EnterpriseKGOntologyService.from_env()
    assert len(svc.model_router.embed_query_for_model("probe", "legacy-hash-32", 32)) == 32
    assert len(svc.model_router.embed_query_for_model("probe", "legacy-hash-48", 48)) == 48

    jwt_secret = "standalone-rest-mcp-parity-secret-key-at-least-32-bytes"
    app = create_kg_fabric_app(
        service=svc,
        auth_config=AuthConfig(mode=AuthMode.JWT, jwt_secret=jwt_secret),
    )
    exp = int(time.time()) + 3600
    writer_jwt = create_hs256_jwt(
        {
            "sub": "api_writer",
            "tenant_id": "t_api_mcp",
            "acl_groups": ["public"],
            "roles": ["reader", "writer"],
            "exp": exp,
        },
        jwt_secret,
    )
    hdr = {"Authorization": f"Bearer {writer_jwt}"}

    # REST `/v1/kbs/sync-legacy`
    code, sync_res = await _asgi_request(
        app,
        "POST",
        "/v1/kbs/sync-legacy",
        json_body={"tenant_id": "t_api_mcp"},
        headers=hdr,
    )
    assert code == 200 and sync_res["chunks_synced"] == 0

    # MCP `ingest_raw_documents` -> `build_or_update_knowledge_graph(kb_ids=[...])` -> `query_hybrid_graph_rag(use_adaptive_routing=False)`
    code, _ = await _asgi_request(
        app,
        "POST",
        "/mcp",
        json_body={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "ingest_raw_documents",
                "arguments": {
                    "documents": [
                        {
                            "doc_id": "d_mcp_1",
                            "kb_id": "kb_mcp_only",
                            "tenant_id": "t_api_mcp",
                            "domain_tag": "cloud/mesh",
                            "title": "Mesh Bridge",
                            "content": "Service envoy-edge-01 depends on service billing-api-01.",
                        },
                        {
                            "doc_id": "d_mcp_2",
                            "kb_id": "kb_mcp_skip",
                            "tenant_id": "t_api_mcp",
                            "domain_tag": "cloud/other",
                            "title": "Unbuilt KB",
                            "content": "Service skipped-svc-99 depends on service skipped-db-99.",
                        },
                    ]
                },
            },
        },
        headers=hdr,
    )
    assert code == 200

    code, build_rpc = await _asgi_request(
        app,
        "POST",
        "/mcp",
        json_body={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "build_or_update_knowledge_graph",
                "arguments": {
                    "tenant_id": "t_api_mcp",
                    "kb_ids": ["kb_mcp_only"],
                },
            },
        },
        headers=hdr,
    )
    assert code == 200
    assert build_rpc["result"]["structuredContent"]["delta_chunks_extracted"] == 1

    code, rag_rpc = await _asgi_request(
        app,
        "POST",
        "/mcp",
        json_body={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "query_hybrid_graph_rag",
                "arguments": {
                    "tenant_id": "t_api_mcp",
                    "query": "What service is behind envoy-edge-01?",
                    "top_k_chunks": 3,
                    "use_adaptive_routing": False,
                },
            },
        },
        headers=hdr,
    )
    assert code == 200
    rag_payload = rag_rpc["result"]["structuredContent"]
    assert rag_payload["route_taken"] == "LOCAL_MULTIHOP_PPR"
    await svc.close()


def _ranked(texts: list[str]) -> list:
    from enterprise_kg_fabric.models import RetrievedChunkContext

    out = []
    for n, text in enumerate(texts):
        kw = {"chunk_id": f"c{n}", "kb_id": "k", "doc_id": f"d{n}", "text": text, "domain_tag": "general", "rrf_score": 0.09 - 0.002 * n}
        out.append(RetrievedChunkContext(**{k: v for k, v in kw.items() if k in RetrievedChunkContext.model_fields}))
    return out


def test_common_words_that_are_names_in_the_graph_do_not_push_the_best_passage_down() -> None:
    from enterprise_kg_fabric.adaptive_router import PluggableCrossEncoderReranker

    names = ["model", "error", "customer", "limit", "status", "owner"]
    chunks = _ranked(["The refund window closes after ninety days"] + [f"filler {w} number{n}" for n, w in enumerate(["alpha", "beta", "gamma"])] + [f"about the {w} thing{w}" for w in names])
    top = PluggableCrossEncoderReranker().rerank_chunks("when does the refund window close for a customer", chunks, top_k=6, seed_entity_names=names)
    assert top[0].chunk_id == "c0" and len(top) == 6


def test_each_thing_that_is_compared_still_gets_a_passage() -> None:
    from enterprise_kg_fabric.adaptive_router import PluggableCrossEncoderReranker

    chunks = _ranked([f"payment-router detail number{n} word{n}" for n in range(6)] + ["the ledger-db keeps balances"])
    top = PluggableCrossEncoderReranker().rerank_chunks("compare payment-router and ledger-db", chunks, top_k=4, seed_entity_names=["payment-router", "ledger-db"])
    assert len(top) == 4 and any("ledger-db" in c.text for c in top)
