from __future__ import annotations

import httpx
import pytest

from enterprise_kg_fabric import (
    AdaptiveQueryRouter,
    ClusterIndexSyncContract,
    EnterpriseKGOntologyService,
    GraphBuildSagaStage,
    GraphIngestionAndBuildService,
    GraphQueryAndRetrievalService,
    GraphRAGQueryRequest,
    IngestionAndBuildContract,
    OntologyClassDef,
    OntologyCompatibilityMode,
    OntologyConceptReviewRequest,
    OntologyGovernanceContract,
    OntologyGovernanceService,
    QueryRouteDecision,
    RawDocumentInput,
    UpperOntologyCategory,
    create_kg_fabric_app,
)


@pytest.mark.asyncio
async def test_standalone_domain_services_contracts_and_role_scoped_apps() -> None:
    """
    Verifies that OntologyGovernanceService, GraphIngestionAndBuildService, and
    GraphQueryAndRetrievalService satisfy their explicit Protocol contracts, work standalone,
    and can be mounted independently via `create_kg_fabric_app(service_role=...)`.
    """
    gov = OntologyGovernanceService()
    qry = GraphQueryAndRetrievalService(
        vector_store=gov.vector_store,
        graph_store=gov.graph_store,
        embedding_provider=gov.embedding_provider,
        governance_contract=gov,
    )
    ing = GraphIngestionAndBuildService(
        vector_store=gov.vector_store,
        graph_store=gov.graph_store,
        embedding_provider=gov.embedding_provider,
        governance_contract=gov,
        cluster_contract=qry,
    )
    gov.bind_ingestion_contract(ing)
    qry.bind_ingestion_contract(ing)

    assert isinstance(gov, OntologyGovernanceContract)
    assert isinstance(ing, IngestionAndBuildContract)
    assert isinstance(qry, ClusterIndexSyncContract)

    await gov.seed_ontology(
        "t_mod",
        classes=[
            OntologyClassDef(
                class_name="PaymentGateway",
                upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                synonyms=["gateway"],
            )
        ],
    )
    await ing.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="d1",
                kb_id="kb_mod",
                tenant_id="t_mod",
                title="Gateway Runbook",
                content="PaymentGateway edge-gw-01 routes traffic to ledger-db-01.",
            )
        ]
    )
    rep = await ing.build_or_update_knowledge_graph(tenant_id="t_mod")
    assert rep.delta_chunks_extracted >= 1 and rep.saga_id.startswith("saga_")

    q_res = await qry.query_graph_rag(
        GraphRAGQueryRequest(
            tenant_id="t_mod",
            query="What does edge-gw-01 route traffic to?",
            use_adaptive_routing=True,
        )
    )
    assert len(q_res.chunk_contexts) >= 1
    assert q_res.route_explanation is not None

    # Role-scoped FastAPI mounts isolate scaling & ownership surfaces cleanly
    svc = EnterpriseKGOntologyService()
    query_app = create_kg_fabric_app(service=svc, service_role="query")
    ingest_app = create_kg_fabric_app(service=svc, service_role="ingestion")
    gov_app = create_kg_fabric_app(service=svc, service_role="governance")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=query_app), base_url="http://test"
    ) as qc:
        assert (await qc.get("/health")).json()["service_role"] == "query"
        assert (
            await qc.post("/v1/rag/query", json={"tenant_id": "t_mod", "query": "test"})
        ).status_code == 200
        assert (
            await qc.post("/v1/graph/build", json={"tenant_id": "t_mod"})
        ).status_code == 404
        assert (await qc.get("/v1/ontology/tbox?tenant_id=t_mod")).status_code == 404

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=ingest_app), base_url="http://test"
    ) as ic:
        assert (await ic.get("/health")).json()["service_role"] == "ingestion"
        assert (
            await ic.post("/v1/graph/build", json={"tenant_id": "t_mod"})
        ).status_code == 200
        assert (
            await ic.post("/v1/rag/query", json={"tenant_id": "t_mod", "query": "test"})
        ).status_code == 404

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=gov_app), base_url="http://test"
    ) as gc:
        assert (await gc.get("/health")).json()["service_role"] == "governance"
        assert (await gc.get("/v1/ontology/tbox?tenant_id=t_mod")).status_code == 200
        assert (
            await gc.post("/v1/graph/build", json={"tenant_id": "t_mod"})
        ).status_code == 404


@pytest.mark.asyncio
async def test_durable_graph_build_saga_crash_recovery_and_idempotency() -> None:
    """
    Fault-injection verification of cross-store GraphBuildSaga durability:
      1. Mid-stage crash AFTER Neo4j upsert BEFORE pgvector entity embeddings & watermarks
         -> reconciled forward (`RECONCILED_FORWARD`) with 0 duplicate LLM extractions.
      2. Mid-stage crash DURING Neo4j upsert (`PROVENANCE_RETRACTED`)
         -> compensated (`COMPENSATED`), cleaning partial state and keeping chunks eligible.
      3. Explicit `idempotency_key` deduplicates repeated build requests (`idempotency_hit=True`).
    """
    svc = EnterpriseKGOntologyService(
        min_kb_support_for_approval=1, min_chunk_support_for_approval=1
    )
    app = create_kg_fabric_app(service=svc)

    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="doc_saga_1",
                kb_id="kb_saga",
                tenant_id="t_saga",
                title="Payments Architecture",
                content="Service payment-router-01 depends on database aurora-ledger-01 in us-east-1.",
            )
        ]
    )
    await svc.induce_and_align_ontology(tenant_id="t_saga")

    # Fault 1: Crash right after Neo4j graph upsert, before pgvector entity embeddings & watermarks
    real_upsert_emb = svc.vector_store.upsert_canonical_entity_embeddings

    async def _crash_on_embeddings(*_a, **_kw):  # type: ignore[no-untyped-def]
        raise RuntimeError("Simulated pgvector outage mid-saga")

    svc.vector_store.upsert_canonical_entity_embeddings = _crash_on_embeddings  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Simulated pgvector outage"):
        await svc.build_or_update_knowledge_graph(tenant_id="t_saga")

    svc.vector_store.upsert_canonical_entity_embeddings = real_upsert_emb  # type: ignore[method-assign]

    failed_sagas = await svc.list_build_sagas("t_saga", stages=["FAILED"])
    assert len(failed_sagas) == 1
    assert failed_sagas[0].failed_at_stage == GraphBuildSagaStage.GRAPH_UPSERTED.value
    # Neo4j already has entities, but watermarks were NOT committed yet!
    assert await svc.graph_store.count_entities("t_saga") >= 1
    unmarked_before = await svc.vector_store.fetch_kb_chunks(
        "kb_saga",
        only_unindexed_or_changed=True,
        target_tbox_version="1.0.0",
        tenant_id="t_saga",
    )
    assert len(unmarked_before) >= 1

    # Reconcile via REST endpoint: must complete forward (sync entity embeddings + commit watermarks)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r_rec = await client.post(
            "/v1/graph/sagas/reconcile",
            json={"tenant_id": "t_saga", "stale_timeout_sec": 0.0},
        )
        assert r_rec.status_code == 200
        rec_body = r_rec.json()
        assert rec_body["sagas_reconciled"] == 1
        assert rec_body["actions"][0]["outcome"] == GraphBuildSagaStage.RECONCILED_FORWARD.value

    # Now incremental build sees 100% watermarked chunks -> 0 re-extractions!
    rep_after = await svc.build_or_update_knowledge_graph(tenant_id="t_saga", incremental=True)
    assert rep_after.delta_chunks_extracted == 0
    assert rep_after.skipped_unchanged_chunks_via_watermark >= 1

    # Fault 2: Ingest a 2nd doc and crash DURING Neo4j upsert -> compensating rollback (`COMPENSATED`)
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="doc_saga_2",
                kb_id="kb_saga",
                tenant_id="t_saga",
                title="WAF Shield",
                content="Microservice checkout-router-02 depends on database aurora-orders-02 in eu-west-1.",
            )
        ]
    )
    real_graph_upsert = svc.graph_store.upsert_entities_and_bitemporal_edges

    async def _crash_on_neo4j(*_a, **_kw):  # type: ignore[no-untyped-def]
        raise RuntimeError("Simulated Neo4j Bolt drop")

    svc.graph_store.upsert_entities_and_bitemporal_edges = _crash_on_neo4j  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Simulated Neo4j Bolt drop"):
        await svc.build_or_update_knowledge_graph(tenant_id="t_saga", incremental=True)

    svc.graph_store.upsert_entities_and_bitemporal_edges = real_graph_upsert  # type: ignore[method-assign]
    comp_res = await svc.reconcile_build_sagas("t_saga", stale_timeout_sec=0.0)
    assert comp_res["sagas_reconciled"] == 1
    assert comp_res["actions"][0]["outcome"] == GraphBuildSagaStage.COMPENSATED.value

    # Next build with explicit idempotency_key extracts doc_saga_2 cleanly; repeating same key hits cache
    idem_rep1 = await svc.build_or_update_knowledge_graph(
        tenant_id="t_saga", incremental=True, idempotency_key="idem-release-42"
    )
    assert idem_rep1.delta_chunks_extracted >= 1
    assert idem_rep1.idempotency_hit is False

    idem_rep2 = await svc.build_or_update_knowledge_graph(
        tenant_id="t_saga", incremental=True, idempotency_key="idem-release-42"
    )
    assert idem_rep2.idempotency_hit is True
    assert idem_rep2.saga_id == idem_rep1.saga_id


@pytest.mark.asyncio
async def test_confidence_gated_query_router_paraphrase_benchmark_and_safe_fallback() -> None:
    """
    Verifies measurable multi-signal AdaptiveQueryRouter:
      1. 50-query (25 paraphrase pairs) benchmark achieves >= 94% accuracy & >= 92% paraphrase stability.
      2. Ambiguous / weak queries fall below confidence threshold and trigger deterministic safe fallback.
      3. Every GraphRAG response includes `route_explanation` (confidence, signals, scores, cost_tier).
    """
    eval_rep = AdaptiveQueryRouter.evaluate_router(min_confidence=0.60)
    assert eval_rep["total_queries"] == 50
    assert eval_rep["paraphrase_pairs_evaluated"] == 25
    assert eval_rep["accuracy"] >= 0.94, f"Router accuracy too low: {eval_rep}"
    assert eval_rep["paraphrase_consistency_rate"] >= 0.92, (
        f"Paraphrase stability too low: {eval_rep}"
    )

    # Weak 2-word query with casual 'overall' must NOT gamble on expensive GLOBAL_SENSEMAKING
    weak_exp = AdaptiveQueryRouter.explain_route("overall status?", min_confidence=0.65)
    assert weak_exp.candidate_route == QueryRouteDecision.GLOBAL_SENSEMAKING
    assert weak_exp.confidence < 0.65
    assert weak_exp.fallback_applied is True
    assert weak_exp.selected_route == QueryRouteDecision.FACTUAL_VECTOR
    assert weak_exp.cost_tier == "low"

    # Conflicting narrative + aggregation query falls back safely when threshold is strict
    conflict_exp = AdaptiveQueryRouter.explain_route(
        "How many reasons explain why payment-router-01 failed?",
        min_confidence=0.75,
    )
    assert "ambiguity:narrative_vs_aggregation" in conflict_exp.matched_signals
    assert conflict_exp.fallback_applied is True
    assert conflict_exp.selected_route == QueryRouteDecision.LOCAL_MULTIHOP_PPR

    # Verify REST `/v1/eval/router` endpoint
    svc = EnterpriseKGOntologyService()
    app = create_kg_fabric_app(service=svc)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        r_eval = await client.post("/v1/eval/router", json={"tenant_id": "enterprise_default"})
        assert r_eval.status_code == 200
        assert r_eval.json()["accuracy"] >= 0.94


@pytest.mark.asyncio
async def test_decoupled_extraction_version_and_targeted_ontology_invalidation() -> None:
    """
    Verifies decoupling of routine ontology evolution from blanket corpus re-extraction:
      1. Metadata/approval/merge governance changes bump `tbox.version` without bumping
         `extraction_schema_epoch` -> 0 watermarks invalidated, 0 chunks re-extracted.
      2. Additive vocabulary seeding (`WithholdingTaxRule`) invalidates ONLY chunks matching
         the new vocabulary/domain while unrelated KBs remain 100% skipped via watermarks.
      3. Upgrading `extraction_version` (`ext-v1 -> ext-v2`) schedules re-extraction cleanly
         without requiring an ontology TBox change.
    """
    svc = EnterpriseKGOntologyService(
        min_kb_support_for_approval=1, min_chunk_support_for_approval=1
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="sre_1",
                kb_id="kb_sre_ops",
                tenant_id="t_compat",
                domain_tag="sre/networking",
                title="Envoy Mesh",
                content="Microservice checkout-router-01 depends on database aurora-primary-01 in us-east-1.",
            ),
            RawDocumentInput(
                doc_id="tax_1",
                kb_id="kb_fin_tax",
                tenant_id="t_compat",
                domain_tag="finance/tax",
                title="IRS Withholding",
                content="Cross-border vendor payouts require IRS Form 1099 withholding tax compliance.",
            ),
        ]
    )
    await svc.induce_and_align_ontology("t_compat")
    b1 = await svc.build_or_update_knowledge_graph("t_compat", incremental=True)
    assert b1.delta_chunks_extracted == 2

    # 1. Compatible governance promotion / review bumps tbox.version, invalidates 0 watermarks
    tbox_curr = await svc.load_or_get_tbox("t_compat")
    first_cls = next(iter(tbox_curr.classes))
    rev = await svc.review_ontology_concept(
        OntologyConceptReviewRequest(
            tenant_id="t_compat",
            concept_kind="CLASS",
            concept_name=first_cls,
            action="approve",
            reason="Steward sign-off",
        )
    )
    assert rev["new_tbox_version"] != "1.0.0"
    assert rev["compatibility_mode"] == OntologyCompatibilityMode.COMPATIBLE_NO_REBUILD.value
    assert rev["watermarks_invalidated"] == 0

    b2 = await svc.build_or_update_knowledge_graph("t_compat", incremental=True)
    assert b2.delta_chunks_extracted == 0
    assert b2.skipped_unchanged_chunks_via_watermark == 2

    # 2. Additive class seeding invalidates ONLY the matching tax chunk (1 of 2), NOT kb_sre_ops!
    seed_res = await svc.seed_ontology(
        "t_compat",
        classes=[
            OntologyClassDef(
                class_name="WithholdingTaxRule",
                upper_category=UpperOntologyCategory.POLICY_OR_STANDARD,
                domain_path="finance/tax",
                synonyms=["withholding tax", "Form 1099"],
            )
        ],
        reason="Add tax policy concept",
    )
    assert seed_res["compatibility_mode"] == OntologyCompatibilityMode.ADDITIVE_TARGETED.value
    assert seed_res["extraction_schema_epoch"] == "1.0.0"
    assert seed_res["watermarks_invalidated"] == 1

    b3 = await svc.build_or_update_knowledge_graph("t_compat", incremental=True)
    assert b3.delta_chunks_extracted == 1
    assert b3.skipped_unchanged_chunks_via_watermark == 1

    # 3. Extractor model/prompt version bump (`ext-v1 -> ext-v2`) re-extracts both chunks cleanly
    b4 = await svc.build_or_update_knowledge_graph(
        "t_compat", incremental=True, extraction_version="ext-v2"
    )
    assert b4.delta_chunks_extracted == 2
    assert b4.extraction_version == "ext-v2"


@pytest.mark.asyncio
async def test_readiness_warmup_cluster_cache_priming_and_latency_budgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies `/readyz` (200 vs 503), `POST /v1/warmup`, in-memory `_cluster_cache` priming
    immediately after `rebuild_chunk_clusters` (zero cold Bolt reload on first query), and
    per-route latency budget tracking in `/v1/metrics`, `/v1/telemetry`, and Prometheus `/metrics`.
    """
    monkeypatch.setenv("KG_FABRIC_ROUTE_BUDGETS_JSON", '{"LOCAL_MULTIHOP_PPR": 0.0001}')
    svc = EnterpriseKGOntologyService()
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id=f"d_{i}",
                kb_id="kb_warm",
                tenant_id="t_warm",
                title=f"Doc {i}",
                content=f"Kubernetes cluster node-{i} runs Envoy proxy in us-west-2.",
            )
            for i in range(6)
        ]
    )
    await svc.rebuild_chunk_clusters("t_warm", target_cluster_size=3)

    # `_cluster_cache` MUST already be warm in memory right after `rebuild_chunk_clusters`!
    assert "t_warm" in svc.query._cluster_cache
    list_calls = 0
    orig_list = svc.graph_store.list_chunk_clusters

    async def _counted_list(*a, **kw):  # type: ignore[no-untyped-def]
        nonlocal list_calls
        list_calls += 1
        return await orig_list(*a, **kw)

    svc.graph_store.list_chunk_clusters = _counted_list  # type: ignore[method-assign]
    disc = await svc.discover_knowledge("t_warm", "Envoy proxy in us-west-2")
    assert len(disc["topics"]) >= 1
    assert list_calls == 0, "Expected 0 Neo4j cluster reloads after rebuild_chunk_clusters primed cache!"

    app = create_kg_fabric_app(service=svc)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        # Simulate in-progress warmup -> /readyz returns 503
        svc.query._warmup_in_progress = True
        r_503 = await client.get("/readyz")
        assert r_503.status_code == 503 and r_503.json()["ready"] is False
        svc.query._warmup_in_progress = False

        # Trigger explicit warmup -> /readyz returns 200
        r_warm = await client.post("/v1/warmup", json={"tenant_ids": ["t_warm"]})
        assert r_warm.status_code == 200 and r_warm.json()["ready"] is True
        r_200 = await client.get("/readyz")
        assert r_200.status_code == 200 and r_200.json()["cached_clusters_total"] >= 1

        # Trigger a LOCAL_MULTIHOP_PPR query against ultra-tight 0.0001 ms budget to verify breach counter
        r_q = await client.post(
            "/v1/rag/query",
            json={"tenant_id": "t_warm", "query": "Which node runs Envoy proxy?"},
        )
        assert r_q.status_code == 200

        m_json = (await client.get("/v1/metrics")).json()
        ppr_stats = m_json["route_latency_stats"]["LOCAL_MULTIHOP_PPR"]
        assert ppr_stats["count"] == 1
        assert ppr_stats["budget_breaches_total"] == 1
        assert ppr_stats["within_budget"] is False

        prom_txt = (await client.get("/metrics")).text
        assert "kg_fabric_ready 1" in prom_txt
        assert 'kg_fabric_route_budget_breaches_total{route="LOCAL_MULTIHOP_PPR"} 1' in prom_txt
