from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import random
import re
import time
import uuid
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from typing import Any

from ..adapters.graph_stores import (
    GraphReads,
    InMemoryOpenCypherGraphEmulator,
    PropertyGraphStorePort,
    graph_missing,
)
from ..adapters.outage import store_is_gone
from ..adapters.pgvector_store import InMemoryPgVectorStoreEmulator, PgVectorStorePort
from ..adaptive_router import AdaptiveQueryRouter, PluggableCrossEncoderReranker
from ..auth import get_current_principal
from ..kb_profiles import KBProfile, ProfileBuilder, WordCounts, add_passages, count_words, fuse_ranks, rank_by_words
from ..chunk_clusters import (
    ChunkClusterBuildReport,
    ChunkClusterRecord,
    _np,
    assign_to_centroids,
    choose_k,
    nearest_neighbors,
    normalize_rows,
    top_terms,
    train_centroids,
)
from ..eval_harness import GraphRAGEvaluationHarness
from ..graph_analytics import GraphAnalyticsEngine, _is_acl_allowed, communities_are_current
from ..llama_index_bridge import LlamaIndexSchemaAndDynamicExtractor
from ..llm_extractor import StructuredLLMExtractorAdapter
from ..models import (
    SHARED_TENANT_ID,
    AnswerabilityCheckRequest,
    AnswerabilityCheckResponse,
    ChunkSearchRequest,
    DLQFailedChunkRecord,
    EnterpriseCompiledTBox,
    EntitySearchMatch,
    EntitySearchRequest,
    EvalSuiteReport,
    EvalTestCase,
    GlobalCommunitySearchRequest,
    GlobalCommunitySearchResponse,
    GraphRAGQueryRequest,
    GraphRAGQueryResponse,
    KGQualityScorecardReport,
    OntologyStatus,
    PPRSearchRequest,
    PPRSearchResponse,
    ReadOnlyCypherSearchRequest,
    ReadOnlyCypherSearchResponse,
    RetrievedChunkContext,
    SubgraphSearchRequest,
    SubgraphSearchResponse,
    SyncJobRecord,
    domain_matches_filter,
    utc_now_iso,
)
from ..multimodal_ingestor import MultimodalDocumentIngestor
from ..pii_redaction import PIIRedactionMode, PresidioPIIRedactor
from ..quality_auditor import KGQualityAuditor
from ..query_demand import build_query_miss, miss_logging_enabled
from ..rag_engine import EnterpriseHybridGraphRAGEngine
from ..source_records import entity_for, graph_for
from ..vector_clustering import (
    EmbeddingProvider,
    FederatedEmbeddingModelRouter,
    SemanticFeatureHashEmbeddingProvider,
    cosine_similarity,
    run_blocking,
)
from .contracts import (
    IngestionAndBuildContract,
    OntologyGovernanceContract,
    ServiceSecurityGuard,
    otel_span,
)
from .ingestion_build_service import _NoOpGovernanceFallback

logger = logging.getLogger(__name__)

# First-class per-route p95 latency budgets (ms). Override via `KG_FABRIC_ROUTE_BUDGETS_JSON`.
DEFAULT_ROUTE_LATENCY_BUDGETS_MS: dict[str, float] = {
    "FACTUAL_VECTOR": 1800.0,
    "CONCEPT_LOOKUP": 1200.0,
    "LOCAL_MULTIHOP_PPR": 2500.0,
    "STRUCTURED_AGGREGATION": 2000.0,
    "GLOBAL_SENSEMAKING": 2000.0,
    "HYBRID_DRIFT": 2800.0,
    "VECTOR_CHUNK_SEARCH": 2200.0,
    "DISCOVER_KNOWLEDGE": 2800.0,
}


class GraphQueryAndRetrievalService:
    """
    Bounded-context service owning Adaptive Hybrid GraphRAG Queries, Granular Retrieval Primitives
    (Vector RRF, HippoRAG 2 Bipartite PPR, Leiden Global Communities, Guarded Read-Only OpenCypher),
    In-Place `:ChunkCluster` Indexing & Routing, Operational Warmup / Readiness (`/readyz`),
    Per-Route Latency Budgets, Router Evaluation, and Quality/RAGAS Telemetry.
    """

    def __init__(
        self,
        vector_store: PgVectorStorePort | None = None,
        graph_store: PropertyGraphStorePort | None = None,
        embedding_provider: EmbeddingProvider | None = None,
        model_router: FederatedEmbeddingModelRouter | None = None,
        pii_redactor: PresidioPIIRedactor | None = None,
        question_redactor: PresidioPIIRedactor | None = None,
        kg_extractor: StructuredLLMExtractorAdapter | None = None,
        graph_analytics: GraphAnalyticsEngine | None = None,
        reranker: PluggableCrossEncoderReranker | None = None,
        rag_engine: EnterpriseHybridGraphRAGEngine | None = None,
        security: ServiceSecurityGuard | None = None,
        governance_contract: OntologyGovernanceContract | None = None,
        ingestion_contract: IngestionAndBuildContract | None = None,
        canonical_embedding_dim: int = 256,
        llm_concurrency: int = 8,
        answer_synthesizer: Any | None = None,
    ) -> None:
        self.canonical_dim = canonical_embedding_dim
        self.llm_concurrency = max(1, int(llm_concurrency))
        self.cluster_cache_ttl_sec = max(
            10.0, float(os.getenv("KG_FABRIC_CLUSTER_CACHE_TTL_SEC", "3600"))
        )
        self.topics_check_sec = float(os.getenv("KG_FABRIC_TOPICS_CHECK_SEC", "5"))
        self._topics_version: dict[str, tuple[float, str | None]] = {}
        self._loading: dict[tuple[str, str], asyncio.Lock] = {}
        self.ping_timeout_sec = 3.0
        self._databases_seen: tuple[float, dict[str, bool]] | None = None
        self._cluster_cache: dict[str, tuple[float, list[Any], dict[Any, Any], set[str]]] = {}
        self._profile_cache: dict[str, tuple[float, dict[str, list[KBProfile]]]] = {}
        self.fanout_max_kbs = int(os.getenv("KG_FABRIC_FANOUT_MAX_KBS", "24"))
        self.cluster_retrain_drift = float(os.getenv("KG_FABRIC_CLUSTER_RETRAIN_DRIFT", "0.3"))

        self.route_latency_budgets_ms: dict[str, float] = dict(DEFAULT_ROUTE_LATENCY_BUDGETS_MS)
        raw_budgets = os.getenv("KG_FABRIC_ROUTE_BUDGETS_JSON", "").strip()
        if raw_budgets.startswith("{"):
            for rk, rv in json.loads(raw_budgets).items():
                self.route_latency_budgets_ms[str(rk).upper()] = float(rv)
        self._route_latencies_ms: dict[str, deque[float]] = {}
        self._route_budget_breaches: dict[str, int] = {}
        self._warmup_in_progress: bool = False
        self._warmup_error: str | None = None
        self._last_warmup_report: dict[str, Any] | None = None

        self.embedding_provider = embedding_provider or SemanticFeatureHashEmbeddingProvider(
            default_dim=canonical_embedding_dim
        )
        self.model_router = model_router or FederatedEmbeddingModelRouter(self.embedding_provider)
        self.pii_redactor = pii_redactor or PresidioPIIRedactor(mode=PIIRedactionMode.REPLACE_TAG)
        self._question_redactor = question_redactor or self.pii_redactor
        self.vector_store = vector_store or InMemoryPgVectorStoreEmulator(
            embedding_provider=self.embedding_provider,
            canonical_dim=canonical_embedding_dim,
            model_router=self.model_router,
        )
        if hasattr(self.vector_store, "kb_router"):
            self.vector_store.kb_router = self._route_existing_kbs
        if hasattr(self.vector_store, "word_counts"):
            self.vector_store.word_counts = self._word_counts
        self.graph_store = graph_store or InMemoryOpenCypherGraphEmulator()
        self.kg_extractor = kg_extractor or StructuredLLMExtractorAdapter(
            use_live_llm=False,
            fallback_extractor=LlamaIndexSchemaAndDynamicExtractor(),
        )
        self.graph_analytics = graph_analytics or GraphAnalyticsEngine(
            embedding_provider=self.embedding_provider,
            canonical_dim=canonical_embedding_dim,
        )
        self.reranker = reranker or PluggableCrossEncoderReranker()
        self.rag_engine = rag_engine or EnterpriseHybridGraphRAGEngine(
            vector_store=self.vector_store,
            graph_store=self.graph_store,
            embedding_provider=self.embedding_provider,
            graph_analytics=self.graph_analytics,
            reranker=self.reranker,
            canonical_dim=canonical_embedding_dim,
            llm_extractor=self.kg_extractor,
            answer_synthesizer=answer_synthesizer,
        )
        self.security = security or ServiceSecurityGuard()
        self.governance: OntologyGovernanceContract = governance_contract or _NoOpGovernanceFallback(
            self.vector_store, self.graph_store
        )
        self._ingestion: IngestionAndBuildContract | None = ingestion_contract

        self._metrics: dict[str, int] = {
            "queries_total": 0,
            "ppr_searches_total": 0,
            "global_searches_total": 0,
            "answerability_checks_total": 0,
            "quality_audits_total": 0,
            "concept_misses_total": 0,
            "unanswerable_total": 0,
            "query_miss_log_failures_total": 0,
        }
        self._last_quality_scores: dict[str, float] = {}

    def bind_ingestion_contract(self, contract: IngestionAndBuildContract) -> None:
        self._ingestion = contract

    # Methods enabling KGQualityAuditor & standalone callers to operate directly against QueryService
    async def load_or_get_tbox(
        self, tenant_id: str = "enterprise_default"
    ) -> EnterpriseCompiledTBox:
        return await self.governance.load_or_get_tbox(tenant_id)

    async def list_dlq_records_async(
        self, tenant_id: str | None = None
    ) -> list[DLQFailedChunkRecord]:
        if self._ingestion is not None:
            return await self._ingestion.list_dlq_records_async(tenant_id=tenant_id)
        return await self.vector_store.list_dlq_records(tenant_id=tenant_id)

    # -------------------------------------------------------------------------
    # ClusterIndexSyncContract Implementation
    # -------------------------------------------------------------------------

    def invalidate_cluster_cache(self, tenant_id: str) -> None:
        if tenant_id == SHARED_TENANT_ID:
            self._cluster_cache.clear()
            self._profile_cache.clear()
        else:
            self._cluster_cache.pop(tenant_id, None)
            self._profile_cache.pop(tenant_id, None)

    async def topics_changed(self, tenant_id: str) -> None:
        """Forget the topics in memory, here and (through a mark in the database) on every other server."""
        version = uuid.uuid4().hex
        await self.vector_store.set_legacy_sync_cursor(f"__topics__::{tenant_id}", version)
        self._topics_version[tenant_id] = (time.monotonic(), version)
        self.invalidate_cluster_cache(tenant_id)

    async def _drop_old_topics(self, tenant_id: str) -> None:
        for tid in dict.fromkeys((tenant_id, SHARED_TENANT_ID)):
            checked, known = self._topics_version.get(tid, (None, None))
            if checked is not None and time.monotonic() - checked < self.topics_check_sec:
                continue
            version = await self.vector_store.get_legacy_sync_cursor(f"__topics__::{tid}")
            self._topics_version[tid] = (time.monotonic(), version)
            if checked is not None and version != known:
                self.invalidate_cluster_cache(tid)

    def evict_tenant_telemetry(self, tenant_id: str) -> None:
        self._last_quality_scores.pop(tenant_id, None)
        self.invalidate_cluster_cache(tenant_id)

    async def update_clusters_if_built(self, tenant_id: str, kb_id: str) -> None:
        try:
            if await self.graph_store.list_chunk_clusters(tenant_id, kb_ids=[kb_id]):
                await self.update_chunk_clusters(tenant_id, kb_ids=[kb_id])
        except Exception:
            logger.exception("Cluster update after sync failed for KB %s", kb_id)

    async def resync_cluster_acls(
        self, tenant_id: str, changed: set[str], chunk_acl_map: dict[str, list[str]]
    ) -> None:
        by_kb: dict[str, list[ChunkClusterRecord]] = {}
        for rec in await self.graph_store.list_chunk_clusters(tenant_id):
            by_kb.setdefault(rec.kb_id, []).append(rec)
        for kb_id, recs in by_kb.items():
            touched = False
            for rec in recs:
                if changed.isdisjoint(rec.member_chunk_ids):
                    continue
                shared: set[str] | None = None
                for cid in rec.member_chunk_ids:
                    groups = set(chunk_acl_map.get(cid, rec.acl_groups))
                    shared = groups if shared is None else shared & groups
                rec.acl_groups = sorted(shared or set()) or ["__no_shared_acl__"]
                touched = True
            if touched:
                await self.graph_store.replace_chunk_clusters(tenant_id, kb_id, recs)
                # Counted under the old permissions. The next cluster update counts again, topics decide until then
                await self.vector_store.replace_kb_profiles(tenant_id, kb_id, [])
        await self.topics_changed(tenant_id)

    # -------------------------------------------------------------------------
    # Adaptive Hybrid GraphRAG, Router Evaluation & Answerability
    # -------------------------------------------------------------------------

    async def evaluate_query_router(
        self,
        tenant_id: str = "enterprise_default",
        cases: Sequence[dict[str, Any]] | None = None,
        min_confidence: float = 0.60,
    ) -> dict[str, Any]:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="reader")
        tbox = await self.governance.load_or_get_tbox(safe_tenant)
        report = AdaptiveQueryRouter.evaluate_router(
            cases=cases,
            tbox=tbox if (tbox.classes or tbox.relations) else None,
            min_confidence=min_confidence,
        )
        report["tenant_id"] = safe_tenant
        return report

    async def query_graph_rag(self, request: GraphRAGQueryRequest, *, llm: bool = True) -> GraphRAGQueryResponse:
        """`llm=False` also stops the model from planning the lookup of a counting question."""
        with otel_span("kg_fabric.query_graph_rag"):
            req_role = "writer" if request.synthesize_with_llm else "reader"
            safe_tenant, safe_acls = self.security.enforce_principal(
                request.tenant_id, request.caller_acl_groups, required_role=req_role
            )
            p = get_current_principal()
            allow_llm_calls = llm and (p is None or p.is_admin or "writer" in p.roles)
            scoped_req = request.model_copy(
                update={"tenant_id": safe_tenant, "caller_acl_groups": safe_acls}
            )
            self._metrics["queries_total"] += 1
            tbox = await self.governance.load_or_get_tbox(safe_tenant)
            t_q0 = time.perf_counter()
            resp = await self.rag_engine.query(
                request=scoped_req, tbox=tbox, allow_llm_calls=allow_llm_calls
            )
            elapsed_ms = round((time.perf_counter() - t_q0) * 1000.0, 2)
            route_key = (
                resp.route_taken.value
                if hasattr(resp.route_taken, "value")
                else str(resp.route_taken)
            )
            self._record_route_latency(route_key, elapsed_ms)
            if resp.fallback_reason:
                await self._record_miss(scoped_req, resp, p.subject if p is not None else "local")
            return resp

    async def _record_miss(
        self, request: GraphRAGQueryRequest, resp: GraphRAGQueryResponse, caller: str
    ) -> None:
        """Best effort: a full disk must not turn an answered question into an error."""
        self._metrics["concept_misses_total"] += 1
        self._metrics["unanswerable_total"] += int(not resp.answerable)
        if not miss_logging_enabled():
            return
        try:
            await self.vector_store.record_query_miss(
                build_query_miss(request, resp, caller=caller, scrub=self._question_redactor.scrub)
            )
        except Exception:
            self._metrics["query_miss_log_failures_total"] += 1
            logger.warning("Could not record a query miss", exc_info=True)

    async def check_answerable(
        self, request: AnswerabilityCheckRequest
    ) -> AnswerabilityCheckResponse:
        safe_tenant, safe_acls = self.security.enforce_principal(
            request.tenant_id, request.caller_acl_groups
        )
        self._metrics["answerability_checks_total"] += 1
        tbox = await self.governance.visible_tbox(safe_tenant, safe_acls)
        indexed_entities = await self.graph_store.search_entities_indexed(
            tenant_id=safe_tenant,
            query=request.query,
            limit=25,
            include_quarantined=False,
            caller_acl_groups=safe_acls,
        )

        q_lower = request.query.lower()
        stop_words = {
            "what", "which", "where", "when", "who", "how", "does", "are", "the",
            "and", "for", "with", "from", "that", "this", "into", "about", "across",
            "depend", "depends", "connected", "impact", "blast", "radius", "show",
            "list", "find", "tell", "give", "have", "been", "being", "their",
        }
        tokens = [
            tok
            for tok in re.findall(r"[a-z0-9][a-z0-9_\-\.]{2,}", q_lower)
            if tok not in stop_words
        ]

        matched_classes: list[str] = []
        for cls_name, cls_def in tbox.classes.items():
            terms = [cls_name.lower()] + [s.lower() for s in cls_def.synonyms]
            if any(t in q_lower for t in terms if len(t) >= 3):
                matched_classes.append(cls_name)

        matched_entities: list[str] = []
        covered_tokens: set[str] = set()
        for ent in indexed_entities:
            names = [ent.canonical_name.lower()] + [a.lower() for a in ent.aliases]
            if any(n in q_lower for n in names if len(n) >= 3):
                matched_entities.append(ent.canonical_name)
                for tok in tokens:
                    if any(tok in n or n in tok for n in names):
                        covered_tokens.add(tok)

        q_vec = await run_blocking(
            self.embedding_provider.embed_text, request.query, self.canonical_dim
        )
        chunk_hits = await self.vector_store.hybrid_search_chunks(
            tenant_id=safe_tenant,
            query_text=request.query,
            query_embedding=q_vec,
            top_k=5,
            caller_acl_groups=safe_acls,
        )
        for chk in chunk_hits:
            chk_l = chk.text.lower()
            for tok in tokens:
                if tok in chk_l:
                    covered_tokens.add(tok)

        for cls_name in matched_classes:
            cls_l = cls_name.lower()
            for tok in tokens:
                if tok in cls_l or cls_l in tok:
                    covered_tokens.add(tok)

        unmatched = [t for t in dict.fromkeys(tokens) if t not in covered_tokens]
        if tokens:
            coverage = round(len(covered_tokens) / len(set(tokens)), 3)
        else:
            coverage = 1.0 if (matched_entities or chunk_hits) else 0.0

        if (matched_entities or covered_tokens) and coverage >= 0.60:
            status = "ANSWERABLE"
            answerable = True
            hint = None
        elif matched_entities or matched_classes or covered_tokens:
            status = "PARTIAL"
            answerable = False
            hint = (
                f"Partial graph/KB coverage ({coverage:.0%}). Missing or restricted concepts: "
                f"{', '.join(unmatched[:5]) or 'none'}."
            )
        else:
            status = "UNANSWERABLE"
            answerable = False
            hint = (
                "No authorized KB chunks, entities, or ontology classes cover this query. "
                "Verify KB ingestion, ontology induction, or caller ACL groups."
            )

        return AnswerabilityCheckResponse(
            query=request.query,
            tenant_id=safe_tenant,
            answerable=answerable,
            status=status,
            coverage_score=coverage,
            matched_tbox_classes=sorted(set(matched_classes)),
            matched_entities=sorted(set(matched_entities)),
            unmatched_terms=unmatched[:10],
            evidence_counts={
                "matched_entities": len(set(matched_entities)),
                "matched_tbox_classes": len(set(matched_classes)),
                "accessible_chunks": len(chunk_hits),
            },
            clarification_hint=hint,
        )

    # -------------------------------------------------------------------------
    # In-Place `:ChunkCluster` Indexing, Warmup, Readiness & Latency Budgets
    # -------------------------------------------------------------------------

    async def _count_words(self, tenant_id: str, kb_id: str, readers: Mapping[str, Sequence[str]]) -> list[KBProfile]:
        """Reads the passages once, text of source tables included, and keeps counts only. `readers` maps chunk id to its groups."""
        builder, ids = ProfileBuilder(kb_id), list(readers)
        for start in range(0, len(ids), 1000):
            chunks = await self.vector_store.fetch_chunks_by_ids(tenant_id, ids[start : start + 1000])

            def count(chunks: Sequence[Any] = chunks) -> None:
                for c in chunks:
                    if c.text:
                        builder.add(c.text, readers[c.chunk_id])

            await run_blocking(count)
        return builder.finish()

    async def _profile_kb(self, tenant_id: str, kb_id: str, readers: Mapping[str, Sequence[str]]) -> None:
        await self.vector_store.replace_kb_profiles(tenant_id, kb_id, await self._count_words(tenant_id, kb_id, readers))

    async def rebuild_chunk_clusters(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
        target_cluster_size: int = 50,
        summarize_with_llm: bool = False,
        sample_size: int = 100_000,
    ) -> ChunkClusterBuildReport:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        t_all = time.perf_counter()
        if self._ingestion is not None:
            await self._ingestion.hydrate_from_registered_legacy_kbs(
                tenant_id=safe_tenant, kb_ids=kb_ids
            )
        report = ChunkClusterBuildReport(tenant_id=safe_tenant)
        kbs = [
            kb
            for kb in await self.vector_store.list_registered_kbs(tenant_id=safe_tenant)
            if not kb_ids or kb.kb_id in kb_ids
        ]
        built: dict[str, list[ChunkClusterRecord]] = {}
        chunk_to_cluster: dict[str, str] = {}
        for kb in kbs:
            t0 = time.perf_counter()
            rng = random.Random(7)
            sample: list[list[float]] = []
            seen = 0
            async for _ids, vecs, _acls in self.vector_store.iter_kb_vectors(kb):
                for vec in vecs:
                    seen += 1
                    if len(sample) < sample_size:
                        sample.append(vec)
                    elif (j := rng.randrange(seen)) < sample_size:
                        sample[j] = vec
            if not seen:
                continue
            centroids = train_centroids(
                normalize_rows(sample), choose_k(seen, target_cluster_size)
            )
            del sample
            report.seconds_training += time.perf_counter() - t0

            t0 = time.perf_counter()
            members: dict[tuple[str, int], list[tuple[float, str]]] = {}
            readers: dict[str, list[str]] = {}
            async for ids, vecs, acls in self.vector_store.iter_kb_vectors(kb):
                readers.update(zip(ids, acls))
                idx, sim = assign_to_centroids(normalize_rows(vecs), centroids)
                for cid, i, s, acl in zip(ids, idx.tolist(), sim.tolist(), acls):
                    sig = ",".join(sorted({str(g).lower() for g in acl})) or "public"
                    members.setdefault((sig, i), []).append((s, cid))
            near = nearest_neighbors(centroids)

            def _cid(sig: str, i: int, kb_id: str = kb.kb_id) -> str:
                return f"cl::{kb_id}::{i}::{hashlib.sha1(sig.encode()).hexdigest()[:6]}"

            records: list[ChunkClusterRecord] = []
            for (sig, i), rows in members.items():
                rows.sort(reverse=True)
                rec = ChunkClusterRecord(
                    cluster_id=_cid(sig, i),
                    tenant_id=safe_tenant,
                    kb_id=kb.kb_id,
                    embedding_model_id=kb.embedding_model_id,
                    embedding_dim=int(centroids.shape[1]),
                    size=len(rows),
                    medoid_chunk_id=rows[0][1],
                    member_chunk_ids=[cid for _, cid in rows],
                    centroid=[round(float(x), 5) for x in centroids[i]],
                    acl_groups=sig.split(","),
                    neighbor_cluster_ids=[_cid(sig, j) for j in near[i] if (sig, j) in members],
                )
                records.append(rec)
                for _, cid in rows:
                    chunk_to_cluster[cid] = rec.cluster_id
            report.seconds_assigning += time.perf_counter() - t0
            await self._profile_kb(safe_tenant, kb.kb_id, readers)
            built[kb.kb_id] = records
            report.per_kb[kb.kb_id] = {"chunks": seen, "clusters": len(records)}
            report.chunks_clustered += seen
            report.clusters_built += len(records)

        t0 = time.perf_counter()
        llm_gen = getattr(self.kg_extractor, "generate_text_sync", None)
        use_llm = bool(
            summarize_with_llm and llm_gen and getattr(self.kg_extractor, "use_live_llm", False)
        )
        sem = asyncio.Semaphore(self.llm_concurrency)

        async def _summarize(rec: ChunkClusterRecord, texts: list[str]) -> None:
            rec.label = ", ".join(top_terms(texts, 5))
            rec.summary = f"{rec.size} similar passages about: {rec.label}"
            if use_llm and texts:
                async with sem:
                    out = await asyncio.to_thread(
                        llm_gen,
                        "In at most two sentences, say what these passages have in common. "
                        "Describe the topic; do not quote the passages.\n"
                        + "\n".join(f"- {t[:400]}" for t in texts),
                        "You label clusters of related enterprise knowledge-base passages.",
                    )
                if out:
                    report.llm_summary_calls += 1
                    rec.summary = out.strip()[:600]

        all_records = [r for recs in built.values() for r in recs]
        for start in range(0, len(all_records), 50):
            batch = all_records[start : start + 50]
            wanted = [cid for r in batch for cid in r.member_chunk_ids[:6]]
            texts_by_id = {
                c.chunk_id: c.text
                for c in await self.vector_store.fetch_chunks_by_ids(safe_tenant, wanted)
            }
            await asyncio.gather(
                *[
                    _summarize(
                        r,
                        [texts_by_id[c] for c in r.member_chunk_ids[:6] if texts_by_id.get(c)],
                    )
                    for r in batch
                ]
            )
        report.seconds_labeling = time.perf_counter() - t0

        if chunk_to_cluster and await self.graph_store.count_entities(safe_tenant):
            counts: dict[str, Counter[str]] = {}
            for ent in (await self.graph_store.get_all_entities(safe_tenant)).values():
                for cid in ent.source_chunk_ids:
                    if (cl := chunk_to_cluster.get(cid)) is not None:
                        counts.setdefault(cl, Counter())[ent.entity_id] += 1
            for rec in all_records:
                rec.top_entity_ids = [
                    e for e, _ in counts.get(rec.cluster_id, Counter()).most_common(10)
                ]

        for kb_id, records in built.items():
            await self.graph_store.replace_chunk_clusters(safe_tenant, kb_id, records)
        await self.topics_changed(safe_tenant)
        if safe_tenant != SHARED_TENANT_ID and not kb_ids:
            shared_clusters = await self.graph_store.list_chunk_clusters(
                SHARED_TENANT_ID, include_shared=False
            )
            self._prime_cluster_cache(safe_tenant, [*all_records, *shared_clusters])
        report.kbs_clustered = len(built)
        report.seconds_total = round(time.perf_counter() - t_all, 2)
        return report

    async def update_chunk_clusters(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
    ) -> ChunkClusterBuildReport:
        safe_tenant, _ = self.security.enforce_principal(tenant_id, required_role="writer")
        t_all = time.perf_counter()
        if self._ingestion is not None:
            await self._ingestion.hydrate_from_registered_legacy_kbs(
                tenant_id=safe_tenant, kb_ids=kb_ids
            )
        report = ChunkClusterBuildReport(tenant_id=safe_tenant)
        by_kb: dict[str, list[ChunkClusterRecord]] = {}
        for rec in await self.graph_store.list_chunk_clusters(safe_tenant, kb_ids=kb_ids):
            by_kb.setdefault(rec.kb_id, []).append(rec)
        np = _np()
        for kb in await self.vector_store.list_registered_kbs(tenant_id=safe_tenant):
            recs = by_kb.get(kb.kb_id)
            if not recs or (kb_ids and kb.kb_id not in kb_ids):
                continue
            # A group whose passages have no reader in common any more (see `resync_cluster_acls`) is hidden from
            # everybody: its passages are put into groups again
            recs = [r for r in recs if r.acl_groups != ["__no_shared_acl__"]]
            if not recs:
                sub = await self.rebuild_chunk_clusters(safe_tenant, kb_ids=[kb.kb_id])
                report.kbs_retrained.append(kb.kb_id)
                report.clusters_built += sub.clusters_built
                continue
            sig_of = {r.cluster_id: ",".join(sorted(g.lower() for g in r.acl_groups)) for r in recs}
            known = {m for r in recs for m in r.member_chunk_ids}
            centroids = normalize_rows([r.centroid for r in recs])
            sums = centroids * np.array([[max(r.size, 1)] for r in recs], dtype=np.float32)
            joined: dict[int, list[str]] = {}
            homeless: dict[str, list[tuple[str, list[float]]]] = {}
            seen: set[str] = set()
            readers: dict[str, list[str]] = {}
            async for ids, vecs, acls in self.vector_store.iter_kb_vectors(kb):
                seen.update(ids)
                readers.update(zip(ids, acls))
                fresh = [j for j, cid in enumerate(ids) if cid not in known]
                if not fresh:
                    continue
                unit = normalize_rows([vecs[j] for j in fresh])
                scores = unit @ centroids.T
                for row, j in enumerate(fresh):
                    sig = ",".join(sorted({str(g).lower() for g in acls[j]})) or "public"
                    allowed = [i for i, r in enumerate(recs) if sig_of[r.cluster_id] == sig]
                    if not allowed:
                        homeless.setdefault(sig, []).append((ids[j], vecs[j]))
                        continue
                    best = allowed[int(scores[row, allowed].argmax())]
                    joined.setdefault(best, []).append(ids[j])
                    sums[best] += unit[row]
            added = sum(len(v) for v in joined.values()) + sum(len(v) for v in homeless.values())
            removed = len(known - seen)
            profiles = await self.vector_store.list_kb_profiles(safe_tenant, kb.kb_id)
            if not profiles:  # topic groups from before the word statistics
                await self._profile_kb(safe_tenant, kb.kb_id, readers)
            elif added:  # what was removed stays counted until the KB is grouped anew
                fresh_words = await self._count_words(safe_tenant, kb.kb_id, {c: g for c, g in readers.items() if c not in known})
                await self.vector_store.replace_kb_profiles(safe_tenant, kb.kb_id, add_passages(profiles, fresh_words))
            if not added and not removed:
                continue
            moved = normalize_rows(sums)
            kept: list[ChunkClusterRecord] = []
            for i, rec in enumerate(recs):
                members = [m for m in rec.member_chunk_ids if m in seen] + joined.get(i, [])
                if not members:
                    continue
                rec.changes_since_training += len(joined.get(i, [])) + (
                    rec.size - (len(members) - len(joined.get(i, [])))
                )
                rec.member_chunk_ids = members
                rec.size = len(members)
                if rec.medoid_chunk_id not in seen:
                    rec.medoid_chunk_id = members[0]
                if i in joined:
                    rec.centroid = [round(float(x), 5) for x in moved[i]]
                rec.updated_at = utc_now_iso()
                kept.append(rec)
            for sig, rows in homeless.items():
                ids_new = [cid for cid, _ in rows]
                texts = [
                    c.text
                    for c in await self.vector_store.fetch_chunks_by_ids(
                        safe_tenant, ids_new[:6]
                    )
                ]
                label = ", ".join(top_terms([t for t in texts if t], 5))
                kept.append(
                    ChunkClusterRecord(
                        cluster_id=f"cl::{kb.kb_id}::n{hashlib.sha1(ids_new[0].encode()).hexdigest()[:8]}::"
                        f"{hashlib.sha1(sig.encode()).hexdigest()[:6]}",
                        tenant_id=safe_tenant,
                        kb_id=kb.kb_id,
                        embedding_model_id=kb.embedding_model_id,
                        embedding_dim=len(rows[0][1]),
                        size=len(rows),
                        medoid_chunk_id=ids_new[0],
                        member_chunk_ids=ids_new,
                        centroid=[
                            round(float(x), 5)
                            for x in normalize_rows(
                                [np.mean(normalize_rows([v for _, v in rows]), axis=0)]
                            )[0]
                        ],
                        label=label,
                        summary=f"{len(rows)} similar passages about: {label}",
                        acl_groups=sig.split(","),
                        changes_since_training=len(rows),
                    )
                )
            report.chunks_added += added
            report.chunks_removed += removed
            total = sum(r.size for r in kept)
            if sum(r.changes_since_training for r in kept) > self.cluster_retrain_drift * max(
                total, 1
            ):
                sub = await self.rebuild_chunk_clusters(
                    safe_tenant,
                    kb_ids=[kb.kb_id],
                    target_cluster_size=max(5, round(total / max(len(kept), 1))),
                )
                report.kbs_retrained.append(kb.kb_id)
                report.clusters_built += sub.clusters_built
            else:
                live_ids = {r.cluster_id for r in kept}
                for r in kept:
                    r.neighbor_cluster_ids = [
                        n for n in r.neighbor_cluster_ids if n in live_ids
                    ]
                await self.graph_store.replace_chunk_clusters(safe_tenant, kb.kb_id, kept)
                report.clusters_built += len(kept)
            report.kbs_clustered += 1
            report.chunks_clustered += total
            report.per_kb[kb.kb_id] = {"chunks": total, "added": added, "removed": removed}
        await self.topics_changed(safe_tenant)
        report.seconds_total = round(time.perf_counter() - t_all, 2)
        return report

    async def submit_chunk_cluster_job(
        self,
        tenant_id: str = "enterprise_default",
        kb_ids: list[str] | None = None,
        target_cluster_size: int = 50,
        summarize_with_llm: bool = False,
        incremental: bool = False,
    ) -> SyncJobRecord:
        if self._ingestion is None:
            raise RuntimeError("Background job submission requires an attached IngestionAndBuildContract.")

        return await self._ingestion.jobs.submit(
            tenant_id,
            "clusters",
            {
                "kb_ids": kb_ids,
                "target_cluster_size": target_cluster_size,
                "summarize_with_llm": summarize_with_llm,
                "incremental": incremental,
            },
        )

    async def run_cluster_job(self, job: SyncJobRecord) -> int:
        p = job.params
        rep = await (
            self.update_chunk_clusters(job.tenant_id, p.get("kb_ids"))
            if p.get("incremental")
            else self.rebuild_chunk_clusters(
                job.tenant_id, p.get("kb_ids"), p.get("target_cluster_size", 50), bool(p.get("summarize_with_llm"))
            )
        )
        return rep.chunks_clustered

    async def _load_profiles(self, tenant_id: str) -> dict[str, list[KBProfile]]:
        await self._drop_old_topics(tenant_id)
        async with self._loading.setdefault(("words", tenant_id), asyncio.Lock()):  # one loads, the others wait for it
            cached = self._profile_cache.get(tenant_id)
            if cached and (time.monotonic() - cached[0]) < self.cluster_cache_ttl_sec:
                return cached[1]
            out: dict[str, list[KBProfile]] = {}
            for p in await self.vector_store.list_kb_profiles(tenant_id, include_shared=True):
                out.setdefault(p.kb_id, []).append(p)
            self._profile_cache[tenant_id] = (time.monotonic(), out)
            return out

    async def _word_counts(self, tenant_id: str, query: str, caller_acl_groups: list[str] | None = None) -> WordCounts | None:
        profiles = await self._load_profiles(tenant_id)
        return count_words(query, (p for ps in profiles.values() for p in ps if _is_acl_allowed(p.acl_groups, caller_acl_groups)))

    @staticmethod
    def _same_size(q: Any, matrix: Any, model_id: str) -> bool:
        """A table registered with the wrong model must not stop the search in all others."""
        if matrix.shape[1] == len(q):
            return True
        logger.warning(
            "Topic groups of model '%s' have vectors of %d numbers, but the model makes %d: they are left out. "
            "Check the registration of these KBs.", model_id, matrix.shape[1], len(q),
        )
        return False

    async def _match_kbs(
        self, tenant_id: str, query: str, caller_acl_groups: list[str] | None, among: set[str] | None = None
    ) -> tuple[list[dict[str, float]], dict[str, str], dict[str, list[tuple[str, int]]]]:
        """
        Three rankings of the KBs, made from statistics without a search: by nearest topic group, by words, and
        by pairs of words. Also the label of the nearest topic, and the pairs found, of each KB.
        """
        clusters, groups = await self._load_chunk_clusters(tenant_id)
        np = _np()
        topics: dict[str, float] = {}
        labels: dict[str, str] = {}
        for (model_id, dim), (idxs, matrix) in groups.items():
            q = normalize_rows([await run_blocking(self.model_router.embed_query_for_model, query, model_id, dim)])[0]
            if not self._same_size(q, matrix, model_id):
                continue
            order: list[str] = []
            for j in np.argsort(-(matrix @ q)):
                c = clusters[idxs[int(j)]]
                if c.kb_id in labels or (among is not None and c.kb_id not in among) or not _is_acl_allowed(c.acl_groups, caller_acl_groups):
                    continue
                labels[c.kb_id] = c.label
                order.append(c.kb_id)
            # Similarities of two embedding models cannot be compared, so the place within the model counts
            topics.update({kb: -place / len(order) for place, kb in enumerate(order)})
        profiles = {
            kb: allowed
            for kb, ps in (await self._load_profiles(tenant_id)).items()
            if (among is None or kb in among) and (allowed := [p for p in ps if _is_acl_allowed(p.acl_groups, caller_acl_groups)])
        }
        words, pairs, found = await run_blocking(rank_by_words, query, profiles)
        return [topics, words, pairs], labels, found

    async def _route_existing_kbs(
        self, tenant_id: str, query: str, kbs: list[Any], caller_acl_groups: list[str] | None = None
    ) -> list[Any]:
        """With more source tables than the limit, only those that fit the question best. A KB without topic groups is always searched."""
        limit = self.fanout_max_kbs
        if limit <= 0 or len(kbs) <= limit:
            return kbs
        # Without topics (the graph is gone) the words of a KB still tell whether it fits
        clustered = {c.kb_id for c in (await self._load_chunk_clusters(tenant_id))[0]} | set(await self._load_profiles(tenant_id))
        candidates = {kb.kb_id for kb in kbs if kb.kb_id in clustered}
        rankings, _, _ = await self._match_kbs(tenant_id, query, caller_acl_groups, candidates)
        fused = fuse_ranks((r, 1.0) for r in rankings)
        keep = set(sorted(fused, key=lambda kb: (-fused[kb], kb))[:limit])
        return [kb for kb in kbs if kb.kb_id in keep or kb.kb_id not in clustered]

    def _prime_cluster_cache(
        self, tenant_id: str, clusters: list[ChunkClusterRecord]
    ) -> tuple[list[ChunkClusterRecord], dict[Any, Any]]:
        groups: dict[Any, Any] = {}
        by_space: dict[tuple[str, int], list[int]] = {}
        for i, c in enumerate(clusters):
            by_space.setdefault((c.embedding_model_id, c.embedding_dim), []).append(i)
        for space, idxs in by_space.items():
            groups[space] = (idxs, normalize_rows([clusters[i].centroid for i in idxs]))
        self._cluster_cache[tenant_id] = (
            time.monotonic(),
            clusters,
            groups,
            {c.kb_id for c in clusters},
        )
        return clusters, groups

    async def _load_chunk_clusters(
        self, tenant_id: str
    ) -> tuple[list[ChunkClusterRecord], dict[Any, Any]]:
        await self._drop_old_topics(tenant_id)
        async with self._loading.setdefault(("topics", tenant_id), asyncio.Lock()):
            cached = self._cluster_cache.get(tenant_id)
            if cached and (time.monotonic() - cached[0]) < self.cluster_cache_ttl_sec:
                return cached[1], cached[2]
            reads = getattr(self.rag_engine, "graph_store", None)
            if not getattr(reads, "gone", False):
                try:
                    clusters = await self.graph_store.list_chunk_clusters(tenant_id, include_shared=True)
                    return self._prime_cluster_cache(tenant_id, clusters)
                except Exception as exc:
                    if not store_is_gone(exc):
                        raise
                    if isinstance(reads, GraphReads):
                        reads.note_gone(exc)
            if (noted := graph_missing.get()) is not None:
                noted.append("topics")
            return (cached[1], cached[2]) if cached else ([], {})

    def _record_route_latency(self, route_name: str, latency_ms: float) -> None:
        key = str(route_name).strip().upper() or "UNKNOWN"
        buf = self._route_latencies_ms.get(key)
        if buf is None:
            buf = deque(maxlen=256)
            self._route_latencies_ms[key] = buf
        buf.append(float(latency_ms))
        budget = self.route_latency_budgets_ms.get(key)
        if budget is not None and latency_ms > budget:
            self._route_budget_breaches[key] = self._route_budget_breaches.get(key, 0) + 1

    def get_route_latency_stats(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        all_routes = sorted(
            set(self.route_latency_budgets_ms.keys()) | set(self._route_latencies_ms.keys())
        )
        for r_key in all_routes:
            samples = sorted(self._route_latencies_ms.get(r_key, ()))
            budget = self.route_latency_budgets_ms.get(r_key)
            breaches = self._route_budget_breaches.get(r_key, 0)
            if not samples:
                out[r_key] = {
                    "count": 0,
                    "p50_ms": None,
                    "p95_ms": None,
                    "budget_p95_ms": budget,
                    "budget_breaches_total": breaches,
                    "within_budget": True,
                }
                continue
            n = len(samples)
            p50 = round(samples[max(0, int(0.50 * (n - 1)))], 2)
            p95 = round(samples[max(0, int(0.95 * (n - 1)))], 2)
            out[r_key] = {
                "count": n,
                "p50_ms": p50,
                "p95_ms": p95,
                "budget_p95_ms": budget,
                "budget_breaches_total": breaches,
                "within_budget": True if budget is None else (p95 <= budget),
            }
        return out

    async def warmup(
        self,
        tenant_ids: Sequence[str] | None = None,
        max_auto_tenants: int = 10,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._warmup_in_progress = True
        self._warmup_error = None
        try:
            model_timings = await run_blocking(self.model_router.warmup_registered_models)
            targets: list[str] = []
            if tenant_ids is not None:
                p = get_current_principal()
                for raw_tid in tenant_ids:
                    if not raw_tid or not raw_tid.strip():
                        continue
                    safe_t, _ = self.security.enforce_principal(
                        raw_tid.strip(), required_role="reader"
                    )
                    if safe_t not in targets:
                        targets.append(safe_t)
                    if p is not None and not p.is_platform_admin:
                        break
            else:
                env_tenants = [
                    t.strip()
                    for t in os.getenv("KG_FABRIC_WARMUP_TENANTS", "").split(",")
                    if t.strip()
                ]
                if env_tenants:
                    targets = env_tenants[: max(1, max_auto_tenants)]
                else:
                    p = get_current_principal()
                    if p is not None and not p.is_platform_admin and p.tenant_id:
                        targets = [p.tenant_id]
                    else:
                        kbs = await self.vector_store.list_registered_kbs(tenant_id=None)
                        discovered = sorted(
                            {
                                kb.tenant_id
                                for kb in kbs
                                if kb.tenant_id and kb.tenant_id != SHARED_TENANT_ID
                            }
                        )
                        targets = discovered[: max(1, max_auto_tenants)]

            tenant_clusters: dict[str, int] = {}
            for tid in targets:
                clusters, _ = await self._load_chunk_clusters(tid)
                await self._load_profiles(tid)
                tenant_clusters[tid] = len(clusters)

            report = {
                "ready": True,
                "warmed_at": utc_now_iso(),
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "models_warmed_ms": model_timings,
                "tenants_warmed": tenant_clusters,
                "total_clusters_cached": sum(tenant_clusters.values()),
            }
            self._last_warmup_report = report
            return report
        except Exception as exc:
            self._warmup_error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._warmup_in_progress = False

    async def databases_reachable(self) -> dict[str, bool]:
        """Asks PostgreSQL and the graph, at most every two seconds."""
        if self._databases_seen and time.monotonic() - self._databases_seen[0] < 2.0:
            return self._databases_seen[1]

        async def ok(store: Any) -> bool:
            try:
                await asyncio.wait_for(store.ping(), self.ping_timeout_sec)
                return True
            except Exception as exc:
                logger.warning("%s cannot be reached: %s: %s", type(store).__name__, type(exc).__name__, exc)
                return False

        postgres, graph = await asyncio.gather(ok(self.vector_store), ok(self.graph_store))
        self._databases_seen = (time.monotonic(), {"postgres": postgres, "graph": graph})
        return self._databases_seen[1]

    def get_readiness_status(self) -> dict[str, Any]:
        if self._warmup_in_progress:
            return {
                "ready": False,
                "status": "warming_up",
                "cached_cluster_tenants": sorted(self._cluster_cache.keys()),
                "last_warmup": self._last_warmup_report,
            }
        if self._warmup_error:
            return {
                "ready": False,
                "status": "warmup_failed",
                "error": self._warmup_error,
                "cached_cluster_tenants": sorted(self._cluster_cache.keys()),
                "last_warmup": self._last_warmup_report,
            }
        return {
            "ready": True,
            "status": "ready",
            "cached_cluster_tenants": sorted(self._cluster_cache.keys()),
            "cached_clusters_total": sum(len(v[1]) for v in self._cluster_cache.values()),
            "last_warmup": self._last_warmup_report,
            "route_latency_budgets_ms": dict(self.route_latency_budgets_ms),
        }

    # -------------------------------------------------------------------------
    # Granular Agentic Search Primitives & Telemetry
    # -------------------------------------------------------------------------

    async def search_chunk_clusters(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        kb_filter: list[str] | None = None,
        caller_acl_groups: list[str] | None = None,
        include_chunks: int = 0,
    ) -> list[dict[str, Any]]:
        safe_tenant, safe_acls = self.security.enforce_principal(tenant_id, caller_acl_groups)
        clusters, groups = await self._load_chunk_clusters(safe_tenant)
        scored: list[tuple[float, float, int]] = []
        for (model_id, dim), (idxs, matrix) in groups.items():
            q = normalize_rows(
                [await run_blocking(self.model_router.embed_query_for_model, query, model_id, dim)]
            )[0]
            if not self._same_size(q, matrix, model_id):
                continue
            sims = (matrix @ q).tolist()
            order = sorted(range(len(idxs)), key=lambda j: -sims[j])
            scored.extend((rank / len(idxs), sims[j], idxs[j]) for rank, j in enumerate(order))
        scored.sort(key=lambda t: (t[0], -t[1]))
        out: list[dict[str, Any]] = []
        for _, score, i in scored:
            c = clusters[i]
            if (kb_filter and c.kb_id not in kb_filter) or not _is_acl_allowed(
                c.acl_groups, safe_acls
            ):
                continue
            item = c.model_dump(exclude={"centroid", "member_chunk_ids"})
            item["score"] = round(float(score), 4)
            item["member_chunk_ids"] = c.member_chunk_ids[:20]
            if include_chunks > 0:
                item["chunks"] = [
                    {
                        "chunk_id": ch.chunk_id,
                        "kb_id": ch.kb_id,
                        "doc_id": ch.doc_id,
                        "text": ch.text,
                    }
                    for ch in await self.vector_store.fetch_chunks_by_ids(
                        safe_tenant,
                        c.member_chunk_ids[:include_chunks],
                        caller_acl_groups=safe_acls,
                    )
                ]
            out.append(item)
            if len(out) >= top_k:
                break
        return out

    async def discover_knowledge(
        self,
        tenant_id: str,
        query: str,
        top_k: int = 5,
        caller_acl_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        safe_tenant, safe_acls = self.security.enforce_principal(tenant_id, caller_acl_groups)
        t_disc0 = time.perf_counter()
        topics, entities, passages = await asyncio.gather(
            self.search_chunk_clusters(safe_tenant, query, top_k, caller_acl_groups=safe_acls),
            self.search_kg_entities(
                EntitySearchRequest(
                    tenant_id=safe_tenant,
                    query=query,
                    top_k=top_k,
                    caller_acl_groups=safe_acls,
                )
            ),
            self.search_vector_chunks(
                ChunkSearchRequest(
                    tenant_id=safe_tenant,
                    query=query,
                    top_k=top_k,
                    caller_acl_groups=safe_acls,
                )
            ),
            return_exceptions=True,
        )
        unavailable: dict[str, str] = {}
        parts: dict[str, list[Any]] = {}
        for name, res in (("topics", topics), ("entities", entities), ("passages", passages)):
            if isinstance(res, PermissionError):
                raise res
            if isinstance(res, BaseException):
                unavailable[name] = f"{type(res).__name__}: {res}"
                res = []
            parts[name] = res
        votes: Counter[str] = Counter()
        for place, p in enumerate(parts["passages"]):
            votes[p.kb_id] += 1.0 / (10 + place)  # type: ignore[assignment]
        rankings, labels, found = await self._match_kbs(safe_tenant, query, safe_acls)
        fused = fuse_ranks([*((r, 1.0) for r in rankings), (votes, 3.0)])
        hits: Counter[str] = Counter()
        hits.update(t["kb_id"] for t in parts["topics"])
        hits.update(kb for e in parts["entities"] for kb in e.source_kb_ids)
        hits.update(p.kb_id for p in parts["passages"])
        regs = {
            kb.kb_id: kb
            for kb in await self.vector_store.list_registered_kbs(
                tenant_id=safe_tenant, include_shared=True
            )
        }
        out_disc = {
            "tenant_id": safe_tenant,
            "query": query,
            "topics": [
                {
                    k: t[k]
                    for k in (
                        "cluster_id",
                        "kb_id",
                        "label",
                        "summary",
                        "size",
                        "score",
                        "medoid_chunk_id",
                    )
                }
                for t in parts["topics"]
            ],
            "entities": [e.model_dump(exclude={"acl_groups"}) for e in parts["entities"]],
            "passages": [
                p.model_dump(include={"chunk_id", "kb_id", "doc_id", "text", "rrf_score"})
                for p in parts["passages"]
            ],
            "knowledge_bases": [
                {
                    "kb_id": kb_id,
                    "hits": hits[kb_id],
                    "domain_tag": regs[kb_id].domain_tag,
                    "shared_across_tenants": regs[kb_id].shared_across_tenants,
                    "source_type": regs[kb_id].source_type.value,
                    "embedding_model_id": regs[kb_id].embedding_model_id,
                    "topic": labels.get(kb_id, ""),
                    "matched_terms": [{"term": t, "passages": n} for t, n in found.get(kb_id, [])[:5]],
                }
                for place, kb_id in enumerate(sorted(fused, key=lambda kb: (-fused[kb], kb)))
                if kb_id in regs and (place < max(top_k, 5) or hits[kb_id])
            ],
            "unavailable": unavailable,
        }
        self._record_route_latency(
            "DISCOVER_KNOWLEDGE", round((time.perf_counter() - t_disc0) * 1000.0, 2)
        )
        return out_disc

    async def search_vector_chunks(
        self, request: ChunkSearchRequest
    ) -> list[RetrievedChunkContext]:
        safe_tenant, safe_acls = self.security.enforce_principal(
            request.tenant_id, request.caller_acl_groups
        )
        t_v0 = time.perf_counter()
        q_vec = await run_blocking(
            self.embedding_provider.embed_text, request.query, self.canonical_dim
        )
        chunks = await self.vector_store.hybrid_search_chunks(
            tenant_id=safe_tenant,
            query_text=request.query,
            query_embedding=q_vec,
            top_k=request.top_k,
            kb_filter=request.kb_filter,
            domain_filter=request.domain_filter,
            caller_acl_groups=safe_acls,
        )
        reranked = self.reranker.rerank_chunks(request.query, chunks, top_k=request.top_k)
        self._record_route_latency(
            "VECTOR_CHUNK_SEARCH", round((time.perf_counter() - t_v0) * 1000.0, 2)
        )
        return reranked

    async def _resolve_seed_names_indexed(
        self,
        tenant_id: str,
        seed_entities: Sequence[str],
        include_quarantined: bool = True,
        caller_acl_groups: Sequence[str] | None = None,
    ) -> list[str]:
        resolved_ids: list[str] = []
        for seed in seed_entities:
            s_clean = seed.strip()
            if not s_clean:
                continue
            direct = await self.graph_store.get_entity_by_id(tenant_id, s_clean)
            if direct is not None and entity_for(direct, caller_acl_groups) is not None:
                if direct.entity_id not in resolved_ids:
                    resolved_ids.append(direct.entity_id)
                continue
            found = await self.graph_store.search_entities_indexed(
                tenant_id=tenant_id,
                query=s_clean,
                limit=5,
                include_quarantined=include_quarantined,
                caller_acl_groups=caller_acl_groups,
            )
            for ent in found:
                if ent.entity_id not in resolved_ids:
                    resolved_ids.append(ent.entity_id)
        return resolved_ids

    async def search_kg_entities(
        self, request: EntitySearchRequest
    ) -> list[EntitySearchMatch]:
        safe_tenant, safe_acls = self.security.enforce_principal(
            request.tenant_id, request.caller_acl_groups
        )
        q_lower = request.query.strip().lower()
        q_vec = await run_blocking(
            self.embedding_provider.embed_text, request.query, self.canonical_dim
        )

        candidates_by_id: dict[str, Any] = {}
        search_kw: dict[str, Any] = {}
        if request.domain_filter is not None:
            search_kw["domain_filter"] = request.domain_filter
        lexical_hits = await self.graph_store.search_entities_indexed(
            tenant_id=safe_tenant,
            query=request.query,
            ontology_class=request.ontology_class_filter,
            limit=max(request.top_k * 2, 20),
            include_quarantined=request.include_quarantined,
            caller_acl_groups=safe_acls,
            **search_kw,
        )
        for ent in lexical_hits:
            candidates_by_id[ent.entity_id] = ent

        vec_hits = await self.vector_store.search_similar_entities(
            tenant_id=safe_tenant,
            query_embedding=q_vec,
            top_k=max(request.top_k * 2, 16),
        )
        for sim_ent, _ in vec_hits:
            if sim_ent.entity_id not in candidates_by_id:
                full_ent = await self.graph_store.get_entity_by_id(
                    safe_tenant, sim_ent.entity_id
                )
                # The vector table knows no readers. Without the node itself, only a caller who may read all gets it
                ent = entity_for(full_ent, safe_acls) if full_ent else (sim_ent if safe_acls is None else None)
                if ent is None:
                    continue
                if (
                    not request.include_quarantined
                    and ent.governance_bucket != OntologyStatus.APPROVED
                ):
                    continue
                if (
                    request.ontology_class_filter
                    and ent.ontology_class.lower() != request.ontology_class_filter.lower()
                ):
                    continue
                if request.domain_filter and not domain_matches_filter(
                    ent.domain_path, request.domain_filter
                ):
                    continue
                candidates_by_id[ent.entity_id] = ent

        matches: list[EntitySearchMatch] = []
        for ent in candidates_by_id.values():
            names = [ent.canonical_name] + list(ent.aliases)
            lexical_boost = 0.0
            for n in names:
                nl = n.lower()
                if nl == q_lower:
                    lexical_boost = max(lexical_boost, 1.0)
                elif q_lower and (q_lower in nl or nl in q_lower):
                    lexical_boost = max(lexical_boost, 0.75)

            ent_vec = ent.embedding or await run_blocking(
                self.embedding_provider.embed_text,
                f"{ent.ontology_class} {ent.canonical_name}",
                self.canonical_dim,
            )
            vec_sim = max(0.0, cosine_similarity(q_vec, ent_vec))
            score = (
                round(0.65 * lexical_boost + 0.35 * vec_sim, 4)
                if lexical_boost > 0
                else round(vec_sim, 4)
            )

            if score >= 0.15 or lexical_boost > 0:
                matches.append(
                    EntitySearchMatch(
                        entity_id=ent.entity_id,
                        canonical_name=ent.canonical_name,
                        ontology_class=ent.ontology_class,
                        upper_category=ent.upper_category,
                        domain_path=ent.domain_path,
                        aliases=ent.aliases,
                        source_kb_ids=ent.source_kb_ids,
                        acl_groups=ent.acl_groups,
                        is_cross_kb_bridge=(len(ent.source_kb_ids) >= 2),
                        match_score=score,
                    )
                )

        matches.sort(key=lambda m: (-m.match_score, -len(m.source_kb_ids)))
        return matches[: request.top_k]

    async def get_entity_details(
        self,
        tenant_id: str,
        entity_id: str,
        caller_acl_groups: list[str] | None = None,
    ) -> dict[str, Any] | None:
        safe_tenant, safe_acls = self.security.enforce_principal(
            tenant_id, caller_acl_groups, required_role="reader"
        )
        ent = await self.graph_store.get_entity_by_id(safe_tenant, entity_id)
        ent = entity_for(ent, safe_acls) if ent is not None else None
        if ent is None:
            return None
        facts, bridges = await self.graph_store.expand_k_hop_subgraph(
            tenant_id=safe_tenant,
            seed_entity_ids=[ent.entity_id],
            max_hops=1,
            include_quarantined=True,
            caller_acl_groups=safe_acls,
        )
        return {
            "entity": ent.model_dump(exclude={"embedding"}),
            "is_cross_kb_bridge": len(ent.source_kb_ids) >= 2,
            "connected_facts": [f.model_dump() for f in facts],
            "cross_kb_bridge_entities": bridges,
        }

    async def traverse_entity_subgraph(
        self, request: SubgraphSearchRequest
    ) -> SubgraphSearchResponse:
        safe_tenant, safe_acls = self.security.enforce_principal(
            request.tenant_id, request.caller_acl_groups
        )
        resolved_ids = await self._resolve_seed_names_indexed(
            tenant_id=safe_tenant,
            seed_entities=request.seed_entities,
            include_quarantined=request.include_quarantined,
            caller_acl_groups=safe_acls,
        )

        facts, bridges = await self.graph_store.expand_k_hop_subgraph(
            tenant_id=safe_tenant,
            seed_entity_ids=resolved_ids,
            max_hops=request.max_hops,
            include_quarantined=request.include_quarantined,
            as_of_iso=request.as_of_iso,
            caller_acl_groups=safe_acls,
        )
        if request.predicate_filter:
            allowed_preds = {p.upper() for p in request.predicate_filter}
            facts = [f for f in facts if f.predicate.upper() in allowed_preds]

        return SubgraphSearchResponse(
            tenant_id=safe_tenant,
            resolved_seed_entity_ids=resolved_ids,
            cross_kb_bridge_entities=bridges,
            facts=facts,
        )

    async def search_ppr_subgraph(self, request: PPRSearchRequest) -> PPRSearchResponse:
        safe_tenant, safe_acls = self.security.enforce_principal(
            request.tenant_id, request.caller_acl_groups
        )
        self._metrics["ppr_searches_total"] += 1
        resolved_ids = await self._resolve_seed_names_indexed(
            tenant_id=safe_tenant,
            seed_entities=request.seed_entities,
            include_quarantined=False,
            caller_acl_groups=safe_acls,
        )
        ego_entities, ego_edges = await self.graph_store.fetch_ego_subgraph(
            tenant_id=safe_tenant,
            seed_entity_ids=resolved_ids,
            max_hops=3,
            include_quarantined=False,
            as_of_iso=request.as_of_iso,
            caller_acl_groups=safe_acls,
        )
        return self.graph_analytics.search_ppr_subgraph(
            tenant_id=safe_tenant,
            entities=ego_entities,
            edges=ego_edges,
            seed_entity_ids=resolved_ids,
            top_k_facts=request.top_k_facts,
            alpha=request.alpha,
            as_of_iso=request.as_of_iso,
            caller_acl_groups=safe_acls,
        )

    async def query_global_communities(
        self, request: GlobalCommunitySearchRequest
    ) -> GlobalCommunitySearchResponse:
        safe_tenant, safe_acls = self.security.enforce_principal(
            request.tenant_id, request.caller_acl_groups
        )
        self._metrics["global_searches_total"] += 1
        persisted = await self.vector_store.load_community_summaries(
            safe_tenant, include_shared=True
        )
        if communities_are_current(persisted, safe_tenant):
            return await run_blocking(
                lambda: self.graph_analytics.query_persisted_communities(
                    tenant_id=safe_tenant,
                    query=request.query,
                    persisted_communities=persisted,
                    top_k_communities=request.top_k_communities,
                    caller_acl_groups=safe_acls,
                )
            )
        all_entities = await self.graph_store.get_all_entities(safe_tenant)
        all_edges = await self.graph_store.get_all_edges(safe_tenant, active_only=True)
        built_comms, eng = self.graph_analytics.detect_communities_and_summarize(
            tenant_id=safe_tenant,
            entities=all_entities,
            edges=all_edges,
            caller_acl_groups=None,
        )
        if built_comms:
            await self.vector_store.save_community_summaries(safe_tenant, built_comms)
        return await run_blocking(
            lambda: self.graph_analytics.query_persisted_communities(
                tenant_id=safe_tenant,
                query=request.query,
                persisted_communities=built_comms,
                top_k_communities=request.top_k_communities,
                caller_acl_groups=safe_acls,
                engine_used=eng,
            )
        )

    async def run_eval_suite(
        self, tenant_id: str, cases: Sequence[EvalTestCase], service_handle: Any = None
    ) -> EvalSuiteReport:
        safe_tenant, _ = self.security.enforce_principal(tenant_id)
        return await GraphRAGEvaluationHarness.evaluate_suite(
            service=service_handle or self, tenant_id=safe_tenant, cases=cases
        )

    async def audit_kg_quality(
        self,
        tenant_id: str = "enterprise_default",
        sample_size_faithfulness: int = 25,
        use_llm_judge: bool = False,
        service_handle: Any = None,
    ) -> KGQualityScorecardReport:
        required_role = "writer" if use_llm_judge else "reader"
        safe_tenant, safe_acls = self.security.enforce_principal(tenant_id, required_role=required_role)
        self._metrics["quality_audits_total"] += 1
        report = await KGQualityAuditor.audit_tenant(
            service=service_handle or self,
            tenant_id=safe_tenant,
            sample_size_faithfulness=sample_size_faithfulness,
            use_llm_judge=use_llm_judge,
            caller_acl_groups=safe_acls,
        )
        if safe_acls is None:  # the score of the whole graph, not of the part one person sees
            self._last_quality_scores[safe_tenant] = report.overall_score
        return report

    @staticmethod
    def _resolve_seed_names_to_ids(
        all_entities: dict[str, Any], seed_entities: Sequence[str]
    ) -> list[str]:
        resolved_ids: list[str] = []
        for seed in seed_entities:
            s_clean = seed.strip()
            if s_clean in all_entities:
                if s_clean not in resolved_ids:
                    resolved_ids.append(s_clean)
                continue
            s_lower = s_clean.lower()
            for eid, ent in all_entities.items():
                names = [ent.canonical_name.lower()] + [a.lower() for a in ent.aliases]
                if s_lower in names or any(s_lower in n for n in names):
                    if eid not in resolved_ids:
                        resolved_ids.append(eid)
        return resolved_ids

    @staticmethod
    def validate_readonly_opencypher(cypher_query: str) -> None:
        forbidden = re.compile(
            r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL)\b",
            re.I,
        )
        m = forbidden.search(cypher_query)
        if m:
            raise ValueError(
                f"Mutating OpenCypher keyword '{m.group(1)}' is forbidden on read-only search endpoint."
            )

    async def execute_readonly_opencypher(
        self, request: ReadOnlyCypherSearchRequest
    ) -> ReadOnlyCypherSearchResponse:
        self.security.require_platform_admin()
        safe_tenant, _ = self.security.enforce_principal(
            request.tenant_id, required_role="admin"
        )
        self.validate_readonly_opencypher(request.cypher_query)
        if re.search(r"tenant_id\s*[:=]\s*['\"]", request.cypher_query, re.I):
            raise ValueError(
                "Hardcoded literal tenant_id is forbidden in OpenCypher; bind $tenant_id parameter instead."
            )
        params = {**request.params, "tenant_id": safe_tenant}
        rows = await self.graph_store.execute_opencypher(
            tenant_id=safe_tenant,
            cypher_query=request.cypher_query,
            params=params,
        )
        return ReadOnlyCypherSearchResponse(
            tenant_id=safe_tenant,
            cypher_query=request.cypher_query,
            rows=rows,
            row_count=len(rows),
        )

    def get_metrics_snapshot(self, tenant_id: str | None = None) -> dict[str, Any]:
        if tenant_id is not None:
            scores = (
                {tenant_id: self._last_quality_scores[tenant_id]}
                if tenant_id in self._last_quality_scores
                else {}
            )
        else:
            scores = dict(self._last_quality_scores)
        ing_counts = (
            self._ingestion.get_operational_counts()
            if self._ingestion is not None
            else {
                "builds_total": 0,
                "sync_jobs_cached": 0,
                "dlq_records_cached": 0,
            }
        )
        worker_status = (
            self._ingestion.sync_worker_status()
            if self._ingestion is not None
            else {"running": False, "interval_sec": 300.0, "last_cycle": None}
        )
        return {
            **self._metrics,
            "source_search_failures_total": getattr(self.vector_store, "source_search_failures_total", 0),
            "builds_total": ing_counts["builds_total"],
            "dlq_total": ing_counts["dlq_records_cached"],
            "sync_jobs_cached": ing_counts["sync_jobs_cached"],
            "dlq_records_cached": ing_counts["dlq_records_cached"],
            "sync_worker": worker_status,
            "readiness": self.get_readiness_status(),
            "route_latency_stats": self.get_route_latency_stats(),
            "last_quality_scores": scores,
            "pii_redaction_audit_counts": dict(self.pii_redactor.counts),
        }

    def get_prometheus_metrics_text(self, tenant_id: str | None = None) -> str:
        snap = self.get_metrics_snapshot(tenant_id=tenant_id)
        lines = [
            "# HELP kg_fabric_queries_total Total GraphRAG queries processed",
            "# TYPE kg_fabric_queries_total counter",
            f"kg_fabric_queries_total {snap['queries_total']}",
            "# HELP kg_fabric_ppr_searches_total Total HippoRAG PPR subgraph searches",
            "# TYPE kg_fabric_ppr_searches_total counter",
            f"kg_fabric_ppr_searches_total {snap['ppr_searches_total']}",
            "# HELP kg_fabric_global_searches_total Total Leiden global community searches",
            "# TYPE kg_fabric_global_searches_total counter",
            f"kg_fabric_global_searches_total {snap['global_searches_total']}",
            "# HELP kg_fabric_answerability_checks_total Total pre-flight answerability checks",
            "# TYPE kg_fabric_answerability_checks_total counter",
            f"kg_fabric_answerability_checks_total {snap['answerability_checks_total']}",
            "# HELP kg_fabric_quality_audits_total Total KG quality scorecard audits run",
            "# TYPE kg_fabric_quality_audits_total counter",
            f"kg_fabric_quality_audits_total {snap['quality_audits_total']}",
            "# HELP kg_fabric_concept_misses_total Questions that no concept answered",
            "# TYPE kg_fabric_concept_misses_total counter",
            f"kg_fabric_concept_misses_total {snap['concept_misses_total']}",
            "# HELP kg_fabric_unanswerable_total Questions refused for lack of evidence",
            "# TYPE kg_fabric_unanswerable_total counter",
            f"kg_fabric_unanswerable_total {snap['unanswerable_total']}",
            "# HELP kg_fabric_source_search_failures_total Source tables that could not be searched",
            "# TYPE kg_fabric_source_search_failures_total counter",
            f"kg_fabric_source_search_failures_total {snap['source_search_failures_total']}",
            "# HELP kg_fabric_query_miss_log_failures_total Concept misses that could not be stored",
            "# TYPE kg_fabric_query_miss_log_failures_total counter",
            f"kg_fabric_query_miss_log_failures_total {snap['query_miss_log_failures_total']}",
            "# HELP kg_fabric_dlq_records_cached Current DLQ failed chunk count",
            "# TYPE kg_fabric_dlq_records_cached gauge",
            f"kg_fabric_dlq_records_cached {snap['dlq_records_cached']}",
            "# HELP kg_fabric_sync_worker_running Whether background incremental sync worker is active",
            "# TYPE kg_fabric_sync_worker_running gauge",
            f"kg_fabric_sync_worker_running {1 if snap['sync_worker']['running'] else 0}",
            "# HELP kg_fabric_ready Whether service warmup and readiness checks have completed",
            "# TYPE kg_fabric_ready gauge",
            f"kg_fabric_ready {1 if snap['readiness']['ready'] else 0}",
        ]
        route_stats = snap.get("route_latency_stats", {})
        if route_stats:
            lines.append(
                "# HELP kg_fabric_route_p95_ms Rolling p95 retrieval latency in milliseconds by route"
            )
            lines.append("# TYPE kg_fabric_route_p95_ms gauge")
            lines.append(
                "# HELP kg_fabric_route_budget_p95_ms Configured p95 latency budget in milliseconds by route"
            )
            lines.append("# TYPE kg_fabric_route_budget_p95_ms gauge")
            lines.append(
                "# HELP kg_fabric_route_budget_breaches_total Total queries exceeding the route latency budget"
            )
            lines.append("# TYPE kg_fabric_route_budget_breaches_total counter")
            for r_name, r_info in sorted(route_stats.items()):
                if r_info.get("p95_ms") is not None:
                    lines.append(f'kg_fabric_route_p95_ms{{route="{r_name}"}} {r_info["p95_ms"]}')
                if r_info.get("budget_p95_ms") is not None:
                    lines.append(
                        f'kg_fabric_route_budget_p95_ms{{route="{r_name}"}} {r_info["budget_p95_ms"]}'
                    )
                lines.append(
                    f'kg_fabric_route_budget_breaches_total{{route="{r_name}"}} {r_info["budget_breaches_total"]}'
                )
        if snap["last_quality_scores"]:
            lines.append(
                "# HELP kg_fabric_quality_score Latest 0-100 KG & Ontology quality scorecard by tenant"
            )
            lines.append("# TYPE kg_fabric_quality_score gauge")
            for tid, score in sorted(snap["last_quality_scores"].items()):
                safe_tid = tid.replace('"', '\\"')
                lines.append(f'kg_fabric_quality_score{{tenant_id="{safe_tid}"}} {score}')
        return "\n".join(lines) + "\n"

    async def get_enterprise_telemetry(
        self, tenant_id: str = "enterprise_default"
    ) -> dict[str, Any]:
        kbs = await self.vector_store.list_registered_kbs(tenant_id=tenant_id)
        entities = await self.graph_store.get_all_entities(tenant_id)
        all_edges = await self.graph_store.get_all_edges(tenant_id, active_only=False)
        _, acls = self.security.enforce_principal(tenant_id)
        entities, all_edges = graph_for(entities, all_edges, acls)
        active_edges = [e for e in all_edges if e.t_invalid == "ACTIVE"]
        tbox = await self.governance.load_or_get_tbox(tenant_id)

        domains: dict[str, int] = {}
        dims: set[int] = set()
        for kb in kbs:
            domains[kb.domain_tag] = domains.get(kb.domain_tag, 0) + 1
            dims.add(kb.embedding_dim)

        cross_kb_entities = [
            e.canonical_name for e in entities.values() if len(e.source_kb_ids) >= 2
        ]
        ing_counts = (
            self._ingestion.get_operational_counts()
            if self._ingestion is not None
            else {"sync_jobs_cached": 0}
        )
        dlq_count = (
            len(self._ingestion.list_dlq_records(tenant_id))
            if self._ingestion is not None
            else 0
        )
        worker_status = (
            self._ingestion.sync_worker_status()
            if self._ingestion is not None
            else {"running": False, "interval_sec": 300.0, "last_cycle": None}
        )

        return {
            "tenant_id": tenant_id,
            "registered_kbs_count": len(kbs),
            "kb_domains_distribution": domains,
            "heterogeneous_embedding_dims_supported": sorted(dims),
            "tbox_version": tbox.version,
            "extraction_schema_epoch": tbox.extraction_schema_epoch,
            "approved_classes_count": sum(
                1 for c in tbox.classes.values() if c.status == OntologyStatus.APPROVED
            ),
            "quarantined_classes_count": sum(
                1
                for c in tbox.classes.values()
                if c.status == OntologyStatus.QUARANTINED_CANDIDATE
            ),
            "approved_relations_count": sum(
                1 for r in tbox.relations.values() if r.status == OntologyStatus.APPROVED
            ),
            "canonical_entities_count": len(entities),
            "cross_kb_bridge_entities_count": len(cross_kb_entities),
            "active_graph_edges_count": len(active_edges),
            "historical_superseded_edges_count": len(all_edges) - len(active_edges),
            "pii_engine_used": self.pii_redactor.engine_name,
            "pii_redaction_audit_counts": dict(self.pii_redactor.counts),
            "llm_extractor_backend": self.kg_extractor.extraction_backend,
            "llm_circuit_breaker_state": self.kg_extractor.circuit_breaker.state,
            "reranker_engine": self.reranker.engine_name,
            "docling_multimodal_available": MultimodalDocumentIngestor.docling_available(),
            "dlq_failed_chunks_count": dlq_count,
            "sync_jobs_tracked": ing_counts["sync_jobs_cached"],
            "sync_worker": worker_status,
            "readiness": self.get_readiness_status(),
            "route_latency_stats": self.get_route_latency_stats(),
        }
