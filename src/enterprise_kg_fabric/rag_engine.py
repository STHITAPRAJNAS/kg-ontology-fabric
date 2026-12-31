from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

from . import concept_flow
from .adapters.graph_stores import GraphReads, PropertyGraphStorePort
from .adapters.pgvector_store import PgVectorStorePort
from .adaptive_router import AdaptiveQueryRouter, PluggableCrossEncoderReranker
from .concept_models import ConceptRecord
from .concept_retrieval import concept_surface_variants, normalize_concept_surface
from .graph_analytics import GraphAnalyticsEngine, communities_are_current
from .source_records import entity_for
from .models import (
    EnterpriseCompiledTBox,
    EvidenceCitation,
    EvidenceItem,
    GraphRAGQueryRequest,
    GraphRAGQueryResponse,
    KGEntityNode,
    OntologyStatus,
    QueryRouteDecision,
    QueryRouteExplanation,
    domain_matches_filter,
)
from .vector_clustering import EmbeddingProvider, run_blocking


class EnterpriseHybridGraphRAGEngine:
    """
    LlamaIndex-powered Adaptive Hybrid GraphRAG Engine (`v0.2.0`):
      - Adaptive Query Router (`Adaptive-RAG`): routes between Factual Vector, Local Multi-Hop
        HippoRAG 2 PPR, Structured OpenCypher, and Microsoft GraphRAG Leiden Global Sensemaking.
      - ABAC Security Trimming (`caller_acl_groups`) enforced across pgvector + Neo4j/Neptune.
      - HippoRAG 2 Personalized PageRank (PPR) hub-damping over multi-hop subgraphs.
      - Pluggable Cross-Encoder Reranking over retrieved vector chunks.
      - N-ary Reified Claim Qualifiers rendered alongside provenance citations.
    """

    def __init__(
        self,
        vector_store: PgVectorStorePort,
        graph_store: PropertyGraphStorePort,
        embedding_provider: EmbeddingProvider,
        graph_analytics: GraphAnalyticsEngine | None = None,
        reranker: PluggableCrossEncoderReranker | None = None,
        canonical_dim: int = 256,
        llm_extractor: Any | None = None,
        answer_synthesizer: Any | None = None,
    ):
        self.vector_store = vector_store
        self.graph_store: Any = GraphReads(graph_store)
        self.embedding_provider = embedding_provider
        self.canonical_dim = canonical_dim
        self.graph_analytics = graph_analytics or GraphAnalyticsEngine(
            embedding_provider=embedding_provider, canonical_dim=canonical_dim
        )
        self.reranker = reranker or PluggableCrossEncoderReranker()
        self.llm_extractor = llm_extractor
        self.answer_synthesizer = answer_synthesizer

    async def synthesize_opencypher_async(
        self,
        query: str,
        tbox: EnterpriseCompiledTBox,
        seed_entities: list[KGEntityNode],
        allow_llm_plan: bool = False,
    ) -> tuple[str, dict[str, Any]]:
        """
        Optional LLM-assisted structured intent planning when `llm_extractor.use_live_llm=True`
        and `allow_llm_plan=True`.

        Security invariant: NEVER executes raw model-written Cypher strings on the shared graph!
        The LLM may ONLY propose a JSON `{predicate, entity_hint}` grounded in `tbox`, which is
        validated and compiled strictly into hardcoded `{tenant_id: $tenant_id}` templates.
        """
        matched_predicate: str | None = None
        primary_seed = seed_entities[0].canonical_name if seed_entities else ""

        if (
            allow_llm_plan
            and self.llm_extractor is not None
            and getattr(self.llm_extractor, "use_live_llm", False)
        ):
            gen_async = getattr(self.llm_extractor, "generate_text_async", None)
            if gen_async is not None:
                preds = list(tbox.relations.keys())[:30]
                seeds = [e.canonical_name for e in seed_entities[:5]]
                prompt = (
                    "Classify the graph lookup intent as strict JSON: "
                    '{"predicate": "UPPER_SNAKE_OR_EMPTY", "entity_hint": "entity_or_empty"}.\n'
                    f"Allowed Predicates: {preds}\nCandidate Entities: {seeds}\nQuestion: {query}"
                )
                import inspect

                plan_schema = {
                    "type": "object",
                    "properties": {
                        "predicate": {"type": "string"},
                        "entity_hint": {"type": "string"},
                    },
                    "required": ["predicate", "entity_hint"],
                    "additionalProperties": False,
                }
                sys_plan = "Return ONLY valid JSON with keys predicate and entity_hint."
                if "json_format" in inspect.signature(gen_async).parameters:
                    raw = await gen_async(prompt, sys_plan, json_format=plan_schema)
                else:
                    raw = await gen_async(prompt, sys_plan)
                if raw:
                    try:
                        import json as _json

                        brace_idx = raw.find("{")
                        if brace_idx >= 0:
                            plan, _ = _json.JSONDecoder().raw_decode(raw[brace_idx:])
                        else:
                            plan = _json.loads(raw)
                        cand_pred = str(plan.get("predicate", "")).strip()
                        if cand_pred:
                            resolved_p = tbox.resolve_predicate(cand_pred)
                            if resolved_p in tbox.relations:
                                matched_predicate = resolved_p
                        cand_ent = str(plan.get("entity_hint", "")).strip()
                        if cand_ent and not primary_seed:
                            primary_seed = cand_ent[:120]
                    except Exception:
                        pass

        if matched_predicate:
            return self._compile_safe_opencypher_template(
                tenant_id=tbox.tenant_id,
                matched_predicate=matched_predicate,
                primary_seed=primary_seed,
            )
        return self.synthesize_opencypher_from_query(query, tbox, seed_entities)

    @staticmethod
    def _compile_safe_opencypher_template(
        tenant_id: str,
        matched_predicate: str | None,
        primary_seed: str,
    ) -> tuple[str, dict[str, Any]]:
        if matched_predicate and primary_seed:
            cypher = (
                "MATCH (seed:Entity {tenant_id: $tenant_id}) "
                "WHERE seed.canonical_name = $entity_name OR toLower(seed.canonical_name) CONTAINS toLower($entity_name) "
                "WITH seed LIMIT 4 "
                "MATCH (seed)-[:KG_RELATION*0..2]-(s:Entity {tenant_id: $tenant_id})"
                "-[r:KG_RELATION]->(t:Entity {tenant_id: $tenant_id}) "
                "WHERE r.predicate = $predicate AND r.t_invalid = 'ACTIVE' "
                "RETURN DISTINCT s.canonical_name AS source, r.predicate AS predicate, "
                "t.canonical_name AS target, r.source_kb_ids AS source_kbs "
                "LIMIT 25"
            )
            return cypher, {
                "tenant_id": tenant_id,
                "predicate": matched_predicate,
                "entity_name": primary_seed,
            }
        if matched_predicate:
            cypher = (
                "MATCH (s:Entity {tenant_id: $tenant_id})-[r:KG_RELATION]->(t:Entity {tenant_id: $tenant_id}) "
                "WHERE r.predicate = $predicate AND r.t_invalid = 'ACTIVE' "
                "RETURN s.canonical_name AS source, r.predicate AS predicate, t.canonical_name AS target, r.source_kb_ids AS source_kbs "
                "LIMIT 25"
            )
            return cypher, {"tenant_id": tenant_id, "predicate": matched_predicate}
        cypher = (
            "MATCH (s:Entity {tenant_id: $tenant_id})-[r:KG_RELATION]->(t:Entity {tenant_id: $tenant_id}) "
            "WHERE r.t_invalid = 'ACTIVE' "
            "RETURN s.canonical_name AS source, r.predicate AS predicate, t.canonical_name AS target "
            "LIMIT 25"
        )
        return cypher, {"tenant_id": tenant_id, "entity_name": primary_seed}

    async def _synthesize_grounded_llm_answer(
        self,
        query: str,
        graph_facts: list[Any],
        chunk_contexts: list[Any],
        deterministic_fallback: str,
    ) -> str:
        """
        Optional grounded LLM answer synthesis with citations (`request.synthesize_with_llm=True`).
        Uses an injected `answer_synthesizer(query, graph_facts, chunk_contexts)` callback or
        `llm_extractor.generate_text_async(...)`, falling back cleanly to structured evidence.
        """
        if self.answer_synthesizer is not None:
            res = self.answer_synthesizer(query, graph_facts, chunk_contexts)
            if hasattr(res, "__await__"):
                res = await res
            if res:
                return str(res)
        if self.llm_extractor is not None and getattr(self.llm_extractor, "use_live_llm", False):
            gen_async = getattr(self.llm_extractor, "generate_text_async", None)
            if gen_async is not None:
                prompt = (
                    f"Answer the user question strictly using ONLY the verified Knowledge Graph facts "
                    f"and Vector KB evidence below. Cite exact KB IDs and entity names inline. "
                    f"Do not invent facts not present in the evidence.\n\n"
                    f"Question: {query}\n\nEvidence:\n{deterministic_fallback}"
                )
                out = await gen_async(
                    prompt,
                    "You are a grounded enterprise GraphRAG synthesizer. Every claim must cite provided evidence.",
                )
                if out:
                    return out
        return deterministic_fallback

    def synthesize_opencypher_from_query(
        self,
        query: str,
        tbox: EnterpriseCompiledTBox,
        seed_entities: list[KGEntityNode],
    ) -> tuple[str, dict[str, Any]]:
        """
        Synthesizes a 100% Neo4j & Amazon Neptune compatible parameterized OpenCypher query
        guided by the induced `EnterpriseCompiledTBox`.
        """
        q_lower = query.lower()
        matched_predicate: str | None = None

        if any(w in q_lower for w in ("compliance", "pci", "gdpr", "soc2", "governed", "regulated", "standard")):
            matched_predicate = "GOVERNED_BY"
        elif any(w in q_lower for w in ("cost center", "budget", "finops", "funded", "allocated", "owned")):
            matched_predicate = "OWNED_BY_PRIMARY"
        elif any(w in q_lower for w in ("region", "deployed", "hosted", "failover", "where")):
            matched_predicate = "DEPLOYED_IN_PRIMARY"
        elif any(w in q_lower for w in ("mitigated", "waf", "remediated", "control", "shield")):
            matched_predicate = "MITIGATED_BY_CONTROL"
        elif any(w in q_lower for w in ("cve", "vulnerability", "incident", "affects", "impacts")):
            matched_predicate = "AFFECTS_ASSET"
        elif any(w in q_lower for w in ("depend", "upstream", "downstream", "database", "aurora")):
            matched_predicate = "DEPENDS_ON"

        primary_seed = seed_entities[0].canonical_name if seed_entities else ""

        if matched_predicate and primary_seed:
            cypher = (
                "MATCH (seed:Entity {tenant_id: $tenant_id}) "
                "WHERE seed.canonical_name = $entity_name OR toLower(seed.canonical_name) CONTAINS toLower($entity_name) "
                "WITH seed LIMIT 4 "
                "MATCH (seed)-[:KG_RELATION*0..2]-(s:Entity {tenant_id: $tenant_id})"
                "-[r:KG_RELATION]->(t:Entity {tenant_id: $tenant_id}) "
                "WHERE r.predicate = $predicate AND r.t_invalid = 'ACTIVE' "
                "RETURN DISTINCT s.canonical_name AS source, r.predicate AS predicate, "
                "t.canonical_name AS target, r.source_kb_ids AS source_kbs "
                "LIMIT 25"
            )
            return cypher, {
                "tenant_id": tbox.tenant_id,
                "predicate": matched_predicate,
                "entity_name": primary_seed,
            }

        if matched_predicate:
            cypher = (
                "MATCH (s:Entity {tenant_id: $tenant_id})-[r:KG_RELATION]->(t:Entity {tenant_id: $tenant_id}) "
                "WHERE r.predicate = $predicate AND r.t_invalid = 'ACTIVE' "
                "RETURN s.canonical_name AS source, r.predicate AS predicate, t.canonical_name AS target, r.source_kb_ids AS source_kbs "
                "LIMIT 25"
            )
            return cypher, {"tenant_id": tbox.tenant_id, "predicate": matched_predicate}

        cypher = (
            "MATCH (s:Entity {tenant_id: $tenant_id})-[r:KG_RELATION]->(t:Entity {tenant_id: $tenant_id}) "
            "WHERE r.t_invalid = 'ACTIVE' "
            "RETURN s.canonical_name AS source, r.predicate AS predicate, t.canonical_name AS target "
            "LIMIT 25"
        )
        return cypher, {"tenant_id": tbox.tenant_id, "entity_name": primary_seed}

    async def query(
        self,
        request: GraphRAGQueryRequest,
        tbox: EnterpriseCompiledTBox,
        allow_llm_calls: bool = True,
    ) -> GraphRAGQueryResponse:
        """Concepts first, then the normal routes, then an honest "not enough evidence"."""
        t0 = time.perf_counter()
        if not request.use_concepts:
            return await self._query_routes(request, tbox, allow_llm_calls)
        found = await concept_flow.find_concepts(
            request, vector_store=self.vector_store, embedding_provider=self.embedding_provider
        )
        if not found.tenant_has_concepts:
            return await self._query_routes(request, tbox, allow_llm_calls)

        route_exp = (
            AdaptiveQueryRouter.explain_concept_route(request.query, [c.title for c in found.named])
            if request.as_of_iso is None
            else None
        )
        if route_exp is not None:
            evidence = concept_flow.concept_evidence(found.named, found.conflicts)
            if evidence:
                resp = GraphRAGQueryResponse(
                    query=request.query,
                    tenant_id=request.tenant_id,
                    tbox_version=tbox.version,
                    route_taken=route_exp.selected_route,
                    route_explanation=route_exp,
                    synthesized_answer=concept_flow.render_concept_answer(
                        request.query, found, evidence
                    ),
                    generated_opencypher_query="-- Answered from OKF concepts",
                    provenance_kbs_contributing=sorted(
                        {c.kb_id for it in evidence for c in it.citations if c.kb_id}
                    ),
                    evidence=evidence,
                    concepts=found.cards,
                    conflicts=found.conflicts,
                )
                return await self._finish(request, resp, allow_llm_calls, t0)

        resp = await self._query_routes(
            request.model_copy(update={"synthesize_with_llm": False}),
            tbox,
            allow_llm_calls,
            concept_seeds=found.named,
            source_pages=found.source_pages,
        )
        seeds = concept_flow.named_seed_surfaces(
            request.query, resp.seed_entities_matched, found.named
        )
        facts = concept_flow.graph_evidence(resp.graph_facts, seeds)
        chunks = concept_flow.chunk_evidence(request.query, resp.chunk_contexts, self.reranker)
        themes = [
            EvidenceItem(
                kind="community",
                text=str(c.get("summary") or c.get("title") or ""),
                citations=[EvidenceCitation(kb_id=str(k)) for k in c.get("contributing_kb_ids", [])],
            )
            for c in resp.community_summaries_used
        ]
        concepts = concept_flow.concept_evidence(found.named, found.conflicts)
        resp.evidence = [*concepts, *facts, *themes, *chunks]
        resp.concepts = found.cards
        resp.conflicts = found.conflicts
        resp.answerable = bool(facts or themes or chunks or resp.opencypher_results and seeds)
        if not resp.answerable:
            resp.synthesized_answer = ""
            resp.evidence = []
            resp.fallback_reason = concept_flow.INSUFFICIENT_EVIDENCE
        elif not found.named and not facts and not themes:
            resp.fallback_reason = concept_flow.NO_CONCEPT
        return await self._finish(request, resp, allow_llm_calls, t0)

    async def _entities_in_question(self, request: GraphRAGQueryRequest) -> list[KGEntityNode]:
        """What the question names, among what this caller may see. A table is also found by the last part of its name."""
        kw: dict[str, Any] = {} if request.domain_filter is None else {"domain_filter": request.domain_filter}
        q_lower = request.query.lower()
        out: dict[str, KGEntityNode] = {}
        for ent in await self.graph_store.search_entities_indexed(
            tenant_id=request.tenant_id, query=request.query, limit=12, include_quarantined=request.include_quarantined_overflow,
            caller_acl_groups=request.caller_acl_groups, **kw,
        ):
            names = [ent.canonical_name, *ent.aliases]
            names += [tail for n in names if "." in n and len(tail := n.rsplit(".", 1)[-1]) >= 4]
            if any(n.lower() in q_lower for n in names if len(n) >= 3):
                out.setdefault(ent.entity_id, ent)
        return list(out.values())

    async def query_related(
        self, request: GraphRAGQueryRequest, tbox: EnterpriseCompiledTBox, concepts: Sequence[ConceptRecord]
    ) -> GraphRAGQueryResponse:
        """Facts and passages around concepts that were already found. Makes no LLM call."""
        return await self._query_routes(request, tbox, allow_llm_calls=False, concept_seeds=concepts,
            source_pages=concept_flow.source_pages_of(concepts), pointer_weight=max(5.0, concept_flow.concept_weight()),  # the question is about them
        )

    async def _finish(
        self,
        request: GraphRAGQueryRequest,
        resp: GraphRAGQueryResponse,
        allow_llm_calls: bool,
        t0: float,
    ) -> GraphRAGQueryResponse:
        """Optional LLM answer. Sentences without a valid citation are removed."""
        if request.synthesize_with_llm and allow_llm_calls and resp.answerable and resp.evidence:
            gen = getattr(self.llm_extractor, "generate_text_async", None)
            if callable(gen) and getattr(self.llm_extractor, "use_live_llm", False):
                raw = await gen(
                    concept_flow.evidence_prompt(request.query, resp.evidence, resp.conflicts),
                    "You answer only from numbered evidence and cite it.",
                )
                cited = concept_flow.keep_cited_sentences(str(raw or ""), len(resp.evidence))
                if cited:
                    resp.synthesized_answer = cited
        resp.retrieval_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return resp

    async def _query_routes(
        self,
        request: GraphRAGQueryRequest,
        tbox: EnterpriseCompiledTBox,
        allow_llm_calls: bool = True,
        concept_seeds: Sequence[ConceptRecord] = (),
        source_pages: Sequence[tuple[str, str]] = (),
        pointer_weight: float | None = None,
    ) -> GraphRAGQueryResponse:
        t0 = time.perf_counter()
        if request.use_adaptive_routing:
            route_exp = AdaptiveQueryRouter.explain_route(
                request.query, as_of_iso=request.as_of_iso, tbox=tbox
            )
            route = route_exp.selected_route
        else:
            route = QueryRouteDecision.LOCAL_MULTIHOP_PPR
            route_exp = QueryRouteExplanation(
                selected_route=route,
                candidate_route=route,
                confidence=1.0,
                reason="Adaptive routing disabled by caller (use_adaptive_routing=False); pinned to LOCAL_MULTIHOP_PPR.",
                matched_signals=["explicit_pin:LOCAL_MULTIHOP_PPR"],
                route_scores={route.value: 1.0},
                fallback_applied=False,
                cost_tier="medium",
            )

        # Route A / DRIFT Priming: Microsoft GraphRAG Global Sensemaking via Persisted Communities
        drift_communities: list[Any] = []
        drift_global_header: str = ""
        if route in (QueryRouteDecision.GLOBAL_SENSEMAKING, QueryRouteDecision.HYBRID_DRIFT):
            persisted = await self.vector_store.load_community_summaries(
                request.tenant_id, include_shared=True
            )
            top_c = 4 if route == QueryRouteDecision.GLOBAL_SENSEMAKING else 3
            if communities_are_current(persisted, request.tenant_id):
                global_res = await run_blocking(lambda: self.graph_analytics.query_persisted_communities(
                    tenant_id=request.tenant_id,
                    query=request.query,
                    persisted_communities=persisted,
                    top_k_communities=top_c,
                    caller_acl_groups=request.caller_acl_groups,
                ))
            else:
                all_entities = await self.graph_store.get_all_entities(request.tenant_id)
                all_edges = await self.graph_store.get_all_edges(request.tenant_id, active_only=True)
                built_comms, eng = self.graph_analytics.detect_communities_and_summarize(
                    tenant_id=request.tenant_id,
                    entities=all_entities,
                    edges=all_edges,
                    caller_acl_groups=None,
                )
                if built_comms:
                    await self.vector_store.save_community_summaries(request.tenant_id, built_comms)
                global_res = await run_blocking(lambda: self.graph_analytics.query_persisted_communities(
                    tenant_id=request.tenant_id,
                    query=request.query,
                    persisted_communities=built_comms,
                    top_k_communities=top_c,
                    caller_acl_groups=request.caller_acl_groups,
                    engine_used=eng,
                ))

            if route == QueryRouteDecision.GLOBAL_SENSEMAKING:
                g_vec = await run_blocking(self.embedding_provider.embed_text, request.query, self.canonical_dim)
                g_raw_chunks = await self.vector_store.hybrid_search_chunks(
                    tenant_id=request.tenant_id,
                    query_text=request.query,
                    query_embedding=g_vec,
                    top_k=max(request.top_k_chunks * 2, 10),
                    kb_filter=request.kb_filter,
                    domain_filter=request.domain_filter,
                    caller_acl_groups=request.caller_acl_groups,
                )
                g_chunks = self.reranker.rerank_chunks(
                    request.query,
                    g_raw_chunks,
                    top_k=request.top_k_chunks,
                    enable_mmr=request.enable_mmr_diversity,
                )
                contributing_kbs = sorted(
                    {kb for comm in global_res.communities_matched for kb in comm.contributing_kb_ids}
                    | {c.kb_id for c in g_chunks}
                )
                g_lines = [global_res.synthesized_global_answer]
                if g_chunks:
                    g_lines.append("\n### Supporting Vector KB Evidence")
                    for chk in g_chunks[:4]:
                        g_lines.append(
                            f"- **[{chk.kb_id} | {chk.chunk_id}]** (score={chk.rrf_score:.4f}): "
                            f"{chk.text[:700].replace(chr(10), ' ')}..."
                        )
                g_det = "\n".join(g_lines)
                g_ans = (
                    await self._synthesize_grounded_llm_answer(
                        request.query, [], g_chunks, g_det
                    )
                    if (request.synthesize_with_llm and allow_llm_calls and (global_res.communities_matched or g_chunks))
                    else g_det
                )
                return GraphRAGQueryResponse(
                    query=request.query,
                    tenant_id=request.tenant_id,
                    tbox_version=tbox.version,
                    route_taken=route,
                    route_explanation=route_exp,
                    synthesized_answer=g_ans,
                    generated_opencypher_query="-- Routed to Persisted Leiden Community Global Sensemaking + Vector RRF",
                    chunk_contexts=g_chunks,
                    community_summaries_used=[
                        c.model_dump(exclude={"embedding"}) for c in global_res.communities_matched
                    ],
                    provenance_kbs_contributing=contributing_kbs,
                    retrieval_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            drift_communities = [
                c.model_dump(exclude={"embedding"}) for c in global_res.communities_matched
            ]
            drift_global_header = global_res.synthesized_global_answer

        q_vec = await run_blocking(self.embedding_provider.embed_text, request.query, self.canonical_dim)

        # Path 1 & 2: Multi-KB Hybrid RRF Chunk Search (fetch wider candidate pool for MMR + PPR fusion)
        candidate_pool_k = max(request.top_k_chunks * 2, 10)
        raw_chunks = await self.vector_store.hybrid_search_chunks(
            tenant_id=request.tenant_id,
            query_text=request.query,
            query_embedding=q_vec,
            top_k=candidate_pool_k,
            kb_filter=request.kb_filter,
            domain_filter=request.domain_filter,
            caller_acl_groups=request.caller_acl_groups,
        )

        # The pages that matching OKF concepts were written from join the same rank fusion
        weight = concept_flow.concept_weight() if pointer_weight is None else pointer_weight
        if source_pages and weight > 0:
            wanted = [p for p in source_pages if request.kb_filter is None or p[0] in request.kb_filter]
            raw_chunks = concept_flow.add_concept_passages(
                raw_chunks,
                await self.vector_store.best_passage_of_pages(
                    request.tenant_id, wanted[:10], q_vec, domain_filter=request.domain_filter, caller_acl_groups=request.caller_acl_groups
                ),
                weight,
            )

        # Route B: Fast Factual Vector-Only Route (skips graph overhead on simple lookups)
        if route == QueryRouteDecision.FACTUAL_VECTOR:
            chunk_contexts = self.reranker.rerank_chunks(
                request.query,
                raw_chunks,
                top_k=request.top_k_chunks,
                enable_mmr=request.enable_mmr_diversity,
            )
            answer_lines = ["### Direct Vector KB Evidence (Adaptive Fast Path)"]
            for chk in chunk_contexts[:4]:
                snippet = chk.text[:700].replace("\n", " ")
                answer_lines.append(f"- **[{chk.kb_id} | {chk.chunk_id}]** (score={chk.rrf_score:.4f}): {snippet}...")
            det_fast = "\n".join(answer_lines)
            fast_ans = (
                await self._synthesize_grounded_llm_answer(
                    request.query, [], chunk_contexts, det_fast
                )
                if (request.synthesize_with_llm and allow_llm_calls and chunk_contexts)
                else det_fast
            )
            # No word of the question asked for relations, but it may name something that the graph knows
            seeds = [
                e for e in await self._entities_in_question(request)
                if concept_flow.named_seed_surfaces(request.query, [e.canonical_name, *e.aliases], ())
            ]
            facts: list[Any] = []
            if seeds:
                facts, _ = await self.graph_store.expand_k_hop_subgraph(
                    tenant_id=request.tenant_id, seed_entity_ids=[e.entity_id for e in seeds], max_hops=1,
                    include_quarantined=request.include_quarantined_overflow, as_of_iso=request.as_of_iso,
                    caller_acl_groups=request.caller_acl_groups,
                )
            return GraphRAGQueryResponse(
                query=request.query,
                tenant_id=request.tenant_id,
                tbox_version=tbox.version,
                route_taken=route,
                route_explanation=route_exp,
                synthesized_answer=fast_ans,
                generated_opencypher_query="-- Skipped via AdaptiveQueryRouter (FACTUAL_VECTOR)",
                seed_entities_matched=[e.canonical_name for e in seeds],
                graph_facts=facts,
                chunk_contexts=chunk_contexts,
                provenance_kbs_contributing=sorted({c.kb_id for c in chunk_contexts}),
                retrieval_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        # Path 3: Indexed Seed Entity Discovery (zero full-tenant graph scan!)
        q_lower = request.query.lower()
        # 3a. Indexed lexical / alias lookup in graph store (Neo4j index / InMemory)
        search_kw: dict[str, Any] = {}
        if request.domain_filter is not None:
            search_kw["domain_filter"] = request.domain_filter
        seed_entities = await self._entities_in_question(request)
        seed_entity_ids = [e.entity_id for e in seed_entities]

        # A concept and its graph entity may be written differently ("Settlement Engine", "settlement-engine")
        for concept in concept_seeds:
            surfaces = concept_surface_variants(concept)
            for ent in await self.graph_store.search_entities_indexed(
                tenant_id=request.tenant_id,
                query=concept.title,
                limit=5,
                include_quarantined=request.include_quarantined_overflow,
                caller_acl_groups=request.caller_acl_groups,
                **search_kw,
            ):
                names = {normalize_concept_surface(n) for n in (ent.canonical_name, *ent.aliases)}
                if names & surfaces and ent.entity_id not in seed_entity_ids:
                    seed_entity_ids.append(ent.entity_id)
                    seed_entities.append(ent)

        # 3b. Canonical Entity Embedding HNSW Similarity fallback in pgvector
        if not seed_entity_ids:
            sim_entities = await self.vector_store.search_similar_entities(
                tenant_id=request.tenant_id,
                query_embedding=q_vec,
                top_k=6,
            )
            for sim_ent, _ in sim_entities:
                full_ent = await self.graph_store.get_entity_by_id(request.tenant_id, sim_ent.entity_id)
                # The vector table knows no readers. Without the node itself, only a caller who may read all gets it
                ent = entity_for(full_ent, request.caller_acl_groups) if full_ent else (sim_ent if request.caller_acl_groups is None else None)
                if ent is None or (not request.include_quarantined_overflow and ent.governance_bucket != OntologyStatus.APPROVED):
                    continue
                if request.domain_filter and ent.domain_path and not domain_matches_filter(
                    ent.domain_path, request.domain_filter
                ):
                    continue
                if ent.entity_id not in seed_entity_ids:
                    seed_entity_ids.append(ent.entity_id)
                    seed_entities.append(ent)
                    if len(seed_entity_ids) >= 4:
                        break

        # Expand K-Hop Subgraph in Neo4j / Neptune (with ABAC security trimming!)
        graph_facts, bridge_entities = await self.graph_store.expand_k_hop_subgraph(
            tenant_id=request.tenant_id,
            seed_entity_ids=seed_entity_ids,
            max_hops=request.max_graph_hops,
            include_quarantined=request.include_quarantined_overflow,
            as_of_iso=request.as_of_iso,
            caller_acl_groups=request.caller_acl_groups,
        )

        # HippoRAG 2 Bipartite Entity-Passage PPR on BOUNDED ego-subgraph (zero full-graph scan!)
        ego_entities: dict[str, KGEntityNode] = {e.entity_id: e for e in seed_entities}
        if request.use_ppr_ranking and seed_entity_ids and graph_facts:
            ego_entities, ego_edges = await self.graph_store.fetch_ego_subgraph(
                tenant_id=request.tenant_id,
                seed_entity_ids=seed_entity_ids,
                max_hops=max(2, request.max_graph_hops),
                include_quarantined=request.include_quarantined_overflow,
                as_of_iso=request.as_of_iso,
                caller_acl_groups=request.caller_acl_groups,
            )
            seed_passage_w = (
                {c.chunk_id: max(0.001, c.rrf_score) for c in raw_chunks[:6]}
                if request.enable_bipartite_passage_ppr
                else None
            )
            ppr_res = self.graph_analytics.search_ppr_subgraph(
                tenant_id=request.tenant_id,
                entities=ego_entities,
                edges=ego_edges,
                seed_entity_ids=seed_entity_ids,
                top_k_facts=max(len(graph_facts), 30),
                as_of_iso=request.as_of_iso,
                include_quarantined=request.include_quarantined_overflow,
                caller_acl_groups=request.caller_acl_groups,
                seed_passage_weights=seed_passage_w,
                enable_bipartite_passages=request.enable_bipartite_passage_ppr,
                top_k_passages=max(request.top_k_chunks, 8),
            )
            ppr_by_edge = {f.edge_id: f.ppr_score for f in ppr_res.ranked_facts}

            # Query-aspect predicate affinity boost so multi-hop target edges surface cleanly in top-10
            wanted_preds: set[str] = set()
            if any(w in q_lower for w in ("compliance", "pci", "gdpr", "soc2", "hipaa", "iso", "sox", "govern", "standard")):
                wanted_preds.add("GOVERNED_BY")
            if any(w in q_lower for w in ("cost", "finops", "budget", "allocat", "cc-")):
                wanted_preds.add("OWNED_BY_PRIMARY")
            if any(w in q_lower for w in ("region", "failover", "deploy", "host")):
                wanted_preds.add("DEPLOYED_IN_PRIMARY")
            if any(w in q_lower for w in ("waf", "mitigat", "remediat", "runbook", "burst", "control", "shield")):
                wanted_preds.add("MITIGATED_BY_CONTROL")
                wanted_preds.add("AFFECTS_ASSET")
            if any(w in q_lower for w in ("cve", "vulnerab", "affect", "advisory")):
                wanted_preds.add("AFFECTS_ASSET")
            if any(w in q_lower for w in ("database", "aurora", "depend", "upstream", "behind", "gateway")):
                wanted_preds.add("DEPENDS_ON")

            for gf in graph_facts:
                gf.ppr_score = ppr_by_edge.get(gf.edge_id, 0.0)
            graph_facts.sort(
                key=lambda f: (
                    0 if (f.hop_distance == 1 or f.predicate in wanted_preds) else f.hop_distance,
                    -(f.ppr_score + (0.15 if f.predicate in wanted_preds else 0.0)),
                    -f.confidence,
                )
            )

            # HippoRAG 2 Associative Passage Feedback: fuse multi-hop provenance chunks on the SAME
            # Reciprocal Rank Fusion (`1 / (60 + rank)`) scale as dense + BM25 so dual-channel vector+BM25
            # hits are reinforced (never evicted by noisy single-hop graph neighbors on partial graphs),
            # while missing multi-hop bridge passages beat weak single-channel tail vector hits.
            if request.enable_bipartite_passage_ppr and ppr_res.top_ranked_passages:
                existing_by_cid = {c.chunk_id: c for c in raw_chunks}
                missing_ppr_cids: list[str] = []
                ppr_rank_by_cid: dict[str, int] = {}
                for p_rank, p_item in enumerate(ppr_res.top_ranked_passages, start=1):
                    cid = str(p_item["chunk_id"])
                    ppr_rank_by_cid[cid] = p_rank
                    ppr_rrf = 1.0 / (60.0 + p_rank)
                    if cid in existing_by_cid:
                        chk_ex = existing_by_cid[cid]
                        chk_ex.rrf_score = round(chk_ex.rrf_score + ppr_rrf, 5)
                        if "hipporag2_bipartite_passage_ppr" not in chk_ex.retrieval_channels:
                            chk_ex.retrieval_channels.append("hipporag2_bipartite_passage_ppr")
                    else:
                        missing_ppr_cids.append(cid)
                if missing_ppr_cids:
                    fetched_ppr_chunks = await self.vector_store.fetch_chunks_by_ids(
                        tenant_id=request.tenant_id,
                        chunk_ids=missing_ppr_cids[: max(request.top_k_chunks, 6)],
                        kb_filter=request.kb_filter,
                        domain_filter=request.domain_filter,
                        caller_acl_groups=request.caller_acl_groups,
                    )
                    for p_chk in fetched_ppr_chunks:
                        p_rank = ppr_rank_by_cid.get(p_chk.chunk_id, 10)
                        p_chk.rrf_score = round(0.95 / (60.0 + p_rank), 5)
                        raw_chunks.append(p_chk)

        # Rerank & diversify across all seed entities + complementary KBs via MMR
        chunk_contexts = self.reranker.rerank_chunks(
            request.query,
            raw_chunks,
            top_k=request.top_k_chunks,
            seed_entity_names=[e.canonical_name for e in seed_entities],
            enable_mmr=request.enable_mmr_diversity,
        )

        # Path 4: Text-to-OpenCypher Structured Query Execution (with strict fail-closed ABAC post-filtering).
        # Avoid firing a slow live LLM planning call on fast non-synthesizing retrieval requests unless
        # the query routed to STRUCTURED_AGGREGATION.
        use_llm_for_cypher = allow_llm_calls and (
            request.synthesize_with_llm or route == QueryRouteDecision.STRUCTURED_AGGREGATION
        )
        cypher_query, cypher_params = await self.synthesize_opencypher_async(
            request.query, tbox, seed_entities, allow_llm_plan=use_llm_for_cypher
        )
        raw_opencypher_rows = await self.graph_store.execute_opencypher(
            tenant_id=request.tenant_id,
            cypher_query=cypher_query,
            params=cypher_params,
        )
        if request.caller_acl_groups is not None:
            # The query reads the graph without looking at readers. A row counts only as a fact that this caller got
            # above, and only with the values of that fact
            allowed_facts = {(gf.source_name, gf.predicate, gf.target_name): gf for gf in graph_facts}
            opencypher_rows = []
            for row in raw_opencypher_rows:
                src_val = row.get("source")
                tgt_val = row.get("target")
                pred_val = row.get("predicate")
                # Fail closed: every row returned to an ABAC-scoped caller MUST carry explicit
                # verified (source, predicate, target) columns matching permitted subgraph facts!
                if not isinstance(src_val, str) or not isinstance(tgt_val, str) or not isinstance(pred_val, str):
                    continue
                fact = allowed_facts.get((src_val, pred_val, tgt_val))
                if fact is None:
                    continue
                known = {
                    "source": src_val, "predicate": pred_val, "target": tgt_val, "source_class": fact.source_class,
                    "target_class": fact.target_class, "source_kbs": fact.source_kb_ids, "t_valid": fact.t_valid,
                }
                opencypher_rows.append({k: known[k] for k in row if k in known})
        else:
            opencypher_rows = raw_opencypher_rows

        contributing_kbs: set[str] = {c.kb_id for c in chunk_contexts}
        for gf in graph_facts:
            contributing_kbs.update(gf.source_kb_ids)

        # Synthesize Grounded Answer with Cross-KB Lineage Citations & N-ary Qualifiers
        answer_lines: list[str] = []
        if drift_global_header:
            answer_lines.append("### Macro Community Context (DRIFT Global Priming)")
            answer_lines.append(drift_global_header[:600])
        if graph_facts:
            answer_lines.append("### Knowledge Graph Multi-Hop Facts (Neo4j / Neptune + PPR Ranked)")
            for gf in graph_facts[:12]:
                kb_badge = ", ".join(gf.source_kb_ids)
                bridge_tag = " [CROSS-KB BRIDGE]" if gf.is_cross_kb_bridge else ""
                qual_str = f" | qualifiers={gf.qualifiers}" if gf.qualifiers else ""
                answer_lines.append(
                    f"- [Hop {gf.hop_distance} | PPR={gf.ppr_score:.3f}]{bridge_tag} **{gf.source_name}** (`{gf.source_class}`) "
                    f"--`{gf.predicate}`--> **{gf.target_name}** (`{gf.target_class}`) "
                    f"*(KBs: {kb_badge} | valid: {gf.t_valid}{qual_str})*"
                )

        if chunk_contexts:
            answer_lines.append("\n### Supporting Vector KB Evidence (`pgvector` Hybrid RRF + HippoRAG-2 Passage PPR + MMR)")
            for chk in chunk_contexts[:6]:
                snippet = chk.text[:700].replace("\n", " ")
                answer_lines.append(
                    f"- **[{chk.kb_id} | {chk.chunk_id}]** (score={chk.rrf_score:.4f}): {snippet}..."
                )

        if not answer_lines:
            answer_lines.append("No matching knowledge graph facts or vector chunks found for the tenant / ACL scope.")

        for dc in drift_communities:
            for c_kb in dc.get("contributing_kb_ids", []):
                contributing_kbs.add(c_kb)

        deterministic_answer = "\n".join(answer_lines)
        final_answer = (
            await self._synthesize_grounded_llm_answer(
                request.query, graph_facts, chunk_contexts, deterministic_answer
            )
            if (request.synthesize_with_llm and allow_llm_calls and (graph_facts or chunk_contexts))
            else deterministic_answer
        )

        return GraphRAGQueryResponse(
            query=request.query,
            tenant_id=request.tenant_id,
            tbox_version=tbox.version,
            route_taken=route,
            route_explanation=route_exp,
            synthesized_answer=final_answer,
            generated_opencypher_query=cypher_query,
            opencypher_results=opencypher_rows,
            seed_entities_matched=[e.canonical_name for e in seed_entities],
            cross_kb_bridge_entities=bridge_entities,
            graph_facts=graph_facts,
            chunk_contexts=chunk_contexts,
            community_summaries_used=drift_communities,
            provenance_kbs_contributing=sorted(contributing_kbs),
            retrieval_latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
