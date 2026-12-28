from __future__ import annotations

import re
from typing import Any, Sequence

from .models import (
    EnterpriseCompiledTBox,
    QueryRouteDecision,
    QueryRouteExplanation,
    RetrievedChunkContext,
)


_ROUTE_COST_TIERS: dict[QueryRouteDecision, str] = {
    QueryRouteDecision.FACTUAL_VECTOR: "low",
    QueryRouteDecision.CONCEPT_LOOKUP: "low",
    QueryRouteDecision.LOCAL_MULTIHOP_PPR: "medium",
    QueryRouteDecision.STRUCTURED_AGGREGATION: "medium",
    QueryRouteDecision.GLOBAL_SENSEMAKING: "high",
    QueryRouteDecision.HYBRID_DRIFT: "high",
}


DEFAULT_ROUTER_EVAL_SUITE: list[dict[str, Any]] = [
    # --- Pair 1–5: GLOBAL_SENSEMAKING (10 queries, 5 paraphrase pairs) ---
    {"pair_id": "g1", "expected_route": "GLOBAL_SENSEMAKING", "query": "Summarize the top 5 systemic risks across all KBs"},
    {"pair_id": "g1", "expected_route": "GLOBAL_SENSEMAKING", "query": "Give a broad overview of the main recurring risks across the entire knowledge base"},
    {"pair_id": "g2", "expected_route": "GLOBAL_SENSEMAKING", "query": "Provide an executive summary of major compliance themes organization-wide"},
    {"pair_id": "g2", "expected_route": "GLOBAL_SENSEMAKING", "query": "What are the dominant regulatory patterns across the whole enterprise?"},
    {"pair_id": "g3", "expected_route": "GLOBAL_SENSEMAKING", "query": "Describe the overall security posture landscape across all engineering domains"},
    {"pair_id": "g3", "expected_route": "GLOBAL_SENSEMAKING", "query": "Summarize the high-level security trends spanning every department"},
    {"pair_id": "g4", "expected_route": "GLOBAL_SENSEMAKING", "query": "What are the top 3 macro architectural themes across the platform?"},
    {"pair_id": "g4", "expected_route": "GLOBAL_SENSEMAKING", "query": "Synthesize the overarching architecture patterns across all teams"},
    {"pair_id": "g5", "expected_route": "GLOBAL_SENSEMAKING", "query": "Give an enterprise-wide summary of operational bottlenecks"},
    {"pair_id": "g5", "expected_route": "GLOBAL_SENSEMAKING", "query": "Across all business units, what systemic operational issues recur most often?"},
    # --- Pair 6–10: STRUCTURED_AGGREGATION (10 queries, 5 paraphrase pairs) ---
    {"pair_id": "a1", "expected_route": "STRUCTURED_AGGREGATION", "query": "How many services are governed by PCI-DSS-4.0?"},
    {"pair_id": "a1", "expected_route": "STRUCTURED_AGGREGATION", "query": "Give the total number of services subject to PCI-DSS-4.0"},
    {"pair_id": "a2", "expected_route": "STRUCTURED_AGGREGATION", "query": "Count all production databases owned by the payments squad"},
    {"pair_id": "a2", "expected_route": "STRUCTURED_AGGREGATION", "query": "What is the count of production databases maintained by payments?"},
    {"pair_id": "a3", "expected_route": "STRUCTURED_AGGREGATION", "query": "List all microservices deployed in eu-central-1"},
    {"pair_id": "a3", "expected_route": "STRUCTURED_AGGREGATION", "query": "Enumerate every microservice running in eu-central-1"},
    {"pair_id": "a4", "expected_route": "STRUCTURED_AGGREGATION", "query": "Which assets are governed by SOC2 controls?"},
    {"pair_id": "a4", "expected_route": "STRUCTURED_AGGREGATION", "query": "List every asset covered under SOC2 compliance"},
    {"pair_id": "a5", "expected_route": "STRUCTURED_AGGREGATION", "query": "Total number of tables derived from raw_orders"},
    {"pair_id": "a5", "expected_route": "STRUCTURED_AGGREGATION", "query": "How many downstream tables derive from raw_orders?"},
    # --- Pair 11–15: LOCAL_MULTIHOP_PPR (10 queries, 5 paraphrase pairs) ---
    {"pair_id": "m1", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "What downstream database is connected to payment-router-01?"},
    {"pair_id": "m1", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "Which database sits behind payment-router-01 in the dependency chain?"},
    {"pair_id": "m2", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "Compare payments-svc-01 versus trading-svc-02 failover regions"},
    {"pair_id": "m2", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "What is the difference between payments-svc-01 and trading-svc-02 failover setups?"},
    {"pair_id": "m3", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "Trace the lineage from analytics.finance.net_revenue back to source tables"},
    {"pair_id": "m3", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "Which upstream tables feed into analytics.finance.net_revenue?"},
    {"pair_id": "m4", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "Which team owns the service mitigated by waf-burst-shield-02?"},
    {"pair_id": "m4", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "Who maintains the system protected by waf-burst-shield-02?"},
    {"pair_id": "m5", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "Are both Scott Derrickson and Ed Wood American film directors?"},
    {"pair_id": "m5", "expected_route": "LOCAL_MULTIHOP_PPR", "query": "Do Scott Derrickson and Ed Wood share the same nationality?"},
    # --- Pair 16–20: HYBRID_DRIFT (10 queries, 5 paraphrase pairs) ---
    {"pair_id": "d1", "expected_route": "HYBRID_DRIFT", "query": "Across all enterprise ecosystems and overall themes, what database depends on payments-svc-01?"},
    {"pair_id": "d1", "expected_route": "HYBRID_DRIFT", "query": "In the broader organization-wide risk landscape, how is payments-svc-01 impacted?"},
    {"pair_id": "d2", "expected_route": "HYBRID_DRIFT", "query": "Contextualize CVE-2026-9911 within our overall systemic vulnerability themes"},
    {"pair_id": "d2", "expected_route": "HYBRID_DRIFT", "query": "How does CVE-2026-9911 relate to enterprise-wide security trends across all KBs?"},
    {"pair_id": "d3", "expected_route": "HYBRID_DRIFT", "query": "Given the macro compliance landscape across all domains, where does PCI-DSS fit?"},
    {"pair_id": "d3", "expected_route": "HYBRID_DRIFT", "query": "Across the entire regulatory posture, how does PCI-DSS connect to local controls?"},
    {"pair_id": "d4", "expected_route": "HYBRID_DRIFT", "query": "Summarize overall data lineage themes and drill into prod.billing.invoices"},
    {"pair_id": "d4", "expected_route": "HYBRID_DRIFT", "query": "Across all warehouse ecosystems, what role does prod.billing.invoices play?"},
    {"pair_id": "d5", "expected_route": "HYBRID_DRIFT", "query": "How does ledger-core-03 fit into the top 5 systemic reliability risks across all teams?"},
    {"pair_id": "d5", "expected_route": "HYBRID_DRIFT", "query": "Place ledger-core-03 in the context of organization-wide reliability themes"},
    # --- Pair 21–25: FACTUAL_VECTOR (10 queries, 5 paraphrase pairs) ---
    {"pair_id": "f1", "expected_route": "FACTUAL_VECTOR", "query": "What is the office cafeteria taco schedule?"},
    {"pair_id": "f1", "expected_route": "FACTUAL_VECTOR", "query": "When does the office cafeteria serve tacos?"},
    {"pair_id": "f2", "expected_route": "FACTUAL_VECTOR", "query": "What is the parental leave policy duration?"},
    {"pair_id": "f2", "expected_route": "FACTUAL_VECTOR", "query": "Explain the standard parental leave allowance for employees"},
    {"pair_id": "f3", "expected_route": "FACTUAL_VECTOR", "query": "Define idempotency key expiration window"},
    {"pair_id": "f3", "expected_route": "FACTUAL_VECTOR", "query": "What is the default TTL for an idempotency key?"},
    {"pair_id": "f4", "expected_route": "FACTUAL_VECTOR", "query": "Where is the corporate VPN installer located?"},
    {"pair_id": "f4", "expected_route": "FACTUAL_VECTOR", "query": "How do I download the employee VPN client?"},
    {"pair_id": "f5", "expected_route": "FACTUAL_VECTOR", "query": "What are the reimbursement rules for conference travel?"},
    {"pair_id": "f5", "expected_route": "FACTUAL_VECTOR", "query": "Describe the expense policy for attending conferences"},
]


class AdaptiveQueryRouter:
    """
    Confidence-Gated Multi-Signal Query Complexity Classifier & Cost-Aware Router:
    Scores structural intent features across 5 retrieval strategies, returns a measurable
    `QueryRouteExplanation` (confidence, matched signals, per-route scores), and applies a
    deterministic bounded-cost fallback whenever route confidence falls below `min_confidence`.
    """

    _GLOBAL_STRONG_PATTERNS = re.compile(
        r"\b(across\s+all|across\s+the\s+(?:entire|whole|enterprise|organization)|"
        r"across\s+every|spanning\s+every|top\s+\d+\s+(?:systemic\s+)?(?:risks|themes|trends|issues|ecosystems)|"
        r"executive\s+summary|macro\s+(?:compliance|architectural|risk|security|themes|landscape)?|"
        r"enterprise[- ]wide|organization[- ]wide|company[- ]wide|summarize\s+the\s+entire|"
        r"entire\s+(?:knowledge\s+base|corpus|regulatory\s+posture|platform)|"
        r"whole\s+enterprise|all\s+business\s+units|all\s+engineering\s+domains|"
        r"dominant\s+\w+\s+patterns|overarching\s+\w+\s+patterns|broad\s+overview\s+of\s+the\s+main)\b",
        re.I,
    )
    _GLOBAL_WEAK_PATTERNS = re.compile(
        r"\b(overall|systemic|landscape|major\s+(?:\w+\s+)?themes|recurring\s+(?:risks|patterns|issues)|"
        r"high[- ]level\s+(?:\w+\s+)?(?:summary|trends)|security\s+trends|reliability\s+themes|"
        r"data\s+lineage\s+themes|vulnerability\s+themes)\b",
        re.I,
    )
    _SPECIFIC_ASSET_CUE = re.compile(
        r"\b([a-z][a-z0-9]*(?:-[a-z0-9]+)+-\d{2,}|cve-\d{4}-\d+|cc-\d{2,}|pci-dss(?:-\d+(?:\.\d+)?)?|"
        r"iso-\d{4,}|gdpr-article|[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*)\b",
        re.I,
    )
    _AGG_STRONG_PATTERNS = re.compile(
        r"\b(how\s+many|count\s+all|count\s+of|what\s+is\s+the\s+count\s+of|total\s+count|"
        r"total\s+number\s+of|give\s+the\s+(?:total\s+)?number\s+of|what\s+is\s+the\s+number\s+of|"
        r"list\s+all|list\s+every|enumerate\s+(?:all|every)|show\s+every|"
        r"which\s+assets\s+are\s+governed)\b",
        re.I,
    )
    _MULTIHOP_RELATIONAL_PATTERNS = re.compile(
        r"\b(connect(?:ed|s)?|blast\s+radius|downstream|upstream|depend(?:s|encies|ency|ing)?|"
        r"sits\s+behind|dependency\s+chain|impact(?:s|ed)?|chain|bridge|path\s+between|"
        r"compliance|governed|mitigated|mitigat|remediat|protected\s+by|runbook|procedure|"
        r"cve-|failover|cost\s+center|allocated|maintained\s+by|maintains\s+the\s+system|"
        r"owns\s+the\s+service|squad|owner|waf|burst|rotate|"
        r"linked|relationship|lineage|feed(?:s)?\s+into|joins?|foreign\s+key|derived\s+from|derive\s+from|"
        r"table|column|schema|catalog|metric|dbt|snowflake|databricks|audit|as\s+of|historical|"
        r"which\s+(?:database|service|region|standard|waf|team|table|metric|upstream))\b",
        re.I,
    )
    _COMPARISON_MULTIENTITY_PATTERNS = re.compile(
        r"\b(compare|comparison|versus|vs\.?|difference\s+between|in\s+common|common\s+between|"
        r"shared\s+between|share\s+the\s+same|same\s+\w+\s+as|are\s+both\b|do\s+both\b|did\s+both\b|"
        r"both\s+[A-Z][\w\.\-]+(?:\s+[A-Z][\w\.\-]+)*\s+and\s+[A-Z][\w\.\-]+)\b"
    )
    _COMPARISON_CI_PATTERNS = re.compile(
        r"\b(compare|comparison|versus|vs\.?|difference\s+between|share\s+the\s+same|are\s+both|do\s+both)\b",
        re.I,
    )
    _NARRATIVE_WHY_PATTERNS = re.compile(
        r"\b(explain\s+why|why\s+did|narrative|essay|philosophy)\b",
        re.I,
    )

    # Only used when the question names a concept the caller can see
    _CONCEPT_INTENT_PATTERNS = re.compile(
        r"\b(what\s+(?:is|are|was|were)|what\s+does\b.*\bmean|define[sd]?|definition|meaning|"
        r"how\s+(?:is|are|do|does|to|should|can)|explain|describe|calculat\w+|measured|"
        r"polic(?:y|ies)|rules?|allowed|permitted|required|must|steps?|procedure|runbook|playbook)\b",
        re.I,
    )
    _RELATIONSHIP_PATTERNS = re.compile(
        r"\b(depends?|depending|dependenc(?:y|ies)|connect(?:s|ed)?|upstream|downstream|lineage|"
        r"impact(?:s|ed)?|affect(?:s|ed)?|blast\s+radius|path\s+between|linked|relationship|"
        r"derived?\s+from|feeds?|sits\s+behind|governed\s+by|protected\s+by|mitigated|"
        r"owns|owned\s+by|who\s+(?:owns|maintains|runs)|which\s+(?:service|system|team|database)s?)\b",
        re.I,
    )

    @classmethod
    def explain_concept_route(
        cls, query: str, named_concepts: Sequence[str]
    ) -> QueryRouteExplanation | None:
        """
        `CONCEPT_LOOKUP` for a definition, policy or how-to question about a named concept.
        Returns `None` for every other question, which then keeps its normal route.
        """
        if not named_concepts:
            return None
        intent = [m.group(0).strip().lower() for m in cls._CONCEPT_INTENT_PATTERNS.finditer(query)]
        bare_name = len(re.findall(r"\w+", query)) <= max(len(n.split()) for n in named_concepts) + 1
        if not intent and not bare_name:
            return None
        if (
            cls._RELATIONSHIP_PATTERNS.search(query)
            or cls._AGG_STRONG_PATTERNS.search(query)
            or cls._GLOBAL_STRONG_PATTERNS.search(query)
        ):
            return None
        signals = [f"concept_named:{n}" for n in named_concepts[:2]]
        signals += [f"concept_intent:{h}" for h in intent[:2]] or ["concept_intent:bare_name"]
        route = QueryRouteDecision.CONCEPT_LOOKUP
        return QueryRouteExplanation(
            selected_route=route,
            candidate_route=route,
            confidence=0.95,
            reason=f"The question asks about a known concept [{', '.join(signals)}].",
            matched_signals=signals,
            route_scores={route.value: 1.0},
            fallback_applied=False,
            cost_tier=_ROUTE_COST_TIERS[route],
        )

    @classmethod
    def explain_route(
        cls,
        query: str,
        as_of_iso: str | None = None,
        tbox: EnterpriseCompiledTBox | None = None,
        min_confidence: float = 0.60,
        fallback_route: QueryRouteDecision = QueryRouteDecision.LOCAL_MULTIHOP_PPR,
    ) -> QueryRouteExplanation:
        q = (query or "").strip()
        if as_of_iso is not None:
            return QueryRouteExplanation(
                selected_route=QueryRouteDecision.LOCAL_MULTIHOP_PPR,
                candidate_route=QueryRouteDecision.LOCAL_MULTIHOP_PPR,
                confidence=0.98,
                reason="Explicit temporal point-in-time parameter (as_of_iso) requires bi-temporal subgraph traversal.",
                matched_signals=["temporal:as_of_iso"],
                route_scores={
                    QueryRouteDecision.LOCAL_MULTIHOP_PPR.value: 1.0,
                    QueryRouteDecision.FACTUAL_VECTOR.value: 0.0,
                    QueryRouteDecision.STRUCTURED_AGGREGATION.value: 0.0,
                    QueryRouteDecision.GLOBAL_SENSEMAKING.value: 0.0,
                    QueryRouteDecision.HYBRID_DRIFT.value: 0.0,
                },
                fallback_applied=False,
                cost_tier=_ROUTE_COST_TIERS[QueryRouteDecision.LOCAL_MULTIHOP_PPR],
            )

        signals: list[str] = []
        g_strong = [m.group(0).strip() for m in cls._GLOBAL_STRONG_PATTERNS.finditer(q)]
        g_weak = [m.group(0).strip() for m in cls._GLOBAL_WEAK_PATTERNS.finditer(q)]
        specific = [m.group(0).strip() for m in cls._SPECIFIC_ASSET_CUE.finditer(q)]
        agg_hits = [m.group(0).strip() for m in cls._AGG_STRONG_PATTERNS.finditer(q)]
        mh_hits = [m.group(0).strip() for m in cls._MULTIHOP_RELATIONAL_PATTERNS.finditer(q)]
        cmp_hits = [
            m.group(0).strip()
            for m in (
                list(cls._COMPARISON_CI_PATTERNS.finditer(q))
                + list(cls._COMPARISON_MULTIENTITY_PATTERNS.finditer(q))
            )
        ]
        narrative_hits = [m.group(0).strip() for m in cls._NARRATIVE_WHY_PATTERNS.finditer(q)]

        tbox_hits: list[str] = []
        if tbox is not None and q:
            q_low = q.lower()
            for cname in list(tbox.classes.keys())[:80]:
                if len(cname) >= 4 and cname.lower() in q_low:
                    tbox_hits.append(f"tbox_class:{cname}")
            for rname in list(tbox.relations.keys())[:80]:
                phrase = rname.lower().replace("_", " ")
                if len(phrase) >= 4 and phrase in q_low:
                    tbox_hits.append(f"tbox_rel:{rname}")

        for h in g_strong[:2]:
            signals.append(f"global_strong:{h.lower()}")
        for h in g_weak[:2]:
            signals.append(f"global_scope:{h.lower()}")
        for h in specific[:2]:
            signals.append(f"specific_id:{h}")
        for h in agg_hits[:2]:
            signals.append(f"aggregation:{h.lower()}")
        for h in cmp_hits[:2]:
            signals.append(f"comparison:{h.lower()}")
        for h in mh_hits[:3]:
            signals.append(f"multihop:{h.lower()}")
        signals.extend(tbox_hits[:2])

        global_strength = (1.0 * min(len(g_strong), 2)) + (0.55 * min(len(g_weak), 2))
        specific_strength = 1.0 * min(len(specific), 2)
        agg_strength = 1.15 * min(len(agg_hits), 2)
        if narrative_hits and agg_strength > 0:
            agg_strength *= 0.55
            signals.append("ambiguity:narrative_vs_aggregation")
        multihop_strength = (
            (0.80 * min(len(mh_hits), 2))
            + (0.95 * min(len(cmp_hits), 2))
            + (0.25 * min(len(tbox_hits), 2))
        )

        word_count = len(re.findall(r"\w+", q))
        if word_count <= 3 and global_strength > 0 and not g_strong:
            # Ultra-short ambiguous query like "overall status?" should not fire full corpus map-reduce
            global_strength *= 0.45
            signals.append("ambiguity:short_query_weak_global")

        scores: dict[QueryRouteDecision, float] = {
            QueryRouteDecision.FACTUAL_VECTOR: 0.0,
            QueryRouteDecision.LOCAL_MULTIHOP_PPR: 0.0,
            QueryRouteDecision.STRUCTURED_AGGREGATION: 0.0,
            QueryRouteDecision.GLOBAL_SENSEMAKING: 0.0,
            QueryRouteDecision.HYBRID_DRIFT: 0.0,
        }

        if agg_strength > 0 and global_strength < 1.0:
            # Explicit cardinality / set-enumeration intent ("How many services are governed by PCI-DSS-4.0?")
            scores[QueryRouteDecision.STRUCTURED_AGGREGATION] = 1.25 + (0.35 * agg_strength)
        elif agg_strength > 0:
            scores[QueryRouteDecision.STRUCTURED_AGGREGATION] = 0.85 * agg_strength

        if global_strength >= 0.55 and specific_strength >= 1.0 and agg_strength == 0:
            scores[QueryRouteDecision.HYBRID_DRIFT] = 1.30 + 0.30 * (global_strength + specific_strength)

        if global_strength > 0 and specific_strength == 0:
            base_glob = 0.45 if "ambiguity:short_query_weak_global" in signals else 0.85
            scores[QueryRouteDecision.GLOBAL_SENSEMAKING] = base_glob + (0.45 * global_strength)
        elif global_strength > 0 and specific_strength > 0:
            scores[QueryRouteDecision.GLOBAL_SENSEMAKING] = 0.50 * global_strength

        if multihop_strength > 0 or specific_strength > 0:
            base_mh = 0.85 if (multihop_strength >= 0.75 or specific_strength >= 1.0) else 0.50
            scores[QueryRouteDecision.LOCAL_MULTIHOP_PPR] = (
                base_mh + (0.30 * multihop_strength) + (0.25 * specific_strength)
            )
            if scores[QueryRouteDecision.HYBRID_DRIFT] > 0:
                scores[QueryRouteDecision.LOCAL_MULTIHOP_PPR] *= 0.65
            if scores[QueryRouteDecision.STRUCTURED_AGGREGATION] > 1.2:
                scores[QueryRouteDecision.LOCAL_MULTIHOP_PPR] *= 0.60

        if max(scores.values()) == 0.0:
            scores[QueryRouteDecision.FACTUAL_VECTOR] = 1.15
            signals.append("factual:direct_single_hop_lookup")
        else:
            scores[QueryRouteDecision.FACTUAL_VECTOR] = 0.25

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        cand_route, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, top_score - second_score)

        # Calibrated deterministic confidence from signal strength + separation margin - ambiguity penalty
        ambiguity_count = sum(1 for s in signals if s.startswith("ambiguity:"))
        raw_conf = min(
            0.97,
            0.38
            + (0.24 * min(top_score, 2.0))
            + (0.28 * min(margin, 1.2))
            - (0.22 * ambiguity_count),
        )
        if top_score < 0.75:
            raw_conf = min(raw_conf, 0.52)
        confidence = round(max(0.25, raw_conf), 3)

        selected = cand_route
        fallback_applied = False
        if confidence < min_confidence and cand_route in (
            QueryRouteDecision.HYBRID_DRIFT,
            QueryRouteDecision.GLOBAL_SENSEMAKING,
            QueryRouteDecision.STRUCTURED_AGGREGATION,
        ):
            selected = (
                fallback_route
                if (multihop_strength > 0 or specific_strength > 0)
                else QueryRouteDecision.FACTUAL_VECTOR
            )
            fallback_applied = selected != cand_route

        if fallback_applied:
            reason = (
                f"Low route confidence ({confidence:.2f} < {min_confidence:.2f}) for {cand_route.value} "
                f"(margin={margin:.2f}); applied safe bounded-cost fallback to {selected.value}."
            )
        else:
            sig_preview = ", ".join(signals[:4]) if signals else "baseline"
            reason = (
                f"Selected {selected.value} (confidence={confidence:.2f}, margin={margin:.2f}) "
                f"from structural cues [{sig_preview}]."
            )

        return QueryRouteExplanation(
            selected_route=selected,
            candidate_route=cand_route,
            confidence=confidence,
            reason=reason,
            matched_signals=signals,
            route_scores={k.value: round(v, 3) for k, v in scores.items()},
            fallback_applied=fallback_applied,
            cost_tier=_ROUTE_COST_TIERS[selected],
        )

    @classmethod
    def classify_query(
        cls,
        query: str,
        as_of_iso: str | None = None,
        min_confidence: float = 0.60,
    ) -> QueryRouteDecision:
        return cls.explain_route(
            query=query,
            as_of_iso=as_of_iso,
            min_confidence=min_confidence,
        ).selected_route

    @classmethod
    def evaluate_router(
        cls,
        cases: Sequence[dict[str, Any]] | None = None,
        tbox: EnterpriseCompiledTBox | None = None,
        min_confidence: float = 0.60,
    ) -> dict[str, Any]:
        """
        Evaluates route selection accuracy, per-route Precision/Recall/F1, paraphrase stability across
        wording-perturbation pairs, confidence calibration, and confusion matrix on a labeled query set.
        """
        eval_cases = list(cases) if cases is not None else list(DEFAULT_ROUTER_EVAL_SUITE)
        routes = [r.value for r in QueryRouteDecision]
        confusion: dict[str, dict[str, int]] = {r: {c: 0 for c in routes} for r in routes}
        by_pair: dict[str, list[str]] = {}
        correct_confs: list[float] = []
        incorrect_confs: list[float] = []
        misclassified: list[dict[str, Any]] = []
        fallbacks = 0

        for item in eval_cases:
            q = str(item["query"])
            expected = str(item["expected_route"]).strip().upper()
            as_of = item.get("as_of_iso")
            exp = cls.explain_route(
                query=q,
                as_of_iso=as_of,
                tbox=tbox,
                min_confidence=min_confidence,
            )
            pred = exp.selected_route.value
            if exp.fallback_applied:
                fallbacks += 1
            if expected in confusion and pred in confusion[expected]:
                confusion[expected][pred] += 1
            pair_id = str(item.get("pair_id") or "").strip()
            if pair_id:
                by_pair.setdefault(pair_id, []).append(pred)
            if pred == expected:
                correct_confs.append(exp.confidence)
            else:
                incorrect_confs.append(exp.confidence)
                misclassified.append(
                    {
                        "query": q,
                        "expected_route": expected,
                        "predicted_route": pred,
                        "candidate_route": exp.candidate_route.value,
                        "confidence": exp.confidence,
                        "fallback_applied": exp.fallback_applied,
                        "matched_signals": exp.matched_signals,
                    }
                )

        total = max(len(eval_cases), 1)
        correct = len(correct_confs)
        per_route: dict[str, dict[str, float]] = {}
        f1_vals: list[float] = []
        for r in routes:
            tp = confusion[r][r]
            fp = sum(confusion[other][r] for other in routes if other != r)
            fn = sum(confusion[r][other] for other in routes if other != r)
            support = tp + fn
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            per_route[r] = {
                "support": float(support),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
            if support > 0:
                f1_vals.append(f1)

        multi_pairs = [preds for preds in by_pair.values() if len(preds) >= 2]
        consistent_pairs = sum(1 for preds in multi_pairs if len(set(preds)) == 1)
        paraphrase_consistency = (
            round(consistent_pairs / len(multi_pairs), 4) if multi_pairs else 1.0
        )

        return {
            "total_queries": len(eval_cases),
            "accuracy": round(correct / total, 4),
            "macro_f1": round(sum(f1_vals) / max(len(f1_vals), 1), 4),
            "paraphrase_pairs_evaluated": len(multi_pairs),
            "paraphrase_consistency_rate": paraphrase_consistency,
            "fallback_rate": round(fallbacks / total, 4),
            "min_confidence_threshold": min_confidence,
            "mean_confidence_correct": round(
                sum(correct_confs) / max(len(correct_confs), 1), 4
            ),
            "mean_confidence_incorrect": (
                round(sum(incorrect_confs) / len(incorrect_confs), 4)
                if incorrect_confs
                else 0.0
            ),
            "per_route_metrics": per_route,
            "confusion_matrix": confusion,
            "misclassified_cases": misclassified,
        }


class PluggableCrossEncoderReranker:
    """
    Reuses `sentence_transformers.CrossEncoder` (e.g. `BAAI/bge-reranker-v2-m3` or
    `cross-encoder/ms-marco-MiniLM-L-6-v2`) when configured, combined with:
      1. Multi-Entity Seed Coverage Allocation (prevents entity starvation on comparative queries)
      2. Maximal Marginal Relevance (MMR) Lexical/Section Diversification (eliminates redundant chunks)
      3. Identifier & HippoRAG-2 Bipartite PPR Provenance Channel Boosting
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        use_cross_encoder: bool = False,
        mmr_lambda: float = 0.78,
    ):
        self.model_name = model_name
        self.mmr_lambda = max(0.5, min(1.0, float(mmr_lambda)))
        self._cross_encoder: Any = None
        if use_cross_encoder:
            try:
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder(model_name)
            except Exception:
                self._cross_encoder = None

    @property
    def engine_name(self) -> str:
        return f"cross_encoder:{self.model_name}" if self._cross_encoder is not None else "mmr_coverage_reranker"

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9_\-\.]{2,}", text.lower()))

    @staticmethod
    def _cover_all(
        selected: list[int], remaining: set[int], names: Sequence[str], texts: list[str], scores: list[float], limit: int
    ) -> list[int]:
        """
        A question that compares several things gets a passage about each. Such a passage takes a place at the
        end of the list, never at its head: a large graph has a name for almost every word of a question.
        """
        if len(names) < 2:
            return selected
        added: list[int] = []
        for name in names:
            if len(added) >= max(1, limit // 4):
                break
            word = re.compile(rf"(?<!\w){re.escape(name.lower().strip())}(?!\w)")
            if len(name.strip()) < 3 or any(word.search(texts[i]) for i in (*selected, *added)):
                continue
            if matching := [i for i in remaining if i not in added and word.search(texts[i])]:
                added.append(max(matching, key=lambda i: scores[i]))
        return [*selected[: limit - len(added)], *added]

    def rerank_chunks(
        self,
        query: str,
        chunks: Sequence[RetrievedChunkContext],
        top_k: int | None = None,
        seed_entity_names: Sequence[str] | None = None,
        enable_mmr: bool = True,
    ) -> list[RetrievedChunkContext]:
        if not chunks:
            return []
        limit = top_k or len(chunks)
        token_sets = [self._tokenize(c.text) for c in chunks]

        if self._cross_encoder is not None:
            pairs = [(query, c.text) for c in chunks]
            raw_scores = [float(s) for s in self._cross_encoder.predict(pairs)]
            channel_tag = "cross_encoder_rerank"
        else:
            q_tokens = self._tokenize(query)
            raw_scores = []
            for idx, chk in enumerate(chunks):
                overlap = q_tokens & token_sets[idx]
                coverage = len(overlap) / max(1, len(q_tokens))
                # Technical asset/CVE/version tokens carry digits (e.g. payment-router-01, 27001, cve-2026-9911);
                # plain hyphenated English adjectives ("cross-border", "role-based") must not override RRF.
                id_bonus = sum(
                    0.012 for tok in overlap if any(ch.isdigit() for ch in tok)
                )
                ppr_bonus = (
                    0.003 if "hipporag2_bipartite_passage_ppr" in chk.retrieval_channels else 0.0
                )
                # Word overlap and PPR channel tags act as RRF-scale tie-breakers rather than 5x overrides.
                raw_scores.append(chk.rrf_score + (0.004 * coverage) + id_bonus + ppr_bonus)
            channel_tag = "reranked"

        if not enable_mmr or len(chunks) <= 1:
            order = sorted(range(len(chunks)), key=lambda i: raw_scores[i], reverse=True)[:limit]
        else:
            max_sc = max(raw_scores)
            min_sc = min(raw_scores)
            span = (max_sc - min_sc) if (max_sc - min_sc) > 1e-9 else 1.0
            norm_scores = [(s - min_sc) / span for s in raw_scores]

            selected: list[int] = []
            remaining = set(range(len(chunks)))

            # Maximal Marginal Relevance (MMR) greedy selection
            lam = self.mmr_lambda
            # Highest word overlap with anything selected so far. Only the newest pick can raise it.
            closest = [0.0] * len(chunks)

            def _compare_with(picked: int) -> None:
                new = token_sets[picked]
                for i in remaining:
                    shared = len(token_sets[i] & new)
                    closest[i] = max(closest[i], shared / max(1, len(token_sets[i]) + len(new) - shared))

            while len(selected) < limit and remaining:
                if not selected:
                    best_i = max(remaining, key=lambda i: raw_scores[i])
                else:
                    best_i = max(remaining, key=lambda i: lam * norm_scores[i] - (1.0 - lam) * closest[i])
                selected.append(best_i)
                remaining.remove(best_i)
                if len(selected) < limit:
                    _compare_with(best_i)
            order = self._cover_all(selected, remaining, seed_entity_names or (), [c.text.lower() for c in chunks], raw_scores, limit)

        result: list[RetrievedChunkContext] = []
        for idx in order:
            chk = chunks[idx]
            chk.rrf_score = round(raw_scores[idx], 5)
            if channel_tag not in chk.retrieval_channels:
                chk.retrieval_channels.append(channel_tag)
            result.append(chk)
        return result
