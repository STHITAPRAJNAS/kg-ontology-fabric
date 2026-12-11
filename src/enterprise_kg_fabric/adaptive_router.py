from __future__ import annotations

import re
from typing import Any, Sequence

from .models import QueryRouteDecision, RetrievedChunkContext


class AdaptiveQueryRouter:
    """
    Adaptive-RAG Query Complexity Classifier & Cost-Aware Router:
    Dispatches incoming queries to the cheapest, highest-precision retrieval strategy:
      1. `HYBRID_DRIFT` -> Microsoft GraphRAG DRIFT (Macro Leiden Community priming + Local HippoRAG 2 drilldown)
      2. `GLOBAL_SENSEMAKING` -> Microsoft GraphRAG Leiden Community Map-Reduce
      3. `STRUCTURED_AGGREGATION` -> Ontology-Grounded OpenCypher Execution
      4. `LOCAL_MULTIHOP_PPR` -> HippoRAG 2 Bipartite Passage-Entity PPR + Hybrid GraphRAG
      5. `FACTUAL_VECTOR` -> Fast Multi-Model pgvector + BM25 RRF (skips graph overhead)
    """

    _GLOBAL_PATTERNS = re.compile(
        r"\b(overall|systemic|across\s+all|top\s+\d+\s+(?:risks|themes|trends|ecosystems)|"
        r"executive\s+summary|macro|landscape|major\s+themes|summarize\s+the\s+entire|"
        r"enterprise[- ]wide|organization[- ]wide)\b",
        re.I,
    )
    _SPECIFIC_ASSET_CUE = re.compile(
        r"\b([a-z0-9]+-[a-z0-9]+-\d{2,}|cve-\d{4}-\d+|cc-\d{2,}|pci-dss|iso-\d{4,}|gdpr-article|"
        r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*)\b",
        re.I,
    )
    _AGG_PATTERNS = re.compile(
        r"\b(how\s+many|count\s+all|list\s+all|total\s+number\s+of|which\s+assets\s+are\s+governed)\b",
        re.I,
    )
    _MULTIHOP_PATTERNS = re.compile(
        r"\b(connect(?:ed|s)?|blast\s+radius|downstream|upstream|depend|impact|chain|bridge|"
        r"path\s+between|compliance|governed|mitigated|mitigat|remediat|runbook|procedure|"
        r"cve-|failover|cost\s+center|allocated|maintained|squad|owner|waf|burst|rotate|"
        r"compare|versus|vs\.?|between|affect|how\s+(?:is|are|do|does)|linked|relationship|"
        r"lineage|joins?|foreign\s+key|derived\s+from|table|column|schema|catalog|metric|dbt|"
        r"snowflake|databricks|audit|as\s+of|june|historical|"
        r"which\s+(?:database|service|region|standard|waf|team|table|metric))\b",
        re.I,
    )

    @classmethod
    def classify_query(
        cls,
        query: str,
        as_of_iso: str | None = None,
    ) -> QueryRouteDecision:
        if as_of_iso is not None:
            return QueryRouteDecision.LOCAL_MULTIHOP_PPR
        has_global = bool(cls._GLOBAL_PATTERNS.search(query))
        has_specific = bool(cls._SPECIFIC_ASSET_CUE.search(query))
        if has_global and has_specific:
            return QueryRouteDecision.HYBRID_DRIFT
        if has_global:
            return QueryRouteDecision.GLOBAL_SENSEMAKING
        if cls._AGG_PATTERNS.search(query):
            return QueryRouteDecision.STRUCTURED_AGGREGATION
        if cls._MULTIHOP_PATTERNS.search(query) or has_specific:
            return QueryRouteDecision.LOCAL_MULTIHOP_PPR
        return QueryRouteDecision.FACTUAL_VECTOR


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

            # Phase 1: Multi-Entity Seed Coverage Guarantee (for comparative / multi-entity queries)
            if seed_entity_names and len(seed_entity_names) >= 2:
                for seed_name in seed_entity_names:
                    if len(selected) >= limit or not remaining:
                        break
                    s_low = seed_name.lower().strip()
                    if len(s_low) < 3:
                        continue
                    matching = [i for i in remaining if s_low in chunks[i].text.lower()]
                    if matching:
                        best_i = max(matching, key=lambda i: raw_scores[i])
                        selected.append(best_i)
                        remaining.remove(best_i)

            # Phase 2: Maximal Marginal Relevance (MMR) greedy selection
            lam = self.mmr_lambda
            while len(selected) < limit and remaining:
                if not selected:
                    best_i = max(remaining, key=lambda i: raw_scores[i])
                else:
                    def _mmr_val(idx: int) -> float:
                        t_i = token_sets[idx]
                        max_sim = max(
                            (
                                len(t_i & token_sets[s_idx]) / max(1, len(t_i | token_sets[s_idx]))
                                for s_idx in selected
                            ),
                            default=0.0,
                        )
                        return (lam * norm_scores[idx]) - ((1.0 - lam) * max_sim)

                    best_i = max(remaining, key=_mmr_val)
                selected.append(best_i)
                remaining.remove(best_i)
            order = selected

        result: list[RetrievedChunkContext] = []
        for idx in order:
            chk = chunks[idx]
            chk.rrf_score = round(raw_scores[idx], 5)
            if channel_tag not in chk.retrieval_channels:
                chk.retrieval_channels.append(channel_tag)
            result.append(chk)
        return result
