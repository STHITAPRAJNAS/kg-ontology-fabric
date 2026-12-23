"""
OKF Concept card search with SQL permission/domain/status filtering, exact title/alias matching,
Reciprocal Rank Fusion (full-text + vector), and 10%-band trust/freshness tie-breaking (Task 17).
"""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Literal

from .adapters.pgvector_store import PgVectorStorePort
from .concept_models import ConceptConflict, ConceptRecord, slugify_concept_title
from .models import ConceptCard, domain_matches_filter
from .vector_clustering import (
    EmbeddingProvider,
    SemanticFeatureHashEmbeddingProvider,
)

TrustTier = Literal["human-reviewed", "machine-confirmed", "unverified"]

_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})$"
)
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_QUESTION_PREFIX_RE = re.compile(
    r"^(?:"
    r"what\s+is|what\s+are|what\s+was|what\s+were|what\s+does|what\s+do|"
    r"how\s+is|how\s+are|how\s+do\s+we|how\s+do\s+i|how\s+to|"
    r"define|definition\s+of|meaning\s+of|policy\s+for|policy\s+on|"
    r"explain|describe|tell\s+me\s+about|show\s+me|give\s+me"
    r")\s+(?:the\s+|a\s+|an\s+|our\s+)?",
    re.IGNORECASE,
)
_QUESTION_SUFFIX_RE = re.compile(
    r"\s+(?:defined|calculated|computed|measured|determined|mean|work|"
    r"in\s+(?:january|february|march|april|may|june|july|august|september|october|november|december"
    r"|q[1-4]|fy\d{2,4}|\d{4}))$",
    re.IGNORECASE,
)
_QUERY_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "our",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)
_TRUST_RANK: dict[TrustTier, int] = {
    "human-reviewed": 2,
    "machine-confirmed": 1,
    "unverified": 0,
}


def parse_okf_timestamp(value: Any) -> datetime | None:
    """Parses RFC 3339 timestamps or YYYY-MM-DD dates into UTC `datetime` per OKF v0.3 §5."""
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not isinstance(value, str):
        return None
    s = value.strip()
    if not s:
        return None
    try:
        if _DATE_RE.match(s):
            return datetime.fromisoformat(f"{s}T00:00:00+00:00")
        if _DATETIME_RE.match(s):
            return datetime.fromisoformat(s.upper().replace("Z", "+00:00")).astimezone(timezone.utc)
        dt = datetime.fromisoformat(s.upper().replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def compute_concept_trust(concept: ConceptRecord) -> TrustTier:
    """
    Computes OKF v0.3 §5.3 & §7 trust tier from current verification events (`at >= generated_at`).
    Only `human:<person>` produces `'human-reviewed'`; `team:`, `process:`, or tool actors produce
    `'machine-confirmed'`.
    """
    gen_dt = parse_okf_timestamp(concept.generated_at)
    current_events = []
    for ev in concept.verified:
        by_str = (ev.by or "").strip()
        ev_dt = parse_okf_timestamp(ev.at)
        if not by_str or ev_dt is None:
            continue
        if gen_dt is None or ev_dt >= gen_dt:
            current_events.append(by_str)
    if not current_events:
        return "unverified"
    if any(actor.startswith("human:") for actor in current_events):
        return "human-reviewed"
    return "machine-confirmed"


def is_concept_stale(concept: ConceptRecord, now: datetime | str | None = None) -> bool:
    """Evaluates OKF v0.3 §5.5 staleness (`stale_after` malformed or `now >= stale_after`)."""
    raw = concept.stale_after
    if raw is None or not str(raw).strip():
        return False
    sa_dt = parse_okf_timestamp(raw)
    if sa_dt is None:
        return True
    now_dt = parse_okf_timestamp(now) or datetime.now(timezone.utc)
    return now_dt >= sa_dt


def normalize_concept_surface(text: str) -> str:
    return _NON_ALNUM_RE.sub(" ", str(text or "").lower()).strip()


def extract_query_concept_target(query: str) -> tuple[str, str]:
    """
    Returns `(norm_query, stripped_target)` where `stripped_target` removes question framing
    (e.g. `'What is settled volume?'` -> `('what is settled volume', 'settled volume')`).
    """
    norm_q = normalize_concept_surface(query)
    if not norm_q:
        return "", ""
    core = _QUESTION_PREFIX_RE.sub("", norm_q).strip()
    core = _QUESTION_SUFFIX_RE.sub("", core).strip()
    if core.startswith(("the ", "a ", "an ")):
        core = core.split(" ", 1)[1].strip()
    return norm_q, (core or norm_q)


def query_content_tokens(query: str) -> list[str]:
    norm_q = normalize_concept_surface(query)
    tokens = [t for t in norm_q.split() if len(t) >= 2 and t not in _QUERY_STOPWORDS]
    if tokens:
        return tokens
    return [t for t in norm_q.split() if len(t) >= 2]


def concept_surface_variants(concept: ConceptRecord) -> set[str]:
    """Normalized surface strings for exact title, slug-stem, and alias matching."""
    surfaces: set[str] = set()
    for raw in (concept.title, slugify_concept_title(concept.title).replace("-", " "), *concept.aliases):
        norm = normalize_concept_surface(raw)
        if norm:
            surfaces.add(norm)
    return surfaces


def match_concept_tier(concept: ConceptRecord, norm_q: str, core_q: str) -> int:
    """
    Returns:
      - `2` when `norm_q` or `core_q` is an exact normalized title, slug-stem, or alias match
      - `1` when a whole multi-char title/alias surface appears verbatim inside `norm_q`
      - `0` otherwise
    """
    if not norm_q:
        return 0
    surfaces = concept_surface_variants(concept)
    probes = {p for p in (norm_q, core_q) if len(p) >= 2}
    if surfaces & probes:
        return 2
    padded_q = f" {norm_q} "
    for surf in surfaces:
        if len(surf) >= 4 and f" {surf} " in padded_q:
            return 1
    return 0


def compute_lexical_concept_score(concept: ConceptRecord, q_tokens: Sequence[str]) -> float:
    """Deterministic BM25-weighted field score over title, aliases, description, and sections."""
    if not q_tokens:
        return 0.0
    title_words = set(normalize_concept_surface(concept.title).split())
    alias_words = set(normalize_concept_surface(" ".join(concept.aliases)).split())
    desc_words = set(normalize_concept_surface(concept.description).split())
    body_parts: list[str] = []
    for sec in concept.sections:
        body_parts.append(sec.heading)
        for clm in sec.claims:
            body_parts.append(clm.text)
    body_words = set(normalize_concept_surface(" ".join(body_parts)).split())
    all_words = title_words | alias_words | desc_words | body_words
    if not all_words:
        return 0.0

    total = 0.0
    matched_tokens = 0
    for tok in q_tokens:
        tok_hit = 0.0
        if tok in title_words:
            tok_hit = max(tok_hit, 3.0)
        if tok in alias_words:
            tok_hit = max(tok_hit, 2.8)
        if tok in desc_words:
            tok_hit = max(tok_hit, 1.5)
        if tok in body_words:
            tok_hit = max(tok_hit, 1.0)
        if tok_hit == 0.0 and len(tok) >= 4:
            stem = tok[:5]
            if any(w.startswith(stem) for w in (title_words | alias_words)):
                tok_hit = 2.0
            elif any(w.startswith(stem) for w in (desc_words | body_words)):
                tok_hit = 0.8
        if tok_hit > 0.0:
            matched_tokens += 1
            total += tok_hit
    if matched_tokens == 0:
        return 0.0
    coverage = matched_tokens / len(q_tokens)
    return round((total / (3.0 * len(q_tokens))) * (0.5 + 0.5 * coverage), 6)


def resolve_visible_conflicts_for_caller(
    conflicts: Sequence[ConceptConflict],
    acl_visible_concept_ids: set[str],
) -> tuple[list[ConceptConflict], set[str]]:
    """
    Filters `conflicts` to ONLY open conflicts where EVERY participating concept is visible to
    the caller (`len >= 2` and all in `acl_visible_concept_ids`). Never leaks hidden conflict sides.
    """
    visible_confs: list[ConceptConflict] = []
    conflicted_cids: set[str] = set()
    for conf in conflicts:
        if conf.status != "open":
            continue
        if len(conf.concept_ids) >= 2 and all(
            cid in acl_visible_concept_ids for cid in conf.concept_ids
        ):
            visible_confs.append(conf)
            conflicted_cids.update(conf.concept_ids)
    return visible_confs, conflicted_cids


async def visible_conflicts_for(
    tenant_id: str,
    concept_ids: Sequence[str],
    *,
    caller_acl_groups: Sequence[str] | None,
    statuses: Sequence[str],
    vector_store: PgVectorStorePort,
    include_shared: bool = True,
) -> tuple[list[ConceptConflict], list[ConceptRecord]]:
    """
    Open conflicts that touch `concept_ids` and whose every side the caller can see, together with
    the concepts involved. Reads only those concepts, not the whole tenant.
    """
    if not concept_ids:
        return [], []
    conflicts = await vector_store.list_concept_conflicts(
        tenant_id, status="open", concept_ids=list(concept_ids), include_shared=include_shared
    )
    visible: dict[str, ConceptRecord] = {}
    for cid in sorted({cid for conf in conflicts for cid in conf.concept_ids}):
        rec = await vector_store.get_concept(
            tenant_id, cid, caller_acl_groups=caller_acl_groups, include_shared=include_shared
        )
        if rec is not None and rec.status in statuses:
            visible[cid] = rec
    shown, involved = resolve_visible_conflicts_for_caller(conflicts, set(visible))
    return shown, [visible[cid] for cid in sorted(involved)]


async def search_concepts(
    tenant_id: str,
    query: str,
    *,
    caller_acl_groups: Sequence[str] | None,
    domain_filter: Sequence[str] | None = None,
    top_k: int = 5,
    include_drafts: bool = False,
    vector_store: PgVectorStorePort | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    now: datetime | str | None = None,
    include_shared: bool = True,
) -> list[ConceptCard]:
    """
    Searches ACL-, status-, and domain-filtered OKF concepts:
      1. Permission, domain, and status filtering are executed inside the store/SQL query.
      2. Exact normalized title or alias matches rank first.
      3. Remaining candidates are ranked by Reciprocal Rank Fusion (RRF) of full-text and vector search.
      4. Within 10% relevance score bands, reviewed (`human-reviewed` > `machine-confirmed` > `unverified`)
         and current (`not stale` > `stale`) break ties without lifting irrelevant concepts.
      5. `has_visible_conflict` is `True` ONLY when the caller has ACL visibility to ALL sides of an open conflict.
    """
    if vector_store is None:
        raise ValueError("search_concepts requires a configured vector_store.")
    clean_q = (query or "").strip()
    if not clean_q or top_k <= 0:
        return []

    embedder = embedding_provider or getattr(vector_store, "embedding_provider", None) or SemanticFeatureHashEmbeddingProvider()
    dim = int(getattr(vector_store, "canonical_dim", 256))
    q_vec = embedder.embed_text(clean_q, dim=dim)
    statuses = ["stable", "draft"] if include_drafts else ["stable"]

    candidate_Limit = max(top_k * 8, 40)
    scored_rows = await vector_store.search_concept_records(
        tenant_id=tenant_id,
        query_text=clean_q,
        query_embedding=q_vec,
        caller_acl_groups=caller_acl_groups,
        domain_filter=domain_filter,
        statuses=statuses,
        limit=candidate_Limit,
        include_shared=include_shared,
    )
    norm_q, core_q = extract_query_concept_target(clean_q)
    # A question that names a retired concept gets its replacement (OKF v0.3 5.4)
    renamed: dict[str, int] = {}
    for row in await vector_store.search_concept_records(
        tenant_id=tenant_id, query_text=clean_q, query_embedding=q_vec, caller_acl_groups=caller_acl_groups,
        domain_filter=domain_filter, statuses=["deprecated"], limit=10, include_shared=include_shared,
    ):
        old: ConceptRecord = row["concept"]
        tier = match_concept_tier(old, norm_q, core_q)
        if tier == 0:
            continue
        rec, seen = old, {old.concept_id}
        while rec is not None and rec.status == "deprecated" and rec.superseded_by and rec.superseded_by not in seen:
            seen.add(rec.superseded_by)
            rec = await vector_store.get_concept(tenant_id, rec.superseded_by, caller_acl_groups=caller_acl_groups, include_shared=include_shared)
        if rec is None or rec.status not in statuses or not domain_matches_filter(rec.domain_path, domain_filter):
            continue
        renamed[rec.concept_id] = max(tier, renamed.get(rec.concept_id, 0))
        if rec.concept_id not in {r["concept"].concept_id for r in scored_rows}:
            scored_rows = [*scored_rows, {**row, "concept": rec}]
    if not scored_rows:
        return []

    # `has_visible_conflict` must reflect every domain, but only sides the caller can see
    visible_confs, _ = await visible_conflicts_for(
        tenant_id,
        [item["concept"].concept_id for item in scored_rows],
        caller_acl_groups=caller_acl_groups,
        statuses=statuses,
        include_shared=include_shared,
        vector_store=vector_store,
    )
    visible_conflicted_cids = {cid for conf in visible_confs for cid in conf.concept_ids}

    q_tokens = query_content_tokens(clean_q)

    # Compute exact tier, lexical rank, and vector rank across SQL-filtered candidates
    enriched: list[dict[str, Any]] = []
    for item in scored_rows:
        rec: ConceptRecord = item["concept"]
        sql_lex = float(item.get("lexical_score") or 0.0)
        vec_sim = max(0.0, float(item.get("vector_score") or 0.0))
        field_lex = compute_lexical_concept_score(rec, q_tokens)
        comb_lex = max(sql_lex, field_lex)
        tier = max(match_concept_tier(rec, norm_q, core_q), renamed.get(rec.concept_id, 0))

        # Reject irrelevant concepts so trust tie-breaking can never promote noise
        if tier == 0 and comb_lex <= 0.0 and vec_sim < 0.25:
            continue
        if tier == 0 and field_lex <= 0.0 and sql_lex <= 0.0 and vec_sim < 0.45:
            continue

        enriched.append(
            {
                "concept": rec,
                "tier": tier,
                "lex": comb_lex,
                "vec": vec_sim,
                "trust": compute_concept_trust(rec),
                "stale": is_concept_stale(rec, now=now),
            }
        )

    if not enriched:
        return []

    # Reciprocal Rank Fusion (k = 60) over lexical and vector rankings
    rrf_k = 60.0
    max_rrf = 2.0 / (rrf_k + 1.0)

    lex_positive = sorted(
        [e for e in enriched if e["lex"] > 0.0],
        key=lambda e: (-e["lex"], e["concept"].concept_id),
    )
    lex_rank_map = {e["concept"].concept_id: idx + 1 for idx, e in enumerate(lex_positive)}

    vec_positive = sorted(
        [e for e in enriched if e["vec"] > 0.0],
        key=lambda e: (-e["vec"], e["concept"].concept_id),
    )
    vec_rank_map = {e["concept"].concept_id: idx + 1 for idx, e in enumerate(vec_positive)}

    for e in enriched:
        cid = e["concept"].concept_id
        r_lex = lex_rank_map.get(cid)
        r_vec = vec_rank_map.get(cid)
        rrf_val = (1.0 / (rrf_k + r_lex) if r_lex is not None else 0.0) + (
            1.0 / (rrf_k + r_vec) if r_vec is not None else 0.0
        )
        norm_rrf = rrf_val / max_rrf
        if e["tier"] == 2:
            # Exact title or alias match tier
            raw_rel = 1.0 + 0.05 * norm_rrf + 0.02 * e["vec"]
        elif e["tier"] == 1:
            # Verbatim title/alias phrase named inside question
            raw_rel = 0.78 + 0.14 * norm_rrf + 0.05 * e["vec"]
        else:
            raw_rel = 0.65 * norm_rrf + 0.20 * min(1.0, e["lex"]) + 0.10 * e["vec"]
        e["raw_score"] = round(raw_rel, 6)

    # Sort primarily by exact_tier, then raw relevance
    enriched.sort(
        key=lambda e: (
            -(1 if e["tier"] == 2 else 0),
            -e["raw_score"],
            e["concept"].concept_id,
        )
    )

    # 10% relevance band tie-breaking: within 10% of the band anchor's `raw_score` (and same exact-match class),
    # prefer higher trust (`human-reviewed` > `machine-confirmed` > `unverified`) and current (`not stale` > `stale`).
    final_ordered: list[dict[str, Any]] = []
    idx = 0
    n = len(enriched)
    while idx < n:
        anchor = enriched[idx]
        anchor_is_exact = anchor["tier"] == 2
        threshold = anchor["raw_score"] * 0.90
        band = [anchor]
        j = idx + 1
        while j < n:
            cand = enriched[j]
            if (cand["tier"] == 2) != anchor_is_exact:
                break
            if cand["raw_score"] + 1e-9 >= threshold:
                band.append(cand)
                j += 1
            else:
                break
        band.sort(
            key=lambda e: (
                -_TRUST_RANK[e["trust"]],
                0 if not e["stale"] else 1,
                -e["raw_score"],
                e["concept"].concept_id,
            )
        )
        final_ordered.extend(band)
        idx = j

    cards: list[ConceptCard] = []
    for e in final_ordered[:top_k]:
        rec = e["concept"]
        disp_score = round(min(1.0, e["raw_score"]) if not math.isnan(e["raw_score"]) else 0.0, 4)
        cards.append(
            ConceptCard(
                concept_id=rec.concept_id,
                title=rec.title,
                description=rec.description,
                kind=rec.kind.value,
                domain_path=rec.domain_path,
                trust=e["trust"],
                status=rec.status,
                stale=e["stale"],
                has_visible_conflict=(rec.concept_id in visible_conflicted_cids),
                score=disp_score,
            )
        )
    return cards
