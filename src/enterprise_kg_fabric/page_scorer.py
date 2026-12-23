from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import struct
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from .page_assembler import PageRecord
from .vector_clustering import (
    EmbeddingProvider,
    SemanticFeatureHashEmbeddingProvider,
    cosine_similarity,
)

_WORD_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_NUMBER_RE = re.compile(r"(?<![a-z0-9_])\d+(?:[.,]\d+)*(?:\s*%|\b)")
_HEADING_LINE_RE = re.compile(r"^\s*#{1,4}\s+(.+?)\s*$", re.M)
_MEETING_DATE_TITLE_RE = re.compile(
    r"^\s*\d{4}[-/]\d{2}[-/]\d{2}\b.*\b(notes?|sync|standup|meeting|retro|minutes|1:1)\b",
    re.I,
)

# Negation & inclusion/exclusion polarity tokens that indicate a potential semantic conflict
# between otherwise near-identical pages (must NEVER be collapsed by deduplication!).
_POLARITY_CONFLICT_STEMS: dict[str, str] = {
    "not": "not",
    "never": "never",
    "no": "no",
    "none": "none",
    "without": "without",
    "neither": "neither",
    "nor": "nor",
    "cannot": "cannot",
    "cant": "cannot",
    "except": "except",
    "exclude": "exclude",
    "excludes": "exclude",
    "excluding": "exclude",
    "excluded": "exclude",
    "exclusion": "exclude",
    "include": "include",
    "includes": "include",
    "including": "include",
    "included": "include",
    "inclusion": "include",
    "prohibit": "prohibit",
    "prohibits": "prohibit",
    "prohibited": "prohibit",
    "forbid": "prohibit",
    "forbidden": "prohibit",
    "mandatory": "mandatory",
    "optional": "optional",
    "must": "must",
    "may": "may",
}

_SKIP_STATUSES = frozenset({"archived", "trashed", "deleted", "obsolete"})
_SKIP_LABELS = frozenset({"archived", "archive", "template", "meeting-notes", "meeting_notes", "scratch"})
_SKIP_TITLE_CUES = (
    "[template]",
    "template:",
    "page template",
    "meeting notes",
    "standup notes",
    "weekly sync",
    "biweekly sync",
    "sprint retro",
    "retro notes",
    "1:1 notes",
    "minutes:",
)

_APPROVED_AUTHORITY_LABELS = frozenset(
    {
        "approved",
        "certified",
        "policy",
        "standard",
        "official",
        "canonical",
        "governed",
        "sox",
        "gaap",
    }
)
_CONCEPT_LABELS = _APPROVED_AUTHORITY_LABELS | frozenset(
    {
        "metric",
        "kpi",
        "definition",
        "glossary",
        "concept",
        "terminology",
        "runbook",
        "playbook",
        "sop",
        "system",
        "service",
        "architecture",
        "component",
        "compliance",
    }
)
_UNOFFICIAL_SPACE_CUES = ("sandbox", "scratch", "personal", "draft", "archive", "test", "tmp")

_TITLE_CONCEPT_CUES = (
    "definition",
    "glossary",
    "metric",
    "kpi",
    "policy",
    "standard",
    "runbook",
    "playbook",
    "sop",
    "architecture",
    "specification",
    "adr",
    "decision record",
    "guideline",
)
_HEADING_CONCEPT_CUES = (
    "definition",
    "calculation",
    "formula",
    "scope",
    "policy",
    "rules",
    "procedure",
    "runbook",
    "steps",
    "architecture",
    "dependencies",
    "ownership",
    "governance",
)
_BODY_CONCEPT_PHRASES = (
    "is defined as",
    "refers to",
    "is calculated as",
    "is measured as",
    "must not",
    "shall not",
    "is required to",
    "excludes ",
    "includes ",
    "depends on ",
)

# Deterministic 64-permutation universal hashing coefficients mod Mersenne prime (2^61 - 1)
_MERSENNE_61 = (1 << 61) - 1
_MINHASH_NUM_PERMS = 64
_MINHASH_BANDS = 16
_MINHASH_ROWS_PER_BAND = 4


def _build_minhash_coeffs() -> list[tuple[int, int]]:
    coeffs: list[tuple[int, int]] = []
    for i in range(_MINHASH_NUM_PERMS):
        digest = hashlib.sha256(f"kg-fabric-minhash-perm-{i}".encode("utf-8")).digest()
        a_raw, b_raw = struct.unpack(">QQ", digest[:16])
        a = (a_raw % (_MERSENNE_61 - 1)) + 1
        b = b_raw % _MERSENNE_61
        coeffs.append((a, b))
    return coeffs


_MINHASH_COEFFS = _build_minhash_coeffs()


class PageKind(str, Enum):
    DEFINITION = "DEFINITION"
    METRIC = "METRIC"
    POLICY = "POLICY"
    RUNBOOK = "RUNBOOK"
    SYSTEM = "SYSTEM"
    DECISION = "DECISION"
    OTHER = "OTHER"
    SKIP = "SKIP"


class ScoreWeights(BaseModel):
    demand: float = 0.25
    concept: float = 0.25
    authority: float = 0.20
    links: float = 0.15
    usage: float = 0.15
    staleness: float = -0.20
    duplication: float = -0.50


class PageScore(BaseModel):
    page_id: str
    kb_id: str
    kind: PageKind
    score: float
    signals: dict[str, float] = Field(default_factory=dict)
    missing: list[str] = Field(default_factory=list)
    duplicate_of: str | None = None
    reasons: list[str] = Field(default_factory=list)
    # Distinct callers whose question this page answered when no concept could
    proven_demand: int = 0


def _parse_utc(raw: datetime | str | None) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.astimezone(timezone.utc) if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    s = str(raw).strip()
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            d = date.fromisoformat(s)
            return datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
        except ValueError:
            return None
    iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        return None
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _percentile_95(values: Sequence[int]) -> float:
    if not values:
        return 0.0
    ordered = sorted(max(0, int(v)) for v in values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = 0.95 * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _lookup_page_text(
    idx: int,
    page: PageRecord,
    texts: Mapping[str, str] | Sequence[str],
) -> str:
    if isinstance(texts, Mapping):
        for key in (f"{page.kb_id}::{page.page_id}", f"{page.kb_id}:{page.page_id}", page.page_id, page.doc_id):
            if key in texts:
                return str(texts[key] or "")
        return ""
    return str(texts[idx] or "") if idx < len(texts) else ""


_WHOLE_PHRASE_CACHE: dict[str, re.Pattern[str]] = {}


def _has_whole_phrase(haystack_low: str, phrase: str) -> bool:
    """
    Matches `phrase` on whole-word boundaries (allowing direct English plural `-s`/`-es`/`-ies`
    only on the trailing word) so partial substrings like 'rate' in 'Corporate'/'Configuration'
    or 'ratio' in 'Migration'/'Operations' or 'api' in 'Capital' NEVER false-match.
    """
    clean = phrase.strip().lower()
    if not clean or not haystack_low:
        return False
    pat = _WHOLE_PHRASE_CACHE.get(clean)
    if pat is None:
        if not re.search(r"[a-z0-9]", clean):
            pat = re.compile(re.escape(clean))
        else:
            prefix = r"(?<![a-z0-9])" if clean[0].isalnum() else ""
            if clean[-1].isalpha() and len(clean) >= 3:
                if clean.endswith("y") and len(clean) >= 4 and clean[-2] not in "aeiou":
                    stem_expr = f"(?:{re.escape(clean)}|{re.escape(clean[:-1])}ies)"
                else:
                    stem_expr = f"{re.escape(clean)}(?:s|es)?"
                suffix = r"(?![a-z0-9])"
            elif clean[-1].isalnum():
                stem_expr = re.escape(clean)
                suffix = r"(?![a-z0-9])"
            else:
                stem_expr = re.escape(clean)
                suffix = ""
            pat = re.compile(f"{prefix}{stem_expr}{suffix}")
        _WHOLE_PHRASE_CACHE[clean] = pat
    return pat.search(haystack_low) is not None


def _has_any_whole_phrase(haystack_low: str, phrases: Sequence[str]) -> bool:
    return any(_has_whole_phrase(haystack_low, p) for p in phrases)


def _classify_page(page: PageRecord, text: str, words: Sequence[str]) -> tuple[PageKind, str]:
    status_low = page.status.strip().lower()
    labels_low = {lbl.strip().lower() for lbl in page.labels if lbl.strip()}
    title_low = page.title.strip().lower()
    text_low = text.lower()

    if status_low in _SKIP_STATUSES:
        return PageKind.SKIP, f"skipped ({status_low} status)"
    if labels_low & _SKIP_LABELS:
        hit = sorted(labels_low & _SKIP_LABELS)[0]
        return PageKind.SKIP, f"skipped ({hit} label)"
    if _has_any_whole_phrase(title_low, _SKIP_TITLE_CUES) or _MEETING_DATE_TITLE_RE.match(title_low):
        return PageKind.SKIP, "skipped (template or meeting notes)"
    # Glossary entries and small policies are often short, so a short page with a clear label or
    # title still counts. Without one there is too little to go on.
    named_on_purpose = bool(labels_low & _CONCEPT_LABELS) or _has_any_whole_phrase(
        title_low, _TITLE_CONCEPT_CUES
    )
    if len(words) < (12 if named_on_purpose else 40):
        return PageKind.SKIP, f"skipped (under 40 words: {len(words)})"

    if (
        labels_low & {"metric", "kpi", "financial-metric"}
        or _has_any_whole_phrase(
            title_low,
            ("metric", "kpi", "margin", "revenue", "volume", "rate", "ratio", "shrinkage", "turnover"),
        )
        or _has_any_whole_phrase(
            text_low, ("is calculated as", "is measured as", "numerator", "denominator", "formula:")
        )
    ):
        return PageKind.METRIC, "classified as metric"

    if (
        labels_low & {"runbook", "playbook", "sop", "operations"}
        or _has_any_whole_phrase(
            title_low, ("runbook", "playbook", "sop", "failover", "troubleshooting", "incident")
        )
        or (
            len(re.findall(r"^\s*\d+\.\s+\S+", text, flags=re.M)) >= 3
            and _has_any_whole_phrase(
                text_low, ("step", "verify", "rollback", "escalate", "drain", "restart")
            )
        )
    ):
        return PageKind.RUNBOOK, "classified as runbook"

    if (
        labels_low & {"policy", "standard", "compliance", "governance"}
        or _has_any_whole_phrase(
            title_low, ("policy", "standard", "compliance", "control", "mandate", "governance")
        )
        or _has_any_whole_phrase(
            text_low,
            ("must not", "shall not", "is prohibited", "approval threshold", "compliance requirement"),
        )
    ):
        return PageKind.POLICY, "classified as policy"

    if (
        labels_low & {"adr", "decision", "rfc"}
        or _has_any_whole_phrase(title_low, ("adr-", "adr:", "decision record", "rfc-", "rfc:"))
    ):
        return PageKind.DECISION, "classified as decision"

    if (
        labels_low & {"system", "service", "architecture", "component"}
        or _has_any_whole_phrase(
            title_low,
            ("service", "system", "architecture", "database", "api", "engine", "pipeline"),
        )
        or _has_any_whole_phrase(
            text_low,
            ("depends on", "deployed in", "microservice", "sla", "upstream", "downstream"),
        )
    ):
        return PageKind.SYSTEM, "classified as system"

    if (
        labels_low & {"definition", "glossary", "concept", "terminology"}
        or _has_any_whole_phrase(
            title_low, ("definition", "glossary", "overview", "concept", "what is")
        )
        or _has_any_whole_phrase(text_low, ("is defined as", "refers to", "denotes"))
    ):
        return PageKind.DEFINITION, "classified as definition"

    return PageKind.OTHER, "classified as general page"


def _compute_concept_signal(page: PageRecord, text: str) -> tuple[float, str]:
    title_low = page.title.strip().lower()
    labels_low = {lbl.strip().lower() for lbl in page.labels if lbl.strip()}
    if (
        labels_low
        & (
            _APPROVED_AUTHORITY_LABELS
            | {"definition", "glossary", "metric", "kpi", "runbook", "playbook", "system", "architecture", "adr"}
        )
    ) or _has_any_whole_phrase(title_low, _TITLE_CONCEPT_CUES):
        return 1.0, "title/label concept cue"
    headings = [m.group(1).strip().lower() for m in _HEADING_LINE_RE.finditer(text)]
    if any(_has_any_whole_phrase(h, _HEADING_CONCEPT_CUES) for h in headings):
        return 0.6, "heading concept cue"
    text_low = text.lower()
    if _has_any_whole_phrase(text_low, _BODY_CONCEPT_PHRASES):
        return 0.4, "definitional body phrase"
    return 0.0, ""


def _compute_authority_signal(page: PageRecord) -> tuple[float | None, str]:
    has_labels = bool(page.labels)
    space_clean = page.space.strip()
    author_clean = page.author.strip()
    if not has_labels and not space_clean and not author_clean:
        return None, ""

    best = 0.0
    reason = ""
    labels_low = {lbl.strip().lower() for lbl in page.labels if lbl.strip()}
    if labels_low & _APPROVED_AUTHORITY_LABELS:
        best = 1.0
        reason = "approved/policy label"
    if space_clean:
        sp_low = space_clean.lower()
        is_unofficial = sp_low.startswith("~") or any(u in sp_low for u in _UNOFFICIAL_SPACE_CUES)
        if not is_unofficial and best < 0.8:
            best = 0.8
            reason = f"official space '{space_clean}'"
    if author_clean and author_clean.lower() not in {"unknown", "anonymous", "none", "n/a"} and best < 0.5:
        best = 0.5
        reason = f"named author '{author_clean}'"
    return best, reason


def _shingle_hashes(words: Sequence[str], k: int = 5) -> set[int]:
    if not words:
        return set()
    if len(words) < k:
        gram = " ".join(words)
        h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big") & _MERSENNE_61
        return {h}
    out: set[int] = set()
    for i in range(len(words) - k + 1):
        gram = " ".join(words[i : i + k])
        h = int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big") & _MERSENNE_61
        out.add(h)
    return out


def _minhash_signature(shingles: set[int]) -> tuple[int, ...]:
    if not shingles:
        return (_MERSENNE_61,) * _MINHASH_NUM_PERMS
    sig: list[int] = []
    for a, b in _MINHASH_COEFFS:
        min_val = min(((a * x + b) % _MERSENNE_61) for x in shingles)
        sig.append(min_val)
    return tuple(sig)


def _conflict_fingerprint(words: Sequence[str], raw_text: str) -> tuple[frozenset[str], frozenset[str]]:
    """
    Extracts `(normalized_numbers, polarity_stems)` from a page.
    If two near-duplicate pages differ in numbers or negation/inclusion-exclusion polarity,
    they represent a potential business conflict and MUST NOT be deduplicated!
    """
    nums = frozenset(re.sub(r"[\s,]", "", m.group(0)) for m in _NUMBER_RE.finditer(raw_text.lower()))
    pols = frozenset(_POLARITY_CONFLICT_STEMS[w] for w in words if w in _POLARITY_CONFLICT_STEMS)
    return nums, pols


def _find_near_duplicates(
    pages: Sequence[PageRecord],
    words_per_page: Sequence[list[str]],
    raw_texts: Sequence[str],
    authority_vals: Sequence[float | None],
    updated_dts: Sequence[datetime | None],
) -> dict[int, int]:
    """
    Banded 64-permutation 5-shingle MinHash + exact normalized hash deduplication (Jaccard >= 0.85).
    Returns `{loser_idx: winner_idx}` keeping higher authority first, then newer `updated_at`.
    """
    n = len(pages)
    if n <= 1:
        return {}

    norm_hashes: list[str] = [
        hashlib.sha256(" ".join(words).encode("utf-8")).hexdigest() for words in words_per_page
    ]
    shingles_list: list[set[int]] = [_shingle_hashes(words, k=5) for words in words_per_page]
    conflict_fps = [_conflict_fingerprint(words_per_page[i], raw_texts[i]) for i in range(n)]
    acl_keys = [
        tuple(sorted({g.strip().lower() for g in p.acl_groups if g.strip()})) for p in pages
    ]

    # Rank pages by canonical preference: higher authority -> newer timestamp -> deterministic ID
    epoch_zero = datetime(1970, 1, 1, tzinfo=timezone.utc)

    def _pref_key(i: int) -> tuple[float, float, str, str]:
        auth = authority_vals[i] if authority_vals[i] is not None else -1.0
        ts = (updated_dts[i] or epoch_zero).timestamp()
        return (auth, ts, pages[i].kb_id, pages[i].page_id)

    # Sort indices from highest-preference winner to lowest
    ranked_indices = sorted(range(n), key=lambda i: (-_pref_key(i)[0], -_pref_key(i)[1], pages[i].kb_id, pages[i].page_id))
    rank_pos = {idx: pos for pos, idx in enumerate(ranked_indices)}

    exact_buckets: dict[str, list[int]] = {}
    band_buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    for i in ranked_indices:
        if not words_per_page[i]:
            continue
        exact_buckets.setdefault(norm_hashes[i], []).append(i)
        sig = _minhash_signature(shingles_list[i])
        for b in range(_MINHASH_BANDS):
            start = b * _MINHASH_ROWS_PER_BAND
            band_key = (b, sig[start : start + _MINHASH_ROWS_PER_BAND])
            band_buckets.setdefault(band_key, []).append(i)

    candidate_pairs: set[tuple[int, int]] = set()
    for bucket in (*exact_buckets.values(), *band_buckets.values()):
        if len(bucket) < 2:
            continue
        # Within a bucket, compare members against the top few higher-ranked candidates
        # (avoids quadratic blowup even on giant identical-template buckets!)
        anchors = bucket[:8]
        for wi in anchors:
            for li in bucket:
                if rank_pos[wi] < rank_pos[li]:
                    candidate_pairs.add((wi, li))

    duplicate_of_idx: dict[int, int] = {}
    for wi, li in sorted(candidate_pairs, key=lambda pair: (rank_pos[pair[0]], rank_pos[pair[1]])):
        if li in duplicate_of_idx or wi in duplicate_of_idx:
            continue
        # Never deduplicate across different ACL visibility scopes!
        if acl_keys[wi] != acl_keys[li]:
            continue
        # Never collapse pages whose numbers or negation/polarity words differ!
        if conflict_fps[wi] != conflict_fps[li]:
            continue
        if norm_hashes[wi] == norm_hashes[li]:
            duplicate_of_idx[li] = wi
            continue
        s_w = shingles_list[wi]
        s_l = shingles_list[li]
        union_sz = len(s_w | s_l)
        if union_sz == 0:
            continue
        jacc = len(s_w & s_l) / union_sz
        if jacc >= 0.85:
            duplicate_of_idx[li] = wi

    return duplicate_of_idx


def score_pages(
    pages: Sequence[PageRecord],
    texts: Mapping[str, str] | Sequence[str],
    *,
    demand_questions: Sequence[str] = (),
    weights: ScoreWeights | None = None,
    now: datetime | str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    page_embeddings: dict[tuple[str, str], list[float]] | None = None,
    demand_pages: Mapping[tuple[str, str], int] | None = None,
) -> list[PageScore]:
    """
    Classifies, de-duplicates, and scores assembled pages in `[0, 1]` with zero LLM calls.
    Missing positive signals rescale the denominator by present weights so missing telemetry
    (e.g. absent `view_count` or `inbound_links`) never masquerades as zero usage.
    `demand_pages` holds pages whose raw text answered real questions that no concept could, with
    the number of distinct callers. Such a page gets full demand.
    """
    if not pages:
        return []
    w = weights or ScoreWeights()
    now_dt = _parse_utc(now) or datetime.now(timezone.utc)
    embedder = embedding_provider or SemanticFeatureHashEmbeddingProvider(default_dim=256)

    raw_texts = [_lookup_page_text(i, p, texts) for i, p in enumerate(pages)]
    words_per_page = [_WORD_RE.findall(f"{p.title} {txt}".lower()) for p, txt in zip(pages, raw_texts)]
    body_words_per_page = [
        (_WORD_RE.findall(txt.lower()) if txt.strip() else words_per_page[idx])
        for idx, txt in enumerate(raw_texts)
    ]

    # Embed every page once as `title + first 500 characters` in the unified service vector space
    embed_inputs = [f"{p.title}\n{txt[:500]}".strip() for p, txt in zip(pages, raw_texts)]
    p_vecs = embedder.embed_batch(embed_inputs)
    if page_embeddings is not None:
        for p, vec in zip(pages, p_vecs):
            page_embeddings[(p.kb_id, p.page_id)] = vec

    clean_questions = [str(q).strip() for q in demand_questions if str(q).strip()]
    q_vecs = embedder.embed_batch(clean_questions) if clean_questions else []

    # Domain-scoped p95 denominators for `links` and `usage`
    links_by_dom: dict[str, list[int]] = {}
    views_by_dom: dict[str, list[int]] = {}
    all_links: list[int] = []
    all_views: list[int] = []
    for p in pages:
        dom_key = p.domain_path.split("/", 1)[0] if p.domain_path else ""
        if p.inbound_links is not None:
            links_by_dom.setdefault(dom_key, []).append(p.inbound_links)
            all_links.append(p.inbound_links)
        if p.view_count is not None:
            views_by_dom.setdefault(dom_key, []).append(p.view_count)
            all_views.append(p.view_count)

    global_links_p95 = _percentile_95(all_links)
    global_views_p95 = _percentile_95(all_views)
    dom_links_p95 = {
        d: (_percentile_95(vals) if len(vals) >= 2 else global_links_p95)
        for d, vals in links_by_dom.items()
    }
    dom_views_p95 = {
        d: (_percentile_95(vals) if len(vals) >= 2 else global_views_p95)
        for d, vals in views_by_dom.items()
    }

    authority_vals: list[float | None] = []
    authority_reasons: list[str] = []
    updated_dts: list[datetime | None] = []
    for p in pages:
        a_val, a_reason = _compute_authority_signal(p)
        authority_vals.append(a_val)
        authority_reasons.append(a_reason)
        updated_dts.append(_parse_utc(p.updated_at))

    dup_map = _find_near_duplicates(
        pages, body_words_per_page, raw_texts, authority_vals, updated_dts
    )

    scored: list[PageScore] = []
    for i, p in enumerate(pages):
        txt = raw_texts[i]
        words = words_per_page[i]
        kind, kind_reason = _classify_page(p, txt, words)

        signals: dict[str, float] = {}
        missing: list[str] = []
        reasons: list[str] = [kind_reason]

        # 1. demand (0.25)
        askers = (demand_pages or {}).get((p.kb_id, p.page_id), 0)
        if askers:
            signals["demand"] = 1.0
            reasons.append(f"answered questions from {askers} callers that no concept covered")
        elif q_vecs:
            best_cos = max(cosine_similarity(p_vecs[i], qv) for qv in q_vecs)
            dem_sig = min(1.0, max(0.0, (best_cos - 0.5) / 0.4))
            signals["demand"] = round(dem_sig, 4)
            if dem_sig >= 0.5:
                reasons.append(f"strong question demand ({dem_sig:.2f})")
        elif demand_pages:
            signals["demand"] = 0.0
        else:
            missing.append("demand")

        # 2. concept (0.25)
        c_sig, c_reason = _compute_concept_signal(p, txt)
        signals["concept"] = round(c_sig, 4)
        if c_reason:
            reasons.append(c_reason)

        # 3. authority (0.20)
        a_val = authority_vals[i]
        if a_val is None:
            missing.append("authority")
        else:
            signals["authority"] = round(a_val, 4)
            if authority_reasons[i]:
                reasons.append(authority_reasons[i])

        # 4. links (0.15)
        dom_key = p.domain_path.split("/", 1)[0] if p.domain_path else ""
        if p.inbound_links is None:
            missing.append("links")
        else:
            p95_l = dom_links_p95.get(dom_key, global_links_p95)
            l_sig = (
                min(1.0, math.log1p(max(0, p.inbound_links)) / math.log1p(p95_l))
                if p95_l > 0
                else 0.0
            )
            signals["links"] = round(l_sig, 4)
            if l_sig >= 0.6:
                reasons.append(f"high inbound links ({p.inbound_links})")

        # 5. usage (0.15)
        if p.view_count is None:
            missing.append("usage")
        else:
            p95_v = dom_views_p95.get(dom_key, global_views_p95)
            u_sig = (
                min(1.0, math.log1p(max(0, p.view_count)) / math.log1p(p95_v))
                if p95_v > 0
                else 0.0
            )
            signals["usage"] = round(u_sig, 4)
            if u_sig >= 0.6:
                reasons.append(f"high view count ({p.view_count})")

        # 6. staleness (-0.20)
        u_dt = updated_dts[i]
        if u_dt is None:
            missing.append("staleness")
        else:
            age_years = max(0.0, (now_dt - u_dt).total_seconds() / (365.25 * 86400.0))
            st_sig = 0.0 if age_years <= 1.0 else min(1.0, (age_years - 1.0) / 3.0)
            signals["staleness"] = round(st_sig, 4)
            if st_sig >= 0.5:
                reasons.append(f"stale ({age_years:.1f}y old)")

        # 7. duplication (-0.50)
        dup_of: str | None = None
        if i in dup_map:
            winner = pages[dup_map[i]]
            dup_of = winner.page_id if winner.kb_id == p.kb_id else f"{winner.kb_id}:{winner.page_id}"
            signals["duplication"] = 1.0
            reasons.append(f"near-duplicate of {dup_of}")
        else:
            signals["duplication"] = 0.0

        pos_pairs = (
            ("demand", w.demand),
            ("concept", w.concept),
            ("authority", w.authority),
            ("links", w.links),
            ("usage", w.usage),
        )
        pos_num = sum(weight * signals[name] for name, weight in pos_pairs if name in signals)
        pos_den = sum(weight for name, weight in pos_pairs if name in signals)
        pos_rescaled = (pos_num / pos_den) if pos_den > 0 else 0.0

        penalty = (w.staleness * signals.get("staleness", 0.0)) + (
            w.duplication * signals.get("duplication", 0.0)
        )
        final_score = 0.0 if kind == PageKind.SKIP else max(0.0, min(1.0, pos_rescaled + penalty))

        scored.append(
            PageScore(
                page_id=p.page_id,
                kb_id=p.kb_id,
                kind=kind,
                score=round(final_score, 6),
                signals=signals,
                missing=missing,
                duplicate_of=dup_of,
                reasons=reasons,
                proven_demand=askers,
            )
        )

    scored.sort(
        key=lambda s: (
            1 if s.kind == PageKind.SKIP else 0,
            -s.score,
            s.kb_id,
            s.page_id,
        )
    )
    return scored


def format_page_scores_csv(
    scores: Sequence[PageScore],
    titles_by_key: Mapping[tuple[str, str], str] | None = None,
) -> str:
    """Formats `PageScore` rows as CSV with one readable reason summary per row."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(
        ["kb_id", "page_id", "title", "kind", "score", "duplicate_of", "missing", "reason"]
    )
    t_map = titles_by_key or {}
    for sc in scores:
        writer.writerow(
            [
                sc.kb_id,
                sc.page_id,
                t_map.get((sc.kb_id, sc.page_id), sc.page_id),
                sc.kind.value,
                f"{sc.score:.4f}",
                sc.duplicate_of or "",
                ";".join(sc.missing),
                "; ".join(sc.reasons),
            ]
        )
    return buf.getvalue()


def write_page_scores_csv(
    out_path: str | Path,
    scores: Sequence[PageScore],
    titles_by_key: Mapping[tuple[str, str], str] | None = None,
) -> Path:
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(format_page_scores_csv(scores, titles_by_key), encoding="utf-8", newline="\n")
    return dest
