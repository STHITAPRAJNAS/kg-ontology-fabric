from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from itertools import accumulate
from pathlib import Path
from typing import Any

import numpy as np
from datasketch import MinHash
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

_MERSENNE_61 = (1 << 61) - 1
_MINHASH_NUM_PERMS = 64
_MINHASH_BANDS = 16
_MINHASH_ROWS_PER_BAND = 4
_ANCHORS_PER_BUCKET = 8
# Two texts with 85% of their shingles in common agree in about 54 of the 64 places of the signature.
# 32 or fewer happens once in ten billion such pairs, so these need no reading.
_MIN_EQUAL_PLACES = 33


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


_SCORE_FIELDS = set(PageScore.model_fields)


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
    # Plain search first: it rules out nearly every phrase and is many times faster than the pattern
    if not clean or (clean[:-1] if clean[-1] == "y" else clean) not in haystack_low:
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
    line = " ".join(words).encode("utf-8")
    ends = list(accumulate(len(w.encode("utf-8")) + 1 for w in words))  # one past the space after each word
    starts = [0, *ends]
    digests = b"".join(
        hashlib.blake2b(line[start : end - 1], digest_size=8).digest() for start, end in zip(starts, ends[k - 1 :])
    )
    return set((np.frombuffer(digests, dtype=">u8") & np.uint64(_MERSENNE_61)).tolist())


def _minhash_signature(shingles: Iterable[int]) -> tuple[int, ...]:
    sketch = MinHash(num_perm=_MINHASH_NUM_PERMS, seed=1, hashfunc=lambda h: h & 0xFFFFFFFF)
    if shingles:
        sketch.update_batch(sorted(shingles))
    return tuple(int(v) for v in sketch.hashvalues)


def _conflict_fingerprint(words: Sequence[str], raw_text: str) -> tuple[frozenset[str], frozenset[str]]:
    """
    Extracts `(normalized_numbers, polarity_stems)` from a page.
    If two near-duplicate pages differ in numbers or negation/inclusion-exclusion polarity,
    they represent a potential business conflict and MUST NOT be deduplicated!
    """
    nums = frozenset(re.sub(r"[\s,]", "", m.group(0)) for m in _NUMBER_RE.finditer(raw_text.lower()))
    pols = frozenset(_POLARITY_CONFLICT_STEMS[w] for w in words if w in _POLARITY_CONFLICT_STEMS)
    return nums, pols


@dataclass(frozen=True, slots=True)
class PageFacts:
    """All that scoring needs to know about the text of a page. Under 1 KB, however long the page is."""

    kind: PageKind
    kind_reason: str
    concept: float
    concept_reason: str
    text_hash: bytes  # of the words, without case and punctuation
    signature: bytes  # MinHash, empty for a page without words
    conflict: bytes  # stands for the numbers and words like "not"


def _body_words(page: PageRecord, text: str) -> list[str]:
    return _WORD_RE.findall((text if text.strip() else f"{page.title} {text}").lower())


def page_shingles(page: PageRecord, text: str) -> np.ndarray:
    """Hashes of all runs of five words, sorted. Eight bytes for each word of the page."""
    return np.array(sorted(_shingle_hashes(_body_words(page, text))), dtype=np.uint64)


def read_page(page: PageRecord, text: str, shingles: np.ndarray | None = None) -> PageFacts:
    """`shingles` saves work if the caller has them already."""
    kind, kind_reason = _classify_page(page, text, _WORD_RE.findall(f"{page.title} {text}".lower()))
    concept, concept_reason = _compute_concept_signal(page, text)
    words = _body_words(page, text)
    numbers, polarity = _conflict_fingerprint(words, text)
    found = (page_shingles(page, text) if shingles is None else shingles).tolist()
    signature = np.array(_minhash_signature(found), dtype=np.uint32).tobytes() if words else b""
    return PageFacts(
        kind=kind,
        kind_reason=kind_reason,
        concept=concept,
        concept_reason=concept_reason,
        text_hash=hashlib.sha256(" ".join(words).encode("utf-8")).digest(),
        signature=signature,
        conflict=hashlib.sha256(repr((sorted(numbers), sorted(polarity))).encode("utf-8")).digest()[:16],
    )


def _codes(keys: Iterable[Any]) -> np.ndarray:
    """The same small number for the same key."""
    seen: dict[Any, int] = {}
    return np.array([seen.setdefault(k, len(seen)) for k in keys], dtype=np.uint64)


def _pairs_in_buckets(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """
    Pairs of positions whose (high, low) keys are equal, as `first << 32 | second`. In each bucket only
    the first eight are compared with the rest, so that thousands of copies of one template stay cheap.
    """
    order = np.lexsort((low, high))
    high, low = high[order], low[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (high[1:] != high[:-1]) | (low[1:] != low[:-1])
    start = np.maximum.accumulate(np.where(first, np.arange(len(order)), 0))
    place = np.arange(len(order)) - start
    found = []
    for anchor in range(_ANCHORS_PER_BUCKET):
        later = np.flatnonzero(place > anchor)
        found.append(order[start[later] + anchor].astype(np.uint64) << np.uint64(32) | order[later].astype(np.uint64))
    return np.concatenate(found)


class NearCopies:
    """
    Finds pages with almost the same text: 64-permutation MinHash over 5-word shingles in 16 bands, then
    the exact share of common shingles (Jaccard >= 0.85). Of two copies the one with higher authority
    stays, then the newer one.

    The exact share needs the shingles of the few pages that look alike. Take the `batches()` one by one
    and `decide` each, with the shingles of its pages, before the next. `found` maps a copy to the page
    that stays.
    """

    def __init__(self, pages: Sequence[PageRecord], facts: Sequence[PageFacts]) -> None:
        self.found: dict[int, int] = {}

        def preference(i: int) -> tuple[float, float, str, str]:
            authority = _compute_authority_signal(pages[i])[0]
            updated = _parse_utc(pages[i].updated_at)
            return (
                -(authority if authority is not None else -1.0),
                -(updated.timestamp() if updated else 0.0),
                pages[i].kb_id,
                pages[i].page_id,
            )

        # From here on a page is its place in this list. The better one of a pair comes first.
        self._ranked = sorted((i for i in range(len(pages)) if facts[i].signature), key=preference)
        self._texts = _codes(facts[i].text_hash for i in self._ranked)
        self._pairs = np.empty(0, dtype=np.uint64)
        if len(self._ranked) < 2:
            return
        # Never across different readers, nor when a number or a word like "not" differs
        readers = _codes(
            tuple(sorted({g.strip().lower() for g in pages[i].acl_groups if g.strip()})) for i in self._ranked
        )
        conflicts = _codes(facts[i].conflict for i in self._ranked)
        signatures = np.frombuffer(b"".join(facts[i].signature for i in self._ranked), dtype=np.uint32)
        signatures = signatures.reshape(len(self._ranked), _MINHASH_NUM_PERMS)
        # Two rows of a band in one number, so a band is two numbers
        halves = signatures.reshape(len(self._ranked), -1, 2).astype(np.uint64)
        halves = halves[:, :, 0] << np.uint64(32) | halves[:, :, 1]
        step = _MINHASH_ROWS_PER_BAND // 2
        keys = [(self._texts, np.zeros_like(self._texts))]
        keys += [(halves[:, b * step], halves[:, b * step + 1]) for b in range(_MINHASH_BANDS)]
        for high, low in keys:
            pairs = _pairs_in_buckets(high, low)
            a, b = (pairs >> np.uint64(32)).astype(np.int64), (pairs & np.uint64(0xFFFFFFFF)).astype(np.int64)
            possible = np.flatnonzero((readers[a] == readers[b]) & (conflicts[a] == conflicts[b]))
            for some in np.array_split(possible, len(possible) // 100_000 + 1):
                equal = np.count_nonzero(signatures[a[some]] == signatures[b[some]], axis=1)
                self._pairs = np.union1d(self._pairs, pairs[some[equal >= _MIN_EQUAL_PLACES]])

    def batches(self, pages_at_once: int = 500) -> Iterator[list[tuple[int, int]]]:
        """Pairs still to be decided, best pages first. A batch needs the shingles of about `pages_at_once` pages."""
        batch: list[tuple[int, int]] = []
        pages: set[int] = set()
        for pair in self._pairs:
            keep, copy = int(pair) >> 32, int(pair) & 0xFFFFFFFF
            if self._ranked[keep] in self.found or self._ranked[copy] in self.found:
                continue
            batch.append((keep, copy))
            if self._texts[keep] != self._texts[copy]:
                pages |= {keep, copy}
            if len(pages) >= pages_at_once:
                yield batch
                batch, pages = [], set()
        if batch:
            yield batch

    def pages_needed(self, batch: Sequence[tuple[int, int]]) -> list[int]:
        return sorted({self._ranked[i] for a, b in batch if self._texts[a] != self._texts[b] for i in (a, b)})

    def decide(self, batch: Sequence[tuple[int, int]], shingles: Mapping[int, np.ndarray]) -> None:
        """A page without shingles, because it changed a moment ago, is not a copy in this build."""
        for a, b in batch:
            keep, copy = self._ranked[a], self._ranked[b]
            if keep in self.found or copy in self.found:
                continue
            if self._texts[a] != self._texts[b]:
                if keep not in shingles or copy not in shingles:
                    continue
                one, two = shingles[keep], shingles[copy]
                common = len(np.intersect1d(one, two, assume_unique=True))
                if common / (len(one) + len(two) - common) < 0.85:
                    continue
            self.found[copy] = keep


def score_pages(
    pages: Sequence[PageRecord],
    texts: Mapping[str, str] | Sequence[str] = (),
    *,
    facts: Sequence[PageFacts] | None = None,
    copies: Mapping[int, int] | None = None,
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

    Too many pages to hold their texts? Give the `facts` of each page (`read_page`) and the `copies`
    found by `NearCopies` instead.
    """
    if not pages:
        return []
    w = weights or ScoreWeights()
    now_dt = _parse_utc(now) or datetime.now(timezone.utc)
    embedder = embedding_provider or SemanticFeatureHashEmbeddingProvider(default_dim=256)

    clean_questions = [str(q).strip() for q in demand_questions if str(q).strip()]
    q_vecs = embedder.embed_batch(clean_questions) if clean_questions else []
    p_vecs: list[list[float]] = []
    if facts is None or copies is None or q_vecs or page_embeddings is not None:
        raw_texts = [_lookup_page_text(i, p, texts) for i, p in enumerate(pages)]
        if q_vecs or page_embeddings is not None:
            # Embed every page once as `title + first 500 characters` in the unified service vector space
            p_vecs = embedder.embed_batch([f"{p.title}\n{txt[:500]}".strip() for p, txt in zip(pages, raw_texts)])
            if page_embeddings is not None:
                for p, vec in zip(pages, p_vecs):
                    page_embeddings[(p.kb_id, p.page_id)] = vec
        if facts is None:
            facts = [read_page(p, txt) for p, txt in zip(pages, raw_texts)]
        if copies is None:
            near = NearCopies(pages, facts)
            for batch in near.batches():
                near.decide(batch, {i: page_shingles(pages[i], raw_texts[i]) for i in near.pages_needed(batch)})
            copies = near.found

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

    scored: list[PageScore] = []
    for i, p in enumerate(pages):
        kind, kind_reason = facts[i].kind, facts[i].kind_reason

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
        c_sig, c_reason = facts[i].concept, facts[i].concept_reason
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
        if i in copies:
            winner = pages[copies[i]]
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
            # Not checked again, and one set of field names for all: half the time and memory
            PageScore.model_construct(
                _SCORE_FIELDS,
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
