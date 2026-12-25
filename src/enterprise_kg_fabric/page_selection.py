from __future__ import annotations

import hashlib
import heapq
import math
import os
import re
from collections.abc import Collection, Mapping, Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from .models import utc_now_iso
from .page_assembler import PageRecord
from .page_scorer import PageKind, PageScore


class SelectionStatus(str, Enum):
    SELECTED = "SELECTED"
    EXPLORATION = "EXPLORATION"
    DEFERRED = "DEFERRED"
    REJECTED = "REJECTED"


class PageSelection(BaseModel):
    tenant_id: str = "enterprise_default"
    kb_id: str
    page_id: str
    doc_id: str = ""
    space: str = ""
    kind: PageKind = PageKind.OTHER
    score: float = 0.0
    score_json: dict[str, Any] = Field(default_factory=dict)
    status: SelectionStatus
    reasons: list[str] = Field(default_factory=list)
    page_version: str = ""
    content_sha256: str = ""
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    updated_at: str = Field(default_factory=utc_now_iso)


_SELECTION_FIELDS = set(PageSelection.model_fields)

# Words that say what a page is, not what it is about
_FORM_WORDS = frozenset(
    "a an and definition for glossary guide how kpi metric of overview page policy procedure "
    "process runbook standard the to".split()
)
# A topic that more other pages mention than this is a common phrase, not one concept
_MAX_COUNTERPARTS = 5
_MAX_TOPIC_WORDS = 6


def _title_words(title: str) -> list[str]:
    return [w for w in re.findall(r"\w+", title.lower()) if w not in _FORM_WORDS]


def _counterparts(
    chosen: Sequence[PageScore],
    pool: Sequence[PageScore],
    page_lookup: Mapping[tuple[str, str], PageRecord],
) -> list[PageScore]:
    """
    Pages of other sources whose title holds the full topic of a chosen page. Two teams that define
    one thing differently are only noticed when both pages are read, and the second page often has a
    plain title and a low score.
    """
    topics: dict[tuple[str, ...], set[str]] = {}
    for s in chosen:
        rec = page_lookup.get((s.kb_id, s.page_id))
        words = tuple(_title_words(rec.title)) if rec is not None and s.kind != PageKind.OTHER else ()
        if 2 <= len(words) <= _MAX_TOPIC_WORDS:
            topics.setdefault(words, set()).add(s.kb_id)
    found: dict[tuple[str, ...], list[PageScore]] = {}
    for s in pool:
        rec = page_lookup.get((s.kb_id, s.page_id))
        if rec is None:
            continue
        words = _title_words(rec.title)
        grams = {
            tuple(words[i : i + n])
            for n in range(2, _MAX_TOPIC_WORDS + 1)
            for i in range(len(words) - n + 1)
        }
        for g in grams & topics.keys():
            if topics[g] - {s.kb_id}:
                found.setdefault(g, []).append(s)
    hits = {
        (s.kb_id, s.page_id): s for group in found.values() if len(group) <= _MAX_COUNTERPARTS for s in group
    }
    return sorted(hits.values(), key=lambda s: (-s.score, s.kb_id, s.page_id))


def page_share() -> float:
    """The share of a tenant's pages that the LLM reads in the end. Large estates often want 0.02 to 0.05."""
    return min(1.0, max(0.0, float(os.getenv("KG_FABRIC_LLM_PAGE_SHARE", "0.10"))))


def select_pages(
    scores: Sequence[PageScore],
    *,
    pages: Sequence[PageRecord] | Mapping[tuple[str, str], PageRecord] | None = None,
    fraction: float = 0.10,
    max_pages: int | None = None,
    already_read: Collection[tuple[str, str]] = (),
    min_per_space: int = 3,
    exploration: float = 0.05,
    seed: int = 7,
) -> list[PageSelection]:
    """
    Deterministically selects scored pages within quota & exploration budgets:
      1. Rejects near-duplicates (`duplicate_of is not None`).
      2. Guarantees every space up to `min_per_space` top-scoring eligible (`kind != SKIP`) pages.
         With very many spaces, these minimums use at most a third of the slots, largest spaces first
         (and never more than an explicit `max_pages`).
      3. Fills remaining main slots by global descending score. Up to a tenth of the main slots go to
         pages of other sources on the same topic as a page chosen so far.
      4. Reserves `exploration` (default 5%) of total slots for a seeded random sample of
         unselected non-duplicate pages (including `SKIP` pages).
      With `max_pages`, pages in `already_read` (kb_id, page_id) stay selected and do not count, so each
      build with a budget goes on with the next best pages until `fraction` of all pages is reached.
      5. Marks remaining eligible pages `DEFERRED` (not failed) so later runs can pick them up.
    """
    if not scores:
        return []

    page_lookup: dict[tuple[str, str], PageRecord] = {}
    if isinstance(pages, Mapping):
        page_lookup = dict(pages)
    elif isinstance(pages, Sequence):
        page_lookup = {(p.kb_id, p.page_id): p for p in pages}

    def _space_of(sc: PageScore) -> str:
        prec = page_lookup.get((sc.kb_id, sc.page_id))
        if prec is not None and prec.space.strip():
            return prec.space.strip()
        return sc.kb_id

    # Canonical deterministic order: non-SKIP first, score descending, (kb_id, page_id) ascending
    ordered_scores = sorted(
        scores,
        key=lambda s: (
            1 if s.kind == PageKind.SKIP else 0,
            -s.score,
            s.kb_id,
            s.page_id,
        ),
    )

    eligible = [
        s for s in ordered_scores if s.kind != PageKind.SKIP and s.duplicate_of is None
    ]
    eligible_by_space: dict[str, list[PageScore]] = {}
    for s in eligible:
        eligible_by_space.setdefault(_space_of(s), []).append(s)

    n_total = len(ordered_scores)
    desired_from_fraction = math.ceil(n_total * max(0.0, fraction)) if fraction > 0 else 0
    floor_needed = (
        sum(min(max(0, min_per_space), len(sp_list)) for sp_list in eligible_by_space.values())
        if min_per_space > 0
        else 0
    )
    # Some sources make a space of every project or folder. Their minimums may use a third of the slots
    # (ten spaces always get theirs); the rest is for the best pages, wherever they are.
    floor_needed = min(floor_needed, max(math.ceil(desired_from_fraction / 3), 10 * max(0, min_per_space)))

    # Compute main & exploration slot targets
    base_total = max(desired_from_fraction, floor_needed)
    if max_pages is not None:
        read = set(already_read)
        kept = [s for s in eligible if (s.kb_id, s.page_id) in read]
        total_slots = min(max(base_total, len(kept)), len(kept) + max(0, int(max_pages)))
    else:
        total_slots = base_total

    if exploration > 0 and total_slots > 0:
        raw_exp = total_slots * exploration
        explore_slots = max(1, int(round(raw_exp))) if total_slots >= int(round(1.0 / exploration)) else int(round(raw_exp))
        if max_pages is None and (total_slots - explore_slots) < floor_needed:
            # Keep every space's minimum intact while preserving the exploration slice
            main_slots = floor_needed
            explore_slots = max(1, int(round((main_slots / max(1e-6, 1.0 - exploration)) * exploration)))
            total_slots = main_slots + explore_slots
        else:
            explore_slots = min(explore_slots, total_slots)
            main_slots = max(0, total_slots - explore_slots)
    else:
        explore_slots = 0
        main_slots = total_slots

    selected_keys: set[tuple[str, str]] = set()
    selected_reasons: dict[tuple[str, str], str] = {}

    if max_pages is not None:
        for s in kept[:main_slots]:
            selected_keys.add((s.kb_id, s.page_id))
            selected_reasons[(s.kb_id, s.page_id)] = "read in an earlier build"

    # 1. Pages that real people needed and no concept covered, for up to a third of the budget
    demanded = [s for s in eligible if s.proven_demand > 0]
    demanded.sort(key=lambda s: (-s.proven_demand, -s.score, s.kb_id, s.page_id))
    for cand in demanded[: math.ceil(main_slots / 3)]:
        if len(selected_keys) >= main_slots:
            break
        selected_keys.add((cand.kb_id, cand.page_id))
        selected_reasons[(cand.kb_id, cand.page_id)] = (
            f"asked for by {cand.proven_demand} callers"
        )

    # 2. Per-space minimum guarantee
    if min_per_space > 0 and main_slots > 0:
        # Round-robin across sorted spaces so even under a tight `max_pages` cap spaces share fairly
        floor_slots = min(main_slots, len(selected_keys) + floor_needed)
        for rank_idx in range(min_per_space):
            # The largest spaces first, so that when slots run out only tiny ones go without
            sorted_spaces = sorted(
                (sp for sp, found in eligible_by_space.items() if rank_idx < len(found)),
                key=lambda sp: (-len(eligible_by_space[sp]), -eligible_by_space[sp][rank_idx].score, sp),
            )
            for sp in sorted_spaces:
                if len(selected_keys) >= floor_slots:
                    break
                sp_list = eligible_by_space[sp]
                if rank_idx < len(sp_list):
                    cand = sp_list[rank_idx]
                    ckey = (cand.kb_id, cand.page_id)
                    if ckey not in selected_keys:
                        selected_keys.add(ckey)
                        selected_reasons[ckey] = f"space minimum ({sp} #{rank_idx + 1})"
            if len(selected_keys) >= floor_slots:
                break

    # 3. Global top-score fill up to `main_slots`, with room for the other side of chosen topics
    def _fill(candidates: Sequence[PageScore], limit: int, reason: str) -> None:
        for cand in candidates:
            if len(selected_keys) >= limit:
                return
            ckey = (cand.kb_id, cand.page_id)
            if ckey not in selected_keys:
                selected_keys.add(ckey)
                selected_reasons[ckey] = reason

    _fill(eligible, main_slots - main_slots // 10, "top global score")
    chosen = [s for s in eligible if (s.kb_id, s.page_id) in selected_keys]
    rest = [s for s in eligible if (s.kb_id, s.page_id) not in selected_keys]
    _fill(_counterparts(chosen, rest, page_lookup), main_slots, "same topic as a selected page of another source")
    _fill(eligible, main_slots, "top global score")

    # 4. Exploration sample. Each page has a fixed place in a seeded shuffle, so a few new or changed
    # pages do not replace the whole sample and cause unchanged pages to be read again.
    def _shuffle_rank(s: PageScore) -> str:
        return hashlib.sha256(f"{seed}\x1f{s.kb_id}\x1f{s.page_id}".encode()).hexdigest()

    exploration_pool = [
        s for s in ordered_scores if (s.kb_id, s.page_id) not in selected_keys and s.duplicate_of is None
    ]
    exploration_keys = {
        (p.kb_id, p.page_id) for p in heapq.nsmallest(explore_slots, exploration_pool, key=_shuffle_rank)
    }

    # 5. Materialize deterministic PageSelection records
    out: list[PageSelection] = []
    now = utc_now_iso()
    for sc in ordered_scores:
        ckey = (sc.kb_id, sc.page_id)
        prec = page_lookup.get(ckey)
        reasons = list(sc.reasons)
        if ckey in selected_keys:
            status = SelectionStatus.SELECTED
            reasons.append(selected_reasons[ckey])
        elif ckey in exploration_keys:
            status = SelectionStatus.EXPLORATION
            reasons.append(f"exploration sample (seed={seed})")
        elif sc.duplicate_of is not None:
            status = SelectionStatus.REJECTED
            reasons.append(f"rejected duplicate of {sc.duplicate_of}")
        elif sc.kind == PageKind.SKIP:
            status = SelectionStatus.REJECTED
            reasons.append("rejected skipped page")
        else:
            status = SelectionStatus.DEFERRED
            reasons.append("deferred past selection quota")

        out.append(
            # Not checked again, and one set of field names for all: half the time and memory
            PageSelection.model_construct(
                _SELECTION_FIELDS,
                tenant_id=prec.tenant_id if prec is not None else "enterprise_default",
                kb_id=sc.kb_id,
                page_id=sc.page_id,
                doc_id=prec.doc_id if prec is not None else sc.page_id,
                space=_space_of(sc),
                kind=sc.kind,
                score=sc.score,
                score_json={
                    "kind": sc.kind.value,
                    "score": sc.score,
                    "signals": dict(sc.signals),
                    "missing": list(sc.missing),
                    "duplicate_of": sc.duplicate_of,
                },
                status=status,
                reasons=reasons,
                page_version=prec.version if prec is not None else "",
                content_sha256=prec.content_sha256 if prec is not None else "",
                acl_groups=list(prec.acl_groups) if prec is not None else ["public"],
                updated_at=now,
            )
        )
    return out
