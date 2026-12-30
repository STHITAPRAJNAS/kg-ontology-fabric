from __future__ import annotations

import difflib
import hashlib
import re
from dataclasses import dataclass
from typing import Any

from .models import (
    EnterpriseCompiledTBox,
    HeldFactRecord,
    HeldFactStatus,
    OntologyStatus,
    SourceLocator,
    VectorChunkRecord,
    VerifierMode,
)

_PLACEHOLDER_NAMES = frozenset(
    "unknown none null n/a na unspecified undefined other various it they this that".split()
)
_PLACEHOLDER_PHRASES = (
    "not mentioned",
    "not explicitly",
    "not specified",
    "not stated",
    "not provided",
    "not applicable",
)
_STOPWORDS = frozenset(
    "the and for with from into onto over under that this these those was were are been being".split()
)
_CTX_PREFIX_RE = re.compile(r"^\[Domain:[^\]]+\]\s*")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class TripleVerificationOutcome:
    verified: bool
    hold_reason: str = ""
    matched_quote: str = ""
    match_similarity: float = 0.0
    locator: SourceLocator | None = None


def strip_contextual_prefix(chunk_text: str) -> tuple[str, int]:
    """Strips `[Domain: ... | KB: ... | Section: ...] ` header and returns `(body_text, stripped_len)`."""
    m = _CTX_PREFIX_RE.match(chunk_text)
    if not m:
        return chunk_text, 0
    return chunk_text[m.end() :], m.end()


def _is_placeholder(name: str) -> bool:
    n = name.strip().lower()
    if not n or len(n) > 160:
        return True
    if n in _PLACEHOLDER_NAMES:
        return True
    return any(p in n for p in _PLACEHOLDER_PHRASES)


def _entity_grounded_in_span(entity_name: str, span_text: str) -> bool:
    """
    Verifies that `entity_name` appears in `span_text` either verbatim (case/punctuation-normalized)
    or via its distinctive content tokens (`len >= 3`, excluding stopwords).
    """
    ent_clean = entity_name.strip().lower()
    span_low = span_text.lower()
    if not ent_clean or not span_low:
        return False
    if ent_clean in span_low:
        return True
    ent_alnum = re.sub(r"[^a-z0-9]+", " ", ent_clean).strip()
    span_alnum = re.sub(r"[^a-z0-9]+", " ", span_low).strip()
    if ent_alnum and ent_alnum in span_alnum:
        return True
    tokens = [
        tok
        for tok in re.findall(r"[a-z0-9]{2,}", ent_clean)
        if (len(tok) >= 3 or any(c.isdigit() for c in tok)) and tok not in _STOPWORDS
    ]
    if not tokens:
        return False
    matched = sum(1 for tok in tokens if tok in span_alnum)
    # Require >= 50% of distinctive tokens (and all digit-bearing ID tokens!) to appear in the quote/span
    digit_tokens = [tok for tok in tokens if any(c.isdigit() for c in tok)]
    if any(dt not in span_alnum for dt in digit_tokens):
        return False
    return matched >= max(1, (len(tokens) + 1) // 2)


def _short_form_in_span(name: str, span: str, body: str) -> bool:
    """
    'Schneider' for 'Wilfried Schneider': the last word of a name stands for the whole name when the text
    gives the whole name too, and no other name in it ends with that word.
    """
    words = name.split()
    if len(words) < 2 or len(words[-1]) < 4 or not words[-1][0].isupper() or name not in body:
        return False
    last = re.escape(words[-1])
    others = {m[1] for m in re.finditer(rf"\b([A-Z][\w.'-]*)[\"')]*\s+{last}\b", body)} - {w.strip("\"'()") for w in words}
    return not others and re.search(rf"\b{last}\b", span) is not None


def _locate_verbatim_or_ws_normalized(quote: str, body: str) -> tuple[int, int] | None:
    """
    Finds `quote` inside `body` with exact character boundaries `(start, end)` in `body`.
    Handles exact substring match, case-insensitive exact match, and flexible whitespace/quote-char runs.
    """
    q = quote.strip()
    if not q or not body:
        return None
    idx = body.find(q)
    if idx >= 0:
        return (idx, idx + len(q))
    idx_ci = body.lower().find(q.lower())
    if idx_ci >= 0:
        return (idx_ci, idx_ci + len(q))

    # Build a whitespace-and-smart-quote tolerant regex anchored to exact tokens of `quote`
    q_norm = (
        q.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .strip(" \"'`")
    )
    parts = [p for p in re.split(r"\s+", q_norm) if p]
    if not parts:
        return None
    escaped_parts = []
    for p in parts:
        ep = re.escape(p)
        ep = ep.replace(r"\'", "['\u2018\u2019]").replace(r"\"", '["\u201c\u201d]')
        escaped_parts.append(ep)
    pattern = r"\s+".join(escaped_parts)
    m = re.search(pattern, body, flags=re.IGNORECASE)
    if m:
        return (m.start(), m.end())
    return None


def _locate_fuzzy_span(quote: str, body: str, threshold: float = 0.82) -> tuple[int, int, float] | None:
    """Locates the closest sentence or sliding window in `body` matching `quote` with similarity >= threshold."""
    q = quote.strip()
    if not q or not body:
        return None
    exact = _locate_verbatim_or_ws_normalized(q, body)
    if exact is not None:
        return (exact[0], exact[1], 1.0)

    q_low = re.sub(r"\s+", " ", q.lower())
    best_ratio = 0.0
    best_span: tuple[int, int] | None = None

    # Check sentence candidates first
    cursor = 0
    for piece in _SENT_SPLIT_RE.split(body):
        piece_clean = piece.strip()
        if not piece_clean:
            continue
        pos = body.find(piece_clean, cursor)
        if pos < 0:
            pos = body.find(piece_clean)
        else:
            cursor = pos + len(piece_clean)
        if pos < 0:
            continue
        p_low = re.sub(r"\s+", " ", piece_clean.lower())
        ratio = difflib.SequenceMatcher(None, q_low, p_low).ratio()
        if q_low in p_low:
            ratio = max(ratio, 0.95)
        if ratio > best_ratio:
            best_ratio = ratio
            best_span = (pos, pos + len(piece_clean))

    # Also check word-aligned window near length of quote
    if best_ratio < threshold and len(body) <= 8000:
        win_len = max(len(q), 24)
        step = max(12, win_len // 4)
        for start in range(0, max(1, len(body) - min(len(q) // 2, 12)), step):
            end = min(len(body), start + int(win_len * 1.25))
            cand = re.sub(r"\s+", " ", body[start:end].lower())
            ratio = difflib.SequenceMatcher(None, q_low, cand).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_span = (start, end)

    if best_span is not None and best_ratio >= threshold:
        return (best_span[0], best_span[1], round(best_ratio, 4))
    return None


def _find_cooccurring_sentence_span(
    subject: str, obj: str, body: str
) -> tuple[int, int, str] | None:
    """Finds a single verbatim sentence/line in `body` that grounds both `subject` and `object`."""
    cursor = 0
    for piece in _SENT_SPLIT_RE.split(body):
        piece_clean = piece.strip()
        if not piece_clean:
            continue
        pos = body.find(piece_clean, cursor)
        if pos < 0:
            pos = body.find(piece_clean)
        else:
            cursor = pos + len(piece_clean)
        if pos < 0:
            continue
        if _entity_grounded_in_span(subject, piece_clean) and _entity_grounded_in_span(
            obj, piece_clean
        ):
            return (pos, pos + len(piece_clean), body[pos : pos + len(piece_clean)])
    # Multi-sentence adjacent window (2 consecutive sentences for document-level coreference)
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(body) if s.strip()]
    for i in range(len(sents) - 1):
        pair_s, pair_e = sents[i], sents[i + 1]
        p0 = body.find(pair_s)
        p1 = body.find(pair_e, max(0, p0))
        if p0 >= 0 and p1 >= p0:
            window = body[p0 : p1 + len(pair_e)]
            if _entity_grounded_in_span(subject, window) and _entity_grounded_in_span(obj, window):
                return (p0, p1 + len(pair_e), window)
    return None


def build_source_locator_from_chunk_span(
    chunk: VectorChunkRecord,
    body: str,
    span_start: int,
    span_end: int,
    extra_meta: dict[str, Any] | None = None,
) -> SourceLocator:
    """Maps a `(span_start, span_end)` inside `body` to exact document-level character & line coordinates."""
    meta = {**(chunk.metadata or {}), **(extra_meta or {})}
    doc_char_base = int(meta.get("doc_char_start") or 0)
    doc_line_base = int(meta.get("doc_line_start") or 1)

    prefix_before_start = body[: max(0, span_start)]
    matched_slice = body[max(0, span_start) : max(span_start, span_end)]
    line_start = doc_line_base + prefix_before_start.count("\n")
    line_end = line_start + matched_slice.count("\n")

    return SourceLocator(
        doc_id=chunk.doc_id,
        chunk_id=chunk.chunk_id,
        char_start=doc_char_base + max(0, span_start),
        char_end=doc_char_base + max(span_start, span_end),
        line_start=line_start,
        line_end=line_end,
        page_number=int(meta["page_number"]) if meta.get("page_number") is not None else None,
        slide_number=int(meta["slide_number"]) if meta.get("slide_number") is not None else None,
        sheet_name=str(meta.get("sheet_name") or ""),
        row_index=int(meta["row_index"]) if meta.get("row_index") is not None else None,
        cell_ref=str(meta.get("cell_ref") or ""),
        symbol_path=str(meta.get("symbol_path") or ""),
        media_t_start_ms=(
            int(meta["media_t_start_ms"]) if meta.get("media_t_start_ms") is not None else None
        ),
        media_t_end_ms=(
            int(meta["media_t_end_ms"]) if meta.get("media_t_end_ms") is not None else None
        ),
    )


class QuoteProvenanceVerifier:
    """
    Proof-before-output verification gate (`exact`, `fuzzy`, `off`).
    Guarantees that no model-extracted triple enters the Knowledge Graph unless backed by a
    verifiable quote & grounded endpoints in the source document; unverified claims are routed
    into the `held` quarantine (`HeldFactRecord`) with a machine-readable `hold_reason`.
    """

    def __init__(
        self,
        mode: VerifierMode | str = VerifierMode.EXACT,
        fuzzy_threshold: float = 0.82,
        require_explicit_quote: bool = True,
        enforce_tbox_domain_range: bool = False,
    ) -> None:
        if isinstance(mode, VerifierMode):
            self.mode = mode
        else:
            norm = str(mode or "exact").strip().lower()
            self.mode = VerifierMode(norm) if norm in {"exact", "fuzzy", "off"} else VerifierMode.EXACT
        self.fuzzy_threshold = float(fuzzy_threshold)
        self.require_explicit_quote = bool(require_explicit_quote)
        self.enforce_tbox_domain_range = bool(enforce_tbox_domain_range)

    def verify_triple(
        self,
        *,
        chunk: VectorChunkRecord,
        subject_name: str,
        subject_class: str,
        predicate: str,
        object_name: str,
        object_class: str,
        evidence_quote: str = "",
        tbox: EnterpriseCompiledTBox | None = None,
        allow_dynamic_emergent: bool = True,
        existing_locator: SourceLocator | None = None,
        is_deterministic: bool = False,
    ) -> TripleVerificationOutcome:
        subj = subject_name.strip()
        obj = object_name.strip()
        if not subj or not obj or _is_placeholder(subj) or _is_placeholder(obj):
            return TripleVerificationOutcome(verified=False, hold_reason="PLACEHOLDER_ENDPOINT")
        if subj.lower() == obj.lower():
            return TripleVerificationOutcome(verified=False, hold_reason="SELF_LOOP_TRIPLE")

        # Optional strict TBox schema gate
        if tbox is not None and not allow_dynamic_emergent:
            rel_def = tbox.relations.get(predicate)
            if rel_def is None or rel_def.status != OntologyStatus.APPROVED:
                return TripleVerificationOutcome(
                    verified=False, hold_reason=f"UNAPPROVED_PREDICATE:{predicate}"
                )
            if self.enforce_tbox_domain_range:
                if rel_def.domain_classes and not tbox.is_a(subject_class, rel_def.domain_classes):
                    return TripleVerificationOutcome(
                        verified=False,
                        hold_reason=f"DOMAIN_CLASS_MISMATCH:{subject_class}_NOT_IN_{rel_def.domain_classes}",
                    )
                if rel_def.range_classes and not tbox.is_a(object_class, rel_def.range_classes):
                    return TripleVerificationOutcome(
                        verified=False,
                        hold_reason=f"RANGE_CLASS_MISMATCH:{object_class}_NOT_IN_{rel_def.range_classes}",
                    )

        body, _ = strip_contextual_prefix(chunk.text)

        # Deterministic zero-model preprocessors (Code AST, CSV tables, SQL/warehouse catalogs, OKF)
        if is_deterministic:
            loc = existing_locator
            if loc is None and body:
                span = _locate_verbatim_or_ws_normalized(evidence_quote, body) if evidence_quote else None
                if span is not None:
                    loc = build_source_locator_from_chunk_span(chunk, body, span[0], span[1])
                else:
                    loc = build_source_locator_from_chunk_span(chunk, body, 0, min(len(body), 200))
            elif loc is None:
                loc = SourceLocator(doc_id=chunk.doc_id, chunk_id=chunk.chunk_id)
            return TripleVerificationOutcome(
                verified=True,
                matched_quote=evidence_quote or (body[:220] if body else ""),
                match_similarity=1.0,
                locator=loc,
            )

        if self.mode == VerifierMode.OFF:
            if not (_entity_grounded_in_span(subj, body) and _entity_grounded_in_span(obj, body)):
                return TripleVerificationOutcome(
                    verified=False, hold_reason="ENDPOINT_NOT_IN_SOURCE"
                )
            co = _find_cooccurring_sentence_span(subj, obj, body)
            if co is not None:
                loc = build_source_locator_from_chunk_span(chunk, body, co[0], co[1])
                q_txt = co[2]
            else:
                loc = build_source_locator_from_chunk_span(chunk, body, 0, min(len(body), 220))
                q_txt = evidence_quote or body[:220]
            return TripleVerificationOutcome(
                verified=True,
                matched_quote=q_txt,
                match_similarity=1.0,
                locator=loc,
            )

        raw_quote = (evidence_quote or "").strip()
        if not raw_quote:
            if self.require_explicit_quote:
                return TripleVerificationOutcome(
                    verified=False, hold_reason="MISSING_EVIDENCE_QUOTE"
                )
            co = _find_cooccurring_sentence_span(subj, obj, body)
            if co is None:
                return TripleVerificationOutcome(
                    verified=False, hold_reason="NO_VERBATIM_SPAN_GROUNDING_BOTH_ENDPOINTS"
                )
            loc = build_source_locator_from_chunk_span(chunk, body, co[0], co[1])
            return TripleVerificationOutcome(
                verified=True,
                matched_quote=co[2],
                match_similarity=1.0,
                locator=loc,
            )

        if self.mode == VerifierMode.EXACT:
            span = _locate_verbatim_or_ws_normalized(raw_quote, body)
            if span is None:
                return TripleVerificationOutcome(
                    verified=False,
                    hold_reason="QUOTE_NOT_IN_SOURCE",
                    matched_quote=raw_quote,
                    match_similarity=0.0,
                )
            verified_slice = body[span[0] : span[1]]
            # Allow document-title / section-header coreference for subject while checking quote + body
            quote_or_header = f"{chunk.section_path} {verified_slice}"
            if not (_entity_grounded_in_span(subj, quote_or_header) or _short_form_in_span(subj, verified_slice, body)):
                if not _entity_grounded_in_span(subj, body):
                    return TripleVerificationOutcome(
                        verified=False,
                        hold_reason="SUBJECT_NOT_IN_SOURCE",
                        matched_quote=verified_slice,
                        match_similarity=1.0,
                    )
                return TripleVerificationOutcome(
                    verified=False,
                    hold_reason="SUBJECT_NOT_GROUNDED_IN_QUOTE",
                    matched_quote=verified_slice,
                    match_similarity=1.0,
                    locator=build_source_locator_from_chunk_span(chunk, body, span[0], span[1]),
                )
            if not _entity_grounded_in_span(obj, quote_or_header):
                if not _entity_grounded_in_span(obj, body):
                    return TripleVerificationOutcome(
                        verified=False,
                        hold_reason="OBJECT_NOT_IN_SOURCE",
                        matched_quote=verified_slice,
                        match_similarity=1.0,
                    )
                return TripleVerificationOutcome(
                    verified=False,
                    hold_reason="OBJECT_NOT_GROUNDED_IN_QUOTE",
                    matched_quote=verified_slice,
                    match_similarity=1.0,
                    locator=build_source_locator_from_chunk_span(chunk, body, span[0], span[1]),
                )
            loc = build_source_locator_from_chunk_span(chunk, body, span[0], span[1])
            return TripleVerificationOutcome(
                verified=True,
                matched_quote=verified_slice,
                match_similarity=1.0,
                locator=loc,
            )

        # VerifierMode.FUZZY
        fspan = _locate_fuzzy_span(raw_quote, body, threshold=self.fuzzy_threshold)
        if fspan is None:
            return TripleVerificationOutcome(
                verified=False,
                hold_reason="QUOTE_BELOW_FUZZY_THRESHOLD",
                matched_quote=raw_quote,
                match_similarity=0.0,
            )
        verified_slice = body[fspan[0] : fspan[1]]
        quote_or_header = f"{chunk.section_path} {verified_slice}"
        if not _entity_grounded_in_span(subj, quote_or_header):
            return TripleVerificationOutcome(
                verified=False,
                hold_reason="SUBJECT_NOT_GROUNDED_IN_QUOTE",
                matched_quote=verified_slice,
                match_similarity=fspan[2],
                locator=build_source_locator_from_chunk_span(chunk, body, fspan[0], fspan[1]),
            )
        if not _entity_grounded_in_span(obj, quote_or_header):
            return TripleVerificationOutcome(
                verified=False,
                hold_reason="OBJECT_NOT_GROUNDED_IN_QUOTE",
                matched_quote=verified_slice,
                match_similarity=fspan[2],
                locator=build_source_locator_from_chunk_span(chunk, body, fspan[0], fspan[1]),
            )
        loc = build_source_locator_from_chunk_span(chunk, body, fspan[0], fspan[1])
        return TripleVerificationOutcome(
            verified=True,
            matched_quote=verified_slice,
            match_similarity=fspan[2],
            locator=loc,
        )

    @staticmethod
    def build_held_record(
        *,
        chunk: VectorChunkRecord,
        subject_name: str,
        subject_class: str,
        predicate: str,
        object_name: str,
        object_class: str,
        evidence_quote: str,
        confidence: float,
        verifier_mode: str,
        outcome: TripleVerificationOutcome,
    ) -> HeldFactRecord:
        digest = hashlib.sha256(
            f"{chunk.tenant_id}|{chunk.chunk_id}|{subject_name}|{predicate}|{object_name}|{outcome.hold_reason}".encode(
                "utf-8"
            )
        ).hexdigest()[:14]
        is_ref = chunk.metadata.get("storage") == "reference"
        return HeldFactRecord(
            held_id=f"held_{digest}",
            tenant_id=chunk.tenant_id,
            kb_id=chunk.kb_id,
            doc_id=chunk.doc_id,
            chunk_id=chunk.chunk_id,
            subject_name=subject_name.strip() or "<empty>",
            subject_class=subject_class,
            predicate=predicate,
            object_name=object_name.strip() or "<empty>",
            object_class=object_class,
            evidence_quote="" if is_ref else (outcome.matched_quote or evidence_quote)[:400],
            confidence=confidence,
            verifier_mode=verifier_mode,
            hold_reason=outcome.hold_reason or "UNVERIFIED",
            match_similarity=outcome.match_similarity,
            source_locator=outcome.locator,
            acl_groups=list(chunk.acl_groups or ["public"]),
            status=HeldFactStatus.HELD,
        )
