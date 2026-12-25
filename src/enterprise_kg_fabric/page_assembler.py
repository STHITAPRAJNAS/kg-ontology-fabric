from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from .acl import combine_acls
from .models import (
    PageMetadataMapping,
    VectorChunkRecord,
    VectorKBRegistration,
    normalize_domain_path,
)

_BUILTIN_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "page_id": ("page_id", "confluence_page_id", "file_id", "ref_doc_id", "document_id", "doc_id"),
    "chunk_index": ("chunk_index", "chunk_idx", "node_index", "seq", "position", "index"),
    "title": ("title", "page_title", "file_name", "document_title", "name"),
    "url": ("url", "source_uri", "web_url", "page_url", "permalink"),
    "space": ("space", "space_key", "site_name", "folder", "file_path"),
    "version": ("version", "page_version", "revision", "etag"),
    "labels": ("labels", "tags", "categories"),
    "ancestors": ("ancestors", "breadcrumbs", "parent_titles"),
    "status": ("status", "page_status", "state"),
    "author": ("author", "owner", "created_by", "last_modified_by"),
    "updated_at": ("updated_at", "last_modified", "modified_at"),
    "view_count": ("view_count", "views", "usage_count"),
    "inbound_links": ("inbound_links", "backlinks_count", "in_links"),
}


class PageRecord(BaseModel):
    """Reconstructed logical page/document assembled from embedded vector chunks without an LLM."""

    tenant_id: str
    kb_id: str
    page_id: str
    doc_id: str
    domain_path: str
    title: str
    url: str = ""
    space: str = ""
    version: str = ""
    labels: list[str] = Field(default_factory=list)
    ancestors: list[str] = Field(default_factory=list)
    status: str = "current"
    author: str = ""
    updated_at: str | None = None
    view_count: int | None = None
    inbound_links: int | None = None
    chunk_ids: list[str] = Field(default_factory=list)
    content_sha256: str
    acl_groups: list[str] = Field(default_factory=list)
    order_reliable: bool


class AssemblyReport(BaseModel):
    pages_assembled: int = 0
    chunks_inspected: int = 0
    excluded_incompatible_acl: int = 0
    unreliable_order_pages: int = 0
    excluded_pages: list[tuple[str, str]] = Field(default_factory=list)


def _parse_node_content(meta: Mapping[str, Any]) -> dict[str, Any]:
    raw = meta.get("_node_content")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except (ValueError, TypeError):
            pass
    return {}


def _read_mapped_value(
    meta: Mapping[str, Any],
    node_meta: Mapping[str, Any],
    mapping: PageMetadataMapping,
    field_name: str,
) -> Any:
    explicit_key = getattr(mapping, field_name, None)
    probe_keys = (explicit_key,) if explicit_key else _BUILTIN_FIELD_ALIASES[field_name]
    for key in probe_keys:
        if not key:
            continue
        if key in meta and meta[key] is not None:
            val = meta[key]
            if not (isinstance(val, str) and not val.strip()):
                return val
        if key in node_meta and node_meta[key] is not None:
            val = node_meta[key]
            if not (isinstance(val, str) and not val.strip()):
                return val
    return None


def _as_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()] if "," in raw else ([raw.strip()] if raw.strip() else [])
        return parts
    if isinstance(raw, Sequence):
        return [str(x).strip() for x in raw if str(x).strip()]
    return []


def _as_optional_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except (ValueError, TypeError):
        return None


def _extract_node_id(chunk: VectorChunkRecord, meta: Mapping[str, Any], node_content: Mapping[str, Any]) -> str:
    for candidate in (meta.get("node_id"), node_content.get("id_"), node_content.get("node_id")):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    prefix = f"{chunk.tenant_id}::{chunk.kb_id}::"
    if chunk.chunk_id.startswith(prefix):
        return chunk.chunk_id[len(prefix) :]
    return chunk.chunk_id


def _extract_link_ids(
    meta: Mapping[str, Any], node_content: Mapping[str, Any]
) -> tuple[bool, str | None, str | None]:
    """
    Returns `(has_relationship_meta, prev_node_id, next_node_id)` from LlamaIndex `_node_content`
    (`relationships` keys `"2"`/`"PREVIOUS"` and `"3"`/`"NEXT"`) or flat `prev_node_id`/`next_node_id`.
    """
    rels = node_content.get("relationships")
    has_rel_meta = isinstance(rels, Mapping) and len(rels) > 0
    prev_id: str | None = None
    next_id: str | None = None
    if isinstance(rels, Mapping):
        for p_key in ("2", "PREVIOUS", "NodeRelationship.PREVIOUS"):
            p_obj = rels.get(p_key)
            if isinstance(p_obj, Mapping) and p_obj.get("node_id"):
                prev_id = str(p_obj["node_id"]).strip() or None
                break
        for n_key in ("3", "NEXT", "NodeRelationship.NEXT"):
            n_obj = rels.get(n_key)
            if isinstance(n_obj, Mapping) and n_obj.get("node_id"):
                next_id = str(n_obj["node_id"]).strip() or None
                break
    if prev_id is None and isinstance(meta.get("prev_node_id"), str) and meta["prev_node_id"].strip():
        prev_id = meta["prev_node_id"].strip()
        has_rel_meta = True
    if next_id is None and isinstance(meta.get("next_node_id"), str) and meta["next_node_id"].strip():
        next_id = meta["next_node_id"].strip()
        has_rel_meta = True
    return has_rel_meta, prev_id, next_id


def _extract_char_offsets(
    meta: Mapping[str, Any], node_content: Mapping[str, Any]
) -> tuple[int | None, int | None]:
    raw_s = meta.get("start_char_idx", node_content.get("start_char_idx"))
    raw_e = meta.get("end_char_idx", node_content.get("end_char_idx"))
    start = _as_optional_int(raw_s)
    end = _as_optional_int(raw_e)
    return start, end


def _order_page_chunks(
    page_chunks: Sequence[VectorChunkRecord],
    mapping: PageMetadataMapping,
) -> tuple[list[VectorChunkRecord], bool]:
    """
    Orders a page's chunks strictly in precedence order:
      1. `previous` / `next` node links (LlamaIndex `_node_content` relationships)
      2. Explicit `chunk_index`
      3. `start_char_idx` (best-effort sort; `order_reliable=False`)
      4. Original order (`order_reliable=False`)

    `order_reliable` is `True` ONLY when links form one unbroken chain across all chunks
    or explicit chunk indexes cover every chunk with no duplicates and no gaps.
    """
    n = len(page_chunks)
    if n == 0:
        return [], False

    parsed_ncs: list[dict[str, Any]] = []
    node_ids: list[str] = []
    links: list[tuple[bool, str | None, str | None]] = []
    any_link_meta = False

    for chk in page_chunks:
        meta = chk.metadata or {}
        nc = _parse_node_content(meta)
        parsed_ncs.append(nc)
        nid = _extract_node_id(chk, meta, nc)
        node_ids.append(nid)
        has_rel, prev_id, next_id = _extract_link_ids(meta, nc)
        links.append((has_rel, prev_id, next_id))
        if has_rel or prev_id is not None or next_id is not None:
            any_link_meta = True

    # 1. `previous` / `next` link chain reconstruction
    if any_link_meta and len(set(node_ids)) == n:
        by_nid = {nid: idx for idx, nid in enumerate(node_ids)}
        forward: dict[str, str] = {}
        backward: dict[str, str] = {}
        broken = False
        for nid, (has_rel, prev_id, next_id) in zip(node_ids, links):
            if not has_rel and prev_id is None and next_id is None:
                broken = True
            if prev_id is not None:
                if prev_id not in by_nid or prev_id == nid:
                    broken = True
                else:
                    if forward.get(prev_id, nid) != nid or backward.get(nid, prev_id) != prev_id:
                        broken = True
                    forward[prev_id] = nid
                    backward[nid] = prev_id
            if next_id is not None:
                if next_id not in by_nid or next_id == nid:
                    broken = True
                else:
                    if forward.get(nid, next_id) != next_id or backward.get(next_id, nid) != nid:
                        broken = True
                    forward[nid] = next_id
                    backward[next_id] = nid

        heads = [nid for nid in node_ids if nid not in backward]
        visited_order: list[int] = []
        seen_nids: set[str] = set()
        for h in heads:
            cur: str | None = h
            while cur is not None and cur not in seen_nids:
                seen_nids.add(cur)
                visited_order.append(by_nid[cur])
                cur = forward.get(cur)
        for idx, nid in enumerate(node_ids):
            if nid not in seen_nids:
                seen_nids.add(nid)
                visited_order.append(idx)

        ordered = [page_chunks[i] for i in visited_order]
        unbroken_single_chain = (
            not broken
            and len(heads) == 1
            and len(visited_order) == n
            and (n == 1 or len(forward) == n - 1)
        )
        if unbroken_single_chain:
            return ordered, True
        # If explicit prev/next pointers existed (e.g. a middle chunk was missing), keep best-effort
        # component order and mark `order_reliable=False` unless gap-free explicit chunk_index exists.
        if any(p is not None or nx is not None for _, p, nx in links):
            return ordered, False

    # 2. Explicit `chunk_index`
    explicit_indices: list[int | None] = []
    for chk, nc in zip(page_chunks, parsed_ncs):
        meta = chk.metadata or {}
        nc_meta = nc.get("metadata") if isinstance(nc.get("metadata"), Mapping) else {}
        raw_idx = _read_mapped_value(meta, nc_meta, mapping, "chunk_index")
        explicit_indices.append(_as_optional_int(raw_idx))

    if all(idx is not None for idx in explicit_indices):
        indexed_pairs = sorted(
            zip(explicit_indices, range(n)),
            key=lambda pair: (int(pair[0]), pair[1]),  # type: ignore[arg-type]
        )
        sorted_vals = [int(v) for v, _ in indexed_pairs if v is not None]
        ordered = [page_chunks[i] for _, i in indexed_pairs]
        gap_free = sorted_vals == list(range(0, n)) or sorted_vals == list(range(1, n + 1))
        return ordered, gap_free

    if any(idx is not None for idx in explicit_indices):
        indexed_pairs = sorted(
            enumerate(explicit_indices),
            key=lambda pair: (0, int(pair[1]), pair[0]) if pair[1] is not None else (1, 0, pair[0]),
        )
        return [page_chunks[i] for i, _ in indexed_pairs], False

    # 3. `start_char_idx` fallback (never trusted for `order_reliable=True`)
    starts = [
        _extract_char_offsets(chk.metadata or {}, nc)[0]
        for chk, nc in zip(page_chunks, parsed_ncs)
    ]
    if any(s is not None for s in starts):
        start_pairs = sorted(
            enumerate(starts),
            key=lambda pair: (0, int(pair[1]), pair[0]) if pair[1] is not None else (1, 0, pair[0]),
        )
        return [page_chunks[i] for i, _ in start_pairs], False

    # 4. No order metadata
    return list(page_chunks), False


_CONTEXTUAL_PREFIX_RE = re.compile(
    r"^\[Domain:\s*[^|\]]+\|\s*KB:\s*[^|\]]+\|\s*Section:\s*[^\]]+\]\s*"
)


def _strip_contextual_header(text: str) -> str:
    return _CONTEXTUAL_PREFIX_RE.sub("", text, count=1) if text.startswith("[Domain:") else text


def _merge_ordered_chunk_texts(ordered_chunks: Sequence[VectorChunkRecord]) -> str:
    """
    Joins ordered chunks while trimming real chunker overlap:
      1. Uses `(start_char_idx, end_char_idx)` overlap ONLY when offsets advance monotonically
         and the overlapping slice matches verbatim in both chunks.
      2. Otherwise trims an exact suffix/prefix match of 20..400 characters (preserving repeated
         short lines < 20 chars AND preserving periodic repeated-sentence bodies where the boundary
         phrase repeats multiple times inside both chunks without overlap metadata).
    """
    if not ordered_chunks:
        return ""
    first_txt = _strip_contextual_header(ordered_chunks[0].text)
    parts: list[str] = [first_txt]
    prev_chk = ordered_chunks[0]
    prev_txt = first_txt
    prev_nc = _parse_node_content(prev_chk.metadata or {})
    prev_start, prev_end = _extract_char_offsets(prev_chk.metadata or {}, prev_nc)

    for curr_chk in ordered_chunks[1:]:
        curr_txt = _strip_contextual_header(curr_chk.text)
        curr_meta = curr_chk.metadata or {}
        curr_nc = _parse_node_content(curr_meta)
        curr_start, curr_end = _extract_char_offsets(curr_meta, curr_nc)

        trimmed: str | None = None
        # 1. Offset-verified overlap
        if (
            prev_start is not None
            and prev_end is not None
            and curr_start is not None
            and curr_end is not None
            and 0 <= prev_start < curr_start <= prev_end <= curr_end
        ):
            ov_len = prev_end - curr_start
            if ov_len == 0:
                trimmed = curr_txt
            elif 0 < ov_len <= min(len(prev_txt), len(curr_txt)) and prev_txt[-ov_len:] == curr_txt[:ov_len]:
                trimmed = curr_txt[ov_len:]

        # 2. Exact 20..400 character suffix/prefix match
        if trimmed is None:
            explicit_ov = _as_optional_int(curr_meta.get("chunk_overlap"))
            max_k = min(400, len(prev_txt), len(curr_txt))
            matched_k = 0
            for k in range(max_k, 19, -1):
                if prev_txt.endswith(curr_txt[:k]):
                    cand = curr_txt[:k]
                    # Guard against pages composed of repeated identical sentences with 0 actual overlap
                    # (and bogus non-monotonic offsets): if the candidate block already repeats multiple
                    # times inside both chunks and no explicit `chunk_overlap` was declared, do not drop text.
                    if (
                        explicit_ov is None
                        and prev_txt.count(cand) >= 2
                        and curr_txt.count(cand) >= 2
                    ):
                        continue
                    matched_k = k
                    break
            if matched_k > 0:
                trimmed = curr_txt[matched_k:]
            else:
                if parts[-1] and curr_txt and not parts[-1].endswith(("\n", " ")) and not curr_txt.startswith(("\n", " ")):
                    trimmed = "\n" + curr_txt
                else:
                    trimmed = curr_txt

        parts.append(trimmed)
        prev_chk = curr_chk
        prev_txt = curr_txt
        prev_start, prev_end = curr_start, curr_end

    return "".join(parts)


def page_text(
    page: PageRecord,
    chunks: Sequence[VectorChunkRecord] | Mapping[str, VectorChunkRecord],
) -> str:
    """Recomputes full page text on demand from `page.chunk_ids` (never stored on `PageRecord`)."""
    by_id: Mapping[str, VectorChunkRecord] = (
        chunks if isinstance(chunks, Mapping) else {c.chunk_id: c for c in chunks}
    )
    ordered = [by_id[cid] for cid in page.chunk_ids if cid in by_id]
    return _merge_ordered_chunk_texts(ordered)


def page_id_of(metadata: Mapping[str, Any] | None, doc_id: str, mapping: PageMetadataMapping) -> str:
    """The page a passage belongs to."""
    meta = metadata or {}
    nc = _parse_node_content(meta)
    nc_meta = nc.get("metadata") if isinstance(nc.get("metadata"), Mapping) else {}
    raw_pid = _read_mapped_value(meta, nc_meta, mapping, "page_id")
    return str(raw_pid).strip() if raw_pid is not None and str(raw_pid).strip() else doc_id


def iter_pages_with_text(
    kb_id: str,
    kb_chunks: Sequence[VectorChunkRecord],
    registration: VectorKBRegistration | None,
    report: AssemblyReport,
) -> Iterator[tuple[PageRecord, str]]:
    """The pages of one KB. `kb_chunks` may be a part of the KB if it holds whole pages."""
    mapping = registration.page_mapping if registration is not None else PageMetadataMapping()
    reg_domain = normalize_domain_path(registration.domain_tag) if registration is not None else ""

    by_page_id: dict[str, list[VectorChunkRecord]] = {}
    for chk in kb_chunks:
        report.chunks_inspected += 1
        by_page_id.setdefault(page_id_of(chk.metadata, chk.doc_id, mapping), []).append(chk)

    for pid, p_chunks in by_page_id.items():
        merged_acls = combine_acls([c.acl_groups for c in p_chunks])
        if merged_acls is None:
            report.excluded_incompatible_acl += 1
            report.excluded_pages.append((kb_id, pid))
            continue

        ordered_chunks, reliable = _order_page_chunks(p_chunks, mapping)
        if not reliable:
            report.unreliable_order_pages += 1

        first = ordered_chunks[0]
        # Aggregate first non-empty page metadata field across ordered chunks
        agg_meta: dict[str, Any] = {}
        for field_name in (
            "title",
            "url",
            "space",
            "version",
            "labels",
            "ancestors",
            "status",
            "author",
            "updated_at",
            "view_count",
            "inbound_links",
        ):
            for chk in ordered_chunks:
                meta = chk.metadata or {}
                nc = _parse_node_content(meta)
                nc_meta = nc.get("metadata") if isinstance(nc.get("metadata"), Mapping) else {}
                val = _read_mapped_value(meta, nc_meta, mapping, field_name)
                if val is not None:
                    agg_meta[field_name] = val
                    break

        raw_dom = first.domain_tag or reg_domain
        dom_path = "" if raw_dom.lower() in {"", "general", "default"} else normalize_domain_path(raw_dom)
        assembled_txt = _merge_ordered_chunk_texts(ordered_chunks)
        text_sha = hashlib.sha256(assembled_txt.encode("utf-8")).hexdigest()

        upd_val = (
            str(agg_meta["updated_at"]).strip()
            if agg_meta.get("updated_at") is not None and str(agg_meta["updated_at"]).strip()
            else None
        )
        rec = PageRecord(
            tenant_id=first.tenant_id,
            kb_id=kb_id,
            page_id=pid,
            doc_id=first.doc_id,
            domain_path=dom_path,
            title=str(agg_meta.get("title") or pid).strip(),
            url=str(agg_meta.get("url") or "").strip(),
            space=str(agg_meta.get("space") or "").strip(),
            version=str(agg_meta.get("version") or "").strip(),
            labels=_as_str_list(agg_meta.get("labels")),
            ancestors=_as_str_list(agg_meta.get("ancestors")),
            status=str(agg_meta.get("status") or "current").strip().lower(),
            author=str(agg_meta.get("author") or "").strip(),
            updated_at=upd_val,
            view_count=_as_optional_int(agg_meta.get("view_count")),
            inbound_links=_as_optional_int(agg_meta.get("inbound_links")),
            chunk_ids=[c.chunk_id for c in ordered_chunks],
            content_sha256=text_sha,
            acl_groups=merged_acls,
            order_reliable=reliable,
        )
        report.pages_assembled += 1
        yield rec, assembled_txt


def iter_assembled_pages(
    chunks_by_kb: Mapping[str, Iterable[VectorChunkRecord]],
    registrations: Mapping[str, VectorKBRegistration] | None = None,
    report: AssemblyReport | None = None,
) -> Iterator[PageRecord]:
    """Streams assembled `PageRecord`s one KB at a time so tenant memory stays bounded."""
    rep = report if report is not None else AssemblyReport()
    regs = registrations or {}
    for kb_id, kb_chunks in chunks_by_kb.items():
        chunk_seq = kb_chunks if isinstance(kb_chunks, Sequence) else list(kb_chunks)
        for page, _ in iter_pages_with_text(kb_id, chunk_seq, regs.get(kb_id), rep):
            yield page


def assemble_pages(
    chunks: Iterable[VectorChunkRecord],
    registration: VectorKBRegistration | Mapping[str, VectorKBRegistration] | None = None,
) -> tuple[list[PageRecord], AssemblyReport]:
    """Groups `chunks` one KB at a time and reconstructs ordered, ACL-intersected `PageRecord`s."""
    by_kb: dict[str, list[VectorChunkRecord]] = {}
    for chk in chunks:
        by_kb.setdefault(chk.kb_id, []).append(chk)

    if isinstance(registration, VectorKBRegistration):
        regs: dict[str, VectorKBRegistration] = {registration.kb_id: registration}
        for kid in by_kb:
            regs.setdefault(kid, registration)
    elif isinstance(registration, Mapping):
        regs = dict(registration)
    else:
        regs = {}

    report = AssemblyReport()
    pages = list(iter_assembled_pages(by_kb, regs, report=report))
    return pages, report
