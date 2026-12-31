"""
Who may read which part of a node or an edge.

The graph holds a thing or a fact once, also when several pages state it. What each page said stays in a record of
its own (`sources`), with the readers of that page. `entity_for`, `edge_for` and `graph_for` give one caller the
node or edge as if only the pages that this caller may open existed. Every way out of the graph goes through them.

The other fields of a node or edge are the sum of its records. They are for administrators and for building.
"""
from __future__ import annotations

import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from typing import Any, TypeVar

from .models import KGEntityNode, KGRelationEdge, SourceRecord

Item = TypeVar("Item", KGEntityNode, KGRelationEdge)


def _add(target: list[Any], values: Iterable[Any]) -> None:
    target.extend(v for v in dict.fromkeys(values) if v not in target)


def _groups(acl_groups: Iterable[str]) -> set[str]:
    return {g.lower() for g in acl_groups}


def may_read(rec: SourceRecord, caller_acl_groups: Sequence[str] | None) -> bool:
    if caller_acl_groups is None:
        return True
    groups, caller = _groups(rec.acl_groups), _groups(caller_acl_groups)
    if rec.needs_all_groups:
        return groups - {"public"} <= caller
    return not groups or "public" in groups or bool(groups & caller)


def records_of(item: KGEntityNode | KGRelationEdge) -> list[SourceRecord]:
    """The records of an item. One from before they existed has a single record for all of its pages."""
    if item.sources:
        return item.sources
    several = max(len(set(item.source_chunk_ids)), len(set(item.source_kb_ids))) > 1
    rec = SourceRecord(
        kb_ids=list(item.source_kb_ids), chunk_ids=list(item.source_chunk_ids), acl_groups=list(item.acl_groups),
        # Nobody can tell any more which page said what, so only people who may read all of them see it
        needs_all_groups=several and len(_groups(item.acl_groups)) > 1, confidence=item.confidence,
    )
    if isinstance(item, KGEntityNode):
        rec.name, rec.aliases, rec.ontology_class = item.canonical_name, list(item.aliases), item.ontology_class
        rec.domain_path, rec.summary, rec.properties = item.domain_path, item.summary, dict(item.properties)
    else:
        rec.quotes, rec.qualifiers, rec.t_valid = list(item.evidence_snippets), dict(item.qualifiers), item.t_valid
    return [rec]


def _says_the_same(a: SourceRecord, b: SourceRecord) -> bool:
    return (
        a.name == b.name and a.summary == b.summary and a.quotes == b.quotes and a.kb_ids == b.kb_ids
        and a.needs_all_groups == b.needs_all_groups and set(a.acl_groups) == set(b.acl_groups) and a.aliases == b.aliases
        and a.ontology_class == b.ontology_class and a.domain_path == b.domain_path
        and a.properties == b.properties and a.qualifiers == b.qualifiers
    )


def _put(records: list[SourceRecord], rec: SourceRecord) -> None:
    """Pages of one knowledge base with the same readers that say the same share a record, so that a node which
    thousands of pages name stays small."""
    for known in records:
        if _says_the_same(known, rec):
            _add(known.chunk_ids, rec.chunk_ids)
            known.confidence, known.t_valid = max(known.confidence, rec.confidence), max(known.t_valid, rec.t_valid)
            return
    records.append(rec)


def _without(records: Iterable[SourceRecord], chunk_ids: Collection[str], kb_id: str | None = None) -> list[SourceRecord]:
    out = []
    for rec in records:
        chunks = [c for c in rec.chunk_ids if c not in chunk_ids]
        kbs = [k for k in rec.kb_ids if k != kb_id]
        if chunks and (kbs or not rec.kb_ids):
            out.append(rec.model_copy(update={"chunk_ids": chunks, "kb_ids": kbs}))
    return out


def add_source(item: KGEntityNode | KGRelationEdge, rec: SourceRecord, *, replace_chunk: bool = False) -> None:
    """Notes what one page says. With `replace_chunk`, what this page said before goes."""
    records = [r.model_copy(deep=True) for r in records_of(item)] if not item.sources else item.sources
    if replace_chunk:
        records = _without(records, set(rec.chunk_ids))
    _put(records, rec)
    item.sources = records


def merge_sources(stored: Item, new: Item) -> None:
    """Adds the records of a new version of an item to the stored one. A page that was read again replaces its old record."""
    fresh = [r.model_copy(deep=True) for r in records_of(new)]
    kept = _without(records_of(stored), {c for r in fresh for c in r.chunk_ids}) if any(r.chunk_ids for r in fresh) else []
    records = [r.model_copy(deep=True) for r in kept]
    for rec in fresh:
        _put(records, rec)
    stored.sources = records
    refresh(stored)


def refresh(item: KGEntityNode | KGRelationEdge) -> None:
    """Page ids, knowledge bases, readers and quotes of an item, from its records."""
    kbs: list[str] = []
    chunks: list[str] = []
    groups: list[str] = []
    for rec in item.sources:
        kbs += rec.kb_ids
        chunks += rec.chunk_ids
        groups += rec.acl_groups
    item.source_kb_ids, item.source_chunk_ids, item.acl_groups = (list(dict.fromkeys(x)) for x in (kbs, chunks, groups))
    if isinstance(item, KGRelationEdge):
        quotes: list[str] = []
        for rec in item.sources:
            _add(quotes, rec.quotes)
        item.evidence_snippets = quotes


def _rebuild(item: Item, records: list[SourceRecord]) -> Item:
    """The item as these records alone would have made it."""
    out = item.model_copy(update={"sources": records})
    refresh(out)
    out.confidence = max((r.confidence for r in records), default=item.confidence)
    if isinstance(out, KGRelationEdge):
        out.qualifiers = {k: v for r in records for k, v in r.qualifiers.items()}
        out.t_valid = max((r.t_valid for r in records if r.t_valid), default=item.t_valid)
        return out
    names: list[str] = []
    for rec in records:
        _add(names, [n for n in (rec.name, *rec.aliases) if n])
    if names and out.canonical_name not in names:
        # As in a build: a compact name with hyphens before one with spaces
        out.canonical_name = next((n for n in names if "-" in n and " " not in n), names[0])
    classes = [r.ontology_class for r in records if r.ontology_class]
    if classes and out.ontology_class not in classes:
        out.ontology_class = classes[0]
    written = sorted(records, key=lambda r: "okf_path" not in r.properties)  # a page that a person wrote as a definition counts first
    out.aliases = names
    out.summary = next((r.summary for r in written if r.summary), "")
    out.domain_path = next((r.domain_path for r in written if r.domain_path), "")
    out.properties = {}
    for rec in written:
        for k, v in rec.properties.items():
            out.properties.setdefault(k, v)
    if out.domain_path:
        out.properties["domain_path"] = out.domain_path
    out.mention_count = max(1, len(out.source_chunk_ids))
    out.embedding = []
    return out


def _shown_to(item: Item, caller_acl_groups: Sequence[str] | None) -> Item | None:
    if caller_acl_groups is None:
        return item
    records = records_of(item)
    readable = [r for r in records if may_read(r, caller_acl_groups)]
    if len(readable) == len(records):
        return item
    return _rebuild(item, readable) if readable else None


def entity_for(entity: KGEntityNode, caller_acl_groups: Sequence[str] | None) -> KGEntityNode | None:
    """The node as this caller may see it. None: nothing of it. `caller_acl_groups=None` sees all."""
    return _shown_to(entity, caller_acl_groups)


def edge_for(edge: KGRelationEdge, caller_acl_groups: Sequence[str] | None) -> KGRelationEdge | None:
    """The edge as this caller may see it. Its two ends need `entity_for`."""
    return _shown_to(edge, caller_acl_groups)


def graph_for(
    entities: Mapping[str, KGEntityNode], edges: Iterable[KGRelationEdge], caller_acl_groups: Sequence[str] | None
) -> tuple[dict[str, KGEntityNode], list[KGRelationEdge]]:
    """Nodes and edges as this caller may see them. An edge needs both of its ends."""
    if caller_acl_groups is None:
        return dict(entities), list(edges)
    nodes = {eid: e for eid, ent in entities.items() if (e := entity_for(ent, caller_acl_groups)) is not None}
    links = [
        e for edge in edges
        if edge.source_entity_id in nodes and edge.target_entity_id in nodes and (e := edge_for(edge, caller_acl_groups)) is not None
    ]
    return nodes, links


# --- changes of pages -------------------------------------------------------------------------------------------


def drop_pages(item: Item, chunk_ids: Collection[str], kb_id: str | None = None) -> Item | None:
    """The item without these pages, or None when no page is left. Nothing that only they said stays."""
    records = _without(records_of(item), chunk_ids, kb_id)
    if not records:
        return None
    if any(r.needs_all_groups for r in records) or not item.sources:
        out = item.model_copy(update={"sources": records})  # what it said cannot be told apart
        refresh(out)
        return out
    out = _rebuild(item, records)
    if isinstance(item, KGEntityNode):
        out.embedding = item.embedding
    return out


def set_readers(item: KGEntityNode | KGRelationEdge, chunk_acl_map: Mapping[str, Sequence[str]]) -> bool:
    """New readers of pages. True if that changed the item. A page that the map does not know keeps its readers."""
    before = records_of(item)
    records: list[SourceRecord] = []
    for rec in before:
        if rec.needs_all_groups or (len(rec.chunk_ids) > 1 and not item.sources):
            groups = sorted({g for c in rec.chunk_ids for g in chunk_acl_map.get(c) or rec.acl_groups} or set(rec.acl_groups))
            if rec.needs_all_groups:  # it may still hold words of a page whose readers changed or that is gone
                groups = sorted({*groups, *rec.acl_groups})
            several = len(_groups(groups)) > 1
            _put(records, rec.model_copy(deep=True, update={"acl_groups": list(groups), "needs_all_groups": several}))
            continue
        by_readers: dict[tuple[str, ...], list[str]] = {}
        for c in rec.chunk_ids:
            by_readers.setdefault(tuple(sorted(chunk_acl_map.get(c) or rec.acl_groups)), []).append(c)
        for readers, chunks in by_readers.items():
            _put(records, rec.model_copy(deep=True, update={"acl_groups": list(readers), "chunk_ids": chunks}))
        if not rec.chunk_ids:
            _put(records, rec.model_copy(deep=True))

    def readers_of(rs: Iterable[SourceRecord]) -> dict[str, tuple[str, ...]]:
        return {c: tuple(sorted(r.acl_groups)) for r in rs for c in r.chunk_ids}

    if readers_of(before) == readers_of(records):
        return False
    item.sources = records
    refresh(item)
    return True


def rename_pages(item: KGEntityNode | KGRelationEdge, old_to_new: Mapping[str, str]) -> None:
    item.sources = [r.model_copy(deep=True) for r in records_of(item)]
    for rec in item.sources:
        rec.chunk_ids = list(dict.fromkeys(old_to_new.get(c, c) for c in rec.chunk_ids))
    refresh(item)


def drop_quotes(item: KGRelationEdge, kb_id: str) -> None:
    item.sources = [r.model_copy(deep=True) for r in records_of(item)]
    for rec in item.sources:
        if kb_id in rec.kb_ids:
            rec.quotes = []
    refresh(item)


# --- storage ----------------------------------------------------------------------------------------------------


def dump_sources(item: KGEntityNode | KGRelationEdge) -> str:
    """One text for graph databases, which have no lists of objects. Empty for an item without records."""
    return json.dumps([r.model_dump(mode="json", exclude_defaults=True) for r in item.sources]) if item.sources else ""


def load_sources(raw: Any) -> list[SourceRecord]:
    return [SourceRecord.model_validate(r) for r in json.loads(raw)] if isinstance(raw, str) and raw else []
