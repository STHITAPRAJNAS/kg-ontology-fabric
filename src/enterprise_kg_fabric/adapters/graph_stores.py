from __future__ import annotations

import logging
import os
import time
import asyncio
import json
import re
from contextvars import ContextVar
from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Sequence

from .outage import store_is_gone
from ..source_records import (
    drop_pages, drop_quotes, dump_sources, edge_for, entity_for, graph_for, load_sources, merge_sources, rename_pages, set_readers,
)
from ..models import (
    SHARED_TENANT_ID,
    EnterpriseCompiledTBox,
    KGEntityNode,
    KGRelationEdge,
    OntologyStatus,
    RetrievedGraphFact,
    UpperOntologyCategory,
    domain_matches_filter,
)


logger = logging.getLogger(__name__)


def _graph_read_tenants(tenant_id: str, include_shared: bool = True) -> list[str]:
    if include_shared and tenant_id and tenant_id not in ("*", SHARED_TENANT_ID):
        return [tenant_id, SHARED_TENANT_ID]
    return [tenant_id]


def _loads_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return dict(parsed) if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _row_list(row: Any, name: str, default: list[str] | None = None) -> list[str]:
    """A list of a row: Neo4j stores lists, Neptune the JSON text of one."""
    raw = row.get(name)
    if raw is None:
        raw = row.get(f"{name}_json")
    if isinstance(raw, str) and raw:
        raw = json.loads(raw)
    return [str(x) for x in raw] if raw else list(default or [])


def _node_from_row(row: Any) -> KGEntityNode:
    return KGEntityNode(
        entity_id=row["entity_id"],
        tenant_id=row["tenant_id"],
        canonical_name=row["canonical_name"],
        ontology_class=row["ontology_class"],
        upper_category=UpperOntologyCategory(row["upper_category"]),
        domain_path=row.get("domain_path") or "",
        properties=_loads_json_dict(row.get("properties_json")),
        aliases=_row_list(row, "aliases"),
        summary=row.get("summary") or "",
        source_kb_ids=_row_list(row, "source_kb_ids"),
        source_chunk_ids=_row_list(row, "source_chunk_ids"),
        acl_groups=_row_list(row, "acl_groups", ["public"]),
        mention_count=int(row.get("mention_count") or 1),
        confidence=float(row.get("confidence") or 0.9),
        governance_bucket=OntologyStatus(row.get("governance_bucket") or "APPROVED"),
        sources=load_sources(row.get("sources_json")),
    )


def _edge_from_row(row: Any, tenant_id: str) -> KGRelationEdge:
    return KGRelationEdge(
        edge_id=row["edge_id"],
        tenant_id=tenant_id,
        source_entity_id=row["source_entity_id"],
        target_entity_id=row["target_entity_id"],
        predicate=row["predicate"],
        is_functional=bool(row.get("is_functional")),
        confidence=float(row.get("confidence") or 0.9),
        t_valid=row["t_valid"],
        t_invalid=row["t_invalid"],
        source_kb_ids=_row_list(row, "source_kb_ids"),
        source_chunk_ids=_row_list(row, "source_chunk_ids"),
        evidence_snippets=_row_list(row, "evidence_snippets"),
        acl_groups=_row_list(row, "acl_groups", ["public"]),
        qualifiers=_loads_json_dict(row.get("qualifiers_json")),
        governance_bucket=OntologyStatus(row.get("governance_bucket") or "APPROVED"),
        sources=load_sources(row.get("sources_json")),
    )


def _fact(edge: KGRelationEdge, source: KGEntityNode, target: KGEntityNode, hop: int) -> RetrievedGraphFact:
    return RetrievedGraphFact(
        edge_id=edge.edge_id,
        source_name=source.canonical_name,
        source_class=source.ontology_class,
        predicate=edge.predicate,
        target_name=target.canonical_name,
        target_class=target.ontology_class,
        hop_distance=hop,
        source_kb_ids=edge.source_kb_ids,
        is_cross_kb_bridge=len({*source.source_kb_ids, *target.source_kb_ids, *edge.source_kb_ids}) >= 2,
        t_valid=edge.t_valid,
        t_invalid=edge.t_invalid,
        confidence=edge.confidence,
        qualifiers=edge.qualifiers,
        acl_groups=edge.acl_groups,
    )


def _still_named(node: KGEntityNode, q_lower: str, tokens: Sequence[str]) -> bool:
    """Whether a search finds the node by a name that this caller may see, and not only by a hidden one."""
    names = [n.lower() for n in (node.canonical_name, *node.aliases)]
    return not q_lower or any(q_lower in n or (len(n) >= 3 and n in q_lower) or any(t in n for t in tokens) for n in names)


def _batches(rows: list[Any], size: int = 1000) -> list[list[Any]]:
    return [rows[i : i + size] for i in range(0, len(rows), size)]


class PropertyGraphStorePort(ABC):
    """Port interface for Neo4j and Amazon Neptune OpenCypher Property Graph stores."""

    @abstractmethod
    async def persist_ontology_tbox(self, tbox: EnterpriseCompiledTBox) -> None:
        raise NotImplementedError

    @abstractmethod
    async def upsert_entities_and_bitemporal_edges(
        self,
        tenant_id: str,
        entities: Sequence[KGEntityNode],
        edges: Sequence[KGRelationEdge],
    ) -> int:
        """Upserts vertices & edges; returns count of superseded functional edges closed."""
        raise NotImplementedError

    @abstractmethod
    async def get_all_entities(self, tenant_id: str) -> dict[str, KGEntityNode]:
        raise NotImplementedError

    @abstractmethod
    async def get_all_edges(
        self,
        tenant_id: str,
        active_only: bool = True,
    ) -> list[KGRelationEdge]:
        raise NotImplementedError

    @abstractmethod
    async def expand_k_hop_subgraph(
        self,
        tenant_id: str,
        seed_entity_ids: Sequence[str],
        max_hops: int = 2,
        include_quarantined: bool = False,
        as_of_iso: str | None = None,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> tuple[list[RetrievedGraphFact], list[str]]:
        """
        Traverses 1..K hops from seed entities, returning:
          - list of RetrievedGraphFact
          - list of cross_kb_bridge_entity_names (entities linking 2+ distinct KBs on the path)
        """
        raise NotImplementedError

    @abstractmethod
    async def execute_opencypher(
        self,
        tenant_id: str,
        cypher_query: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    async def get_co_referenced_chunk_ids(
        self,
        tenant_id: str,
        chunk_ids: Sequence[str],
        kb_id: str | None = None,
    ) -> tuple[bool, list[str]]:
        """
        Returns `(has_matching_provenance, co_referenced_remaining_chunk_ids)` for entities/edges
        touching `chunk_ids` or `kb_id`, avoiding full-tenant chunk ACL scans on 1M+ row tenants.
        """
        chunk_set = set(chunk_ids)
        if not chunk_set and not kb_id:
            return False, []
        touched = False
        co_refs: set[str] = set()
        for ent in (await self.get_all_entities(tenant_id)).values():
            if chunk_set.intersection(ent.source_chunk_ids) or (kb_id and kb_id in ent.source_kb_ids):
                touched = True
                co_refs.update(c for c in ent.source_chunk_ids if c not in chunk_set)
        for edge in await self.get_all_edges(tenant_id, active_only=False):
            if chunk_set.intersection(edge.source_chunk_ids) or (kb_id and kb_id in edge.source_kb_ids):
                touched = True
                co_refs.update(c for c in edge.source_chunk_ids if c not in chunk_set)
        return touched, sorted(co_refs)

    async def delete_chunks_provenance(
        self,
        tenant_id: str,
        chunk_ids: Sequence[str],
        kb_id: str | None = None,
        remaining_chunk_acls: dict[str, list[str]] | None = None,
    ) -> tuple[list[str], int]:
        """
        Takes pages out of the graph, with everything that only they said. Nodes and edges that no other page
        states are deleted. Returns the ids of deleted nodes and the number of deleted edges.
        """
        pages = set(chunk_ids)
        if not pages and not kb_id:
            return [], 0
        nodes, edges = await self._touched(tenant_id, chunk_ids, kb_id)
        left_nodes, left_edges, gone_nodes, gone_edges = [], [], [], []
        for node in nodes:
            if (left := drop_pages(node, pages, kb_id)) is None:
                gone_nodes.append(node.entity_id)
                continue
            set_readers(left, remaining_chunk_acls or {})
            left_nodes.append(left)
        for edge in edges:
            if (left_edge := drop_pages(edge, pages, kb_id)) is None:
                gone_edges.append(edge.edge_id)
                continue
            set_readers(left_edge, remaining_chunk_acls or {})
            left_edges.append(left_edge)
        deleted_edges = await self._remove(tenant_id, gone_nodes, gone_edges)
        await self._write(tenant_id, left_nodes, left_edges)
        return gone_nodes, deleted_edges

    async def get_entity_by_id(
        self, tenant_id: str, entity_id: str, include_shared: bool = True
    ) -> KGEntityNode | None:
        for tid in _graph_read_tenants(tenant_id, include_shared):
            all_ents = await self.get_all_entities(tid)
            if entity_id in all_ents:
                return all_ents[entity_id]
        return None

    async def get_entities_by_ids(
        self, tenant_id: str, entity_ids: Sequence[str], include_shared: bool = False
    ) -> dict[str, KGEntityNode]:
        """Fetches only the requested canonical entities (zero full-tenant graph scan for HNSW-backed ER)."""
        id_set = set(entity_ids)
        if not id_set:
            return {}
        out: dict[str, KGEntityNode] = {}
        for tid in _graph_read_tenants(tenant_id, include_shared):
            all_ents = await self.get_all_entities(tid)
            for eid, ent in all_ents.items():
                if eid in id_set and eid not in out:
                    out[eid] = ent
        return out

    async def ping(self) -> None:
        """Raises if the graph cannot be reached."""

    async def count_entities(self, tenant_id: str) -> int:
        """Returns the total entity count for a tenant (used to gate inline vs external Leiden)."""
        return len(await self.get_all_entities(tenant_id))

    # --- Concept usage (blast radius) -------------------------------------------------------
    # Backends with a query engine override `query_entities_by_class_or_name` and
    # `query_active_edges`; the defaults filter a full scan and are only meant for the
    # in-process emulator, where a full scan is all there is.

    _TABLE_DEPENDENCY_PREDICATES = (
        "HAS_COLUMN", "GOVERNED_BY_CONTRACT", "GOVERNED_BY", "MAINTAINED_BY_TEAM", "OWNED_BY_TEAM",
    )
    _CONTRACT_OWNER_PREDICATES = ("OWNED_BY_TEAM", "MAINTAINED_BY_TEAM")

    async def query_entities_by_class_or_name(
        self, tenant_id: str, ontology_class: str, names_lower: Sequence[str]
    ) -> dict[str, KGEntityNode]:
        """Entities whose class is `ontology_class` or whose lower-cased name is in `names_lower`."""
        names = set(names_lower)
        return {
            eid: e
            for eid, e in (await self.get_all_entities(tenant_id)).items()
            if e.ontology_class == ontology_class or e.canonical_name.lower() in names
        }

    async def query_active_edges(
        self,
        tenant_id: str,
        *,
        touching_entity_ids: Sequence[str] | None = None,
        source_entity_ids: Sequence[str] | None = None,
        predicates: Sequence[str] | None = None,
        predicate_or_semantic: str | None = None,
    ) -> list[KGRelationEdge]:
        """Active edges matching every given filter (None = no filter on that field)."""
        return self._filter_active_edges(
            await self.get_all_edges(tenant_id, active_only=True),
            touching_entity_ids, source_entity_ids, predicates, predicate_or_semantic,
        )

    @staticmethod
    def _filter_active_edges(
        edges: Sequence[KGRelationEdge],
        touching_entity_ids: Sequence[str] | None,
        source_entity_ids: Sequence[str] | None,
        predicates: Sequence[str] | None,
        predicate_or_semantic: str | None,
    ) -> list[KGRelationEdge]:
        touch = set(touching_entity_ids) if touching_entity_ids is not None else None
        src = set(source_entity_ids) if source_entity_ids is not None else None
        preds = set(predicates) if predicates is not None else None
        out: list[KGRelationEdge] = []
        for e in edges:
            if e.t_invalid != "ACTIVE":
                continue
            if touch is not None and e.source_entity_id not in touch and e.target_entity_id not in touch:
                continue
            if src is not None and e.source_entity_id not in src:
                continue
            if preds is not None and e.predicate not in preds:
                continue
            if predicate_or_semantic is not None and e.predicate != predicate_or_semantic and (
                str(e.qualifiers.get("semantic_predicate") or "") != predicate_or_semantic
            ):
                continue
            out.append(e)
        return out

    async def fetch_concept_usage_subgraph(
        self,
        tenant_id: str,
        concept_kind: str,
        concept_name: str,
        synonyms: Sequence[str] = (),
    ) -> tuple[dict[str, KGEntityNode], list[KGRelationEdge]]:
        """
        The part of the graph a blast-radius report reads, and nothing else: the concept's own
        entities (or edges, for a relation), every active edge touching them, then one hop from
        the DataTables found (columns, contracts, owner teams) and from those contracts (owners).
        `compute_blast_radius_from_graph` gives the same report on this subgraph as on the full graph.
        """
        edges_by_id: dict[str, KGRelationEdge] = {}
        seed_ids: set[str] = set()
        if concept_kind.upper() == "CLASS":
            names = sorted({concept_name.lower(), *(s.lower() for s in synonyms if s)})
            seeds = await self.query_entities_by_class_or_name(tenant_id, concept_name, names)
            seed_ids = set(seeds)
            if seed_ids:
                for e in await self.query_active_edges(tenant_id, touching_entity_ids=sorted(seed_ids)):
                    edges_by_id[e.edge_id] = e
        else:
            for e in await self.query_active_edges(tenant_id, predicate_or_semantic=concept_name):
                edges_by_id[e.edge_id] = e

        def _endpoints() -> set[str]:
            ids = set(seed_ids)
            for e in edges_by_id.values():
                ids.add(e.source_entity_id)
                ids.add(e.target_entity_id)
            return ids

        entities = await self.get_entities_by_ids(tenant_id, sorted(_endpoints()))
        table_ids = sorted(eid for eid, e in entities.items() if e.ontology_class == "DataTable")
        if table_ids:
            for e in await self.query_active_edges(
                tenant_id, source_entity_ids=table_ids, predicates=self._TABLE_DEPENDENCY_PREDICATES
            ):
                edges_by_id[e.edge_id] = e
            contract_ids = sorted(
                {e.target_entity_id for e in edges_by_id.values()
                 if e.source_entity_id in set(table_ids) and e.predicate in {"GOVERNED_BY_CONTRACT", "GOVERNED_BY"}}
            )
            if contract_ids:
                for e in await self.query_active_edges(
                    tenant_id, source_entity_ids=contract_ids, predicates=self._CONTRACT_OWNER_PREDICATES
                ):
                    edges_by_id[e.edge_id] = e
        missing = sorted(_endpoints() - set(entities))
        if missing:
            entities.update(await self.get_entities_by_ids(tenant_id, missing))
        return entities, list(edges_by_id.values())

    async def replace_chunk_clusters(
        self, tenant_id: str, kb_id: str, clusters: Sequence[Any]
    ) -> int:
        """Replaces every chunk cluster of `kb_id` (an empty list removes them)."""
        raise NotImplementedError("Chunk clusters are not supported on this graph backend yet.")

    async def list_chunk_clusters(
        self,
        tenant_id: str,
        include_shared: bool = False,
        kb_ids: Sequence[str] | None = None,
    ) -> list[Any]:
        return []

    async def _touched(
        self, tenant_id: str, chunk_ids: Sequence[str], kb_id: str | None = None
    ) -> tuple[list[KGEntityNode], list[KGRelationEdge]]:
        """Nodes and edges that one of these pages or this knowledge base states."""
        pages = set(chunk_ids)

        def hit(item: KGEntityNode | KGRelationEdge) -> bool:
            return bool(pages.intersection(item.source_chunk_ids)) or (kb_id is not None and kb_id in item.source_kb_ids)

        nodes = (await self.get_all_entities(tenant_id)).values()
        return [n for n in nodes if hit(n)], [e for e in await self.get_all_edges(tenant_id, active_only=False) if hit(e)]

    async def _write(self, tenant_id: str, nodes: Sequence[KGEntityNode], edges: Sequence[KGRelationEdge]) -> None:
        """Stores these nodes and edges as they are. Both ends of an edge exist."""
        raise NotImplementedError

    async def _remove(self, tenant_id: str, node_ids: Sequence[str], edge_ids: Sequence[str]) -> int:
        """Deletes nodes with their edges, and edges. Returns the number of edges."""
        raise NotImplementedError

    async def _with_stored(
        self, tenant_id: str, entities: Sequence[KGEntityNode], edges: Sequence[KGRelationEdge]
    ) -> tuple[list[KGEntityNode], list[KGRelationEdge]]:
        """New nodes and edges together with what other pages said about them in earlier builds."""
        known = await self.get_entities_by_ids(tenant_id, [e.entity_id for e in entities])
        nodes: list[KGEntityNode] = []
        for new in entities:
            node = new.model_copy()
            if (old := known.get(new.entity_id)) is not None and old is not new:
                merge_sources(old, new)
                node.sources = old.sources
                node.source_kb_ids, node.source_chunk_ids, node.acl_groups = old.source_kb_ids, old.source_chunk_ids, old.acl_groups
                node.aliases = list(dict.fromkeys([*new.aliases, *old.aliases]))
            nodes.append(node)
        known_edges = await self._edges_by_id(tenant_id, edges)
        links: list[KGRelationEdge] = []
        for new_edge in edges:
            link = new_edge.model_copy()
            if (old_edge := known_edges.get(new_edge.edge_id)) is not None and old_edge is not new_edge:
                merge_sources(old_edge, new_edge)
                link.sources = old_edge.sources
                link.source_kb_ids, link.source_chunk_ids = old_edge.source_kb_ids, old_edge.source_chunk_ids
                link.acl_groups, link.evidence_snippets = old_edge.acl_groups, old_edge.evidence_snippets
                link.qualifiers = {**old_edge.qualifiers, **new_edge.qualifiers}
                link.confidence = max(old_edge.confidence, new_edge.confidence)
            links.append(link)
        return nodes, links

    async def _edges_by_id(self, tenant_id: str, edges: Sequence[KGRelationEdge]) -> dict[str, KGRelationEdge]:
        wanted = {e.edge_id for e in edges}
        return {e.edge_id: e for e in await self.get_all_edges(tenant_id, active_only=False) if e.edge_id in wanted} if wanted else {}

    async def clear_kb_evidence_snippets(self, tenant_id: str, kb_id: str) -> int:
        """Drops the quotes that pages of `kb_id` gave to edges (reference-mode KBs keep only chunk ids)."""
        _, touched = await self._touched(tenant_id, [], kb_id)
        edges = [e for e in touched if e.evidence_snippets]
        for edge in edges:
            drop_quotes(edge, kb_id)
        await self._write(tenant_id, [], edges)
        return len(edges)

    async def update_provenance_acls(
        self,
        tenant_id: str,
        chunk_ids: Sequence[str],
        chunk_acl_map: dict[str, list[str]],
    ) -> tuple[int, int]:
        """
        New readers of pages, without reading them again: only what these pages said gets the new readers.
        Returns `(entities_updated, edges_updated)`.
        """
        if not chunk_ids:
            return 0, 0
        nodes, edges = await self._touched(tenant_id, chunk_ids)
        changed_nodes = [n for n in nodes if set_readers(n, chunk_acl_map)]
        changed_edges = [e for e in edges if set_readers(e, chunk_acl_map)]
        await self._write(tenant_id, changed_nodes, changed_edges)
        return len(changed_nodes), len(changed_edges)

    async def rekey_chunk_provenance(
        self,
        tenant_id: str,
        old_to_new: dict[str, str],
    ) -> tuple[int, int]:
        """Replaces the IDs of pages that were indexed again on nodes and edges."""
        if not old_to_new:
            return 0, 0
        nodes, edges = await self._touched(tenant_id, list(old_to_new))
        for item in (*nodes, *edges):
            rename_pages(item, old_to_new)
        await self._write(tenant_id, nodes, edges)
        return len(nodes), len(edges)

    _QUERY_STOPWORDS: frozenset[str] = frozenset(
        {
            "what",
            "which",
            "where",
            "when",
            "who",
            "whom",
            "whose",
            "why",
            "how",
            "are",
            "is",
            "was",
            "were",
            "be",
            "been",
            "being",
            "the",
            "and",
            "for",
            "with",
            "from",
            "into",
            "onto",
            "that",
            "this",
            "these",
            "those",
            "connect",
            "connected",
            "connects",
            "behind",
            "between",
            "across",
            "about",
            "does",
            "did",
            "can",
            "could",
            "should",
            "would",
            "have",
            "has",
            "had",
            "to",
            "in",
            "on",
            "of",
            "by",
            "at",
            "or",
            "as",
            "an",
            "all",
            "any",
        }
    )

    @classmethod
    def _extract_entity_query_tokens(cls, q_low: str) -> list[str]:
        raw = re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]{1,}", q_low)
        seen: list[str] = []
        for tok in raw:
            if len(tok) >= 3 and tok not in cls._QUERY_STOPWORDS and tok not in seen:
                seen.append(tok)
        # Prioritize compound identifiers (e.g. `payments-svc-01`, `cve-2026-4010`) first
        seen.sort(key=lambda t: ("-" in t or "_" in t or any(ch.isdigit() for ch in t), len(t)), reverse=True)
        return seen[:16]

    async def search_entities_indexed(
        self,
        tenant_id: str,
        query: str,
        ontology_class: str | None = None,
        limit: int = 10,
        include_quarantined: bool = False,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[KGEntityNode]:
        all_ents: dict[str, KGEntityNode] = {}
        for tid in _graph_read_tenants(tenant_id, include_shared):
            for eid, e in (await self.get_all_entities(tid)).items():
                all_ents.setdefault(eid, e)
        q_low = query.strip().lower()
        q_tokens = self._extract_entity_query_tokens(q_low)
        scored: list[tuple[int, int, int, KGEntityNode]] = []
        for ent in all_ents.values():
            if not include_quarantined and ent.governance_bucket != OntologyStatus.APPROVED:
                continue
            if ontology_class and ent.ontology_class.lower() != ontology_class.lower():
                continue
            if domain_filter and not domain_matches_filter(ent.domain_path, domain_filter):
                continue
            if (shown := entity_for(ent, caller_acl_groups)) is None:
                continue
            ent = shown
            cname = ent.canonical_name.lower()
            aliases = [a.lower() for a in ent.aliases]
            names = [cname] + aliases
            if not q_low:
                tier = 1
            elif cname == q_low or q_low in aliases:
                tier = 5
            elif len(cname) >= 3 and cname in q_low:
                tier = 4
            elif any(len(a) >= 3 and a in q_low for a in aliases) or q_low in cname:
                tier = 3
            else:
                tok_hits = sum(1 for tok in q_tokens if any(tok in n for n in names))
                if tok_hits == 0:
                    continue
                tier = min(2, tok_hits)
            scored.append((tier, len(cname), ent.mention_count, ent))
        scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        return [item[3] for item in scored[:limit]]

    async def fetch_ego_subgraph(
        self,
        tenant_id: str,
        seed_entity_ids: Sequence[str],
        max_hops: int = 2,
        include_quarantined: bool = False,
        as_of_iso: str | None = None,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> tuple[dict[str, KGEntityNode], list[KGRelationEdge]]:
        """Returns a bounded K-hop ego-subgraph around seed entities (avoids loading the full tenant graph)."""
        all_ents: dict[str, KGEntityNode] = {}
        all_edges: list[KGRelationEdge] = []
        for tid in _graph_read_tenants(tenant_id, include_shared):
            all_ents.update(await self.get_all_entities(tid))
            all_edges.extend(await self.get_all_edges(tid, active_only=(as_of_iso is None)))
        return graph_for(all_ents, all_edges, caller_acl_groups)

    async def rename_concept_in_graph(
        self, tenant_id: str, concept_kind: str, old_name: str, new_name: str
    ) -> int:
        return 0

    async def update_concept_governance_bucket(
        self, tenant_id: str, concept_kind: str, concept_name: str, new_status: OntologyStatus
    ) -> int:
        return 0

    async def purge_tenant(self, tenant_id: str) -> int:
        return 0

    async def close(self) -> None:
        return None


class InMemoryOpenCypherGraphEmulator(PropertyGraphStorePort):
    """
    High-fidelity in-process emulator for Neo4j / Amazon Neptune OpenCypher Property Graph.
    Supports:
      - TBox Meta-Graph storage (:OntologyClass, :OntologyRelation)
      - ABox Bi-Temporal Functional Edge superseding (closes `t_invalid` when a functional predicate changes target)
      - Point-in-time historical graph traversal (`as_of_iso`)
      - Multi-hop subgraph expansion with Cross-KB Bridge Entity detection
      - OpenCypher query evaluation
    """

    def __init__(self) -> None:
        self._tboxes: dict[str, EnterpriseCompiledTBox] = {}
        self._entities: dict[str, dict[str, KGEntityNode]] = {}
        self._edges: dict[str, dict[str, KGRelationEdge]] = {}
        self._chunk_clusters: dict[tuple[str, str], list[Any]] = {}

    async def replace_chunk_clusters(
        self, tenant_id: str, kb_id: str, clusters: Sequence[Any]
    ) -> int:
        self._chunk_clusters[(tenant_id, kb_id)] = list(clusters)
        return len(clusters)

    async def list_chunk_clusters(
        self,
        tenant_id: str,
        include_shared: bool = False,
        kb_ids: Sequence[str] | None = None,
    ) -> list[Any]:
        if kb_ids is not None and len(kb_ids) == 0:
            return []
        allowed = set(_graph_read_tenants(tenant_id, include_shared))
        kb_allow = set(kb_ids) if kb_ids is not None else None
        return [
            c
            for (tid, kid), cs in self._chunk_clusters.items()
            if tid in allowed and (kb_allow is None or kid in kb_allow)
            for c in cs
        ]

    async def persist_ontology_tbox(self, tbox: EnterpriseCompiledTBox) -> None:
        self._tboxes[tbox.tenant_id] = tbox

    async def get_co_referenced_chunk_ids(
        self,
        tenant_id: str,
        chunk_ids: Sequence[str],
        kb_id: str | None = None,
    ) -> tuple[bool, list[str]]:
        chunk_set = set(chunk_ids)
        if not chunk_set and not kb_id:
            return False, []
        touched = False
        co_refs: set[str] = set()
        for ent in self._entities.get(tenant_id, {}).values():
            if chunk_set.intersection(ent.source_chunk_ids) or (kb_id and kb_id in ent.source_kb_ids):
                touched = True
                co_refs.update(c for c in ent.source_chunk_ids if c not in chunk_set)
        for edge in self._edges.get(tenant_id, {}).values():
            if chunk_set.intersection(edge.source_chunk_ids) or (kb_id and kb_id in edge.source_kb_ids):
                touched = True
                co_refs.update(c for c in edge.source_chunk_ids if c not in chunk_set)
        return touched, sorted(co_refs)

    async def _write(self, tenant_id: str, nodes: Sequence[KGEntityNode], edges: Sequence[KGRelationEdge]) -> None:
        self._entities.setdefault(tenant_id, {}).update({n.entity_id: n for n in nodes})
        self._edges.setdefault(tenant_id, {}).update({e.edge_id: e for e in edges})

    async def _remove(self, tenant_id: str, node_ids: Sequence[str], edge_ids: Sequence[str]) -> int:
        nodes, edges, gone = self._entities.get(tenant_id, {}), self._edges.get(tenant_id, {}), set(node_ids)
        for nid in node_ids:
            nodes.pop(nid, None)
        attached = [k for k, e in edges.items() if e.source_entity_id in gone or e.target_entity_id in gone]
        return sum(edges.pop(eid, None) is not None for eid in {*edge_ids, *attached})

    async def purge_tenant(self, tenant_id: str) -> int:
        ent_count = len(self._entities.pop(tenant_id, {}))
        self._edges.pop(tenant_id, None)
        self._chunk_clusters = {k: v for k, v in self._chunk_clusters.items() if k[0] != tenant_id}
        self._tboxes.pop(tenant_id, None)
        return ent_count

    async def upsert_entities_and_bitemporal_edges(
        self,
        tenant_id: str,
        entities: Sequence[KGEntityNode],
        edges: Sequence[KGRelationEdge],
    ) -> int:
        ent_store = self._entities.setdefault(tenant_id, {})
        edge_store = self._edges.setdefault(tenant_id, {})

        for ent in entities:
            if ent.entity_id not in ent_store:
                ent_store[ent.entity_id] = ent
            else:
                existing = ent_store[ent.entity_id]
                if existing is ent:
                    continue
                merge_sources(existing, ent)
                for al in ent.aliases:
                    if al not in existing.aliases:
                        existing.aliases.append(al)
                if ent.domain_path and not existing.domain_path:
                    existing.domain_path = ent.domain_path
                if ent.properties:
                    existing.properties.update(ent.properties)
                existing.mention_count = max(existing.mention_count, ent.mention_count)
                existing.governance_bucket = ent.governance_bucket

        superseded_closed = 0
        # Sort edges chronologically by t_valid so bi-temporal functional superseding is deterministic
        sorted_edges = sorted(edges, key=lambda e: e.t_valid)

        for new_edge in sorted_edges:
            if new_edge.is_functional:
                # Check if there is an existing ACTIVE edge with the same (source_entity_id, predicate)
                # pointing to a DIFFERENT target_entity_id
                for ex_edge in list(edge_store.values()):
                    if (
                        ex_edge.source_entity_id == new_edge.source_entity_id
                        and ex_edge.predicate == new_edge.predicate
                        and ex_edge.target_entity_id != new_edge.target_entity_id
                        and ex_edge.t_invalid == "ACTIVE"
                    ):
                        if new_edge.t_valid >= ex_edge.t_valid:
                            ex_edge.t_invalid = new_edge.t_valid
                            superseded_closed += 1
                        else:
                            # The incoming edge is actually an older historical record
                            new_edge.t_invalid = ex_edge.t_valid
                            superseded_closed += 1

            if new_edge.edge_id not in edge_store:
                edge_store[new_edge.edge_id] = new_edge
            else:
                ex = edge_store[new_edge.edge_id]
                if ex is not new_edge:
                    merge_sources(ex, new_edge)
                    ex.qualifiers = {**ex.qualifiers, **new_edge.qualifiers}
                if new_edge.t_invalid != "ACTIVE":
                    ex.t_invalid = new_edge.t_invalid

        return superseded_closed

    async def get_all_entities(self, tenant_id: str) -> dict[str, KGEntityNode]:
        return dict(self._entities.get(tenant_id, {}))

    async def get_all_edges(
        self,
        tenant_id: str,
        active_only: bool = True,
    ) -> list[KGRelationEdge]:
        all_edges = list(self._edges.get(tenant_id, {}).values())
        if active_only:
            return [e for e in all_edges if e.t_invalid == "ACTIVE"]
        return all_edges

    @staticmethod
    def _is_edge_valid_at(edge: KGRelationEdge, as_of_iso: str | None) -> bool:
        if as_of_iso is None:
            return edge.t_invalid == "ACTIVE"
        if edge.t_valid > as_of_iso:
            return False
        if edge.t_invalid != "ACTIVE" and edge.t_invalid <= as_of_iso:
            return False
        return True

    @staticmethod
    def _is_acl_allowed(item_acls: Sequence[str], caller_acls: Sequence[str] | None) -> bool:
        if caller_acls is None or not item_acls:
            return True
        item_set = {g.lower() for g in item_acls}
        if "public" in item_set:
            return True
        return bool({g.lower() for g in caller_acls}.intersection(item_set))

    async def expand_k_hop_subgraph(
        self,
        tenant_id: str,
        seed_entity_ids: Sequence[str],
        max_hops: int = 2,
        include_quarantined: bool = False,
        as_of_iso: str | None = None,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> tuple[list[RetrievedGraphFact], list[str]]:
        nodes, edges = self._visible(tenant_id, include_shared, caller_acl_groups)
        visited = {eid for eid in seed_entity_ids if eid in nodes}
        visited_edges: set[str] = set()
        queue: deque[tuple[str, int]] = deque((eid, 0) for eid in seed_entity_ids if eid in nodes)
        facts: list[RetrievedGraphFact] = []
        bridges: set[str] = set()
        while queue:
            curr_id, curr_hop = queue.popleft()
            if len(nodes[curr_id].source_kb_ids) >= 2:
                bridges.add(nodes[curr_id].canonical_name)
            if curr_hop >= max_hops:
                continue
            for edge in edges:
                if curr_id not in (edge.source_entity_id, edge.target_entity_id) or edge.edge_id in visited_edges:
                    continue
                if not include_quarantined and edge.governance_bucket != OntologyStatus.APPROVED:
                    continue
                if not self._is_edge_valid_at(edge, as_of_iso):
                    continue
                visited_edges.add(edge.edge_id)
                source, target = nodes[edge.source_entity_id], nodes[edge.target_entity_id]
                bridges.update(n.canonical_name for n in (source, target) if len(n.source_kb_ids) >= 2)
                facts.append(_fact(edge, source, target, curr_hop + 1))
                neighbor = edge.target_entity_id if edge.source_entity_id == curr_id else edge.source_entity_id
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, curr_hop + 1))
        facts.sort(key=lambda f: (f.hop_distance, -int(f.is_cross_kb_bridge), -f.confidence))
        return facts, sorted(bridges)

    def _visible(
        self, tenant_id: str, include_shared: bool, caller_acl_groups: Sequence[str] | None
    ) -> tuple[dict[str, KGEntityNode], list[KGRelationEdge]]:
        nodes: dict[str, KGEntityNode] = {}
        edges: dict[str, KGRelationEdge] = {}
        for tid in _graph_read_tenants(tenant_id, include_shared):
            nodes.update(self._entities.get(tid, {}))
            edges.update(self._edges.get(tid, {}))
        linked = [e for e in edges.values() if e.source_entity_id in nodes and e.target_entity_id in nodes]
        return graph_for(nodes, linked, caller_acl_groups)

    async def execute_opencypher(
        self,
        tenant_id: str,
        cypher_query: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Evaluates structured OpenCypher queries synthesized by LlamaIndex TextToCypherRetriever
        against the in-memory property graph.
        """
        ent_store = self._entities.get(tenant_id, {})
        edge_store = self._edges.get(tenant_id, {})
        params = params or {}

        # Check for predicate or class filters in params or query string
        target_pred = params.get("predicate")
        if not target_pred:
            m_pred = re.search(r":([A-Z][A-Z0-9_]{2,30})", cypher_query)
            if m_pred and m_pred.group(1) not in {"ENTITY", "ONTOLOGYCLASS", "KG_RELATION", "ONTOLOGYRELATION"}:
                target_pred = m_pred.group(1)

        entity_filter = (params.get("entity_name") or "").lower()
        results: list[dict[str, Any]] = []

        for edge in edge_store.values():
            if edge.t_invalid != "ACTIVE":
                continue
            if target_pred and edge.predicate != target_pred:
                continue
            s_ent = ent_store.get(edge.source_entity_id)
            t_ent = ent_store.get(edge.target_entity_id)
            if s_ent is None or t_ent is None:
                continue
            if entity_filter and (
                entity_filter not in s_ent.canonical_name.lower()
                and entity_filter not in t_ent.canonical_name.lower()
            ):
                continue
            results.append(
                {
                    "source": s_ent.canonical_name,
                    "source_class": s_ent.ontology_class,
                    "predicate": edge.predicate,
                    "target": t_ent.canonical_name,
                    "target_class": t_ent.ontology_class,
                    "source_kbs": edge.source_kb_ids,
                    "t_valid": edge.t_valid,
                }
            )
        return results[:25]

    async def get_entity_by_id(
        self, tenant_id: str, entity_id: str, include_shared: bool = True
    ) -> KGEntityNode | None:
        for tid in _graph_read_tenants(tenant_id, include_shared):
            ent = self._entities.get(tid, {}).get(entity_id)
            if ent is not None:
                return ent
        return None

    async def get_entities_by_ids(
        self, tenant_id: str, entity_ids: Sequence[str], include_shared: bool = False
    ) -> dict[str, KGEntityNode]:
        out: dict[str, KGEntityNode] = {}
        for tid in _graph_read_tenants(tenant_id, include_shared):
            store = self._entities.get(tid, {})
            for eid in entity_ids:
                if eid in store and eid not in out:
                    out[eid] = store[eid]
        return out

    async def count_entities(self, tenant_id: str) -> int:
        return len(self._entities.get(tenant_id, {}))

    async def search_entities_indexed(
        self,
        tenant_id: str,
        query: str,
        ontology_class: str | None = None,
        limit: int = 10,
        include_quarantined: bool = False,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[KGEntityNode]:
        raw_tokens = [
            t.lower()
            for t in re.findall(r"[A-Za-z0-9_\-\.]+", query)
            if len(t) >= 3 and t.lower() not in self._QUERY_STOPWORDS
        ]
        q_lower = query.strip().lower()
        tokens = raw_tokens if raw_tokens else ([q_lower] if q_lower else [])
        scored: list[tuple[int, int, KGEntityNode]] = []
        seen_ids: set[str] = set()
        for tid in _graph_read_tenants(tenant_id, include_shared):
            for ent in self._entities.get(tid, {}).values():
                if ent.entity_id in seen_ids:
                    continue
                seen_ids.add(ent.entity_id)
                if ontology_class and ent.ontology_class != ontology_class:
                    continue
                if domain_filter and not domain_matches_filter(ent.domain_path, domain_filter):
                    continue
                if not include_quarantined and ent.governance_bucket != OntologyStatus.APPROVED:
                    continue
                if (shown := entity_for(ent, caller_acl_groups)) is None:
                    continue
                ent = shown
                cname_low = ent.canonical_name.lower()
                aliases_low = [a.lower() for a in ent.aliases]
                tier = 99
                if not q_lower:
                    tier = 2
                elif cname_low == q_lower or any(a == q_lower for a in aliases_low):
                    tier = 0
                elif any(cname_low == tok for tok in tokens):
                    tier = 1
                elif q_lower in cname_low or any(q_lower in a for a in aliases_low):
                    tier = 2
                elif any(tok in cname_low or any(tok in a for a in aliases_low) for tok in tokens):
                    tier = 3
                if tier < 99:
                    scored.append((tier, -int(ent.mention_count), ent))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [ent for _, _, ent in scored[:limit]]

    async def fetch_ego_subgraph(
        self,
        tenant_id: str,
        seed_entity_ids: Sequence[str],
        max_hops: int = 2,
        include_quarantined: bool = False,
        as_of_iso: str | None = None,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> tuple[dict[str, KGEntityNode], list[KGRelationEdge]]:
        nodes, edges = self._visible(tenant_id, include_shared, caller_acl_groups)
        if not include_quarantined:
            nodes = {eid: n for eid, n in nodes.items() if n.governance_bucket == OntologyStatus.APPROVED}
            edges = [e for e in edges if e.governance_bucket == OntologyStatus.APPROVED]
        edges = [
            e for e in edges
            if e.source_entity_id in nodes and e.target_entity_id in nodes and self._is_edge_valid_at(e, as_of_iso)
        ]
        frontier = {eid for eid in seed_entity_ids if eid in nodes}
        visited = set(frontier)
        collected: dict[str, KGRelationEdge] = {}
        for _ in range(max(1, max_hops)):
            touching = [e for e in edges if e.source_entity_id in frontier or e.target_entity_id in frontier]
            collected.update({e.edge_id: e for e in touching})
            frontier = {i for e in touching for i in (e.source_entity_id, e.target_entity_id)} - visited
            visited |= frontier
            if not frontier:
                break
        return {eid: nodes[eid] for eid in visited}, list(collected.values())

    async def rename_concept_in_graph(
        self, tenant_id: str, concept_kind: str, old_name: str, new_name: str
    ) -> int:
        updated = 0
        if concept_kind.upper() == "CLASS":
            for ent in self._entities.get(tenant_id, {}).values():
                for rec in ent.sources:
                    if rec.ontology_class == old_name:
                        rec.ontology_class = new_name
                if ent.ontology_class == old_name:
                    ent.ontology_class = new_name
                    updated += 1
        else:
            for edge in self._edges.get(tenant_id, {}).values():
                if edge.predicate == old_name:
                    edge.predicate = new_name
                    updated += 1
        return updated

    async def update_concept_governance_bucket(
        self, tenant_id: str, concept_kind: str, concept_name: str, new_status: OntologyStatus
    ) -> int:
        updated = 0
        if concept_kind.upper() == "CLASS":
            for ent in self._entities.get(tenant_id, {}).values():
                if ent.ontology_class == concept_name:
                    ent.governance_bucket = new_status
                    updated += 1
        else:
            for edge in self._edges.get(tenant_id, {}).values():
                if edge.predicate == concept_name:
                    edge.governance_bucket = new_status
                    updated += 1
        return updated


class _DatabaseGraph(PropertyGraphStorePort):
    """What Neo4j and Neptune share: walking the graph in steps, one query for each hop."""

    async def _step(
        self, tenant_ids: list[str], frontier: list[str], include_quarantined: bool, as_of_iso: str | None,
        caller_acl_groups: Sequence[str] | None,
    ) -> list[dict[str, Any]]:
        """Edges around these nodes, with `neighbor_id` and the number of edges of that neighbour (`nbr_deg`)."""
        raise NotImplementedError

    async def _walk(
        self,
        tenant_id: str,
        seed_entity_ids: Sequence[str],
        max_hops: int,
        include_quarantined: bool,
        as_of_iso: str | None,
        caller_acl_groups: Sequence[str] | None,
        include_shared: bool,
        approved_nodes_only: bool,
    ) -> tuple[dict[str, KGEntityNode], list[tuple[KGRelationEdge, int]]]:
        """From the seeds outward, only over nodes and edges that the caller may see, as the caller may see them."""
        nodes: dict[str, KGEntityNode] = {}
        asked: set[str] = set()

        async def load(ids: Sequence[str]) -> None:
            new = [i for i in dict.fromkeys(ids) if i not in asked]
            asked.update(new)
            for eid, node in (await self.get_entities_by_ids(tenant_id, new, include_shared=include_shared)).items():
                if approved_nodes_only and node.governance_bucket != OntologyStatus.APPROVED:
                    continue
                if (shown := entity_for(node, caller_acl_groups)) is not None:
                    nodes[eid] = shown

        await load(seed_entity_ids)
        frontier = [i for i in dict.fromkeys(seed_entity_ids) if i in nodes]
        visited = set(frontier)
        found: dict[str, tuple[KGRelationEdge, int]] = {}
        for hop in range(1, max_hops + 1):
            if not frontier:
                break
            rows = await self._step(
                _graph_read_tenants(tenant_id, include_shared), frontier, include_quarantined, as_of_iso, caller_acl_groups
            )
            await load([i for r in rows for i in (r["source_entity_id"], r["target_entity_id"])])
            frontier = []
            for r in rows:
                if r["source_entity_id"] not in nodes or r["target_entity_id"] not in nodes:
                    continue
                if r["edge_id"] not in found:
                    edge = edge_for(_edge_from_row(r, tenant_id), caller_acl_groups)
                    if edge is None or not InMemoryOpenCypherGraphEmulator._is_edge_valid_at(edge, as_of_iso):
                        continue
                    found[edge.edge_id] = (edge, hop)
                neighbor = r["neighbor_id"]
                if neighbor not in visited:
                    visited.add(neighbor)
                    # A hub such as a standard or a region is shown, but not walked through to all its other users
                    if int(r.get("nbr_deg") or 1) <= 30:
                        frontier.append(neighbor)
        return nodes, list(found.values())

    async def expand_k_hop_subgraph(
        self,
        tenant_id: str,
        seed_entity_ids: Sequence[str],
        max_hops: int = 2,
        include_quarantined: bool = False,
        as_of_iso: str | None = None,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> tuple[list[RetrievedGraphFact], list[str]]:
        nodes, found = await self._walk(
            tenant_id, seed_entity_ids, max_hops, include_quarantined, as_of_iso, caller_acl_groups, include_shared, False
        )
        facts = [_fact(e, nodes[e.source_entity_id], nodes[e.target_entity_id], hop) for e, hop in found]
        ends = {i for e, _ in found for i in (e.source_entity_id, e.target_entity_id)}
        facts.sort(key=lambda f: (f.hop_distance, -int(f.is_cross_kb_bridge), -f.confidence))
        return facts, sorted({nodes[i].canonical_name for i in ends if len(nodes[i].source_kb_ids) >= 2})

    async def fetch_ego_subgraph(
        self,
        tenant_id: str,
        seed_entity_ids: Sequence[str],
        max_hops: int = 2,
        include_quarantined: bool = False,
        as_of_iso: str | None = None,
        caller_acl_groups: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> tuple[dict[str, KGEntityNode], list[KGRelationEdge]]:
        nodes, found = await self._walk(
            tenant_id, seed_entity_ids, max(1, min(int(max_hops), 3)), include_quarantined, as_of_iso, caller_acl_groups,
            include_shared, not include_quarantined,
        )
        return nodes, [e for e, _ in found]


class Neo4jOpenCypherGraphAdapter(_DatabaseGraph):
    """
    Production Neo4j 5.x Bolt + OpenCypher Property Graph Adapter.
    100% live Bolt execution (zero in-memory dependency) using parameterized `UNWIND` batching
    for TBox Meta-Graph + ABox Entity persistence, bi-temporal functional edge superseding,
    and live K-hop OpenCypher subgraph traversal.
    """

    def __init__(self, uri: str, username: str = "neo4j", password: str | None = None):
        import os

        self.uri = uri
        self.username = username
        self.password = password if password is not None else os.environ.get("KG_FABRIC_NEO4J_PASS", "")
        self._driver: Any = None

    def _get_driver(self) -> Any:
        if self._driver is None:
            from neo4j import AsyncGraphDatabase

            self._driver = AsyncGraphDatabase.driver(
                self.uri, auth=(self.username, self.password),
                # A new graph has no labels yet. Neo4j says so for every name of every query, a page of log each time
                notifications_disabled_categories=["UNRECOGNIZED"],
                connection_timeout=float(os.environ.get("KG_FABRIC_GRAPH_CONNECT_TIMEOUT_SEC", "5")),
            )
        return self._driver

    async def close(self) -> None:
        if self._driver is not None:
            await self._driver.close()
            self._driver = None

    async def ping(self) -> None:
        async with self._get_driver().session() as session:
            await (await session.run("RETURN 1")).consume()

    async def persist_ontology_tbox(self, tbox: EnterpriseCompiledTBox) -> None:
        driver = self._get_driver()
        class_rows = [c.model_dump() for c in tbox.classes.values()]
        rel_rows = [r.model_dump() for r in tbox.relations.values()]
        async with driver.session() as session:
            await session.run(
                "CREATE TEXT INDEX idx_entity_canonical_name IF NOT EXISTS FOR (n:Entity) ON (n.canonical_name)"
            )
            if class_rows:
                await session.run(
                    """
                    UNWIND $classes AS c
                    MERGE (cls:OntologyClass {class_name: c.class_name, tenant_id: $tenant_id})
                    SET cls.upper_category = c.upper_category,
                        cls.domain_path = c.domain_path,
                        cls.parent_class = c.parent_class,
                        cls.description = c.description,
                        cls.synonyms = c.synonyms,
                        cls.status = c.status,
                        cls.support_chunk_count = c.support_chunk_count,
                        cls.tbox_version = $version
                    """,
                    classes=class_rows,
                    tenant_id=tbox.tenant_id,
                    version=tbox.version,
                )
            if rel_rows:
                await session.run(
                    """
                    UNWIND $rels AS r
                    MERGE (rel:OntologyRelation {predicate: r.predicate, tenant_id: $tenant_id})
                    SET rel.domain_path = r.domain_path,
                        rel.domain_classes = r.domain_classes,
                        rel.range_classes = r.range_classes,
                        rel.is_functional = r.is_functional,
                        rel.is_transitive = r.is_transitive,
                        rel.synonyms = r.synonyms,
                        rel.status = r.status,
                        rel.tbox_version = $version
                    """,
                    rels=rel_rows,
                    tenant_id=tbox.tenant_id,
                    version=tbox.version,
                )

    async def _ensure_indexes(self, session: Any) -> None:
        if getattr(self, "_indexes_ready", False):
            return
        try:
            await session.run(
                "CREATE INDEX entity_tenant_id_idx IF NOT EXISTS FOR (n:Entity) ON (n.tenant_id, n.entity_id)"
            )
            await session.run(
                "CREATE INDEX kg_rel_edge_id_idx IF NOT EXISTS FOR ()-[r:KG_RELATION]-() ON (r.edge_id)"
            )
            await session.run(
                "CREATE INDEX entity_tenant_class_idx IF NOT EXISTS FOR (n:Entity) ON (n.tenant_id, n.ontology_class)"
            )
            await session.run(
                "CREATE INDEX kg_rel_predicate_idx IF NOT EXISTS FOR ()-[r:KG_RELATION]-() ON (r.predicate)"
            )
        except Exception:
            pass
        self._indexes_ready = True

    async def upsert_entities_and_bitemporal_edges(
        self,
        tenant_id: str,
        entities: Sequence[KGEntityNode],
        edges: Sequence[KGRelationEdge],
    ) -> int:
        driver = self._get_driver()
        entities, edges = await self._with_stored(tenant_id, entities, edges)
        ent_rows = []
        for e in entities:
            d = e.model_dump(exclude={"embedding"})
            d["properties_json"] = json.dumps(e.properties)
            d["sources_json"] = dump_sources(e)
            ent_rows.append(d)
        sorted_edges = sorted(edges, key=lambda e: e.t_valid)
        superseded_closed = 0

        async with driver.session() as session:
            await self._ensure_indexes(session)
            if ent_rows:
                await session.run(
                    """
                    UNWIND $entities AS e
                    MERGE (n:Entity {entity_id: e.entity_id, tenant_id: e.tenant_id})
                    SET n.canonical_name = e.canonical_name,
                        n.ontology_class = e.ontology_class,
                        n.upper_category = e.upper_category,
                        n.domain_path = e.domain_path,
                        n.properties_json = e.properties_json,
                        n.aliases = e.aliases,
                        n.summary = e.summary,
                        n.source_kb_ids = e.source_kb_ids,
                        n.source_chunk_ids = e.source_chunk_ids,
                        n.acl_groups = e.acl_groups,
                        n.mention_count = e.mention_count,
                        n.confidence = e.confidence,
                        n.governance_bucket = e.governance_bucket,
                        n.sources_json = e.sources_json,
                        n.updated_at = e.updated_at
                    """,
                    entities=ent_rows,
                )

            non_functional_batch: list[dict[str, Any]] = []
            for edge in sorted_edges:
                edge_dict = edge.model_dump(exclude={"qualifiers"})
                edge_dict["qualifiers_json"] = json.dumps(edge.qualifiers)
                edge_dict["sources_json"] = dump_sources(edge)
                if not edge.is_functional:
                    non_functional_batch.append(edge_dict)
                    continue

                # Functional edges require ordered bi-temporal superseding checks
                res_close = await session.run(
                    """
                    MATCH (s:Entity {entity_id: $src_id, tenant_id: $tenant_id})
                          -[old:KG_RELATION]->(other:Entity {tenant_id: $tenant_id})
                    WHERE old.predicate = $predicate
                      AND old.t_invalid = 'ACTIVE'
                      AND other.entity_id <> $tgt_id
                      AND old.t_valid <= $t_valid
                    SET old.t_invalid = $t_valid
                    RETURN count(old) AS closed_cnt
                    """,
                    src_id=edge.source_entity_id,
                    tgt_id=edge.target_entity_id,
                    tenant_id=tenant_id,
                    predicate=edge.predicate,
                    t_valid=edge.t_valid,
                )
                rec = await res_close.single()
                if rec:
                    superseded_closed += int(rec["closed_cnt"])

                # Check if a NEWER active functional edge already exists (out-of-order historical backfill)
                res_newer = await session.run(
                    """
                    MATCH (s:Entity {entity_id: $src_id, tenant_id: $tenant_id})
                          -[newer:KG_RELATION]->(other:Entity {tenant_id: $tenant_id})
                    WHERE newer.predicate = $predicate
                      AND newer.t_invalid = 'ACTIVE'
                      AND other.entity_id <> $tgt_id
                      AND newer.t_valid > $t_valid
                    RETURN newer.t_valid AS newer_t_valid
                    ORDER BY newer.t_valid ASC
                    LIMIT 1
                    """,
                    src_id=edge.source_entity_id,
                    tgt_id=edge.target_entity_id,
                    tenant_id=tenant_id,
                    predicate=edge.predicate,
                    t_valid=edge.t_valid,
                )
                newer_rec = await res_newer.single()
                if newer_rec and newer_rec["newer_t_valid"]:
                    edge_dict["t_invalid"] = newer_rec["newer_t_valid"]
                    superseded_closed += 1

                await session.run(
                    """
                    MATCH (s:Entity {entity_id: $r.source_entity_id, tenant_id: $r.tenant_id})
                    MATCH (t:Entity {entity_id: $r.target_entity_id, tenant_id: $r.tenant_id})
                    MERGE (s)-[rel:KG_RELATION {edge_id: $r.edge_id}]->(t)
                    SET rel.predicate = $r.predicate,
                        rel.is_functional = $r.is_functional,
                        rel.t_valid = $r.t_valid,
                        rel.t_invalid = $r.t_invalid,
                        rel.source_kb_ids = $r.source_kb_ids,
                        rel.source_chunk_ids = $r.source_chunk_ids,
                        rel.evidence_snippets = $r.evidence_snippets,
                        rel.acl_groups = $r.acl_groups,
                        rel.qualifiers_json = $r.qualifiers_json,
                        rel.confidence = $r.confidence,
                        rel.governance_bucket = $r.governance_bucket,
                        rel.sources_json = $r.sources_json
                    """,
                    r=edge_dict,
                )

            if non_functional_batch:
                await session.run(
                    """
                    UNWIND $edges AS r
                    MATCH (s:Entity {entity_id: r.source_entity_id, tenant_id: r.tenant_id})
                    MATCH (t:Entity {entity_id: r.target_entity_id, tenant_id: r.tenant_id})
                    MERGE (s)-[rel:KG_RELATION {edge_id: r.edge_id}]->(t)
                    SET rel.predicate = r.predicate,
                        rel.is_functional = r.is_functional,
                        rel.t_valid = r.t_valid,
                        rel.t_invalid = r.t_invalid,
                        rel.source_kb_ids = r.source_kb_ids,
                        rel.source_chunk_ids = r.source_chunk_ids,
                        rel.evidence_snippets = r.evidence_snippets,
                        rel.acl_groups = r.acl_groups,
                        rel.qualifiers_json = r.qualifiers_json,
                        rel.confidence = r.confidence,
                        rel.governance_bucket = r.governance_bucket,
                        rel.sources_json = r.sources_json
                    """,
                    edges=non_functional_batch,
                )
        return superseded_closed

    async def get_all_entities(self, tenant_id: str) -> dict[str, KGEntityNode]:
        return await self._fetch_entities(tenant_id, "", {})

    async def query_entities_by_class_or_name(
        self, tenant_id: str, ontology_class: str, names_lower: Sequence[str]
    ) -> dict[str, KGEntityNode]:
        return await self._fetch_entities(
            tenant_id,
            "WHERE n.ontology_class = $cls OR toLower(n.canonical_name) IN $names",
            {"cls": ontology_class, "names": list(names_lower)},
        )

    async def query_active_edges(
        self,
        tenant_id: str,
        *,
        touching_entity_ids: Sequence[str] | None = None,
        source_entity_ids: Sequence[str] | None = None,
        predicates: Sequence[str] | None = None,
        predicate_or_semantic: str | None = None,
    ) -> list[KGRelationEdge]:
        conds = ["rel.t_invalid = 'ACTIVE'"]
        params: dict[str, Any] = {}
        if touching_entity_ids is not None:
            conds.append("(s.entity_id IN $touch OR t.entity_id IN $touch)")
            params["touch"] = list(touching_entity_ids)
        if source_entity_ids is not None:
            conds.append("s.entity_id IN $src")
            params["src"] = list(source_entity_ids)
        if predicates is not None:
            conds.append("rel.predicate IN $preds")
            params["preds"] = list(predicates)
        if predicate_or_semantic is not None:
            # semantic_predicate qualifiers are only written on JOINS_WITH edges (schema inducer);
            # CONTAINS is a pre-filter, the exact qualifier match runs in Python below.
            conds.append("(rel.predicate = $pq OR (rel.predicate = 'JOINS_WITH' AND rel.qualifiers_json CONTAINS $pq))")
            params["pq"] = predicate_or_semantic
        edges = await self._fetch_edges(tenant_id, "WHERE " + " AND ".join(conds), params)
        return self._filter_active_edges(
            edges, touching_entity_ids, source_entity_ids, predicates, predicate_or_semantic
        )

    async def _fetch_entities(
        self, tenant_id: str, where_clause: str, params: dict[str, Any]
    ) -> dict[str, KGEntityNode]:

        driver = self._get_driver()
        async with driver.session() as session:
            result = await session.run(
                f"""
                MATCH (n:Entity {{tenant_id: $tenant_id}})
                {where_clause}
                RETURN n.entity_id AS entity_id,
                       n.tenant_id AS tenant_id,
                       n.canonical_name AS canonical_name,
                       n.ontology_class AS ontology_class,
                       n.upper_category AS upper_category,
                       coalesce(n.domain_path, '') AS domain_path,
                       coalesce(n.properties_json, '{{}}') AS properties_json,
                       coalesce(n.aliases, []) AS aliases,
                       coalesce(n.summary, '') AS summary,
                       coalesce(n.source_kb_ids, []) AS source_kb_ids,
                       coalesce(n.source_chunk_ids, []) AS source_chunk_ids,
                       coalesce(n.acl_groups, ['public']) AS acl_groups,
                       coalesce(n.mention_count, 1) AS mention_count,
                       coalesce(n.confidence, 0.9) AS confidence,
                       coalesce(n.governance_bucket, 'APPROVED') AS governance_bucket,
                       n.sources_json AS sources_json
                """,
                tenant_id=tenant_id,
                **params,
            )
            rows = await result.data()
        out: dict[str, KGEntityNode] = {}
        for r in rows:
            out[r["entity_id"]] = _node_from_row(r)
        return out

    async def get_all_edges(self, tenant_id: str, active_only: bool = True) -> list[KGRelationEdge]:
        where_clause = "WHERE rel.t_invalid = 'ACTIVE'" if active_only else ""
        return await self._fetch_edges(tenant_id, where_clause, {})

    async def _fetch_edges(
        self, tenant_id: str, where_clause: str, params: dict[str, Any]
    ) -> list[KGRelationEdge]:
        driver = self._get_driver()
        async with driver.session() as session:
            result = await session.run(
                f"""
                MATCH (s:Entity {{tenant_id: $tenant_id}})-[rel:KG_RELATION]->(t:Entity {{tenant_id: $tenant_id}})
                {where_clause}
                RETURN {self._EDGE_COLUMNS}
                """,
                tenant_id=tenant_id,
                **params,
            )
            return [_edge_from_row(r, tenant_id) for r in await result.data()]

    _EDGE_COLUMNS = """rel.edge_id AS edge_id,
                       s.entity_id AS source_entity_id,
                       t.entity_id AS target_entity_id,
                       rel.predicate AS predicate,
                       coalesce(rel.is_functional, false) AS is_functional,
                       coalesce(rel.confidence, 0.9) AS confidence,
                       rel.t_valid AS t_valid,
                       rel.t_invalid AS t_invalid,
                       rel.source_kb_ids AS source_kb_ids,
                       rel.source_chunk_ids AS source_chunk_ids,
                       rel.evidence_snippets AS evidence_snippets,
                       rel.acl_groups AS acl_groups,
                       rel.qualifiers_json AS qualifiers_json,
                       coalesce(rel.governance_bucket, 'APPROVED') AS governance_bucket,
                       rel.sources_json AS sources_json"""

    async def _touched(
        self, tenant_id: str, chunk_ids: Sequence[str], kb_id: str | None = None
    ) -> tuple[list[KGEntityNode], list[KGRelationEdge]]:
        params = {"pages": list(chunk_ids), "kb": kb_id}
        where = "WHERE any(c IN coalesce({0}.source_chunk_ids, []) WHERE c IN $pages) OR ($kb IS NOT NULL AND $kb IN coalesce({0}.source_kb_ids, []))"
        nodes = await self._fetch_entities(tenant_id, where.format("n"), params)
        return list(nodes.values()), await self._fetch_edges(tenant_id, where.format("rel"), params)

    async def _edges_by_id(self, tenant_id: str, edges: Sequence[KGRelationEdge]) -> dict[str, KGRelationEdge]:
        out: dict[str, KGRelationEdge] = {}
        for part in _batches(list(edges)):
            params = {"starts": sorted({e.source_entity_id for e in part}), "edge_ids": [e.edge_id for e in part]}
            found = await self._fetch_edges(tenant_id, "WHERE s.entity_id IN $starts AND rel.edge_id IN $edge_ids", params)
            out.update({e.edge_id: e for e in found})
        return out

    async def _write(self, tenant_id: str, nodes: Sequence[KGEntityNode], edges: Sequence[KGRelationEdge]) -> None:
        async with self._get_driver().session() as session:
            for part in _batches(list(nodes)):
                rows = [
                    {
                        **n.model_dump(include=set(self._NODE_FIELDS) | {"entity_id"}),
                        "properties_json": json.dumps(n.properties), "sources_json": dump_sources(n),
                    }
                    for n in part
                ]
                await session.run(
                    f"""
                    UNWIND $rows AS u
                    MATCH (n:Entity {{tenant_id: $tenant_id, entity_id: u.entity_id}})
                    SET {", ".join(f"n.{f} = u.{f}" for f in (*self._NODE_FIELDS, "properties_json", "sources_json"))}
                    """,
                    tenant_id=tenant_id,
                    rows=rows,
                )
            for part in _batches(list(edges)):
                rows = [
                    {
                        **e.model_dump(include=set(self._EDGE_FIELDS) | {"edge_id", "source_entity_id"}),
                        "qualifiers_json": json.dumps(e.qualifiers), "sources_json": dump_sources(e),
                    }
                    for e in part
                ]
                await session.run(
                    f"""
                    UNWIND $rows AS u
                    MATCH (:Entity {{tenant_id: $tenant_id, entity_id: u.source_entity_id}})-[rel:KG_RELATION {{edge_id: u.edge_id}}]->(:Entity)
                    SET {", ".join(f"rel.{f} = u.{f}" for f in (*self._EDGE_FIELDS, "qualifiers_json", "sources_json"))}
                    """,
                    tenant_id=tenant_id,
                    rows=rows,
                )

    # what the pages behind a node or an edge decide. The rest (governance, end of validity) stays as it is
    _NODE_FIELDS = (
        "canonical_name", "ontology_class", "domain_path", "aliases", "summary", "source_kb_ids", "source_chunk_ids",
        "acl_groups", "mention_count", "confidence",
    )
    _EDGE_FIELDS = ("source_kb_ids", "source_chunk_ids", "evidence_snippets", "acl_groups", "confidence", "t_valid")

    async def _remove(self, tenant_id: str, node_ids: Sequence[str], edge_ids: Sequence[str]) -> int:
        async with self._get_driver().session() as session:
            for part in _batches(list(edge_ids)):
                await session.run(
                    "MATCH (:Entity {tenant_id: $tenant_id})-[rel:KG_RELATION]->(:Entity) WHERE rel.edge_id IN $ids DELETE rel",
                    tenant_id=tenant_id, ids=part,
                )
            for part in _batches(list(node_ids)):
                await session.run(
                    "MATCH (n:Entity {tenant_id: $tenant_id}) WHERE n.entity_id IN $ids DETACH DELETE n", tenant_id=tenant_id, ids=part,
                )
        return len(edge_ids)

    async def _step(
        self, tenant_ids: list[str], frontier: list[str], include_quarantined: bool, as_of_iso: str | None,
        caller_acl_groups: Sequence[str] | None,
    ) -> list[dict[str, Any]]:
        async with self._get_driver().session() as session:
            result = await session.run(
                f"""
                MATCH (a:Entity)-[rel:KG_RELATION]-(b:Entity)
                WHERE a.tenant_id IN $tenant_ids
                  AND b.tenant_id = a.tenant_id
                  AND a.entity_id IN $frontier
                  AND ($include_q OR coalesce(rel.governance_bucket, 'APPROVED') = 'APPROVED')
                  AND (
                    $caller_acls IS NULL
                    OR 'public' IN coalesce(rel.acl_groups, ['public'])
                    OR ANY(g IN coalesce(rel.acl_groups, ['public']) WHERE toLower(g) IN $caller_acls)
                  )
                  AND (
                    $caller_acls IS NULL
                    OR 'public' IN coalesce(b.acl_groups, ['public'])
                    OR ANY(g IN coalesce(b.acl_groups, ['public']) WHERE toLower(g) IN $caller_acls)
                  )
                  AND (
                    ($as_of IS NULL AND rel.t_invalid = 'ACTIVE')
                    OR ($as_of IS NOT NULL AND rel.t_valid <= $as_of AND (rel.t_invalid = 'ACTIVE' OR rel.t_invalid > $as_of))
                  )
                WITH rel, startNode(rel) AS s, endNode(rel) AS t, b.entity_id AS neighbor_id,
                     COUNT {{ (b)-[:KG_RELATION]-() }} AS nbr_deg
                RETURN DISTINCT {self._EDGE_COLUMNS}, neighbor_id, nbr_deg
                """,
                tenant_ids=tenant_ids,
                frontier=frontier,
                include_q=include_quarantined,
                as_of=as_of_iso,
                caller_acls=None if caller_acl_groups is None else [g.lower() for g in caller_acl_groups],
            )
            return await result.data()

    async def execute_opencypher(
        self,
        tenant_id: str,
        cypher_query: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        driver = self._get_driver()
        try:
            from neo4j import READ_ACCESS

            session_kwargs: dict[str, Any] = {"default_access_mode": READ_ACCESS}
        except ImportError:
            session_kwargs = {}
        async with driver.session(**session_kwargs) as session:
            result = await session.run(cypher_query, **(params or {}))
            records = await result.data()
            return records

    async def get_co_referenced_chunk_ids(
        self,
        tenant_id: str,
        chunk_ids: Sequence[str],
        kb_id: str | None = None,
    ) -> tuple[bool, list[str]]:
        chunk_list = list(chunk_ids)
        if not chunk_list and not kb_id:
            return False, []
        chunk_set = set(chunk_list)
        driver = self._get_driver()
        touched = False
        co_refs: set[str] = set()
        async with driver.session() as session:
            res_n = await session.run(
                """
                MATCH (n:Entity {tenant_id: $tenant_id})
                WHERE ANY(c IN coalesce(n.source_chunk_ids, []) WHERE c IN $chunk_ids)
                   OR ($kb_id IS NOT NULL AND $kb_id IN coalesce(n.source_kb_ids, []))
                RETURN coalesce(n.source_chunk_ids, []) AS cids
                """,
                tenant_id=tenant_id,
                chunk_ids=chunk_list,
                kb_id=kb_id,
            )
            async for r in res_n:
                touched = True
                co_refs.update(str(c) for c in (r["cids"] or []) if str(c) not in chunk_set)
            res_e = await session.run(
                """
                MATCH (:Entity {tenant_id: $tenant_id})-[rel:KG_RELATION]->(:Entity {tenant_id: $tenant_id})
                WHERE ANY(c IN coalesce(rel.source_chunk_ids, []) WHERE c IN $chunk_ids)
                   OR ($kb_id IS NOT NULL AND $kb_id IN coalesce(rel.source_kb_ids, []))
                RETURN coalesce(rel.source_chunk_ids, []) AS cids
                """,
                tenant_id=tenant_id,
                chunk_ids=chunk_list,
                kb_id=kb_id,
            )
            async for r in res_e:
                touched = True
                co_refs.update(str(c) for c in (r["cids"] or []) if str(c) not in chunk_set)
        return touched, sorted(co_refs)

    async def get_entity_by_id(
        self, tenant_id: str, entity_id: str, include_shared: bool = True
    ) -> KGEntityNode | None:
        driver = self._get_driver()
        tenant_ids = _graph_read_tenants(tenant_id, include_shared)
        async with driver.session() as session:
            res = await session.run(
                """
                MATCH (n:Entity)
                WHERE n.tenant_id IN $tenant_ids AND n.entity_id = $entity_id
                RETURN n.entity_id AS entity_id,
                       n.tenant_id AS tenant_id,
                       n.canonical_name AS canonical_name,
                       n.ontology_class AS ontology_class,
                       n.upper_category AS upper_category,
                       coalesce(n.domain_path, '') AS domain_path,
                       coalesce(n.properties_json, '{}') AS properties_json,
                       coalesce(n.aliases, []) AS aliases,
                       coalesce(n.summary, '') AS summary,
                       coalesce(n.source_kb_ids, []) AS source_kb_ids,
                       coalesce(n.source_chunk_ids, []) AS source_chunk_ids,
                       coalesce(n.acl_groups, ['public']) AS acl_groups,
                       coalesce(n.mention_count, 1) AS mention_count,
                       coalesce(n.confidence, 0.9) AS confidence,
                       coalesce(n.governance_bucket, 'APPROVED') AS governance_bucket,
                       n.sources_json AS sources_json
                LIMIT 1
                """,
                tenant_ids=tenant_ids,
                entity_id=entity_id,
            )
            r = await res.single()
            if not r:
                return None
            return _node_from_row(r)

    async def get_entities_by_ids(
        self, tenant_id: str, entity_ids: Sequence[str], include_shared: bool = False
    ) -> dict[str, KGEntityNode]:
        ids = list(dict.fromkeys(entity_ids))
        if not ids:
            return {}
        driver = self._get_driver()
        tenant_ids = _graph_read_tenants(tenant_id, include_shared)
        out: dict[str, KGEntityNode] = {}
        async with driver.session() as session:
            res = await session.run(
                """
                MATCH (n:Entity)
                WHERE n.tenant_id IN $tenant_ids AND n.entity_id IN $entity_ids
                RETURN n.entity_id AS entity_id,
                       n.tenant_id AS tenant_id,
                       n.canonical_name AS canonical_name,
                       n.ontology_class AS ontology_class,
                       n.upper_category AS upper_category,
                       coalesce(n.domain_path, '') AS domain_path,
                       coalesce(n.properties_json, '{}') AS properties_json,
                       coalesce(n.aliases, []) AS aliases,
                       coalesce(n.summary, '') AS summary,
                       coalesce(n.source_kb_ids, []) AS source_kb_ids,
                       coalesce(n.source_chunk_ids, []) AS source_chunk_ids,
                       coalesce(n.acl_groups, ['public']) AS acl_groups,
                       coalesce(n.mention_count, 1) AS mention_count,
                       coalesce(n.confidence, 0.9) AS confidence,
                       coalesce(n.governance_bucket, 'APPROVED') AS governance_bucket,
                       n.sources_json AS sources_json
                """,
                tenant_ids=tenant_ids,
                entity_ids=ids,
            )
            async for r in res:
                out[r["entity_id"]] = _node_from_row(r)
        return out

    async def count_entities(self, tenant_id: str) -> int:
        driver = self._get_driver()
        async with driver.session() as session:
            res = await session.run(
                "MATCH (n:Entity {tenant_id: $tenant_id}) RETURN count(n) AS cnt",
                tenant_id=tenant_id,
            )
            r = await res.single()
            return int(r["cnt"]) if r else 0

    async def replace_chunk_clusters(
        self, tenant_id: str, kb_id: str, clusters: Sequence[Any]
    ) -> int:
        """
        (:ChunkCluster) nodes hold a centroid, the id of the most central chunk and the ids of the
        member chunks: references only. [:NEAR] links similar clusters, [:MENTIONS] links a cluster
        to entities extracted from its chunks.
        """
        driver = self._get_driver()
        rows = [c.model_dump() for c in clusters]
        async with driver.session() as session:
            await session.run(
                "CREATE INDEX idx_chunk_cluster IF NOT EXISTS FOR (c:ChunkCluster) ON (c.tenant_id, c.cluster_id)"
            )
            await session.run(
                "CREATE INDEX idx_chunk_cluster_kb IF NOT EXISTS FOR (c:ChunkCluster) ON (c.tenant_id, c.kb_id)"
            )
            await session.run(
                "MATCH (c:ChunkCluster {tenant_id: $tenant_id, kb_id: $kb_id}) DETACH DELETE c",
                tenant_id=tenant_id,
                kb_id=kb_id,
            )
            for i in range(0, len(rows), 200):
                await session.run(
                    """
                    UNWIND $rows AS r
                    CREATE (c:ChunkCluster)
                    SET c = r
                    """,
                    rows=rows[i : i + 200],
                )
            for i in range(0, len(rows), 200):
                batch = [
                    {"id": r["cluster_id"], "near": r["neighbor_cluster_ids"], "ents": r["top_entity_ids"]}
                    for r in rows[i : i + 200]
                ]
                await session.run(
                    """
                    UNWIND $rows AS r
                    MATCH (a:ChunkCluster {tenant_id: $tenant_id, cluster_id: r.id})
                    UNWIND r.near AS nid
                    MATCH (b:ChunkCluster {tenant_id: $tenant_id, cluster_id: nid})
                    MERGE (a)-[:NEAR]->(b)
                    """,
                    rows=batch,
                    tenant_id=tenant_id,
                )
                await session.run(
                    """
                    UNWIND $rows AS r
                    MATCH (a:ChunkCluster {tenant_id: $tenant_id, cluster_id: r.id})
                    UNWIND r.ents AS eid
                    MATCH (e:Entity {tenant_id: $tenant_id, entity_id: eid})
                    MERGE (a)-[:MENTIONS]->(e)
                    """,
                    rows=batch,
                    tenant_id=tenant_id,
                )
        return len(rows)

    async def list_chunk_clusters(
        self,
        tenant_id: str,
        include_shared: bool = False,
        kb_ids: Sequence[str] | None = None,
    ) -> list[Any]:
        from ..chunk_clusters import ChunkClusterRecord

        if kb_ids is not None and len(kb_ids) == 0:
            return []
        driver = self._get_driver()
        tenant_ids = _graph_read_tenants(tenant_id, include_shared)
        kb_list = list(kb_ids) if kb_ids is not None else None
        async with driver.session() as session:
            res = await session.run(
                """
                MATCH (c:ChunkCluster)
                WHERE c.tenant_id IN $tenant_ids
                  AND ($kb_ids IS NULL OR c.kb_id IN $kb_ids)
                RETURN properties(c) AS p
                """,
                tenant_ids=tenant_ids,
                kb_ids=kb_list,
            )
            return [ChunkClusterRecord.model_validate(dict(r["p"])) async for r in res]

    async def search_entities_indexed(
        self,
        tenant_id: str,
        query: str,
        ontology_class: str | None = None,
        limit: int = 10,
        include_quarantined: bool = False,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[KGEntityNode]:
        from ..models import normalize_domain_path

        raw_q = query.strip()
        q_low = raw_q.lower()
        q_tokens = self._extract_entity_query_tokens(q_low)
        acl_low = [g.lower() for g in caller_acl_groups] if caller_acl_groups is not None else None
        dom_norm = [normalize_domain_path(d) for d in domain_filter if d and normalize_domain_path(d)] if domain_filter else None
        tenant_ids = _graph_read_tenants(tenant_id, include_shared)
        driver = self._get_driver()
        async with driver.session() as session:
            # ABAC filter + match_tier ranking pushed directly into Cypher BEFORE `LIMIT` so
            # neither restricted nodes nor noisy partial token hits can crowd out exact mentions!
            res = await session.run(
                """
                MATCH (n:Entity)
                WHERE n.tenant_id IN $tenant_ids
                  AND ($include_q OR coalesce(n.governance_bucket, 'APPROVED') = 'APPROVED')
                  AND ($cls IS NULL OR toLower(n.ontology_class) = toLower($cls))
                  AND (
                        $doms IS NULL
                        OR ANY(d IN $doms WHERE toLower(coalesce(n.domain_path, '')) = d OR toLower(coalesce(n.domain_path, '')) STARTS WITH (d + '/'))
                  )
                  AND (
                        $acls IS NULL
                        OR ANY(g IN coalesce(n.acl_groups, ['public']) WHERE toLower(g) = 'public' OR toLower(g) IN $acls)
                  )
                  AND (
                        $q = ''
                        OR n.canonical_name = $raw_q
                        OR n.canonical_name STARTS WITH $raw_q
                        OR n.canonical_name CONTAINS $raw_q
                        OR toLower(n.canonical_name) CONTAINS $q
                        OR (size(n.canonical_name) >= 3 AND $q CONTAINS toLower(n.canonical_name))
                        OR ANY(tok IN $tokens WHERE toLower(n.canonical_name) CONTAINS tok)
                        OR ANY(a IN coalesce(n.aliases, []) WHERE size(a) >= 3 AND (toLower(a) CONTAINS $q OR $q CONTAINS toLower(a)))
                  )
                WITH n,
                     CASE
                       WHEN toLower(n.canonical_name) = $q THEN 5
                       WHEN size(n.canonical_name) >= 3 AND $q CONTAINS toLower(n.canonical_name) THEN 4
                       WHEN ANY(a IN coalesce(n.aliases, []) WHERE size(a) >= 3 AND $q CONTAINS toLower(a))
                            OR toLower(n.canonical_name) CONTAINS $q THEN 3
                       ELSE size([tok IN $tokens WHERE toLower(n.canonical_name) CONTAINS tok])
                     END AS match_tier
                ORDER BY match_tier DESC, size(n.canonical_name) DESC, coalesce(n.mention_count, 1) DESC
                LIMIT $lim
                RETURN n.entity_id AS entity_id,
                       n.tenant_id AS tenant_id,
                       n.canonical_name AS canonical_name,
                       n.ontology_class AS ontology_class,
                       n.upper_category AS upper_category,
                       coalesce(n.domain_path, '') AS domain_path,
                       coalesce(n.properties_json, '{}') AS properties_json,
                       coalesce(n.aliases, []) AS aliases,
                       coalesce(n.summary, '') AS summary,
                       coalesce(n.source_kb_ids, []) AS source_kb_ids,
                       coalesce(n.source_chunk_ids, []) AS source_chunk_ids,
                       coalesce(n.acl_groups, ['public']) AS acl_groups,
                       coalesce(n.mention_count, 1) AS mention_count,
                       coalesce(n.confidence, 0.9) AS confidence,
                       coalesce(n.governance_bucket, 'APPROVED') AS governance_bucket,
                       n.sources_json AS sources_json
                """,
                tenant_ids=tenant_ids,
                include_q=include_quarantined,
                cls=ontology_class,
                doms=dom_norm,
                acls=acl_low,
                raw_q=raw_q,
                q=q_low,
                tokens=q_tokens,
                lim=limit if caller_acl_groups is None else limit * 4,  # some are only found by a hidden name
            )
            rows = await res.data()
        out: list[KGEntityNode] = []
        for r in rows:
            node = _node_from_row(r)
            shown = entity_for(node, caller_acl_groups)
            if shown is None or (shown is not node and not _still_named(shown, q_low, q_tokens)):
                continue
            out.append(shown)
            if len(out) >= limit:
                break
        return out

    async def rename_concept_in_graph(
        self, tenant_id: str, concept_kind: str, old_name: str, new_name: str
    ) -> int:
        driver = self._get_driver()
        async with driver.session() as session:
            if concept_kind.upper() == "CLASS":
                res = await session.run(
                    """
                    MATCH (n:Entity {tenant_id: $tenant_id, ontology_class: $old_name})
                    SET n.ontology_class = $new_name,
                        n.sources_json = replace(n.sources_json, $old_json, $new_json)
                    RETURN count(n) AS cnt
                    """,
                    tenant_id=tenant_id,
                    old_name=old_name,
                    new_name=new_name,
                    old_json=f'"ontology_class": {json.dumps(old_name)}',
                    new_json=f'"ontology_class": {json.dumps(new_name)}',
                )
            else:
                res = await session.run(
                    """
                    MATCH (:Entity {tenant_id: $tenant_id})-[r:KG_RELATION {predicate: $old_name}]->(:Entity {tenant_id: $tenant_id})
                    SET r.predicate = $new_name
                    RETURN count(r) AS cnt
                    """,
                    tenant_id=tenant_id,
                    old_name=old_name,
                    new_name=new_name,
                )
            rec = await res.single()
            return int(rec["cnt"]) if rec and rec["cnt"] is not None else 0

    async def update_concept_governance_bucket(
        self, tenant_id: str, concept_kind: str, concept_name: str, new_status: OntologyStatus
    ) -> int:
        driver = self._get_driver()
        async with driver.session() as session:
            if concept_kind.upper() == "CLASS":
                res = await session.run(
                    """
                    MATCH (n:Entity {tenant_id: $tenant_id, ontology_class: $cname})
                    SET n.governance_bucket = $status
                    RETURN count(n) AS cnt
                    """,
                    tenant_id=tenant_id,
                    cname=concept_name,
                    status=new_status.value,
                )
            else:
                res = await session.run(
                    """
                    MATCH (:Entity {tenant_id: $tenant_id})-[r:KG_RELATION {predicate: $cname}]->(:Entity {tenant_id: $tenant_id})
                    SET r.governance_bucket = $status
                    RETURN count(r) AS cnt
                    """,
                    tenant_id=tenant_id,
                    cname=concept_name,
                    status=new_status.value,
                )
            rec = await res.single()
            return int(rec["cnt"]) if rec and rec["cnt"] is not None else 0

    async def purge_tenant(self, tenant_id: str) -> int:
        driver = self._get_driver()
        async with driver.session() as session:
            res = await session.run(
                """
                MATCH (m {tenant_id: $tenant_id})
                DETACH DELETE m
                RETURN count(m) AS cnt
                """,
                tenant_id=tenant_id,
            )
            rec = await res.single()
            return int(rec["cnt"]) if rec and rec["cnt"] is not None else 0


class NeptuneOpenCypherGraphAdapter(_DatabaseGraph):
    """
    Production Amazon Neptune Database / Neptune Analytics OpenCypher Adapter.
    Uses `boto3` `neptunedata` client (`execute_open_cypher_query`) with AWS SigV4
    authentication and 100% live Neptune-compatible OpenCypher (zero Neo4j APOC or
    in-memory mirror dependency).
    """

    def __init__(self, endpoint_url: str, region_name: str = "us-east-1"):
        self.endpoint_url = (
            endpoint_url
            if endpoint_url.startswith("http")
            else f"https://{endpoint_url}:8182"
        )
        self.region_name = region_name
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            import boto3

            session = boto3.Session(region_name=self.region_name)
            self._client = session.client(
                "neptunedata",
                region_name=self.region_name,
                endpoint_url=self.endpoint_url,
            )
        return self._client

    async def _run_neptune_cypher(
        self, query: str, params: dict[str, Any]
    ) -> list[dict[str, Any]]:
        client = self._get_client()
        resp = await asyncio.to_thread(
            client.execute_open_cypher_query,
            openCypherQuery=query,
            parameters=json.dumps(params),
        )
        return resp.get("results", [])

    async def persist_ontology_tbox(self, tbox: EnterpriseCompiledTBox) -> None:
        class_rows = [c.model_dump() for c in tbox.classes.values()]
        rel_rows = [r.model_dump() for r in tbox.relations.values()]
        if class_rows:
            await self._run_neptune_cypher(
                """
                UNWIND $classes AS c
                MERGE (cls:OntologyClass {class_name: c.class_name, tenant_id: $tenant_id})
                SET cls.upper_category = c.upper_category,
                    cls.domain_path = c.domain_path,
                    cls.parent_class = c.parent_class,
                    cls.description = c.description,
                    cls.status = c.status,
                    cls.tbox_version = $version
                """,
                {"classes": class_rows, "tenant_id": tbox.tenant_id, "version": tbox.version},
            )
        if rel_rows:
            await self._run_neptune_cypher(
                """
                UNWIND $rels AS r
                MERGE (rel:OntologyRelation {predicate: r.predicate, tenant_id: $tenant_id})
                SET rel.domain_path = r.domain_path,
                    rel.is_functional = r.is_functional,
                    rel.is_transitive = r.is_transitive,
                    rel.status = r.status,
                    rel.tbox_version = $version
                """,
                {"rels": rel_rows, "tenant_id": tbox.tenant_id, "version": tbox.version},
            )

    async def upsert_entities_and_bitemporal_edges(
        self,
        tenant_id: str,
        entities: Sequence[KGEntityNode],
        edges: Sequence[KGRelationEdge],
    ) -> int:
        entities, edges = await self._with_stored(tenant_id, entities, edges)
        ent_rows = []
        for e in entities:
            d = e.model_dump(exclude={"embedding"})
            d["aliases_json"] = json.dumps(e.aliases)
            d["properties_json"] = json.dumps(e.properties)
            d["sources_json"] = dump_sources(e)
            d["source_kb_ids_json"] = json.dumps(e.source_kb_ids)
            d["source_chunk_ids_json"] = json.dumps(e.source_chunk_ids)
            d["acl_groups_json"] = json.dumps(e.acl_groups)
            ent_rows.append(d)
        if ent_rows:
            await self._run_neptune_cypher(
                """
                UNWIND $entities AS e
                MERGE (n:Entity {entity_id: e.entity_id, tenant_id: e.tenant_id})
                SET n.canonical_name = e.canonical_name,
                    n.ontology_class = e.ontology_class,
                    n.upper_category = e.upper_category,
                    n.domain_path = e.domain_path,
                    n.properties_json = e.properties_json,
                    n.aliases_json = e.aliases_json,
                    n.summary = e.summary,
                    n.source_kb_ids_json = e.source_kb_ids_json,
                    n.source_chunk_ids_json = e.source_chunk_ids_json,
                    n.acl_groups_json = e.acl_groups_json,
                    n.mention_count = e.mention_count,
                    n.confidence = e.confidence,
                    n.governance_bucket = e.governance_bucket,
                        n.sources_json = e.sources_json,
                    n.updated_at = e.updated_at
                """,
                {"entities": ent_rows},
            )

        sorted_edges = sorted(edges, key=lambda e: e.t_valid)
        superseded_closed = 0
        non_func_rows: list[dict[str, Any]] = []
        for edge in sorted_edges:
            ed = edge.model_dump(exclude={"qualifiers"})
            ed["source_kb_ids_json"] = json.dumps(edge.source_kb_ids)
            ed["source_chunk_ids_json"] = json.dumps(edge.source_chunk_ids)
            ed["evidence_snippets_json"] = json.dumps(edge.evidence_snippets)
            ed["acl_groups_json"] = json.dumps(edge.acl_groups)
            ed["qualifiers_json"] = json.dumps(edge.qualifiers)
            ed["sources_json"] = dump_sources(edge)

            if not edge.is_functional:
                non_func_rows.append(ed)
                continue

            closed = await self._run_neptune_cypher(
                """
                MATCH (s:Entity {entity_id: $src_id, tenant_id: $tenant_id})
                      -[old:KG_RELATION]->(other:Entity {tenant_id: $tenant_id})
                WHERE old.predicate = $predicate
                  AND old.t_invalid = 'ACTIVE'
                  AND other.entity_id <> $tgt_id
                  AND old.t_valid <= $t_valid
                SET old.t_invalid = $t_valid
                RETURN count(old) AS closed_cnt
                """,
                {
                    "src_id": edge.source_entity_id,
                    "tgt_id": edge.target_entity_id,
                    "tenant_id": tenant_id,
                    "predicate": edge.predicate,
                    "t_valid": edge.t_valid,
                },
            )
            if closed:
                superseded_closed += int(closed[0].get("closed_cnt", 0))

            newer = await self._run_neptune_cypher(
                """
                MATCH (s:Entity {entity_id: $src_id, tenant_id: $tenant_id})
                      -[newer:KG_RELATION]->(other:Entity {tenant_id: $tenant_id})
                WHERE newer.predicate = $predicate
                  AND newer.t_invalid = 'ACTIVE'
                  AND other.entity_id <> $tgt_id
                  AND newer.t_valid > $t_valid
                RETURN newer.t_valid AS newer_t_valid
                ORDER BY newer.t_valid ASC
                LIMIT 1
                """,
                {
                    "src_id": edge.source_entity_id,
                    "tgt_id": edge.target_entity_id,
                    "tenant_id": tenant_id,
                    "predicate": edge.predicate,
                    "t_valid": edge.t_valid,
                },
            )
            if newer and newer[0].get("newer_t_valid"):
                ed["t_invalid"] = newer[0]["newer_t_valid"]
                superseded_closed += 1

            await self._run_neptune_cypher(
                """
                MATCH (s:Entity {entity_id: $r.source_entity_id, tenant_id: $r.tenant_id})
                MATCH (t:Entity {entity_id: $r.target_entity_id, tenant_id: $r.tenant_id})
                MERGE (s)-[rel:KG_RELATION {edge_id: $r.edge_id}]->(t)
                SET rel.predicate = $r.predicate,
                    rel.is_functional = $r.is_functional,
                    rel.t_valid = $r.t_valid,
                    rel.t_invalid = $r.t_invalid,
                    rel.source_kb_ids_json = $r.source_kb_ids_json,
                    rel.source_chunk_ids_json = $r.source_chunk_ids_json,
                    rel.evidence_snippets_json = $r.evidence_snippets_json,
                    rel.acl_groups_json = $r.acl_groups_json,
                    rel.qualifiers_json = $r.qualifiers_json,
                    rel.confidence = $r.confidence,
                    rel.governance_bucket = $r.governance_bucket,
                        rel.sources_json = $r.sources_json
                """,
                {"r": ed},
            )

        if non_func_rows:
            await self._run_neptune_cypher(
                """
                UNWIND $edges AS r
                MATCH (s:Entity {entity_id: r.source_entity_id, tenant_id: r.tenant_id})
                MATCH (t:Entity {entity_id: r.target_entity_id, tenant_id: r.tenant_id})
                MERGE (s)-[rel:KG_RELATION {edge_id: r.edge_id}]->(t)
                SET rel.predicate = r.predicate,
                    rel.is_functional = r.is_functional,
                    rel.t_valid = r.t_valid,
                    rel.t_invalid = r.t_invalid,
                    rel.source_kb_ids_json = r.source_kb_ids_json,
                    rel.source_chunk_ids_json = r.source_chunk_ids_json,
                    rel.evidence_snippets_json = r.evidence_snippets_json,
                    rel.acl_groups_json = r.acl_groups_json,
                    rel.qualifiers_json = r.qualifiers_json,
                    rel.confidence = r.confidence,
                    rel.governance_bucket = r.governance_bucket,
                        rel.sources_json = r.sources_json
                """,
                {"edges": non_func_rows},
            )
        return superseded_closed

    @staticmethod
    def _loads_list(raw: Any, default: list[str] | None = None) -> list[str]:
        if isinstance(raw, list):
            return [str(x) for x in raw]
        if isinstance(raw, str) and raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed]
            except Exception:
                pass
        return list(default or [])

    @staticmethod
    def _loads_dict(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return dict(raw)
        if isinstance(raw, str) and raw:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
        return {}

    async def get_all_entities(self, tenant_id: str) -> dict[str, KGEntityNode]:
        return await self._fetch_entities(tenant_id, "", {})

    async def query_entities_by_class_or_name(
        self, tenant_id: str, ontology_class: str, names_lower: Sequence[str]
    ) -> dict[str, KGEntityNode]:
        return await self._fetch_entities(
            tenant_id,
            "WHERE n.ontology_class = $cls OR toLower(n.canonical_name) IN $names",
            {"cls": ontology_class, "names": list(names_lower)},
        )

    async def query_active_edges(
        self,
        tenant_id: str,
        *,
        touching_entity_ids: Sequence[str] | None = None,
        source_entity_ids: Sequence[str] | None = None,
        predicates: Sequence[str] | None = None,
        predicate_or_semantic: str | None = None,
    ) -> list[KGRelationEdge]:
        conds = ["rel.t_invalid = 'ACTIVE'"]
        params: dict[str, Any] = {}
        if touching_entity_ids is not None:
            conds.append("(s.entity_id IN $touch OR t.entity_id IN $touch)")
            params["touch"] = list(touching_entity_ids)
        if source_entity_ids is not None:
            conds.append("s.entity_id IN $src")
            params["src"] = list(source_entity_ids)
        if predicates is not None:
            conds.append("rel.predicate IN $preds")
            params["preds"] = list(predicates)
        if predicate_or_semantic is not None:
            conds.append("(rel.predicate = $pq OR (rel.predicate = 'JOINS_WITH' AND rel.qualifiers_json CONTAINS $pq))")
            params["pq"] = predicate_or_semantic
        edges = await self._fetch_edges(tenant_id, "WHERE " + " AND ".join(conds), params)
        return self._filter_active_edges(
            edges, touching_entity_ids, source_entity_ids, predicates, predicate_or_semantic
        )

    async def _fetch_entities(
        self, tenant_id: str, where_clause: str, params: dict[str, Any]
    ) -> dict[str, KGEntityNode]:

        rows = await self._run_neptune_cypher(
            f"""
            MATCH (n:Entity {{tenant_id: $tenant_id}})
            {where_clause}
            RETURN n.entity_id AS entity_id,
                   n.tenant_id AS tenant_id,
                   n.canonical_name AS canonical_name,
                   n.ontology_class AS ontology_class,
                   n.upper_category AS upper_category,
                   coalesce(n.domain_path, '') AS domain_path,
                   coalesce(n.properties_json, '{{}}') AS properties_json,
                   n.aliases_json AS aliases_json,
                   coalesce(n.summary, '') AS summary,
                   n.source_kb_ids_json AS source_kb_ids_json,
                   n.source_chunk_ids_json AS source_chunk_ids_json,
                   n.acl_groups_json AS acl_groups_json,
                   coalesce(n.mention_count, 1) AS mention_count,
                   coalesce(n.confidence, 0.9) AS confidence,
                   coalesce(n.governance_bucket, 'APPROVED') AS governance_bucket,
                       n.sources_json AS sources_json
            """,
            {"tenant_id": tenant_id, **params},
        )
        out: dict[str, KGEntityNode] = {}
        for r in rows:
            out[r["entity_id"]] = _node_from_row(r)
        return out

    async def get_all_edges(self, tenant_id: str, active_only: bool = True) -> list[KGRelationEdge]:
        where_clause = "WHERE rel.t_invalid = 'ACTIVE'" if active_only else ""
        return await self._fetch_edges(tenant_id, where_clause, {})

    async def _fetch_edges(
        self, tenant_id: str, where_clause: str, params: dict[str, Any]
    ) -> list[KGRelationEdge]:
        rows = await self._run_neptune_cypher(
            f"""
            MATCH (s:Entity {{tenant_id: $tenant_id}})-[rel:KG_RELATION]->(t:Entity {{tenant_id: $tenant_id}})
            {where_clause}
            RETURN {self._EDGE_COLUMNS}
            """,
            {"tenant_id": tenant_id, **params},
        )
        return [_edge_from_row(r, tenant_id) for r in rows]

    _EDGE_COLUMNS = """rel.edge_id AS edge_id,
                   s.entity_id AS source_entity_id,
                   t.entity_id AS target_entity_id,
                   rel.predicate AS predicate,
                   coalesce(rel.is_functional, false) AS is_functional,
                   coalesce(rel.confidence, 0.9) AS confidence,
                   rel.t_valid AS t_valid,
                   rel.t_invalid AS t_invalid,
                   rel.source_kb_ids_json AS source_kb_ids_json,
                   rel.source_chunk_ids_json AS source_chunk_ids_json,
                   rel.evidence_snippets_json AS evidence_snippets_json,
                   rel.acl_groups_json AS acl_groups_json,
                   rel.qualifiers_json AS qualifiers_json,
                   coalesce(rel.governance_bucket, 'APPROVED') AS governance_bucket,
                   rel.sources_json AS sources_json"""

    async def _edges_by_id(self, tenant_id: str, edges: Sequence[KGRelationEdge]) -> dict[str, KGRelationEdge]:
        out: dict[str, KGRelationEdge] = {}
        for part in _batches(list(edges)):
            params = {"starts": sorted({e.source_entity_id for e in part}), "edge_ids": [e.edge_id for e in part]}
            found = await self._fetch_edges(tenant_id, "WHERE s.entity_id IN $starts AND rel.edge_id IN $edge_ids", params)
            out.update({e.edge_id: e for e in found})
        return out

    async def _write(self, tenant_id: str, nodes: Sequence[KGEntityNode], edges: Sequence[KGRelationEdge]) -> None:
        lists = ("aliases", "source_kb_ids", "source_chunk_ids", "acl_groups")
        for part in _batches(list(nodes)):
            rows = [
                {
                    "entity_id": n.entity_id, "canonical_name": n.canonical_name, "ontology_class": n.ontology_class,
                    "domain_path": n.domain_path, "summary": n.summary, "mention_count": n.mention_count, "confidence": n.confidence,
                    "properties_json": json.dumps(n.properties), "sources_json": dump_sources(n),
                    **{f"{f}_json": json.dumps(getattr(n, f)) for f in lists},
                }
                for n in part
            ]
            await self._run_neptune_cypher(
                f"""
                UNWIND $rows AS u
                MATCH (n:Entity {{tenant_id: $tenant_id, entity_id: u.entity_id}})
                SET {", ".join(f"n.{f} = u.{f}" for f in rows[0] if f != "entity_id")}
                """,
                {"tenant_id": tenant_id, "rows": rows},
            )
        for part in _batches(list(edges)):
            rows = [
                {
                    "edge_id": e.edge_id, "source_entity_id": e.source_entity_id, "confidence": e.confidence, "t_valid": e.t_valid,
                    "qualifiers_json": json.dumps(e.qualifiers), "sources_json": dump_sources(e),
                    **{f"{f}_json": json.dumps(getattr(e, f)) for f in (*lists[1:], "evidence_snippets")},
                }
                for e in part
            ]
            await self._run_neptune_cypher(
                f"""
                UNWIND $rows AS u
                MATCH (:Entity {{tenant_id: $tenant_id, entity_id: u.source_entity_id}})-[rel:KG_RELATION {{edge_id: u.edge_id}}]->(:Entity)
                SET {", ".join(f"rel.{f} = u.{f}" for f in rows[0] if f not in ("edge_id", "source_entity_id"))}
                """,
                {"tenant_id": tenant_id, "rows": rows},
            )

    async def _remove(self, tenant_id: str, node_ids: Sequence[str], edge_ids: Sequence[str]) -> int:
        for part in _batches(list(edge_ids)):
            await self._run_neptune_cypher(
                "MATCH (:Entity {tenant_id: $tenant_id})-[rel:KG_RELATION]->(:Entity) WHERE rel.edge_id IN $ids DELETE rel",
                {"tenant_id": tenant_id, "ids": part},
            )
        for part in _batches(list(node_ids)):
            await self._run_neptune_cypher(
                "MATCH (n:Entity {tenant_id: $tenant_id}) WHERE n.entity_id IN $ids DETACH DELETE n", {"tenant_id": tenant_id, "ids": part}
            )
        return len(edge_ids)

    async def get_entity_by_id(
        self, tenant_id: str, entity_id: str, include_shared: bool = True
    ) -> KGEntityNode | None:
        ents = await self.get_entities_by_ids(tenant_id, [entity_id], include_shared=include_shared)
        return ents.get(entity_id)

    async def get_entities_by_ids(
        self, tenant_id: str, entity_ids: Sequence[str], include_shared: bool = False
    ) -> dict[str, KGEntityNode]:
        ids = list(dict.fromkeys(entity_ids))
        if not ids:
            return {}
        tenant_ids = _graph_read_tenants(tenant_id, include_shared)
        rows = await self._run_neptune_cypher(
            """
            MATCH (n:Entity)
            WHERE n.tenant_id IN $tenant_ids AND n.entity_id IN $entity_ids
            RETURN n.entity_id AS entity_id,
                   n.tenant_id AS tenant_id,
                   n.canonical_name AS canonical_name,
                   n.ontology_class AS ontology_class,
                   n.upper_category AS upper_category,
                   coalesce(n.domain_path, '') AS domain_path,
                   coalesce(n.properties_json, '{}') AS properties_json,
                   n.aliases_json AS aliases_json,
                   coalesce(n.summary, '') AS summary,
                   n.source_kb_ids_json AS source_kb_ids_json,
                   n.source_chunk_ids_json AS source_chunk_ids_json,
                   n.acl_groups_json AS acl_groups_json,
                   coalesce(n.mention_count, 1) AS mention_count,
                   coalesce(n.confidence, 0.9) AS confidence,
                   coalesce(n.governance_bucket, 'APPROVED') AS governance_bucket,
                       n.sources_json AS sources_json
            """,
            {"tenant_ids": tenant_ids, "entity_ids": ids},
        )
        out: dict[str, KGEntityNode] = {}
        for r in rows:
            out[r["entity_id"]] = _node_from_row(r)
        return out

    async def count_entities(self, tenant_id: str) -> int:
        rows = await self._run_neptune_cypher(
            "MATCH (n:Entity {tenant_id: $tenant_id}) RETURN count(n) AS cnt",
            {"tenant_id": tenant_id},
        )
        return int(rows[0].get("cnt", 0)) if rows else 0

    async def search_entities_indexed(
        self,
        tenant_id: str,
        query: str,
        ontology_class: str | None = None,
        limit: int = 10,
        include_quarantined: bool = False,
        caller_acl_groups: Sequence[str] | None = None,
        domain_filter: Sequence[str] | None = None,
        include_shared: bool = True,
    ) -> list[KGEntityNode]:
        """
        Strict OpenCypher 9 entity lookup for Amazon Neptune (zero Neo4j-5-only syntax,
        zero full-tenant scan): matches canonical_name / aliases_json via `toLower` + `CONTAINS`
        with stopword filtering and ABAC post-filtering.
        """
        raw_tokens = [
            t.lower()
            for t in re.findall(r"[A-Za-z0-9_\-\.]+", query)
            if len(t) >= 3 and t.lower() not in self._QUERY_STOPWORDS
        ]
        q_lower = query.strip().lower()
        tokens = raw_tokens[:10] if raw_tokens else ([q_lower] if q_lower else [])
        cls_clause = "AND n.ontology_class = $ontology_class" if ontology_class else ""
        gov_clause = "" if include_quarantined else "AND n.governance_bucket = 'APPROVED'"
        tenant_ids = _graph_read_tenants(tenant_id, include_shared)
        rows = await self._run_neptune_cypher(
            f"""
            MATCH (n:Entity)
            WHERE n.tenant_id IN $tenant_ids
              AND (
                $q_lower = ''
                OR toLower(n.canonical_name) CONTAINS $q_lower
                OR any(tok IN $tokens WHERE toLower(n.canonical_name) CONTAINS tok)
                OR any(tok IN $tokens WHERE toLower(coalesce(n.aliases_json, '')) CONTAINS tok)
              )
            {cls_clause}
            {gov_clause}
            WITH n,
                 CASE
                     WHEN toLower(n.canonical_name) = $q_lower THEN 0
                     WHEN any(tok IN $tokens WHERE toLower(n.canonical_name) = tok) THEN 1
                     WHEN toLower(n.canonical_name) CONTAINS $q_lower THEN 2
                     ELSE 3
                 END AS match_tier
            RETURN n.entity_id AS entity_id,
                   n.tenant_id AS tenant_id,
                   n.canonical_name AS canonical_name,
                   n.ontology_class AS ontology_class,
                   n.upper_category AS upper_category,
                   coalesce(n.domain_path, '') AS domain_path,
                   coalesce(n.properties_json, '{{}}') AS properties_json,
                   n.aliases_json AS aliases_json,
                   coalesce(n.summary, '') AS summary,
                   n.source_kb_ids_json AS source_kb_ids_json,
                   n.source_chunk_ids_json AS source_chunk_ids_json,
                   n.acl_groups_json AS acl_groups_json,
                   coalesce(n.mention_count, 1) AS mention_count,
                   coalesce(n.confidence, 0.9) AS confidence,
                   coalesce(n.governance_bucket, 'APPROVED') AS governance_bucket,
                       n.sources_json AS sources_json
            ORDER BY match_tier ASC, coalesce(n.mention_count, 1) DESC
            LIMIT $scan_limit
            """,
            {
                "tenant_ids": tenant_ids,
                "q_lower": q_lower,
                "tokens": tokens,
                "ontology_class": ontology_class,
                "scan_limit": max(limit * 4, 24),
            },
        )
        matched: list[KGEntityNode] = []
        for r in rows:
            node = _node_from_row(r)
            shown = entity_for(node, caller_acl_groups)
            if shown is None or (shown is not node and not _still_named(shown, q_lower, tokens)):
                continue
            if domain_filter and not domain_matches_filter(shown.domain_path, domain_filter):
                continue
            matched.append(shown)
            if len(matched) >= limit:
                break
        return matched

    async def _step(
        self, tenant_ids: list[str], frontier: list[str], include_quarantined: bool, as_of_iso: str | None,
        caller_acl_groups: Sequence[str] | None,
    ) -> list[dict[str, Any]]:
        """openCypher 9 only: no `COUNT { ... }`, no list properties. Readers are checked by the caller."""
        gov_clause = "" if include_quarantined else "AND rel.governance_bucket = 'APPROVED' AND b.governance_bucket = 'APPROVED'"
        temporal_clause = (
            "AND rel.t_invalid = 'ACTIVE'"
            if as_of_iso is None
            else "AND rel.t_valid <= $as_of_iso AND (rel.t_invalid = 'ACTIVE' OR rel.t_invalid > $as_of_iso)"
        )
        return await self._run_neptune_cypher(
            f"""
            MATCH (a:Entity)-[rel:KG_RELATION]-(b:Entity)
            WHERE a.tenant_id IN $tenant_ids
              AND b.tenant_id = a.tenant_id
              AND a.entity_id IN $frontier
            {gov_clause}
            {temporal_clause}
            OPTIONAL MATCH (b)-[deg_r:KG_RELATION]-()
            WITH rel, startNode(rel) AS s, endNode(rel) AS t, b, count(deg_r) AS nbr_deg
            RETURN {self._EDGE_COLUMNS}, b.entity_id AS neighbor_id, nbr_deg AS nbr_deg
            LIMIT 400
            """,
            {"tenant_ids": tenant_ids, "frontier": frontier[:60], "as_of_iso": as_of_iso or ""},
        )

    async def ping(self) -> None:
        await self.execute_opencypher("RETURN 1 AS ok")

    async def execute_opencypher(
        self,
        tenant_id: str,
        cypher_query: str,
        params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        return await self._run_neptune_cypher(cypher_query, params or {})

    async def rename_concept_in_graph(
        self, tenant_id: str, concept_kind: str, old_name: str, new_name: str
    ) -> int:
        if concept_kind.upper() == "CLASS":
            res = await self._run_neptune_cypher(
                """
                MATCH (n:Entity {tenant_id: $tenant_id, ontology_class: $old_name})
                SET n.ontology_class = $new_name,
                    n.sources_json = replace(n.sources_json, $old_json, $new_json)
                RETURN count(n) AS cnt
                """,
                {
                    "tenant_id": tenant_id, "old_name": old_name, "new_name": new_name,
                    "old_json": f'"ontology_class": {json.dumps(old_name)}', "new_json": f'"ontology_class": {json.dumps(new_name)}',
                },
            )
        else:
            res = await self._run_neptune_cypher(
                """
                MATCH (:Entity {tenant_id: $tenant_id})-[r:KG_RELATION {predicate: $old_name}]->(:Entity {tenant_id: $tenant_id})
                SET r.predicate = $new_name
                RETURN count(r) AS cnt
                """,
                {"tenant_id": tenant_id, "old_name": old_name, "new_name": new_name},
            )
        return int(res[0].get("cnt", 0)) if res else 0

    async def update_concept_governance_bucket(
        self, tenant_id: str, concept_kind: str, concept_name: str, new_status: OntologyStatus
    ) -> int:
        if concept_kind.upper() == "CLASS":
            res = await self._run_neptune_cypher(
                """
                MATCH (n:Entity {tenant_id: $tenant_id, ontology_class: $cname})
                SET n.governance_bucket = $status
                RETURN count(n) AS cnt
                """,
                {"tenant_id": tenant_id, "cname": concept_name, "status": new_status.value},
            )
        else:
            res = await self._run_neptune_cypher(
                """
                MATCH (:Entity {tenant_id: $tenant_id})-[r:KG_RELATION {predicate: $cname}]->(:Entity {tenant_id: $tenant_id})
                SET r.governance_bucket = $status
                RETURN count(r) AS cnt
                """,
                {"tenant_id": tenant_id, "cname": concept_name, "status": new_status.value},
            )
        return int(res[0].get("cnt", 0)) if res else 0

    async def purge_tenant(self, tenant_id: str) -> int:
        res = await self._run_neptune_cypher(
            """
            MATCH (m {tenant_id: $tenant_id})
            DETACH DELETE m
            RETURN count(m) AS cnt
            """,
            {"tenant_id": tenant_id},
        )
        return int(res[0].get("cnt", 0)) if res else 0


graph_missing: ContextVar[list[str] | None] = ContextVar("graph_missing", default=None)


class GraphReads:
    """
    The graph as questions see it. The graph adds facts to an answer, so a graph that cannot be reached must
    not end the question: lookups give nothing, `graph_missing` notes it, and for some seconds it is not asked again.
    """

    _NOTHING: dict[str, Any] = {
        "search_entities_indexed": list, "get_entity_by_id": lambda: None, "expand_k_hop_subgraph": lambda: ([], []),
        "fetch_ego_subgraph": lambda: ({}, []), "get_all_entities": dict, "get_all_edges": list, "execute_opencypher": list,
    }  # fmt: skip
    pause_sec = 10.0

    def __init__(self, store: Any) -> None:
        self._store = store
        self._again_at = 0.0

    def __getattr__(self, name: str) -> Any:
        target = getattr(self._store, name)
        if name not in self._NOTHING:
            return target

        async def read(*args: Any, **kw: Any) -> Any:
            if time.monotonic() >= self._again_at:
                try:
                    return await target(*args, **kw)
                except Exception as exc:
                    if not store_is_gone(exc):
                        raise
                    self.note_gone(exc)
            if (noted := graph_missing.get()) is not None:
                noted.append(name)
            return self._NOTHING[name]()

        return read

    @property
    def gone(self) -> bool:
        return time.monotonic() < self._again_at

    def note_gone(self, exc: BaseException) -> None:
        self._again_at = time.monotonic() + self.pause_sec
        logger.warning("The graph cannot be reached, questions are answered from passages: %s", exc)
