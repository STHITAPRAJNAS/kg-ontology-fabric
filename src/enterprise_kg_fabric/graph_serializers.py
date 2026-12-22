from __future__ import annotations

import csv
import io
import json
import zipfile
from collections.abc import Sequence
from typing import Any
from xml.sax.saxutils import escape as xml_escape, quoteattr as xml_quoteattr

from .models import (
    EnterpriseCompiledTBox,
    HeldFactRecord,
    KGEntityNode,
    KGRelationEdge,
    domain_matches_filter,
)
from .ontology_inducer import OWLSHACLCompiler

SUPPORTED_GRAPH_EXPORT_FORMATS = (
    "property_graph",
    "jsonld",
    "turtle",
    "graphml",
    "neo4j_csv",
    "mermaid",
    "okf",
    "okf_zip",
)


def _acl_visible(item_acls: Sequence[str] | None, caller_acls: Sequence[str] | None) -> bool:
    if caller_acls is None:
        return True
    i_set = {str(g).lower() for g in (item_acls or ["public"])}
    if "public" in i_set:
        return True
    c_set = {str(g).lower() for g in caller_acls}
    return bool(i_set & c_set)


def filter_graph_for_export(
    *,
    entities: Sequence[KGEntityNode],
    edges: Sequence[KGRelationEdge],
    held_facts: Sequence[HeldFactRecord] = (),
    caller_acl_groups: Sequence[str] | None = None,
    domain_prefix: str | None = None,
    active_only: bool = True,
) -> tuple[list[KGEntityNode], list[KGRelationEdge], list[HeldFactRecord]]:
    dom_filters = [domain_prefix] if (domain_prefix and domain_prefix.strip()) else None
    vis_entities: list[KGEntityNode] = []
    vis_ids: set[str] = set()
    for ent in entities:
        if not _acl_visible(ent.acl_groups, caller_acl_groups):
            continue
        if dom_filters and not domain_matches_filter(ent.domain_path, dom_filters):
            continue
        vis_entities.append(ent)
        vis_ids.add(ent.entity_id)

    vis_edges: list[KGRelationEdge] = []
    for edge in edges:
        if active_only and edge.t_invalid != "ACTIVE":
            continue
        if edge.source_entity_id not in vis_ids or edge.target_entity_id not in vis_ids:
            continue
        if not _acl_visible(edge.acl_groups, caller_acl_groups):
            continue
        vis_edges.append(edge)

    vis_held: list[HeldFactRecord] = []
    for h in held_facts:
        if not _acl_visible(h.acl_groups, caller_acl_groups):
            continue
        vis_held.append(h)

    return vis_entities, vis_edges, vis_held


def serialize_property_graph_json(
    *,
    tbox: EnterpriseCompiledTBox,
    entities: Sequence[KGEntityNode],
    edges: Sequence[KGRelationEdge],
    held_facts: Sequence[HeldFactRecord] = (),
) -> str:
    payload = {
        "format": "property_graph",
        "tenant_id": tbox.tenant_id,
        "tbox_version": tbox.version,
        "schema": {
            "classes": [
                {
                    "class_name": c.class_name,
                    "upper_category": c.upper_category.value,
                    "domain_path": c.domain_path,
                    "parent_class": c.parent_class,
                    "description": c.description,
                    "status": c.status.value,
                }
                for c in sorted(tbox.classes.values(), key=lambda x: x.class_name)
            ],
            "relations": [
                {
                    "predicate": r.predicate,
                    "domain_classes": r.domain_classes,
                    "range_classes": r.range_classes,
                    "is_functional": r.is_functional,
                    "description": r.description,
                    "status": r.status.value,
                }
                for r in sorted(tbox.relations.values(), key=lambda x: x.predicate)
            ],
        },
        "nodes": [
            {
                "id": e.entity_id,
                "label": e.canonical_name,
                "ontology_class": e.ontology_class,
                "upper_category": e.upper_category.value,
                "domain_path": e.domain_path,
                "aliases": e.aliases,
                "properties": e.properties,
                "source_kb_ids": e.source_kb_ids,
                "source_chunk_ids": e.source_chunk_ids,
                "confidence": e.confidence,
            }
            for e in entities
        ],
        "edges": [
            {
                "id": ed.edge_id,
                "source": ed.source_entity_id,
                "target": ed.target_entity_id,
                "predicate": ed.predicate,
                "confidence": ed.confidence,
                "t_valid": ed.t_valid,
                "t_invalid": ed.t_invalid,
                "evidence_snippets": ed.evidence_snippets,
                "source_locator": ed.qualifiers.get("source_locator"),
                "qualifiers": {k: v for k, v in ed.qualifiers.items() if k != "source_locator"},
                "source_kb_ids": ed.source_kb_ids,
                "source_chunk_ids": ed.source_chunk_ids,
            }
            for ed in edges
        ],
        "held": [
            {
                "held_id": h.held_id,
                "subject": h.subject_name,
                "subject_class": h.subject_class,
                "predicate": h.predicate,
                "object": h.object_name,
                "object_class": h.object_class,
                "evidence_quote": h.evidence_quote,
                "hold_reason": h.hold_reason,
                "verifier_mode": h.verifier_mode,
                "match_similarity": h.match_similarity,
                "status": h.status.value,
                "source_locator": h.source_locator.model_dump(exclude_none=True)
                if h.source_locator
                else None,
            }
            for h in held_facts
        ],
        "stats": {
            "nodes_count": len(entities),
            "edges_count": len(edges),
            "held_count": len(held_facts),
        },
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def serialize_jsonld(
    *,
    tbox: EnterpriseCompiledTBox,
    entities: Sequence[KGEntityNode],
    edges: Sequence[KGRelationEdge],
    held_facts: Sequence[HeldFactRecord] = (),
) -> str:
    base_ns = f"urn:kg-fabric:{tbox.tenant_id}:"
    graph_nodes: list[dict[str, Any]] = []

    for cls in sorted(tbox.classes.values(), key=lambda x: x.class_name):
        c_item: dict[str, Any] = {
            "@id": f"kg:{cls.class_name}",
            "@type": "owl:Class",
            "rdfs:label": cls.class_name,
        }
        if cls.parent_class:
            c_item["rdfs:subClassOf"] = {"@id": f"kg:{cls.parent_class}"}
        if cls.description:
            c_item["rdfs:comment"] = cls.description
        graph_nodes.append(c_item)

    for ent in entities:
        e_item: dict[str, Any] = {
            "@id": f"{base_ns}entity:{ent.entity_id}",
            "@type": f"kg:{ent.ontology_class}",
            "rdfs:label": ent.canonical_name,
            "kg:domainPath": ent.domain_path,
            "kg:aliases": ent.aliases,
            "kg:confidence": ent.confidence,
            "prov:hadPrimarySource": ent.source_chunk_ids,
        }
        graph_nodes.append(e_item)

    for ed in edges:
        stmt: dict[str, Any] = {
            "@id": f"{base_ns}edge:{ed.edge_id}",
            "@type": "rdf:Statement",
            "rdf:subject": {"@id": f"{base_ns}entity:{ed.source_entity_id}"},
            "rdf:predicate": {"@id": f"kg:{ed.predicate}"},
            "rdf:object": {"@id": f"{base_ns}entity:{ed.target_entity_id}"},
            "kg:confidence": ed.confidence,
            "kg:tValid": ed.t_valid,
            "kg:tInvalid": ed.t_invalid,
        }
        if ed.evidence_snippets:
            stmt["prov:wasQuotedFrom"] = ed.evidence_snippets[0]
        if ed.qualifiers.get("source_locator"):
            stmt["kg:sourceLocator"] = ed.qualifiers["source_locator"]
        graph_nodes.append(stmt)

    doc: dict[str, Any] = {
        "@context": {
            "owl": "http://www.w3.org/2002/07/owl#",
            "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
            "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
            "prov": "http://www.w3.org/ns/prov#",
            "kg": base_ns,
        },
        "@graph": graph_nodes,
    }
    if held_facts:
        doc["kg:heldQuarantine"] = [
            {
                "held_id": h.held_id,
                "subject": h.subject_name,
                "predicate": h.predicate,
                "object": h.object_name,
                "hold_reason": h.hold_reason,
            }
            for h in held_facts
        ]
    return json.dumps(doc, indent=2, ensure_ascii=False)


def serialize_graphml(
    *,
    entities: Sequence[KGEntityNode],
    edges: Sequence[KGRelationEdge],
) -> str:
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">',
        '  <key id="d_label" for="node" attr.name="label" attr.type="string"/>',
        '  <key id="d_class" for="node" attr.name="ontology_class" attr.type="string"/>',
        '  <key id="d_domain" for="node" attr.name="domain_path" attr.type="string"/>',
        '  <key id="e_pred" for="edge" attr.name="predicate" attr.type="string"/>',
        '  <key id="e_conf" for="edge" attr.name="confidence" attr.type="double"/>',
        '  <key id="e_tvalid" for="edge" attr.name="t_valid" attr.type="string"/>',
        '  <key id="e_locator" for="edge" attr.name="source_locator" attr.type="string"/>',
        '  <graph id="G" edgedefault="directed">',
    ]
    for ent in entities:
        lines.append(f"    <node id={xml_quoteattr(ent.entity_id)}>")
        lines.append(f'      <data key="d_label">{xml_escape(ent.canonical_name)}</data>')
        lines.append(f'      <data key="d_class">{xml_escape(ent.ontology_class)}</data>')
        lines.append(f'      <data key="d_domain">{xml_escape(ent.domain_path)}</data>')
        lines.append("    </node>")
    for ed in edges:
        loc_str = (
            json.dumps(ed.qualifiers["source_locator"], ensure_ascii=False)
            if ed.qualifiers.get("source_locator")
            else ""
        )
        lines.append(
            f"    <edge id={xml_quoteattr(ed.edge_id)} "
            f"source={xml_quoteattr(ed.source_entity_id)} "
            f"target={xml_quoteattr(ed.target_entity_id)}>"
        )
        lines.append(f'      <data key="e_pred">{xml_escape(ed.predicate)}</data>')
        lines.append(f'      <data key="e_conf">{ed.confidence:.4f}</data>')
        lines.append(f'      <data key="e_tvalid">{xml_escape(ed.t_valid)}</data>')
        if loc_str:
            lines.append(f'      <data key="e_locator">{xml_escape(loc_str)}</data>')
        lines.append("    </edge>")
    lines.append("  </graph>")
    lines.append("</graphml>")
    return "\n".join(lines)


def serialize_neo4j_csv_bundle(
    *,
    entities: Sequence[KGEntityNode],
    edges: Sequence[KGRelationEdge],
) -> tuple[str, str]:
    """Returns `(nodes_csv, relationships_csv)` formatted for `neo4j-admin database import`."""
    nodes_buf = io.StringIO()
    n_writer = csv.writer(nodes_buf, lineterminator="\n")
    n_writer.writerow(
        [
            "entity_id:ID",
            "canonical_name",
            "ontology_class",
            "domain_path",
            "confidence:FLOAT",
            ":LABEL",
        ]
    )
    for ent in entities:
        n_writer.writerow(
            [
                ent.entity_id,
                ent.canonical_name,
                ent.ontology_class,
                ent.domain_path,
                f"{ent.confidence:.4f}",
                f"Entity;{ent.ontology_class}",
            ]
        )

    rels_buf = io.StringIO()
    r_writer = csv.writer(rels_buf, lineterminator="\n")
    r_writer.writerow(
        [
            "edge_id",
            ":START_ID",
            ":END_ID",
            "predicate",
            "confidence:FLOAT",
            "t_valid",
            "t_invalid",
            "source_locator_json",
            ":TYPE",
        ]
    )
    for ed in edges:
        loc_json = (
            json.dumps(ed.qualifiers["source_locator"], ensure_ascii=False)
            if ed.qualifiers.get("source_locator")
            else ""
        )
        r_writer.writerow(
            [
                ed.edge_id,
                ed.source_entity_id,
                ed.target_entity_id,
                ed.predicate,
                f"{ed.confidence:.4f}",
                ed.t_valid,
                ed.t_invalid,
                loc_json,
                ed.predicate,
            ]
        )
    return nodes_buf.getvalue(), rels_buf.getvalue()


def serialize_neo4j_csv_zip_bytes(
    *,
    entities: Sequence[KGEntityNode],
    edges: Sequence[KGRelationEdge],
) -> bytes:
    nodes_csv, rels_csv = serialize_neo4j_csv_bundle(entities=entities, edges=edges)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("nodes.csv", nodes_csv)
        zf.writestr("relationships.csv", rels_csv)
    return buf.getvalue()


def serialize_mermaid(
    *,
    entities: Sequence[KGEntityNode],
    edges: Sequence[KGRelationEdge],
    max_edges: int = 200,
) -> str:
    ent_by_id = {e.entity_id: e for e in entities}
    node_idx = {e.entity_id: f"N{idx}" for idx, e in enumerate(entities)}
    lines = ["flowchart LR"]
    for ent in entities:
        nid = node_idx[ent.entity_id]
        safe_lbl = ent.canonical_name.replace('"', "'").replace("\n", " ")
        lines.append(f'    {nid}["{safe_lbl} ({ent.ontology_class})"]')
    for ed in list(edges)[:max_edges]:
        if ed.source_entity_id in ent_by_id and ed.target_entity_id in ent_by_id:
            s_id = node_idx[ed.source_entity_id]
            t_id = node_idx[ed.target_entity_id]
            safe_pred = ed.predicate.replace('"', "'").replace("|", "/")
            lines.append(f'    {s_id} -->|"{safe_pred}"| {t_id}')
    return "\n".join(lines)


def serialize_knowledge_graph(
    *,
    fmt: str,
    tbox: EnterpriseCompiledTBox,
    entities: Sequence[KGEntityNode],
    edges: Sequence[KGRelationEdge],
    held_facts: Sequence[HeldFactRecord] = (),
) -> tuple[str | bytes, str]:
    """
    Serializes an ABAC-filtered Knowledge Graph into the requested format and returns
    `(serialized_payload, media_type)`.
    """
    norm_fmt = fmt.strip().lower()
    if norm_fmt == "property_graph":
        return (
            serialize_property_graph_json(
                tbox=tbox, entities=entities, edges=edges, held_facts=held_facts
            ),
            "application/json",
        )
    if norm_fmt in {"jsonld", "json-ld"}:
        return (
            serialize_jsonld(tbox=tbox, entities=entities, edges=edges, held_facts=held_facts),
            "application/ld+json",
        )
    if norm_fmt in {"turtle", "ttl", "rdf"}:
        tbox_ttl = OWLSHACLCompiler.export_turtle(tbox=tbox)
        abox_lines = [
            "",
            "# --- ABAC-Filtered ABox Entities & Edges ---",
            f"@prefix kgab: <urn:kg-fabric:{tbox.tenant_id}:> .",
        ]
        for ent in entities:
            safe_id = OWLSHACLCompiler._safe_iri_local(ent.entity_id)
            safe_cls = OWLSHACLCompiler._safe_iri_local(ent.ontology_class)
            lbl = ent.canonical_name.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
            abox_lines.append(
                f'kgab:{safe_id} a kg:{safe_cls} ; rdfs:label "{lbl}" .'
            )
        for ed in edges:
            s_id = OWLSHACLCompiler._safe_iri_local(ed.source_entity_id)
            t_id = OWLSHACLCompiler._safe_iri_local(ed.target_entity_id)
            p_id = OWLSHACLCompiler._safe_iri_local(ed.predicate)
            abox_lines.append(f"kgab:{s_id} kg:{p_id} kgab:{t_id} .")
        return (tbox_ttl + "\n" + "\n".join(abox_lines) + "\n", "text/turtle")
    if norm_fmt == "graphml":
        return (serialize_graphml(entities=entities, edges=edges), "application/graphml+xml")
    if norm_fmt == "neo4j_csv":
        return (serialize_neo4j_csv_zip_bytes(entities=entities, edges=edges), "application/zip")
    if norm_fmt == "mermaid":
        return (serialize_mermaid(entities=entities, edges=edges), "text/plain; charset=utf-8")
    if norm_fmt in {"okf", "okf_zip"}:
        from .okf_bundles import export_okf_bundle_files, pack_okf_bundle_zip_bytes

        files = export_okf_bundle_files(
            tbox=tbox,
            entities={e.entity_id: e for e in entities},
            active_edges=list(edges),
            tenant_id=tbox.tenant_id,
        )
        if norm_fmt == "okf_zip":
            return (pack_okf_bundle_zip_bytes(files), "application/zip")
        return (
            json.dumps(
                {
                    "format": "okf",
                    "tenant_id": tbox.tenant_id,
                    "tbox_version": tbox.version,
                    "file_count": len(files),
                    "files": files,
                },
                indent=2,
            ),
            "application/json",
        )
    raise ValueError(
        f"Unsupported export format '{fmt}'. Expected one of {list(SUPPORTED_GRAPH_EXPORT_FORMATS)}."
    )
