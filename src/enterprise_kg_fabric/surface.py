"""
Where each REST route is on the MCP side. A test fails when a route is missing here, so a new feature
cannot end up on one surface by accident.
"""
from __future__ import annotations

_NAMED = "The MCP protocol or the web server itself"
_REVIEW = "A person's decision. On MCP only with KG_FABRIC_MCP_ALLOW_REVIEWS=true"
_DANGER = "Deletes data or changes permissions: for operators, not agents"
_SETUP = "Set up once by an operator"
_OPS = "Operations and monitoring"

# route -> the MCP tools that do the same
MCP_FOR_ROUTE: dict[str, tuple[str, ...]] = {
    "POST /v1/context": ("get_context",),
    "POST /v1/rag/query": ("query_hybrid_graph_rag",),
    "POST /v1/search/concepts": ("search_concepts",),
    "POST /v1/rag/check-answerable": ("check_answerable",),
    "POST /v1/search/chunks": ("search_vector_chunks",),
    "POST /v1/search/clusters": ("search_topic_clusters",),
    "POST /v1/discover": ("discover_knowledge",),
    "POST /v1/search/entities": ("search_kg_entities",),
    "GET /v1/entities/{entity_id}": ("get_entity",),
    "POST /v1/search/subgraph": ("traverse_entity_subgraph",),
    "POST /v1/search/cypher": ("execute_readonly_opencypher",),
    "POST /v1/search/ppr": ("search_ppr_subgraph",),
    "POST /v1/search/global": ("query_global_communities",),
    "GET /v1/concepts": ("list_concepts",),
    "GET /v1/concepts/{concept_id:path}": ("get_concept",),
    "GET /v1/concept-conflicts": ("list_concept_conflicts",),
    "GET /v1/graph/held-facts": ("list_held_facts",),
    "POST /v1/graph/build": ("build_or_update_knowledge_graph",),
    "POST /v1/jobs/build": ("start_build_job",),
    "POST /v1/jobs/clusters": ("start_topic_cluster_job",),
    "GET /v1/jobs": ("list_jobs",),
    "GET /v1/jobs/{job_id}": ("get_job",),
    "POST /v1/jobs/{job_id}/cancel": ("cancel_job",),
    "GET /v1/jobs/dlq": ("list_failed_chunks",),
    "GET /v1/sources": ("list_content_sources",),
    "POST /v1/sources/{source_id}/sync": ("sync_content_source",),
    "POST /v1/kbs/register": ("register_vector_kbs",),
    "POST /v1/kbs/register-batch": ("register_vector_kbs",),
    "POST /v1/kbs/sync-legacy": ("register_vector_kbs",),
    "GET /v1/kbs": ("list_knowledge_bases",),
    "GET /v1/kbs/{kb_id}/documents": ("list_kb_documents",),
    "POST /v1/documents/ingest": ("ingest_raw_documents",),
    "POST /v1/catalog/ingest": ("ingest_data_platform_catalog",),
    "POST /v1/catalog/induce-ontology": ("induce_ontology_from_schema",),
    "POST /v1/contracts/ingest": ("ingest_data_contract",),
    "POST /v1/okf/ingest": ("ingest_okf_bundle",),
    "GET /v1/okf/builtin": ("export_okf_bundle",),
    "GET /v1/ontology/export.okf.json": ("export_okf_bundle",),
    "GET /v1/ontology/export.okf.zip": ("export_okf_bundle",),
    "POST /v1/ontology/files/check": ("check_ontology_files",),
    "POST /v1/ontology/files/propose": ("propose_ontology_files",),
    "POST /v1/ontology/induce": ("induce_and_align_ontology",),
    "POST /v1/ontology/promote": ("promote_quarantined_ontology",),
    "POST /v1/ontology/review": ("review_ontology_concept",),
    "POST /v1/ontology/blast-radius": ("check_ontology_blast_radius",),
    "POST /v1/ontology/proposals": ("propose_ontology_changes",),
    "GET /v1/ontology/proposals": ("get_ontology_proposals",),
    "GET /v1/ontology/proposals/{proposal_id}": ("get_ontology_proposals",),
    "GET /v1/ontology/proposals/{proposal_id}/diff": ("get_ontology_proposals",),
    "POST /v1/ontology/proposals/{proposal_id}/comments": ("comment_on_ontology_proposal",),
    "POST /v1/ontology/proposals/{proposal_id}/merge": ("merge_ontology_proposal",),
    "POST /v1/ontology/proposals/{proposal_id}/close": ("close_ontology_proposal",),
    "GET /v1/quality/report": ("audit_kg_quality",),
    "POST /v1/context/feedback": ("report_context_feedback",),
}

# route -> an MCP resource with the same content
MCP_RESOURCE_FOR_ROUTE: dict[str, str] = {
    "GET /v1/ontology/tbox": "tenant_compiled_tbox",
    "GET /v1/ontology/export.ttl": "tenant_owl_shacl_shapes",
}

# route -> MCP tools that exist only when an operator allows reviews through agents
REVIEW_TOOLS: dict[str, str] = {
    "POST /v1/concepts/{concept_id:path}/review": "review_concept",
    "POST /v1/concept-conflicts/{conflict_id}/resolve": "resolve_concept_conflict",
    "POST /v1/graph/held-facts/{held_id}/resolve": "resolve_held_fact",
}

REST_ONLY: dict[str, str] = {
    **{r: _REVIEW for r in REVIEW_TOOLS},
    **{
        r: _DANGER
        for r in (
            "DELETE /v1/tenants/{tenant_id}", "DELETE /v1/kbs/{kb_id}", "DELETE /v1/documents/{kb_id}/{doc_id}",
            "DELETE /v1/catalog/connectors/{connector_id}", "POST /v1/acls/sync", "POST /v1/ontology/seed",
            "DELETE /v1/sources/{source_id}",
        )
    },
    **{
        r: _SETUP
        for r in (
            "POST /v1/sources", "POST /v1/sources/{source_id}/check", "POST /v1/kbs/{kb_id}/hydrate", "POST /v1/catalog/dbt-manifest", "POST /v1/catalog/connectors",
            "GET /v1/catalog/connectors", "POST /v1/catalog/connectors/{connector_id}/sync", "POST /v1/catalog/mine-sql-history",
        )
    },
    **{
        r: _OPS
        for r in (
            "POST /v1/warmup", "GET /metrics", "GET /v1/metrics", "GET /health", "GET /healthz", "GET /readyz",
            "GET /v1/telemetry", "POST /v1/eval/run", "POST /v1/eval/router", "GET /v1/graph/sagas",
            "POST /v1/graph/sagas/reconcile", "POST /v1/graph/watermarks/invalidate", "POST /v1/graph/communities/refresh",
            "GET /v1/ontology/audit", "GET /v1/ontology/proposals/{proposal_id}/compatibility",
        )
    },
    "POST /v1/clusters/rebuild": "Runs while the caller waits. Agents use start_topic_cluster_job",
    "POST /v1/okf/validate": "The same check runs on import",
    "GET /v1/graph/export": "A whole graph is too large for an agent's context. Use get_context or export_okf_bundle",
    "GET /v1/ontology/export.osi.yaml": "A file for other tools, not for agents",
    "GET /v1/ontology/export.ossie.yaml": "A file for other tools, not for agents",
    "GET /ui": "The web page for people",
    "GET /v1/context/gaps": "Holds the questions of other people. For administrators",
    **{r: _NAMED for r in ("POST /mcp", "POST /mcp/http", "POST /mcp/context", "GET /v1/mcp/tools", "POST /v1/mcp/call")},
}
