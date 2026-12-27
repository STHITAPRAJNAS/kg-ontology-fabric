from __future__ import annotations

import json
import logging
import re
from typing import Any

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from fastapi import HTTPException

from .auth import AuthEnforcer, get_current_principal
from .catalog_ingestor import CatalogIngestionRequest
from .ontology_governance import (
    CommentOntologyProposalRequest,
    CreateOntologyProposalRequest,
    DataContractIngestionRequest,
    MergeOntologyProposalRequest,
    OntologyBlastRadiusRequest,
    OntologyProposalEdits,
    compute_tbox_diff,
)
from .mcp_tools import enabled_tools, register_fastmcp
from .okf_bundles import OKFBundleIngestionRequest
from .ontology_inducer import OWLSHACLCompiler
from .schema_ontology_inducer import SchemaOntologyInductionRequest
from .models import (
    AnswerabilityCheckRequest,
    ChunkSearchRequest,
    EntitySearchRequest,
    GlobalCommunitySearchRequest,
    GraphRAGQueryRequest,
    OntologyConceptReviewRequest,
    PPRSearchRequest,
    RawDocumentInput,
    ReadOnlyCypherSearchRequest,
    SubgraphSearchRequest,
    VectorKBRegistration,
)
from .service import EnterpriseKGOntologyService

logger = logging.getLogger(__name__)

try:
    _MCP_SERVER_VERSION = _pkg_version("enterprise-kg-ontology-fabric")
except PackageNotFoundError:
    _MCP_SERVER_VERSION = "0.3.0"


class KGFabricMcpServer:
    """
    Model Context Protocol (MCP `2025-11-25` / `2025-03-26` Streamable HTTP & JSON-RPC)
    Engine for `enterprise-kg-ontology-fabric`.
    Co-hosted directly inside FastAPI (`/mcp`, `/mcp/http`, `/v1/mcp/call`) and exported via
    `FastMCP` (`stdio` / `sse`) with 27 Tools, 4 Resources, and 2 Prompts.
    """

    SUPPORTED_VERSIONS = ["2025-11-25", "2025-03-26", "2024-11-05"]
    _WRITER_TOOLS = {
        "register_vector_kbs",
        "register_vector_kb",
        "ingest_raw_documents",
        "ingest_raw_document",
        "ingest_data_platform_catalog",
        "induce_ontology_from_schema",
        "induce_and_align_ontology",
        "build_or_update_knowledge_graph",
        "propose_ontology_changes",
        "ingest_data_contract",
        "ingest_okf_bundle",
        "close_ontology_proposal",
    }
    _ADMIN_TOOLS = {
        "promote_quarantined_ontology",
        "review_ontology_concept",
        "merge_ontology_proposal",
    }
    _PLATFORM_ADMIN_TOOLS = {
        "execute_readonly_opencypher",
    }

    # What an agent needs while it answers a question. Served at `/mcp/context`: reading, one tool for feedback, and
    # without tenant and group arguments, which come from the caller's token and are not a model's choice.
    CONTEXT_TOOLS = (
        "get_context",
        "search_concepts",
        "get_concept",
        "list_concepts",
        "search_vector_chunks",
        "get_entity",
        "traverse_entity_subgraph",
        "list_knowledge_bases",
        "report_context_feedback",
    )
    _IDENTITY_ARGS = ("tenant_id", "caller_acl_groups")

    def __init__(self, service: EnterpriseKGOntologyService):
        self.service = service
        self._enforcer = AuthEnforcer()

    @staticmethod
    def list_tools_metadata() -> list[dict[str, Any]]:
        return [*(t.metadata() for t in enabled_tools().values()), *KGFabricMcpServer._older_tools_metadata()]

    @classmethod
    def list_context_tools_metadata(cls) -> list[dict[str, Any]]:
        by_name = {t["name"]: t for t in cls.list_tools_metadata()}
        out = []
        for name in cls.CONTEXT_TOOLS:
            schema = dict(by_name[name]["inputSchema"])
            schema["properties"] = {k: v for k, v in schema["properties"].items() if k not in cls._IDENTITY_ARGS}
            if "required" in schema:
                schema["required"] = [k for k in schema["required"] if k not in cls._IDENTITY_ARGS]
            out.append({**by_name[name], "inputSchema": schema})
        return out

    @staticmethod
    def _older_tools_metadata() -> list[dict[str, Any]]:
        return [
            {
                "name": "query_hybrid_graph_rag",
                "title": "One-Shot 4-Path Hybrid GraphRAG Query",
                "description": (
                    "Executes the full 4-Path Hybrid GraphRAG pipeline (Multi-Model pgvector HNSW + "
                    "BM25 + K-Hop Neo4j/Neptune Graph Expansion + Text-to-OpenCypher) across all KBs."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "query": {"type": "string", "description": "Natural language question"},
                        "max_graph_hops": {"type": "integer", "default": 2},
                        "top_k_chunks": {"type": "integer", "default": 6},
                        "use_adaptive_routing": {"type": "boolean", "default": True},
                        "synthesize_with_llm": {"type": "boolean", "default": False},
                        "kb_filter": {"type": "array", "items": {"type": "string"}},
                        "domain_filter": {"type": "array", "items": {"type": "string"}},
                        "as_of_iso": {"type": "string", "description": "Optional ISO timestamp for bi-temporal time-travel"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "search_concepts",
                "title": "Search Reviewed Business Concepts",
                "description": (
                    "Finds definitions, metrics, policies, runbooks and key systems by name or topic. "
                    "Returns short cards with trust, freshness and conflict labels. Open one with "
                    "get_concept. If nothing fits, use query_hybrid_graph_rag."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 5},
                        "domain_filter": {"type": "array", "items": {"type": "string"}},
                        "include_drafts": {"type": "boolean", "default": True},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "get_concept",
                "title": "Open One Business Concept In Full",
                "description": (
                    "Returns one concept with every cited claim and its sources, as data and as OKF "
                    "Markdown. A concept you may not see and one that does not exist look the same."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "concept_id": {"type": "string", "description": "From a search_concepts card"},
                    },
                    "required": ["concept_id"],
                },
            },
            {
                "name": "discover_knowledge",
                "title": "Discover What The Organisation Knows About A Topic",
                "description": (
                    "Start here. One call returns the matching topics (clusters of related passages), "
                    "knowledge-graph entities, passages, and the knowledge bases that hold them, all "
                    "under the caller's access rights. Use the narrower search tools next."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "search_topic_clusters",
                "title": "Topic-Level Search Over Clusters Of Related Passages",
                "description": (
                    "Finds clusters of similar passages by topic and returns each cluster's label, summary "
                    "and references to its passages; include_chunks also returns its most central passages."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 5},
                        "kb_filter": {"type": "array", "items": {"type": "string"}},
                        "include_chunks": {"type": "integer", "default": 0},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "search_vector_chunks",
                "title": "Granular Multi-KB Vector + BM25 Chunk Search",
                "description": (
                    "Granular search primitive: queries heterogeneous pgvector KBs via "
                    "FederatedEmbeddingModelRouter + BM25 Reciprocal Rank Fusion without graph traversal."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "query": {"type": "string"},
                        "top_k": {"type": "integer", "default": 6},
                        "kb_filter": {"type": "array", "items": {"type": "string"}},
                        "domain_filter": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "search_kg_entities",
                "title": "Granular Knowledge Graph Entity Lookup & Resolution",
                "description": (
                    "Granular search primitive: resolves an entity name, alias, or concept to canonical "
                    "Knowledge Graph nodes and lists all KBs where each entity appears."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "query": {"type": "string"},
                        "ontology_class_filter": {"type": "string"},
                        "top_k": {"type": "integer", "default": 8},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "traverse_entity_subgraph",
                "title": "Granular K-Hop Bi-Temporal Subgraph Traversal",
                "description": (
                    "Granular search primitive: expands 1..K hops in Neo4j/Neptune around specific "
                    "seed entities with optional predicate filters and bi-temporal `as_of_iso` time-travel."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "seed_entities": {"type": "array", "items": {"type": "string"}},
                        "max_hops": {"type": "integer", "default": 2},
                        "predicate_filter": {"type": "array", "items": {"type": "string"}},
                        "as_of_iso": {"type": "string"},
                    },
                    "required": ["seed_entities"],
                },
            },
            {
                "name": "execute_readonly_opencypher",
                "title": "Guarded Read-Only OpenCypher Query Execution",
                "description": (
                    "Granular search primitive: executes a read-only OpenCypher query on Neo4j/Neptune. "
                    "Mutating keywords (CREATE, MERGE, DELETE, SET, DROP) are strictly blocked."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "cypher_query": {"type": "string"},
                        "params": {"type": "object"},
                    },
                    "required": ["cypher_query"],
                },
            },
            {
                "name": "search_ppr_subgraph",
                "title": "HippoRAG 2 Personalized PageRank (PPR) Subgraph Retrieval",
                "description": (
                    "Hub-damped Personalized PageRank traversal seeded from specific entities, "
                    "penalizing noisy supernodes and enforcing ABAC ACLs."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "seed_entities": {"type": "array", "items": {"type": "string"}},
                        "top_k_facts": {"type": "integer", "default": 15},
                        "caller_acl_groups": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["seed_entities"],
                },
            },
            {
                "name": "query_global_communities",
                "title": "Microsoft GraphRAG Global Community Sensemaking",
                "description": (
                    "Answers corpus-wide executive questions across all KBs using Leiden/Louvain "
                    "hierarchical community detection and LightRAG high-level theme summaries."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "query": {"type": "string"},
                        "top_k_communities": {"type": "integer", "default": 4},
                        "caller_acl_groups": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "register_vector_kbs",
                "title": "Register Heterogeneous pgvector KBs",
                "description": "Registers one or more existing PostgreSQL pgvector knowledge bases.",
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "registrations": {"type": "array", "items": {"type": "object"}},
                        "sync_legacy": {
                            "type": "boolean",
                            "default": False,
                            "description": "When True, immediately syncs Reference-Mode pointers (or Copy-Mode rows) for the registered existing pgvector KBs.",
                        },
                    },
                    "required": ["registrations"],
                },
            },
            {
                "name": "ingest_raw_documents",
                "title": "Ingest Raw Documents with Presidio PII Scrubbing",
                "description": "Scrubs PII via Microsoft Presidio, chunks hierarchically via LlamaIndex, and stores in pgvector.",
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "documents": {"type": "array", "items": {"type": "object"}},
                        "native_kb_dim": {"type": "integer", "default": 768},
                    },
                    "required": ["documents"],
                },
            },
            {
                "name": "induce_and_align_ontology",
                "title": "Automated Sub-Linear Vector-Cluster Ontology Induction",
                "description": "Samples cluster medoids & boundary outliers across KBs to induce and align the enterprise TBox.",
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "tbox_version": {"type": "string", "default": "1.0.0"},
                    },
                },
            },
            {
                "name": "build_or_update_knowledge_graph",
                "title": "Incremental SHA-256 Watermark KG Build & SHACL Validation",
                "description": "Extracts delta chunks, resolves cross-KB entities, validates SHACL, and updates Neo4j/Neptune.",
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "incremental": {"type": "boolean", "default": True},
                        "validate_shacl": {"type": "boolean", "default": True},
                        "allow_dynamic_emergent": {"type": "boolean", "default": True},
                        "kb_ids": {"type": "array", "items": {"type": "string"}},
                        "max_chunks": {"type": "integer"},
                        "max_chunks_per_kb": {"type": "integer"},
                        "idempotency_key": {"type": "string"},
                        "extraction_version": {"type": "string"},
                        "verifier_mode": {
                            "type": "string",
                            "enum": ["exact", "fuzzy", "off"],
                            "default": "exact",
                        },
                        "page_selection": {
                            "type": "string",
                            "enum": ["scored", "all"],
                        },
                        "llm_budget": {"type": "integer"},
                        "max_chunks_per_page": {"type": "integer", "default": 12},
                        "scope": {
                            "type": "string",
                            "enum": ["all", "graph", "okf"],
                            "default": "all",
                            "description": "graph: ontology and facts. okf: cited concepts only. all: both.",
                        },
                        "reconcile_sagas_first": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "promote_quarantined_ontology",
                "title": "Promote Quarantined Candidate Ontology Concepts",
                "description": "Promotes corroborated candidate classes and predicates into the approved enterprise TBox.",
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "min_confidence": {"type": "number", "default": 0.80},
                    },
                },
            },
            {
                "name": "check_answerable",
                "title": "Pre-Flight Ontology & Multi-KB Coverage Check",
                "description": (
                    "Evaluates whether the tenant's compiled TBox and authorized KB graph cover a user query "
                    "before generating an answer (returns ANSWERABLE, PARTIAL, or UNANSWERABLE)."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "caller_acl_groups": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "audit_kg_quality",
                "title": "Automated Ontology & Knowledge Graph Quality Scorecard",
                "description": (
                    "Audits the tenant's compiled TBox and Neo4j/Neptune ABox across SHACL conformance, "
                    "schema utilization, domain/range compliance, extraction faithfulness, entity resolution "
                    "duplicates/over-merges, orphan nodes, connected components, cross-KB linkage, and modularity."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "sample_size_faithfulness": {"type": "integer", "default": 25},
                        "use_llm_judge": {"type": "boolean", "default": False},
                    },
                },
            },
            {
                "name": "review_ontology_concept",
                "title": "Per-Concept Ontology Review (Approve / Reject / Merge)",
                "description": (
                    "Approves, rejects (deprecates), or merges a specific TBox class or relation, "
                    "updates Neo4j/Neptune entities/edges, bumps TBox version, and appends an immutable audit entry."
                ),
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "concept_kind": {"type": "string", "enum": ["CLASS", "RELATION"]},
                        "concept_name": {"type": "string"},
                        "action": {"type": "string", "enum": ["approve", "reject", "merge"]},
                        "target_name": {"type": "string"},
                        "reason": {"type": "string", "default": ""},
                    },
                    "required": ["concept_kind", "concept_name", "action"],
                },
            },
            {
                "name": "ingest_data_platform_catalog",
                "title": "Ingest Structured Data Platform Catalog (Databricks / Snowflake / dbt)",
                "description": (
                    "Compiles Databricks Unity Catalog, Snowflake INFORMATION_SCHEMA, or dbt table/column/FK/lineage "
                    "metadata into Layer-0 TBox concepts, pgvector semantic chunks, and Neo4j/Neptune bi-temporal edges "
                    "with N-ary join qualifiers and cross-plane links to operational services & compliance frameworks."
                ),
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "kb_id": {"type": "string", "default": "kb_data_catalog"},
                        "platform": {"type": "string", "default": "databricks"},
                        "tables": {"type": "array", "items": {"type": "object"}},
                        "default_acl_groups": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": ["public"],
                        },
                        "auto_build_graph": {"type": "boolean", "default": True},
                        "native_kb_dim": {"type": "integer", "default": 384},
                    },
                    "required": ["tables"],
                },
            },
            {
                "name": "induce_ontology_from_schema",
                "title": "Induce Business Domain Ontology from Database / Warehouse Schema",
                "description": (
                    "Bootstraps W3C OWL 2 / SHACL domain classes (e.g. Customer, Invoice), semantic FK "
                    "ObjectProperties (e.g. BILLED_TO_CUSTOMER, HAS_CUSTOMER), M:N associative relations, "
                    "and shared-PK subtypes from Databricks, Snowflake, Postgres, SQLite, or dbt schemas."
                ),
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "kb_id": {"type": "string", "default": "kb_schema_ontology"},
                        "platform": {"type": "string", "default": "databricks"},
                        "tables": {"type": "array", "items": {"type": "object"}},
                        "semantic_models": {"type": "array", "items": {"type": "object"}},
                        "include_staging_tables": {"type": "boolean", "default": False},
                        "infer_implicit_foreign_keys": {"type": "boolean", "default": True},
                        "quarantine_novel_concepts": {"type": "boolean", "default": False},
                        "auto_build_graph": {"type": "boolean", "default": True},
                    },
                    "required": ["tables"],
                },
            },
            {
                "name": "check_ontology_blast_radius",
                "title": "Pre-Merge Ontology Blast-Radius Check",
                "description": (
                    "Checks all physical DataTables, DataColumns, DataContracts, OwnerTeams, dependent "
                    "TBox relations, and active KG entities/edges impacted before deprecating or merging "
                    "an ontology class or predicate, filtered by the caller's ABAC rights."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "concept_kind": {"type": "string", "enum": ["CLASS", "RELATION"]},
                        "concept_name": {"type": "string"},
                        "proposed_action": {
                            "type": "string",
                            "enum": ["deprecate", "merge", "modify"],
                            "default": "deprecate",
                        },
                        "target_name": {"type": "string"},
                    },
                    "required": ["concept_kind", "concept_name"],
                },
            },
            {
                "name": "propose_ontology_changes",
                "title": "Create Or Revise An Isolated Draft Ontology Proposal Branch",
                "description": (
                    "Stages ontology additions, edits, merges, or deprecations (or comments/revises an existing "
                    "`proposal_id`) on an isolated draft TBox branch without mutating the live ontology, and "
                    "returns the structured + visual diff for steward review before admin merge."
                ),
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "proposal_id": {
                            "type": "string",
                            "description": "If provided, appends a review comment/revision to this existing proposal.",
                        },
                        "title": {"type": "string", "default": "Agent Ontology Proposal"},
                        "description": {"type": "string", "default": ""},
                        "induce_from_kbs": {"type": "boolean", "default": False},
                        "kb_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Limit induce_from_kbs to these KBs.",
                        },
                        "comment": {"type": "string"},
                        "target_concept": {"type": "string"},
                        "edits": {"type": "object"},
                    },
                },
            },
            {
                "name": "ingest_data_contract",
                "title": "Ingest Open Data Contract (ODCS v3) Or Open Semantic Interchange (OSI) YAML/JSON",
                "description": (
                    "Parses an Open Data Contract Standard (ODCS v3 / Data Contract Specification) or Open "
                    "Semantic Interchange (OSI v1.0) YAML/JSON specification into DataContract governance "
                    "triples, physical table/column/FK metadata, and domain TBox classes (staged as a draft "
                    "ontology proposal by default)."
                ),
                "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "kb_id": {"type": "string", "default": "kb_data_contracts"},
                        "contract_format": {
                            "type": "string",
                            "enum": ["auto", "odcs", "osi"],
                            "default": "auto",
                        },
                        "yaml_text": {"type": "string"},
                        "payload": {"type": "object"},
                        "stage_as_proposal": {"type": "boolean", "default": True},
                        "proposal_title": {"type": "string", "default": ""},
                        "default_acl_groups": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": ["public"],
                        },
                    },
                },
            },
            {
                "name": "get_ontology_proposals",
                "title": "List Ontology Proposals Or Read One With Its Diff",
                "description": (
                    "Without proposal_id: lists the tenant's ontology proposals (optionally by status). "
                    "With proposal_id: returns that proposal and its diff against the live ontology."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "proposal_id": {"type": "string"},
                        "status": {"type": "string", "enum": ["OPEN", "MERGED", "CLOSED"]},
                    },
                },
            },
            {
                "name": "merge_ontology_proposal",
                "title": "Merge An Ontology Proposal Into The Live Ontology (Admin)",
                "description": (
                    "Merges an OPEN proposal into the live ontology. In-use classes or relations it retires "
                    "must be relinked via relink_classes / relink_relations. Merging an already-merged "
                    "proposal whose staged documents failed to ingest retries that ingest."
                ),
                "annotations": {"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "proposal_id": {"type": "string"},
                        "reason": {"type": "string", "default": ""},
                        "relink_classes": {"type": "object", "additionalProperties": {"type": "string"}},
                        "relink_relations": {"type": "object", "additionalProperties": {"type": "string"}},
                        "force": {"type": "boolean", "default": False},
                    },
                    "required": ["proposal_id"],
                },
            },
            {
                "name": "close_ontology_proposal",
                "title": "Close An Ontology Proposal Without Merging",
                "description": "Closes an OPEN ontology proposal; the live ontology is not changed.",
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "proposal_id": {"type": "string"},
                        "reason": {"type": "string", "default": ""},
                    },
                    "required": ["proposal_id"],
                },
            },
            {
                "name": "ingest_okf_bundle",
                "title": "Ingest Open Knowledge Format (OKF v0.2/v0.3) Markdown Bundle",
                "description": (
                    "Ingests a Git-native Open Knowledge Format (OKF) Markdown bundle (`files` map, "
                    "`zip_base64` archive, or `builtin_bundle` starter pack such as 'payments_sre', "
                    "'healthcare_clinical', or 'financial_risk') into domain ontology classes/relations, "
                    "typed KG entities/edges, and pgvector chunks (staged as a proposal by default)."
                ),
                "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "kb_id": {"type": "string", "default": "kb_okf_bundle"},
                        "bundle_id": {"type": "string", "default": ""},
                        "domain_path": {
                            "type": "string",
                            "default": "",
                            "description": "Optional enterprise domain or domain/subdomain path (e.g. 'finance', 'finance/treasury').",
                        },
                        "shared_across_tenants": {
                            "type": "boolean",
                            "default": False,
                            "description": "When True (platform_admin only), publishes this OKF bundle into the cross-tenant '__shared__' KB scope.",
                        },
                        "files": {
                            "type": "object",
                            "additionalProperties": {"type": "string"},
                            "description": "Map of {relative_posix_path: markdown_text}, e.g. {'index.md': '...', 'domains/finance/treasury/index.md': '...'}",
                        },
                        "zip_base64": {"type": "string"},
                        "builtin_bundle": {
                            "type": "string",
                            "description": "Built-in starter domain bundle: 'payments_sre', 'healthcare_clinical', 'financial_risk', or 'enterprise_finance'",
                        },
                        "stage_as_proposal": {"type": "boolean", "default": True},
                        "proposal_title": {"type": "string", "default": ""},
                        "quarantine_unverified_generated": {"type": "boolean", "default": True},
                        "default_acl_groups": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": ["public"],
                        },
                    },
                },
            },
            {
                "name": "export_okf_bundle",
                "title": "Export Tenant Ontology & Knowledge Graph As An OKF v0.2 Bundle",
                "description": (
                    "Exports the tenant's ABAC-visible ontology, entities, relationships, and audit log "
                    "as an Open Knowledge Format (OKF v0.2) Markdown bundle (`index.md`, `log.md`, "
                    "`concepts/<class>/<entity>.md`), or lists built-in starter bundles when `list_builtin_only=true`."
                ),
                "annotations": {"readOnlyHint": True, "destructiveHint": False, "idempotentHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "tenant_id": {"type": "string", "default": "enterprise_default"},
                        "domain_prefix": {
                            "type": "string",
                            "description": "Optional Domain or Domain/Subdomain prefix filter (e.g. 'finance' or 'finance/treasury').",
                        },
                        "kb_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional list of KB IDs to export as a scoped KB -> OKF bundle.",
                        },
                        "include_evidence_passages": {
                            "type": "boolean",
                            "default": False,
                            "description": "Embeds ABAC-visible source vector passages and topic clusters in exported OKF Markdown pages.",
                        },
                        "include_shared": {
                            "type": "boolean",
                            "default": False,
                            "description": "Includes cross-tenant '__shared__' ontology concepts and entities in the exported bundle.",
                        },
                        "list_builtin_only": {"type": "boolean", "default": False},
                    },
                },
            },
        ]

    @staticmethod
    def list_resources_metadata() -> list[dict[str, Any]]:
        return [
            {
                "uri": "kg://fabric/health",
                "name": "fabric_health_and_capabilities",
                "mimeType": "application/json",
                "description": "Live health, PII engine status, and supported MCP capabilities",
            },
            {
                "uri": "kg://kbs/enterprise_default/registry",
                "name": "registered_vector_kbs_catalog",
                "mimeType": "application/json",
                "description": "Catalog of registered heterogeneous pgvector KBs and embedding dimensions",
            },
            {
                "uri": "kg://ontology/enterprise_default/tbox",
                "name": "tenant_compiled_tbox_json",
                "mimeType": "application/json",
                "description": "Compiled & aligned Enterprise Ontology (TBox classes, relations, synonyms)",
            },
            {
                "uri": "kg://ontology/enterprise_default/shapes.ttl",
                "name": "tenant_owl_shacl_turtle",
                "mimeType": "text/turtle",
                "description": "W3C OWL 2 / RDFS / SHACL Turtle (.ttl) ontology export",
            },
        ]

    @staticmethod
    def list_resource_templates_metadata() -> list[dict[str, Any]]:
        return [
            {
                "uriTemplate": "kg://kbs/{tenant_id}/registry",
                "name": "tenant_vector_kbs_registry",
                "mimeType": "application/json",
                "description": "List all registered pgvector KBs for any tenant_id",
            },
            {
                "uriTemplate": "kg://ontology/{tenant_id}/tbox",
                "name": "tenant_compiled_tbox",
                "mimeType": "application/json",
                "description": "Inspect the compiled TBox ontology for any tenant_id",
            },
            {
                "uriTemplate": "kg://ontology/{tenant_id}/shapes.ttl",
                "name": "tenant_owl_shacl_shapes",
                "mimeType": "text/turtle",
                "description": "Export W3C OWL 2 / SHACL Turtle (.ttl) for any tenant_id",
            },
        ]

    @staticmethod
    def list_prompts_metadata() -> list[dict[str, Any]]:
        return [
            {
                "name": "cross_kb_graphrag_investigator",
                "description": "Pre-populates 4-Path Hybrid GraphRAG context + Cross-KB bridges for multi-silo investigation",
                "arguments": [
                    {"name": "tenant_id", "required": False},
                    {"name": "query", "required": True},
                ],
            },
            {
                "name": "ontology_cypher_analyst",
                "description": "Injects the tenant's induced TBox classes/predicates to guide read-only OpenCypher generation",
                "arguments": [
                    {"name": "tenant_id", "required": False},
                    {"name": "question", "required": True},
                ],
            },
        ]

    async def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """The one way out for tool results, over HTTP and stdio: personal data and secrets are masked here."""
        return self.service.pii_redactor.mask(await self._run_tool(tool_name, arguments))

    async def _run_tool(self, tool_name: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        args = dict(arguments or {})
        principal = get_current_principal()
        if principal is not None:
            if tool_name in self._PLATFORM_ADMIN_TOOLS:
                self._enforcer.require_platform_admin(principal)
            elif tool_name in self._ADMIN_TOOLS:
                self._enforcer.require_role(principal, "admin")
            elif tool_name in self._WRITER_TOOLS:
                self._enforcer.require_role(principal, "writer")
            elif tool_name in enabled_tools():
                self._enforcer.require_role(principal, enabled_tools()[tool_name].role)
            req_tenant = str(args.get("tenant_id") or principal.tenant_id or "enterprise_default")
            args["tenant_id"] = self._enforcer.enforce_tenant(principal, req_tenant)
            # Enforce tenant isolation recursively on nested registrations & documents
            if isinstance(args.get("registrations"), list):
                sanitized_regs = []
                for item in args["registrations"]:
                    if isinstance(item, dict):
                        it = dict(item)
                        it["tenant_id"] = self._enforcer.enforce_tenant(
                            principal, str(it.get("tenant_id") or args["tenant_id"])
                        )
                        sanitized_regs.append(it)
                args["registrations"] = sanitized_regs
            if isinstance(args.get("documents"), list):
                sanitized_docs = []
                for item in args["documents"]:
                    if isinstance(item, dict):
                        it = dict(item)
                        it["tenant_id"] = self._enforcer.enforce_tenant(
                            principal, str(it.get("tenant_id") or args["tenant_id"])
                        )
                        sanitized_docs.append(it)
                args["documents"] = sanitized_docs
            tool = enabled_tools().get(tool_name)
            if (tool is not None and "caller_acl_groups" in tool.args.model_fields) or "caller_acl_groups" in args or tool_name in {
                "query_hybrid_graph_rag",
                "query_graph_rag",
                "search_concepts",
                "get_concept",
                "check_answerable",
                "search_vector_chunks",
                "discover_knowledge",
                "search_topic_clusters",
                "search_kg_entities",
                "traverse_entity_subgraph",
                "search_ppr_subgraph",
                "query_global_communities",
                "check_ontology_blast_radius",
                "get_ontology_proposals",
                "export_okf_bundle",
            }:
                raw_acls = args.get("caller_acl_groups")
                args["caller_acl_groups"] = self._enforcer.enforce_acl_groups(
                    principal, list(raw_acls) if isinstance(raw_acls, list) else None
                )

        if tool_name in enabled_tools():
            new_tool = enabled_tools()[tool_name]
            return await new_tool.run(self.service, new_tool.args(**args))

        if tool_name in {"query_hybrid_graph_rag", "query_graph_rag"}:
            if args.get("synthesize_with_llm") and principal is not None:
                self._enforcer.require_role(principal, "writer")
            clean_args = {k: v for k, v in args.items() if v is not None}
            res = await self.service.query_graph_rag(GraphRAGQueryRequest(**clean_args))
            return res.model_dump()

        if tool_name == "search_concepts":
            cards = await self.service.search_concepts(
                args.get("tenant_id") or "enterprise_default",
                str(args["query"]),
                caller_acl_groups=args.get("caller_acl_groups"),
                domain_filter=args.get("domain_filter"),
                top_k=max(1, min(int(args.get("top_k", 5)), 20)),
                include_drafts=bool(args.get("include_drafts", True)),
            )
            return {"concepts": [c.model_dump() for c in cards], "count": len(cards)}

        if tool_name == "get_concept":
            from .concept_writer import render_concept_markdown  # imports this package's version

            rec = await self.service.get_concept(
                args.get("tenant_id") or "enterprise_default",
                str(args["concept_id"]),
                caller_acl_groups=args.get("caller_acl_groups"),
            )
            if rec is None:
                return {"concept": None, "markdown": "", "error": "Concept not found."}
            return {
                "concept": rec.model_dump(mode="json"),
                "markdown": render_concept_markdown(rec),
                "error": None,
            }

        if tool_name == "check_answerable":
            res = await self.service.check_answerable(AnswerabilityCheckRequest(**args))
            return res.model_dump()

        if tool_name == "audit_kg_quality":
            report = await self.service.audit_kg_quality(
                tenant_id=args.get("tenant_id", "enterprise_default"),
                sample_size_faithfulness=int(args.get("sample_size_faithfulness", 25)),
                use_llm_judge=bool(args.get("use_llm_judge", False)),
            )
            return report.model_dump()

        if tool_name == "discover_knowledge":
            return await self.service.discover_knowledge(
                args["tenant_id"] if "tenant_id" in args else "enterprise_default",
                str(args["query"]),
                int(args.get("top_k", 5)),
                args.get("caller_acl_groups"),
            )

        if tool_name == "search_topic_clusters":
            clusters = await self.service.search_chunk_clusters(
                args.get("tenant_id", "enterprise_default"),
                str(args["query"]),
                int(args.get("top_k", 5)),
                args.get("kb_filter"),
                args.get("caller_acl_groups"),
                min(int(args.get("include_chunks", 0)), 20),
            )
            return {"clusters": clusters, "count": len(clusters)}

        if tool_name == "search_vector_chunks":
            chunks = await self.service.search_vector_chunks(ChunkSearchRequest(**args))
            return {"chunks": [c.model_dump() for c in chunks], "count": len(chunks)}

        if tool_name == "search_kg_entities":
            ents = await self.service.search_kg_entities(EntitySearchRequest(**args))
            return {"entities": [e.model_dump() for e in ents], "count": len(ents)}

        if tool_name == "traverse_entity_subgraph":
            sub = await self.service.traverse_entity_subgraph(SubgraphSearchRequest(**args))
            return sub.model_dump()

        if tool_name == "execute_readonly_opencypher":
            c_res = await self.service.execute_readonly_opencypher(ReadOnlyCypherSearchRequest(**args))
            return c_res.model_dump()

        if tool_name == "search_ppr_subgraph":
            p_res = await self.service.search_ppr_subgraph(PPRSearchRequest(**args))
            return p_res.model_dump()

        if tool_name == "query_global_communities":
            g_res = await self.service.query_global_communities(GlobalCommunitySearchRequest(**args))
            return g_res.model_dump()

        if tool_name == "register_vector_kbs":
            regs = [VectorKBRegistration.model_validate(r) for r in args.get("registrations", [])]
            cnt = await self.service.register_vector_kbs_batch(regs)
            out_reg: dict[str, Any] = {"registered_count": cnt}
            if args.get("sync_legacy") and regs:
                synced_total = 0
                failed_kbs: dict[str, str] = {}
                skipped_missing_acl: dict[str, int] = {}
                by_t: dict[str, list[str]] = {}
                for r in regs:
                    by_t.setdefault(r.tenant_id, []).append(r.kb_id)
                for tid_k, kids in by_t.items():
                    h_rep = await self.service.hydrate_from_registered_legacy_kbs(
                        tenant_id=tid_k, kb_ids=kids
                    )
                    synced_total += int(h_rep.hydrated) if hasattr(h_rep, "hydrated") else int(h_rep)
                    failed_kbs.update(getattr(h_rep, "failed_kbs", {}) or {})
                    skipped_missing_acl.update(getattr(h_rep, "skipped_missing_acl", {}) or {})
                out_reg["chunks_synced"] = synced_total
                out_reg["failed_kbs"] = failed_kbs
                out_reg["skipped_missing_acl"] = skipped_missing_acl
            return out_reg

        if tool_name == "ingest_raw_documents":
            docs = [RawDocumentInput.model_validate(d) for d in args.get("documents", [])]
            dim = int(args.get("native_kb_dim", 768))
            created = await self.service.ingest_raw_documents(docs, native_kb_dim=dim)
            return {"documents_ingested": len(docs), "chunks_created": len(created)}

        if tool_name == "induce_and_align_ontology":
            tenant_id = args.get("tenant_id", "enterprise_default")
            version = args.get("tbox_version", "1.0.0")
            _, report = await self.service.induce_and_align_ontology(
                tenant_id=tenant_id, tbox_version=version
            )
            return report.model_dump()

        if tool_name == "build_or_update_knowledge_graph":
            t_id = args.get("tenant_id", "enterprise_default")
            if args.get("reconcile_sagas_first"):
                await self.service.reconcile_build_sagas(tenant_id=t_id)
            report = await self.service.build_or_update_knowledge_graph(
                tenant_id=t_id,
                incremental=bool(args.get("incremental", True)),
                validate_shacl=bool(args.get("validate_shacl", True)),
                allow_dynamic_emergent=bool(args.get("allow_dynamic_emergent", True)),
                max_chunks=int(args["max_chunks"]) if args.get("max_chunks") is not None else 0,
                kb_ids=list(args["kb_ids"]) if isinstance(args.get("kb_ids"), list) else None,
                max_chunks_per_kb=(
                    int(args["max_chunks_per_kb"]) if args.get("max_chunks_per_kb") is not None else None
                ),
                idempotency_key=(
                    str(args["idempotency_key"]) if args.get("idempotency_key") else None
                ),
                extraction_version=(
                    str(args["extraction_version"]) if args.get("extraction_version") else None
                ),
                verifier_mode=(
                    str(args["verifier_mode"]) if args.get("verifier_mode") else None
                ),
                page_selection=(
                    str(args["page_selection"]) if args.get("page_selection") in ("scored", "all") else None  # type: ignore[arg-type]
                ),
                llm_budget=(
                    int(args["llm_budget"]) if args.get("llm_budget") is not None else None
                ),
                max_chunks_per_page=(
                    int(args["max_chunks_per_page"]) if args.get("max_chunks_per_page") is not None else 12
                ),
                scope=str(args.get("scope") or "all"),
            )
            return report.model_dump()

        if tool_name == "promote_quarantined_ontology":
            return await self.service.promote_quarantined_ontology_concepts(
                tenant_id=args.get("tenant_id", "enterprise_default"),
                min_confidence=float(args.get("min_confidence", 0.80)),
            )

        if tool_name == "review_ontology_concept":
            return await self.service.review_ontology_concept(
                OntologyConceptReviewRequest(**args)
            )

        if tool_name == "ingest_data_platform_catalog":
            report = await self.service.ingest_data_platform_catalog(
                CatalogIngestionRequest.model_validate(args)
            )
            return report.model_dump()

        if tool_name == "induce_ontology_from_schema":
            res = await self.service.induce_ontology_from_schema(
                SchemaOntologyInductionRequest.model_validate(args)
            )
            return res.model_dump()

        if tool_name == "check_ontology_blast_radius":
            rep = await self.service.compute_ontology_blast_radius(
                OntologyBlastRadiusRequest.model_validate(args)
            )
            return rep.model_dump()

        if tool_name == "propose_ontology_changes":
            tenant_id = args.get("tenant_id", "enterprise_default")
            proposal_id = args.get("proposal_id")
            raw_edits = args.get("edits")
            parsed_edits = (
                OntologyProposalEdits.model_validate(raw_edits)
                if isinstance(raw_edits, dict)
                else None
            )
            if proposal_id:
                return await self.service.comment_on_ontology_proposal(
                    proposal_id=str(proposal_id),
                    request=CommentOntologyProposalRequest(
                        tenant_id=tenant_id,
                        comment=str(args.get("comment") or "Agent revision"),
                        target_concept=args.get("target_concept"),
                        auto_apply_comment=True,
                        edits=parsed_edits,
                    ),
                )
            prop = await self.service.create_ontology_proposal(
                CreateOntologyProposalRequest(
                    tenant_id=tenant_id,
                    title=str(args.get("title") or "Agent Ontology Proposal"),
                    description=str(args.get("description") or ""),
                    induce_from_kbs=bool(args.get("induce_from_kbs", False)),
                    kb_ids=args.get("kb_ids") or None,
                    edits=parsed_edits or OntologyProposalEdits(),
                )
            )
            # The writer that created the branch gets its diff back directly (no separate reader gate).
            live_tbox = await self.service.load_or_get_tbox(prop.tenant_id)
            diff = compute_tbox_diff(live_tbox, prop)
            return {"proposal": prop.model_dump(), "diff": diff.model_dump()}

        if tool_name == "ingest_data_contract":
            rep = await self.service.ingest_data_contract(
                DataContractIngestionRequest.model_validate(args)
            )
            return rep.model_dump()

        if tool_name == "get_ontology_proposals":
            tenant_id = args.get("tenant_id", "enterprise_default")
            acls = args.get("caller_acl_groups")
            if not args.get("proposal_id"):
                props = await self.service.list_ontology_proposals(tenant_id, args.get("status"), acls)
                return {"proposals": [p.model_dump() for p in props]}
            pid = str(args["proposal_id"])
            prop = await self.service.get_ontology_proposal(tenant_id, pid, acls)
            if prop is None:
                raise KeyError(f"Ontology proposal not found: {pid}")
            diff = await self.service.get_ontology_proposal_diff(tenant_id, pid, acls)
            return {"proposal": prop.model_dump(), "diff": diff.model_dump()}

        if tool_name == "merge_ontology_proposal":
            pid = str(args.pop("proposal_id"))
            return await self.service.merge_ontology_proposal(
                pid, MergeOntologyProposalRequest.model_validate({k: v for k, v in args.items() if v is not None})
            )

        if tool_name == "close_ontology_proposal":
            prop = await self.service.close_ontology_proposal(
                args.get("tenant_id", "enterprise_default"), str(args["proposal_id"]), str(args.get("reason") or "")
            )
            return prop.model_dump()

        if tool_name == "ingest_okf_bundle":
            rep = await self.service.ingest_okf_bundle(
                OKFBundleIngestionRequest.model_validate({k: v for k, v in args.items() if v is not None})
            )
            return rep.model_dump()

        if tool_name == "export_okf_bundle":
            if args.get("list_builtin_only"):
                return {"builtin_bundles": self.service.list_builtin_okf_bundles()}
            raw_kb_ids = args.get("kb_ids")
            parsed_kb_ids = [str(k) for k in raw_kb_ids if str(k).strip()] if isinstance(raw_kb_ids, list) else None
            bundle = await self.service.export_ontology_okf_bundle(
                tenant_id=args.get("tenant_id", "enterprise_default"),
                caller_acl_groups=args.get("caller_acl_groups"),
                kb_ids=parsed_kb_ids,
                domain_prefix=str(args["domain_prefix"]) if args.get("domain_prefix") else None,
                include_evidence_passages=bool(args.get("include_evidence_passages", False)),
                include_shared=bool(args.get("include_shared", False)),
            )
            return bundle.model_dump()

        raise ValueError(f"Unknown MCP tool: {tool_name}")

    async def read_resource(self, uri: str) -> dict[str, Any]:
        return self.service.pii_redactor.mask(await self._read_resource(uri))

    async def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "kg://fabric/health":
            return {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(
                    {
                        "status": "healthy",
                        "service": "enterprise-kg-ontology-fabric",
                        "pii_engine": self.service.pii_redactor.engine_name,
                        "mcp_tools_count": len(self.list_tools_metadata()),
                    }
                ),
            }

        m_reg = re.match(r"^kg://kbs/([^/]+)/registry$", uri)
        if m_reg:
            tenant_id = self._enforcer.enforce_tenant(get_current_principal(), m_reg.group(1))
            kbs = await self.service.list_registered_kbs_paginated(tenant_id=tenant_id, limit=500)
            return {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps([k.model_dump() for k in kbs]),
            }

        m_tbox = re.match(r"^kg://ontology/([^/]+)/tbox$", uri)
        if m_tbox:
            tenant_id = self._enforcer.enforce_tenant(get_current_principal(), m_tbox.group(1))
            tbox = await self.service.visible_tbox(tenant_id)
            return {
                "uri": uri,
                "mimeType": "application/json",
                "text": json.dumps(tbox.model_dump()),
            }

        m_ttl = re.match(r"^kg://ontology/([^/]+)/shapes\.ttl$", uri)
        if m_ttl:
            tenant_id = self._enforcer.enforce_tenant(get_current_principal(), m_ttl.group(1))
            return {
                "uri": uri,
                "mimeType": "text/turtle",
                "text": OWLSHACLCompiler.export_turtle(await self.service.visible_tbox(tenant_id)),
            }

        raise ValueError(f"Unknown MCP resource URI: {uri}")

    async def get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.service.pii_redactor.mask(await self._get_prompt(name, arguments))

    async def _get_prompt(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        args = arguments or {}
        tenant_id = self._enforcer.enforce_tenant(
            get_current_principal(), args.get("tenant_id", "enterprise_default")
        )

        if name == "cross_kb_graphrag_investigator":
            query = args.get("query", "")
            rag = await self.service.query_graph_rag(
                GraphRAGQueryRequest(tenant_id=tenant_id, query=query, max_graph_hops=3)
            )
            return {
                "description": "Cross-KB Hybrid GraphRAG context with multi-hop lineage",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"You are an Enterprise Cross-KB GraphRAG Investigator.\n"
                                f"Question: {query}\n\n"
                                f"Cross-KB Bridge Entities: {rag.cross_kb_bridge_entities}\n"
                                f"Contributing KBs: {rag.provenance_kbs_contributing}\n\n"
                                f"Retrieved Evidence:\n{rag.synthesized_answer}"
                            ),
                        },
                    }
                ],
            }

        if name == "ontology_cypher_analyst":
            question = args.get("question", "")
            tbox = await self.service.visible_tbox(tenant_id)
            classes_list = list(tbox.classes.keys())
            rels_list = list(tbox.relations.keys())
            return {
                "description": "Ontology-grounded OpenCypher query synthesis prompt",
                "messages": [
                    {
                        "role": "user",
                        "content": {
                            "type": "text",
                            "text": (
                                f"Write a read-only OpenCypher query for tenant '{tenant_id}' using "
                                f"Labels `:Entity` and Relationship `:KG_RELATION` (`r.predicate`, `r.t_invalid = 'ACTIVE'`).\n"
                                f"Approved Ontology Classes: {classes_list}\n"
                                f"Approved Ontology Predicates: {rels_list}\n"
                                f"User Question: {question}"
                            ),
                        },
                    }
                ],
            }

        raise ValueError(f"Unknown MCP prompt: {name}")

    async def _tool_result(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """A failed call is a result the model can read and correct, not a broken connection."""
        try:
            structured = await self.call_tool(name, args)
        except Exception as exc:
            if isinstance(exc, (HTTPException, PermissionError)) or str(exc).startswith("Unknown MCP tool"):
                raise  # refused, or no such tool: nothing the model could correct
            if isinstance(exc, (ValueError, KeyError)):
                text = str(exc)
            else:
                logger.exception("MCP tool %s failed", name)
                text = f"{name} failed on the server. Try again later."
            return {"content": [{"type": "text", "text": text}], "isError": True}
        return {
            "content": [{"type": "text", "text": json.dumps(structured)}],
            "structuredContent": structured,
            "isError": False,
        }

    async def handle_jsonrpc(
        self,
        payload: dict[str, Any],
        protocol_version_header: str | None = None,
        context_only: bool = False,
    ) -> dict[str, Any]:
        req_id = payload.get("id")
        method = payload.get("method", "")
        params = payload.get("params") or {}
        negotiated_version = (
            protocol_version_header
            if protocol_version_header in self.SUPPORTED_VERSIONS
            else "2025-11-25"
        )

        try:
            if method == "initialize":
                client_ver = params.get("protocolVersion")
                ver = client_ver if client_ver in self.SUPPORTED_VERSIONS else negotiated_version
                result = {
                    "protocolVersion": ver,
                    "serverInfo": {
                        "name": "enterprise-kg-ontology-fabric",
                        "version": _MCP_SERVER_VERSION,
                    },
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                        "prompts": {"listChanged": False},
                    },
                }
            elif method in ("ping", "notifications/initialized"):
                result = {}
            elif method == "tools/list":
                result = {"tools": self.list_context_tools_metadata() if context_only else self.list_tools_metadata()}
            elif method == "tools/call":
                t_name = params.get("name", "")
                t_args = params.get("arguments") or {}
                if context_only:
                    if t_name not in self.CONTEXT_TOOLS:
                        raise ValueError(f"Unknown tool: {t_name}")
                    t_args = {k: v for k, v in t_args.items() if k not in self._IDENTITY_ARGS}
                result = await self._tool_result(t_name, t_args)
            elif method == "resources/list":
                result = {"resources": self.list_resources_metadata()}
            elif method == "resources/templates/list":
                result = {"resourceTemplates": self.list_resource_templates_metadata()}
            elif method == "resources/read":
                uri = params.get("uri", "")
                contents = await self.read_resource(uri)
                result = {"contents": [contents]}
            elif method == "prompts/list":
                result = {"prompts": self.list_prompts_metadata()}
            elif method == "prompts/get":
                p_name = params.get("name", "")
                p_args = params.get("arguments") or {}
                result = await self.get_prompt(p_name, p_args)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }


def create_fastmcp_server(service: EnterpriseKGOntologyService | None = None) -> Any:
    """
    Creates an official MCP SDK server instance (`MCPServer` on `mcp>=2.0`, `FastMCP` on `mcp 1.x`)
    for `stdio` or `sse` transport (compatible with Claude Desktop, Cursor, Windsurf, and Google Antigravity).
    """
    try:
        from mcp.server.mcpserver import MCPServer as _MCPServerCls
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _MCPServerCls  # type: ignore[no-redef]

    svc = service or EnterpriseKGOntologyService()
    mcp_engine = KGFabricMcpServer(svc)
    fastmcp = _MCPServerCls("enterprise-kg-ontology-fabric")

    register_fastmcp(fastmcp, mcp_engine.call_tool)

    @fastmcp.tool()
    async def query_hybrid_graph_rag(
        query: str,
        tenant_id: str = "enterprise_default",
        max_graph_hops: int = 2,
        top_k_chunks: int = 6,
        use_adaptive_routing: bool = True,
        synthesize_with_llm: bool = False,
        kb_filter: list[str] | None = None,
        domain_filter: list[str] | None = None,
        as_of_iso: str | None = None,
    ) -> dict[str, Any]:
        """Executes the 4-Path Hybrid GraphRAG pipeline across all pgvector KBs and Neo4j/Neptune."""
        return await mcp_engine.call_tool(
            "query_hybrid_graph_rag",
            {
                "tenant_id": tenant_id,
                "query": query,
                "max_graph_hops": max_graph_hops,
                "top_k_chunks": top_k_chunks,
                "use_adaptive_routing": use_adaptive_routing,
                "synthesize_with_llm": synthesize_with_llm,
                "kb_filter": kb_filter,
                "domain_filter": domain_filter,
                "as_of_iso": as_of_iso,
            },
        )

    @fastmcp.tool()
    async def search_concepts(
        query: str,
        tenant_id: str = "enterprise_default",
        top_k: int = 5,
        domain_filter: list[str] | None = None,
        include_drafts: bool = True,
    ) -> dict[str, Any]:
        """Finds business concepts (definitions, metrics, policies, runbooks, systems) as short cards."""
        return await mcp_engine.call_tool(
            "search_concepts",
            {
                "tenant_id": tenant_id,
                "query": query,
                "top_k": top_k,
                "domain_filter": domain_filter,
                "include_drafts": include_drafts,
            },
        )

    @fastmcp.tool()
    async def get_concept(
        concept_id: str,
        tenant_id: str = "enterprise_default",
    ) -> dict[str, Any]:
        """Opens one concept from search_concepts with every cited claim and source."""
        return await mcp_engine.call_tool(
            "get_concept", {"tenant_id": tenant_id, "concept_id": concept_id}
        )

    @fastmcp.tool()
    async def discover_knowledge(
        query: str,
        tenant_id: str = "enterprise_default",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Start here: topics, entities, passages and the KBs that hold them for one question."""
        return await mcp_engine.call_tool(
            "discover_knowledge", {"tenant_id": tenant_id, "query": query, "top_k": top_k}
        )

    @fastmcp.tool()
    async def search_topic_clusters(
        query: str,
        tenant_id: str = "enterprise_default",
        top_k: int = 5,
        include_chunks: int = 0,
    ) -> dict[str, Any]:
        """Topic-level search over clusters of related passages (labels, summaries, passage references)."""
        return await mcp_engine.call_tool(
            "search_topic_clusters",
            {"tenant_id": tenant_id, "query": query, "top_k": top_k, "include_chunks": include_chunks},
        )

    @fastmcp.tool()
    async def search_vector_chunks(
        query: str,
        tenant_id: str = "enterprise_default",
        top_k: int = 6,
    ) -> dict[str, Any]:
        """Granular Multi-KB pgvector + BM25 RRF chunk search."""
        return await mcp_engine.call_tool(
            "search_vector_chunks", {"tenant_id": tenant_id, "query": query, "top_k": top_k}
        )

    @fastmcp.tool()
    async def search_kg_entities(
        query: str,
        tenant_id: str = "enterprise_default",
        ontology_class_filter: str | None = None,
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Granular Knowledge Graph entity resolution & cross-KB provenance search."""
        return await mcp_engine.call_tool(
            "search_kg_entities",
            {
                "tenant_id": tenant_id,
                "query": query,
                "ontology_class_filter": ontology_class_filter,
                "top_k": top_k,
            },
        )

    @fastmcp.tool()
    async def traverse_entity_subgraph(
        seed_entities: list[str],
        tenant_id: str = "enterprise_default",
        max_hops: int = 2,
        as_of_iso: str | None = None,
    ) -> dict[str, Any]:
        """Granular K-hop bi-temporal subgraph expansion around specific entities."""
        return await mcp_engine.call_tool(
            "traverse_entity_subgraph",
            {
                "tenant_id": tenant_id,
                "seed_entities": seed_entities,
                "max_hops": max_hops,
                "as_of_iso": as_of_iso,
            },
        )

    @fastmcp.tool()
    async def execute_readonly_opencypher(
        cypher_query: str,
        tenant_id: str = "enterprise_default",
    ) -> dict[str, Any]:
        """Guarded read-only OpenCypher execution against Neo4j or Amazon Neptune."""
        return await mcp_engine.call_tool(
            "execute_readonly_opencypher",
            {"tenant_id": tenant_id, "cypher_query": cypher_query},
        )

    @fastmcp.tool()
    async def search_ppr_subgraph(
        seed_entities: list[str],
        tenant_id: str = "enterprise_default",
        top_k_facts: int = 15,
        alpha: float = 0.85,
        as_of_iso: str | None = None,
    ) -> dict[str, Any]:
        """HippoRAG 2 Personalized PageRank hub-damped subgraph retrieval."""
        return await mcp_engine.call_tool(
            "search_ppr_subgraph",
            {
                "tenant_id": tenant_id,
                "seed_entities": seed_entities,
                "top_k_facts": top_k_facts,
                "alpha": alpha,
                "as_of_iso": as_of_iso,
            },
        )

    @fastmcp.tool()
    async def query_global_communities(
        query: str,
        tenant_id: str = "enterprise_default",
        top_k_communities: int = 4,
    ) -> dict[str, Any]:
        """Microsoft GraphRAG Leiden/Louvain Global Sensemaking over persisted communities."""
        return await mcp_engine.call_tool(
            "query_global_communities",
            {
                "tenant_id": tenant_id,
                "query": query,
                "top_k_communities": top_k_communities,
            },
        )

    @fastmcp.tool()
    async def check_answerable(
        query: str,
        tenant_id: str = "enterprise_default",
    ) -> dict[str, Any]:
        """Pre-flight ontology & multi-KB coverage check (ANSWERABLE | PARTIAL | UNANSWERABLE)."""
        return await mcp_engine.call_tool(
            "check_answerable", {"tenant_id": tenant_id, "query": query}
        )

    @fastmcp.tool()
    async def audit_kg_quality(
        tenant_id: str = "enterprise_default",
        sample_size_faithfulness: int = 25,
        use_llm_judge: bool = False,
    ) -> dict[str, Any]:
        """Runs the 4-dimension Ontology & Knowledge Graph Quality Scorecard."""
        return await mcp_engine.call_tool(
            "audit_kg_quality",
            {
                "tenant_id": tenant_id,
                "sample_size_faithfulness": sample_size_faithfulness,
                "use_llm_judge": use_llm_judge,
            },
        )

    @fastmcp.tool()
    async def register_vector_kbs(
        registrations: list[dict[str, Any]],
        sync_legacy: bool = False,
    ) -> dict[str, Any]:
        """Registers one or more vector KBs in the tenant federation registry (optionally syncing legacy KB pointers)."""
        return await mcp_engine.call_tool(
            "register_vector_kbs",
            {"registrations": registrations, "sync_legacy": sync_legacy},
        )

    @fastmcp.tool()
    async def ingest_raw_documents(
        documents: list[dict[str, Any]],
        native_kb_dim: int = 768,
    ) -> dict[str, Any]:
        """Ingests raw enterprise documents with hierarchical chunking."""
        return await mcp_engine.call_tool(
            "ingest_raw_documents",
            {"documents": documents, "native_kb_dim": native_kb_dim},
        )

    @fastmcp.tool()
    async def induce_and_align_ontology(
        tenant_id: str = "enterprise_default",
        tbox_version: str = "1.0.0",
    ) -> dict[str, Any]:
        """Induces and aligns the tenant's unified TBox ontology across registered KBs."""
        return await mcp_engine.call_tool(
            "induce_and_align_ontology",
            {"tenant_id": tenant_id, "tbox_version": tbox_version},
        )

    @fastmcp.tool()
    async def build_or_update_knowledge_graph(
        tenant_id: str = "enterprise_default",
        incremental: bool = True,
        validate_shacl: bool = True,
        allow_dynamic_emergent: bool = True,
        kb_ids: list[str] | None = None,
        max_chunks: int | None = None,
        max_chunks_per_kb: int | None = None,
        idempotency_key: str | None = None,
        extraction_version: str | None = None,
        verifier_mode: str | None = None,
        page_selection: str | None = None,
        llm_budget: int | None = None,
        max_chunks_per_page: int = 12,
        scope: str = "all",
        reconcile_sagas_first: bool = False,
    ) -> dict[str, Any]:
        """Builds or incrementally updates the tenant's Knowledge Graph via durable cross-store sagas."""
        return await mcp_engine.call_tool(
            "build_or_update_knowledge_graph",
            {
                "tenant_id": tenant_id,
                "incremental": incremental,
                "validate_shacl": validate_shacl,
                "allow_dynamic_emergent": allow_dynamic_emergent,
                "kb_ids": kb_ids,
                "max_chunks": max_chunks,
                "max_chunks_per_kb": max_chunks_per_kb,
                "idempotency_key": idempotency_key,
                "extraction_version": extraction_version,
                "verifier_mode": verifier_mode,
                "page_selection": page_selection,
                "llm_budget": llm_budget,
                "max_chunks_per_page": max_chunks_per_page,
                "scope": scope,
                "reconcile_sagas_first": reconcile_sagas_first,
            },
        )

    @fastmcp.tool()
    async def promote_quarantined_ontology(
        tenant_id: str = "enterprise_default",
        min_confidence: float = 0.80,
    ) -> dict[str, Any]:
        """Promotes high-confidence quarantined ontology concepts into APPROVED status."""
        return await mcp_engine.call_tool(
            "promote_quarantined_ontology",
            {"tenant_id": tenant_id, "min_confidence": min_confidence},
        )

    @fastmcp.tool()
    async def review_ontology_concept(
        concept_kind: str,
        concept_name: str,
        action: str,
        tenant_id: str = "enterprise_default",
        target_name: str | None = None,
        reason: str = "",
    ) -> dict[str, Any]:
        """Per-concept ontology review: approve, reject, or merge a specific class/relation with audit log."""
        return await mcp_engine.call_tool(
            "review_ontology_concept",
            {
                "tenant_id": tenant_id,
                "concept_kind": concept_kind,
                "concept_name": concept_name,
                "action": action,
                "target_name": target_name,
                "reason": reason,
            },
        )

    @fastmcp.tool()
    async def ingest_data_platform_catalog(
        tables: list[dict[str, Any]],
        tenant_id: str = "enterprise_default",
        kb_id: str = "kb_data_catalog",
        platform: str = "databricks",
        default_acl_groups: list[str] | None = None,
        auto_build_graph: bool = True,
        native_kb_dim: int = 384,
    ) -> dict[str, Any]:
        """Ingests Databricks Unity Catalog, Snowflake, or dbt metadata into the unified TBox & Knowledge Graph."""
        return await mcp_engine.call_tool(
            "ingest_data_platform_catalog",
            {
                "tenant_id": tenant_id,
                "kb_id": kb_id,
                "platform": platform,
                "tables": tables,
                "default_acl_groups": default_acl_groups or ["public"],
                "auto_build_graph": auto_build_graph,
                "native_kb_dim": native_kb_dim,
            },
        )

    @fastmcp.tool()
    async def induce_ontology_from_schema(
        tables: list[dict[str, Any]],
        tenant_id: str = "enterprise_default",
        kb_id: str = "kb_schema_ontology",
        platform: str = "databricks",
        semantic_models: list[dict[str, Any]] | None = None,
        include_staging_tables: bool = False,
        infer_implicit_foreign_keys: bool = True,
        quarantine_novel_concepts: bool = False,
        auto_build_graph: bool = True,
    ) -> dict[str, Any]:
        """Bootstraps domain OWL classes and semantic FK relations directly from warehouse/DB table schemas."""
        return await mcp_engine.call_tool(
            "induce_ontology_from_schema",
            {
                "tenant_id": tenant_id,
                "kb_id": kb_id,
                "platform": platform,
                "tables": tables,
                "semantic_models": semantic_models or [],
                "include_staging_tables": include_staging_tables,
                "infer_implicit_foreign_keys": infer_implicit_foreign_keys,
                "quarantine_novel_concepts": quarantine_novel_concepts,
                "auto_build_graph": auto_build_graph,
            },
        )

    @fastmcp.tool()
    async def check_ontology_blast_radius(
        concept_kind: str,
        concept_name: str,
        tenant_id: str = "enterprise_default",
        proposed_action: str = "deprecate",
        target_name: str | None = None,
    ) -> dict[str, Any]:
        """Checks physical DataTables, DataColumns, DataContracts, OwnerTeams, and KG nodes/edges affected by an ontology change."""
        return await mcp_engine.call_tool(
            "check_ontology_blast_radius",
            {
                "tenant_id": tenant_id,
                "concept_kind": concept_kind,
                "concept_name": concept_name,
                "proposed_action": proposed_action,
                "target_name": target_name,
            },
        )

    @fastmcp.tool()
    async def propose_ontology_changes(
        tenant_id: str = "enterprise_default",
        proposal_id: str | None = None,
        title: str = "Agent Ontology Proposal",
        description: str = "",
        induce_from_kbs: bool = False,
        kb_ids: list[str] | None = None,
        comment: str | None = None,
        target_concept: str | None = None,
        edits: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Creates or revises an isolated draft ontology proposal branch and returns its visual TBox diff."""
        return await mcp_engine.call_tool(
            "propose_ontology_changes",
            {
                "tenant_id": tenant_id,
                "proposal_id": proposal_id,
                "title": title,
                "description": description,
                "induce_from_kbs": induce_from_kbs,
                "kb_ids": kb_ids,
                "comment": comment,
                "target_concept": target_concept,
                "edits": edits,
            },
        )

    @fastmcp.tool()
    async def ingest_data_contract(
        tenant_id: str = "enterprise_default",
        kb_id: str = "kb_data_contracts",
        contract_format: str = "auto",
        yaml_text: str | None = None,
        payload: dict[str, Any] | None = None,
        stage_as_proposal: bool = True,
        proposal_title: str = "",
        default_acl_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        """Ingests an Open Data Contract Standard (ODCS v3) or Open Semantic Interchange (OSI v1.0) YAML/JSON contract."""
        return await mcp_engine.call_tool(
            "ingest_data_contract",
            {
                "tenant_id": tenant_id,
                "kb_id": kb_id,
                "contract_format": contract_format,
                "yaml_text": yaml_text,
                "payload": payload,
                "stage_as_proposal": stage_as_proposal,
                "proposal_title": proposal_title,
                "default_acl_groups": default_acl_groups or ["public"],
            },
        )

    @fastmcp.tool()
    async def get_ontology_proposals(
        tenant_id: str = "enterprise_default",
        proposal_id: str | None = None,
        status: str | None = None,
    ) -> dict[str, Any]:
        """Lists ontology proposals, or returns one proposal with its diff against the live ontology."""
        return await mcp_engine.call_tool(
            "get_ontology_proposals", {"tenant_id": tenant_id, "proposal_id": proposal_id, "status": status}
        )

    @fastmcp.tool()
    async def merge_ontology_proposal(
        proposal_id: str,
        tenant_id: str = "enterprise_default",
        reason: str = "",
        relink_classes: dict[str, str] | None = None,
        relink_relations: dict[str, str] | None = None,
        force: bool = False,
    ) -> dict[str, Any]:
        """Admin: merges an ontology proposal into the live ontology (or retries its staged document ingest)."""
        return await mcp_engine.call_tool(
            "merge_ontology_proposal",
            {
                "tenant_id": tenant_id,
                "proposal_id": proposal_id,
                "reason": reason,
                "relink_classes": relink_classes,
                "relink_relations": relink_relations,
                "force": force,
            },
        )

    @fastmcp.tool()
    async def close_ontology_proposal(
        proposal_id: str, tenant_id: str = "enterprise_default", reason: str = ""
    ) -> dict[str, Any]:
        """Closes an open ontology proposal without merging it."""
        return await mcp_engine.call_tool(
            "close_ontology_proposal", {"tenant_id": tenant_id, "proposal_id": proposal_id, "reason": reason}
        )

    @fastmcp.tool()
    async def ingest_okf_bundle(
        tenant_id: str = "enterprise_default",
        kb_id: str = "kb_okf_bundle",
        bundle_id: str = "",
        files: dict[str, str] | None = None,
        zip_base64: str | None = None,
        builtin_bundle: str | None = None,
        stage_as_proposal: bool = True,
        proposal_title: str = "",
        quarantine_unverified_generated: bool = True,
        default_acl_groups: list[str] | None = None,
    ) -> dict[str, Any]:
        """Ingests an Open Knowledge Format (OKF v0.2/v0.3) Markdown bundle (`files`, `zip_base64`, or `builtin_bundle`)."""
        return await mcp_engine.call_tool(
            "ingest_okf_bundle",
            {
                "tenant_id": tenant_id,
                "kb_id": kb_id,
                "bundle_id": bundle_id,
                "files": files,
                "zip_base64": zip_base64,
                "builtin_bundle": builtin_bundle,
                "stage_as_proposal": stage_as_proposal,
                "proposal_title": proposal_title,
                "quarantine_unverified_generated": quarantine_unverified_generated,
                "default_acl_groups": default_acl_groups or ["public"],
            },
        )

    @fastmcp.tool()
    async def export_okf_bundle(
        tenant_id: str = "enterprise_default",
        domain_prefix: str | None = None,
        kb_ids: list[str] | None = None,
        include_evidence_passages: bool = False,
        include_shared: bool = False,
        list_builtin_only: bool = False,
    ) -> dict[str, Any]:
        """Exports the tenant's ABAC-visible ontology & knowledge graph as an OKF v0.2 Markdown bundle."""
        return await mcp_engine.call_tool(
            "export_okf_bundle",
            {
                "tenant_id": tenant_id,
                "domain_prefix": domain_prefix,
                "kb_ids": kb_ids,
                "include_evidence_passages": include_evidence_passages,
                "include_shared": include_shared,
                "list_builtin_only": list_builtin_only,
            },
        )

    return fastmcp
