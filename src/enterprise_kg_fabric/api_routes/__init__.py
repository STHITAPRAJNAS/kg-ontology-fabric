from .governance_routes import register_governance_routes
from .ingestion_routes import register_ingestion_and_build_routes
from .ops_and_mcp_routes import register_ops_and_mcp_routes
from .query_routes import register_query_and_retrieval_routes

__all__ = [
    "register_governance_routes",
    "register_ingestion_and_build_routes",
    "register_ops_and_mcp_routes",
    "register_query_and_retrieval_routes",
]
