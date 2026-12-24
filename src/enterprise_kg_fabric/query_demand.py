"""Turns questions that no concept answered into a demand signal for the page scorer (Task 19)."""
from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING

from .models import GraphRAGQueryRequest, GraphRAGQueryResponse, QueryMissRecord

if TYPE_CHECKING:
    from .adapters.pgvector_store import PgVectorStorePort
    from .page_assembler import PageRecord

# One agent in a loop must not be able to promote a page
MIN_DEMAND_CALLERS = 3


REPORTED_HELPFUL = "reported_helpful"
REPORTED_UNHELPFUL = "reported_not_helpful"


def caller_hash(tenant_id: str, caller: str) -> str:
    return hashlib.sha256(f"{tenant_id}|{caller}".encode()).hexdigest()[:24]


def miss_logging_enabled() -> bool:
    return os.getenv("KG_FABRIC_LOG_QUERY_MISSES", "true").strip().lower() not in {"0", "false", "no", "off"}


def miss_retention_days() -> int:
    return max(0, int(os.getenv("KG_FABRIC_QUERY_MISS_RETENTION_DAYS", "90")))


async def demanded_pages(
    vector_store: PgVectorStorePort, tenant_id: str, pages: Iterable[PageRecord]
) -> dict[tuple[str, str], int]:
    """Pages at least `MIN_DEMAND_CALLERS` different callers needed, with the number of callers."""
    callers = await vector_store.list_miss_callers(tenant_id)
    if not callers:
        return {}
    out: dict[tuple[str, str], int] = {}
    for page in pages:
        who = set().union(*(callers.get((page.kb_id, cid), set()) for cid in page.chunk_ids))
        if len(who) >= MIN_DEMAND_CALLERS:
            out[(page.kb_id, page.page_id)] = len(who)
    return out


def build_query_miss(
    request: GraphRAGQueryRequest,
    response: GraphRAGQueryResponse,
    *,
    caller: str,
    scrub: Callable[[str], str],
) -> QueryMissRecord:
    chunks = [e for e in response.evidence if e.kind == "chunk" and e.citations]
    return QueryMissRecord(
        miss_id=uuid.uuid4().hex,
        tenant_id=request.tenant_id,
        question=scrub(request.query)[:1000],
        caller_hash=caller_hash(request.tenant_id, caller),
        domain=chunks[0].domain_path if chunks else ",".join(request.domain_filter or []),
        route=response.route_taken.value,
        fallback_reason=response.fallback_reason,
        # Only the best passage earns demand: the others were merely nearby
        chunk_keys=[f"{e.citations[0].kb_id}::{e.citations[0].chunk_id}" for e in chunks[:1]],
        acl_groups=request.caller_acl_groups,
    )
