"""
First live check of Claude on Amazon Bedrock, with invented text and a hard limit on calls.

    AWS_REGION=us-east-1 python examples/bedrock_smoke.py          # shows the settings, calls nothing
    AWS_REGION=us-east-1 python examples/bedrock_smoke.py --yes    # at most 15 requests

Credentials come from the normal AWS chain (role, SSO profile). The model is KG_FABRIC_LLM_MODEL.
Exit code 0: facts were found, checked, and the prompt cache was used.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

from enterprise_kg_fabric.core_relations import add_core_relations
from enterprise_kg_fabric.llm_claude import ClaudeError
from enterprise_kg_fabric.llm_extractor import ExtractionUnavailableError, StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import (
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyRelationDef,
    UpperOntologyCategory,
    VectorChunkRecord,
)

MAX_REQUESTS = 15
KINDS = (
    "Service Database Queue Team Metric Policy Runbook Incident Region Cluster Dashboard Contract Vendor Fee Report "
    "Alert Schedule Ledger Gateway Certificate"
).split()
PASSAGES = [
    "The settlement engine writes every entry to ledger-db. The Payments Core team owns the settlement engine.",
    "The payout service depends on the settlement engine. The Treasury team owns the payout service.",
    "The refund worker does not depend on ledger-db. It reads from refund-queue, and the refund worker depends on refund-queue.",
]


class Limited:
    """Passes requests on until the limit is reached. The SDK's own retries are off, so each one counts."""

    def __init__(self, messages: Any) -> None:
        self.messages = messages
        self.sent = 0

    def create(self, **request: Any) -> Any:
        if self.sent >= MAX_REQUESTS:
            raise ClaudeError(f"The limit of {MAX_REQUESTS} requests is reached.")
        self.sent += 1
        return self.messages.create(**request)


def main(args: list[str]) -> int:
    try:
        llm = StructuredLLMExtractorAdapter(provider="bedrock", use_live_llm=True)
        caller = llm._claude_caller()
        print(f"model {caller.model}, region {caller.region}, effort {caller.effort}, at most {caller.max_tokens} output tokens")
        if "--yes" not in args:
            print(f"Nothing was sent. Add --yes to send at most {MAX_REQUESTS} requests with invented text.")
            return 0
        client = caller.client.with_options(max_retries=0)
        client.api_key = None
    except ClaudeError as exc:
        print("SETUP:", exc)
        return 2
    limited = Limited(client.messages)
    caller._client = SimpleNamespace(messages=limited)

    tbox = EnterpriseCompiledTBox(
        tenant_id="smoke",
        classes={
            k: OntologyClassDef(
                class_name=k,
                upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                description=f"One {k.lower()} that people in the company call by its own name, not {k.lower()}s in general or a group of them.",
            )
            for k in KINDS
        },
        relations={
            "DEPENDS_ON": OntologyRelationDef(predicate="DEPENDS_ON", description="The first cannot work without the second."),
            "WRITES_TO": OntologyRelationDef(predicate="WRITES_TO", description="The first stores data in the second."),
            "OWNS": OntologyRelationDef(predicate="OWNS", description="The team is responsible for the second."),
        },
    )
    facts = 0
    add_core_relations(tbox)  # as in every build: the fixed first part is then long enough for the cache
    for i, text in enumerate(PASSAGES):
        try:
            res = llm.extract_from_chunk(VectorChunkRecord(chunk_id=f"s{i}", kb_id="smoke", doc_id="smoke", text=text), tbox)
        except ExtractionUnavailableError as exc:
            print("FAILED:", exc)
            return 1
        facts += len(res.triples)
        for t in res.triples:
            print(f"  accepted: {t.subject_name} {t.predicate} {t.object_name}")
        for h in res.held_triples:
            print(f"  held back: {h.subject_name} {h.predicate} {h.object_name}")
    print(f"{limited.sent} requests, usage {llm.llm_usage}")
    cached = llm.llm_usage.get("cache_read_tokens", 0) > 0
    if not cached:
        print("The prompt cache was not used. Is the first part shorter than the model's minimum?")
    return 0 if facts and cached else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
