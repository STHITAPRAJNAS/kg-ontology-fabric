from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from enterprise_kg_fabric.llm_budget import DEFAULT_STAGE_SHARES, LLMBudget, LLMStage


def test_default_shares_and_unused_share_rollover() -> None:
    assert sum(DEFAULT_STAGE_SHARES.values()) == pytest.approx(1.0)
    # max_calls=20 -> quotas: ONTOLOGY=2 (10%), EXTRACTION=10 (50%), CLAIM_CHECK=3 (15%),
    # CONCEPT_MATCH=1 (5%), CONCEPT_WRITE=4 (20%)
    budget = LLMBudget(max_calls=20)
    snap0 = budget.snapshot()
    assert snap0["allocated_by_stage"] == {
        "ONTOLOGY": 2,
        "EXTRACTION": 10,
        "CLAIM_CHECK": 3,
        "CONCEPT_MATCH": 1,
        "CONCEPT_WRITE": 4,
    }

    # ONTOLOGY uses only 1 of its 2 calls -> 1 unused call rolls forward to EXTRACTION (10 + 1 = 11)
    assert budget.reserve(LLMStage.ONTOLOGY, "retail") is True
    extracted = sum(1 for _ in range(15) if budget.reserve(LLMStage.EXTRACTION, "retail"))
    assert extracted == 11  # Cannot starve CLAIM_CHECK (3) + CONCEPT_MATCH (1) + CONCEPT_WRITE (4) = 8!

    # Skip CLAIM_CHECK and CONCEPT_MATCH completely -> their 3 + 1 = 4 unused calls roll into CONCEPT_WRITE (4 + 4 = 8)
    written = sum(1 for _ in range(12) if budget.reserve(LLMStage.CONCEPT_WRITE, "retail"))
    assert written == 8
    assert budget.reserve(LLMStage.CONCEPT_WRITE, "retail") is False

    snap = budget.snapshot()
    assert snap["total_used"] == 20
    assert snap["remaining"] == 0


def test_thread_safety_under_32_concurrent_threads_and_domain_cap() -> None:
    budget = LLMBudget(max_calls=50, max_calls_per_domain=30)

    def _worker(worker_id: int) -> int:
        domain = "retail/merchandising" if worker_id % 2 == 0 else "finance/accounting"
        accepted = 0
        for _ in range(20):
            # Final stage sees full cumulative cap, testing pure race-condition contention
            if budget.reserve(LLMStage.CONCEPT_WRITE, domain):
                accepted += 1
        return accepted

    with ThreadPoolExecutor(max_workers=32) as pool:
        counts = list(pool.map(_worker, range(32)))

    snap = budget.snapshot()
    assert sum(counts) == 50
    assert snap["total_used"] == 50
    assert snap["used_by_domain"]["retail/merchandising"] <= 30
    assert snap["used_by_domain"]["finance/accounting"] <= 30
    assert sum(snap["used_by_domain"].values()) == 50
