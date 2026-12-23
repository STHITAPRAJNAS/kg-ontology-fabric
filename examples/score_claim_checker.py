from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("KG_FABRIC_LLM_CONCURRENCY", "1")

from enterprise_kg_fabric import (  # noqa: E402
    ChainedClaimChecker,
    Claim,
    ClaimVerdict,
    LLMClaimChecker,
    RuleClaimChecker,
    StructuredLLMExtractorAdapter,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "claim_cases.jsonl"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live benchmark scorer for ChainedClaimChecker over tests/fixtures/claim_cases.jsonl"
    )
    parser.add_argument("--provider", default=os.getenv("KG_FABRIC_LLM_PROVIDER", "ollama"))
    parser.add_argument("--model", default=os.getenv("KG_FABRIC_LLM_MODEL", "qwen3:8b"))
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE))
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    rows = [
        json.loads(ln)
        for ln in Path(args.fixture).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    llm = StructuredLLMExtractorAdapter(
        provider=args.provider,
        model_name=args.model,
        use_live_llm=True,
    )
    checker = ChainedClaimChecker(RuleClaimChecker(), LLMClaimChecker(llm.generate_text_sync))

    t0 = time.perf_counter()
    verdicts: list[ClaimVerdict] = []
    for start in range(0, len(rows), max(1, args.batch_size)):
        batch_rows = rows[start : start + max(1, args.batch_size)]
        claims = [
            Claim(
                subject=r["subject"],
                predicate=r["predicate"],
                predicate_description=r.get("predicate_description", r["predicate"]),
                object=r["object"],
                quote=r["quote"],
            )
            for r in batch_rows
        ]
        verdicts.extend(checker.check_batch(claims))

    elapsed = round(time.perf_counter() - t0, 2)
    true_total = 0
    true_accepted = 0
    false_total = 0
    false_accepted = 0
    by_category: dict[str, dict[str, int]] = {}

    for row, verdict in zip(rows, verdicts):
        cat = row.get("category", "unknown")
        bucket = by_category.setdefault(cat, {"total": 0, "accepted_as_supports": 0})
        bucket["total"] += 1
        accepted = verdict == ClaimVerdict.SUPPORTS
        if accepted:
            bucket["accepted_as_supports"] += 1
        if row["label"] == "supports":
            true_total += 1
            if accepted:
                true_accepted += 1
        else:
            false_total += 1
            if accepted:
                false_accepted += 1

    true_accept_rate = round(true_accepted / max(1, true_total), 4)
    false_accept_rate = round(false_accepted / max(1, false_total), 4)
    report = {
        "backend": llm.active_backend,
        "provider": args.provider,
        "model": args.model,
        "total_cases": len(rows),
        "elapsed_sec": elapsed,
        "llm_usage": dict(llm.llm_usage),
        "true_claims_total": true_total,
        "true_claims_accepted": true_accepted,
        "true_claim_accept_rate": true_accept_rate,
        "false_claims_total": false_total,
        "false_claims_accepted": false_accepted,
        "false_claim_accept_rate": false_accept_rate,
        "targets_met": {
            "false_accept_le_2pct": false_accept_rate <= 0.02,
            "true_accept_ge_85pct": true_accept_rate >= 0.85,
        },
        "by_category": by_category,
    }
    rendered = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
