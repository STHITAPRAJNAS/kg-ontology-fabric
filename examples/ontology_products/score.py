"""
Runs the queries of the answers and the reference queries, and compares the results with NVIDIA's code for BIRD.

    python examples/ontology_products/score.py --questions questions.json --databases <folder> --out scores.json \
        "no product"=run1.jsonl "this project"=run2.jsonl "Auto Ontology, same agent"=run3.jsonl "Auto Ontology, own agent"=run4.jsonl

`AUTO_ONTOLOGY_EVAL` is the folder of NVIDIA's evaluation. A question without an answer counts as wrong.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
from itertools import combinations
from pathlib import Path
from typing import Any


def interval(diff: list[int]) -> tuple[float, float]:
    rng = random.Random(1)
    means = sorted(statistics.fmean(rng.choices(diff, k=len(diff))) for _ in range(5000))
    return round(100 * means[125], 1), round(100 * means[4874], 1)


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--databases", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--so-far", action="store_true", help="only the questions that every run has answered")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    sys.path.insert(0, os.environ["AUTO_ONTOLOGY_EVAL"])
    from auto_ontology_eval.gym.exec_match import SqliteExecutor, execute_and_compare, extract_sql

    questions = {q["question_id"]: q for q in json.loads(a.questions.read_text(encoding="utf-8"))}
    runs: dict[str, dict[Any, dict[str, Any]]] = {}
    for r in a.runs:
        name, file = r.rsplit("=", 1)
        runs[name] = {x["question_id"]: x for x in map(json.loads, Path(file).read_text(encoding="utf-8").splitlines())}
    if a.so_far:
        questions = {i: q for i, q in questions.items() if all(i in rows for rows in runs.values())}
    executor = SqliteExecutor(a.databases)
    right: dict[str, dict[Any, bool]] = {}
    report: dict[str, Any] = {"questions": len(questions), "runs": {}, "pairs": {}}
    for name, rows in runs.items():
        right[name], tags = {}, {}
        for i, q in questions.items():
            row = rows.get(i, {})
            sql = row.get("sql") or extract_sql(row.get("answer"))
            right[name][i], tags[i], _ = await execute_and_compare(executor, q["db_id"], q["SQL"], sql or None, "bird")
        got = [rows[i] for i in questions if i in rows]
        m = lambda k: round(statistics.fmean(x.get(k) or 0 for x in got), 1)  # noqa: B023, E731
        report["runs"][name] = {
            "right %": round(100 * statistics.fmean(right[name].values()), 1), "answers": len(got), "ended in an error": sum(bool(x["error"]) for x in got),
            "query failed": sum("pred" in (t or "") for t in tags.values()), "seconds": m("seconds"),
            **({"model calls": m("model_calls"), "tokens in": m("tokens_in"), "tokens out": m("tokens_out"), "tool calls": round(statistics.fmean(len(x["calls"]) for x in got), 1)} if got and "calls" in got[0] else {}),
            "by database": {db: round(100 * statistics.fmean(right[name][i] for i, q in questions.items() if q["db_id"] == db), 1) for db in sorted({q["db_id"] for q in questions.values()})},
            "by difficulty": {d: round(100 * statistics.fmean(right[name][i] for i, q in questions.items() if q["difficulty"] == d), 1) for d in sorted({q["difficulty"] for q in questions.values()})},
        }  # fmt: skip
    for x, y in combinations(runs, 2):
        d = [int(right[y][i]) - int(right[x][i]) for i in questions]
        report["pairs"][f"{y} minus {x}"] = {"difference": round(100 * statistics.fmean(d), 1), "95% interval": interval(d), f"only {y}": d.count(1), f"only {x}": d.count(-1)}
    report["right"] = {n: [i for i, ok in r.items() if ok] for n, r in right.items()}
    a.out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "right"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
