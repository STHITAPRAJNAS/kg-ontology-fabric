"""
Draws the questions of tests A and B: 30 for each database of BIRD Dev, none of them from BIRD Mini-Dev.

    python examples/ontology_products/pick.py --dev dev.json --mini-dev mini_dev_sqlite-00000-of-00001.json --out questions.json

`--mini-dev` is the file of July 2025, in `archive/` of huggingface.co/datasets/birdsql/bird_mini_dev. It has the
numbers of the questions in Dev. The file of 2026 has new numbers and new words.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SEED, EACH = 20261231, 30


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--mini-dev", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--practice", type=Path, help="also write 2 questions for each database from Mini-Dev, to try the programs")
    a = ap.parse_args()
    dev = json.loads(a.dev.read_text(encoding="utf-8"))
    mini = {q["question_id"] for q in json.loads(a.mini_dev.read_text(encoding="utf-8"))}
    rng, out, practice = random.Random(SEED), [], []
    for db in sorted({q["db_id"] for q in dev}):
        out += rng.sample([q for q in dev if q["db_id"] == db and q["question_id"] not in mini], EACH)
        practice += random.Random(1).sample([q for q in dev if q["db_id"] == db and q["question_id"] in mini], 2)
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.practice:
        a.practice.write_text(json.dumps(practice, indent=1, ensure_ascii=False), encoding="utf-8")
    print(len(out), "questions,", sum(bool((q.get("evidence") or "").strip()) for q in out), "with a hint", dict(Counter(q["difficulty"] for q in out)))


if __name__ == "__main__":
    main()
