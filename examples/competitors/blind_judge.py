"""
Two tools read the same passages. Which facts are right, when the judge does not know who found them?

    python blind_judge.py make PASSAGES FOLDER ours=ours.jsonl theirs=theirs.jsonl
    python blind_judge.py score FOLDER

`make` writes FOLDER/to_judge.txt: every passage with one shuffled list of the facts of all tools, equal
facts once, and no tool names. The judge gets this file and `results/judge_instructions.md`, and never
FOLDER/key.json, which says where a fact comes from. A judge's answer is saved as FOLDER/verdicts_*.txt with
one line per fact: number | TRUE, REL or FALSE | reason. `score` gives the verdicts back to the tools.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path


def read(path: str | Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def norm(text: object) -> str:
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def make(passages: str, out: Path, tools: list[str]) -> None:
    texts = {r["case"]: r["text"] for r in read(passages)}
    facts: dict[tuple[str, ...], dict] = {}
    for tool in tools:
        name, _, file = tool.partition("=")
        for row in read(file):
            for f in row["facts"]:
                if f.get("status"):  # the text takes the fact back, and the tool says so
                    continue
                k = (row["case"], norm(f["subject"]), f["relation"], norm(f["object"]))
                text = f"{f['subject']} | {f['relation']} | {f['object']}"
                facts.setdefault(k, {"case": row["case"], "fact": text, "from": set()})["from"].add(name)
    by_case = defaultdict(list)
    for f in facts.values():
        by_case[f["case"]].append(f)
    order, key, parts = random.Random(7), [], []
    for case in sorted(by_case):
        order.shuffle(by_case[case])
        lines = []
        for f in by_case[case]:
            key.append({"n": len(key) + 1, "from": sorted(f["from"]), "case": case, "fact": f["fact"]})
            lines.append(f"{len(key)} | {f['fact']}")
        parts.append(f"##### PASSAGE {case}\n{texts[case]}\n--- FACTS OF {case}\n" + "\n".join(lines) + "\n")
    out.mkdir(parents=True, exist_ok=True)
    (out / "to_judge.txt").write_text("\n".join(parts), encoding="utf-8")
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=0), encoding="utf-8")
    print(len(key), "facts")


def score(out: Path) -> None:
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    for file in sorted(out.glob("verdicts*.txt")):
        said = {int(n): v.upper() for n, v in re.findall(r"(?m)^\s*(\d+)\s*\|\s*(\w+)", file.read_text(encoding="utf-8"))}
        counts: dict[str, Counter] = defaultdict(Counter)
        for k in key:
            for tool in k["from"]:
                counts[tool][said.get(k["n"], "MISSING")] += 1
        print(file.name)
        for tool, c in sorted(counts.items()):
            print(f"  {tool}: {c['TRUE']} of {c.total()} true ({c['TRUE'] / c.total():.0%})", dict(c))


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "make":
        make(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        score(Path(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
