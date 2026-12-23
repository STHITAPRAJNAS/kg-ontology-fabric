"""
Same sentences, same model, same relation: which system puts false facts in its graph? (plan Task 22b)

    python examples/competitors/run_comparison.py --model qwen3:8b \
        --oa "docker run --rm -v {dir}:/w -w /w IMAGE ontology-anything" --oa-url http://host.docker.internal:11434

Each case in tests/fixtures/extraction_sentences.jsonl becomes a one-sentence document. The
sentence states one fact, denies it, only says it may happen, or says something unrelated. Each system
gets a schema with that one relation and extracts with its own prompts and its own checks.

  found   the stated fact is in the output, the right way round
  false   any other fact between the two named things is in the output

ontology-anything runs its default strategy with the exact evidence check and `--check-direction`. Its
authors use hosted models (Gemini 3 Flash and a decision model). Those are not used here, so this says
nothing about its published scores. NVIDIA Auto Ontology reads database schemas and answers with SQL.
It has no document extraction to compare.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("KG_FABRIC_LLM_CONCURRENCY", "1")

from enterprise_kg_fabric import StructuredLLMExtractorAdapter  # noqa: E402
from enterprise_kg_fabric.models import (  # noqa: E402
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyRelationDef,
    UpperOntologyCategory,
    VectorChunkRecord,
)

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "tests" / "fixtures" / "extraction_sentences.jsonl"
SYS, ORG, RULE = UpperOntologyCategory.SYSTEM_OR_ASSET, UpperOntologyCategory.ACTOR_OR_ORG, UpperOntologyCategory.POLICY_OR_STANDARD
ENDS = {
    "DEPENDS_ON": (("System", SYS), ("System", SYS)),
    "FEEDS": (("System", SYS), ("System", SYS)),
    "REPLACED_BY": (("System", SYS), ("System", SYS)),
    "ESCALATES_TO": (("Team", ORG), ("Team", ORG)),
    "OWNS_SYSTEM": (("Team", ORG), ("System", SYS)),
    "GOVERNED_BY": (("SystemOrTeam", SYS), ("Rule", RULE)),
    "PRODUCES": (("System", SYS), ("Report", SYS)),
}

Fact = tuple[str, str]


def documents(path: Path = CASES) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    # The reversed cases share their sentence with the supported ones
    docs = [r for r in rows if r["category"] != "reversed"]
    return [{**d, "id": f"d{i:03d}"} for i, d in enumerate(docs)]


def run_ours(docs: list[dict], model: str) -> tuple[dict[str, set[Fact]], dict]:
    llm = StructuredLLMExtractorAdapter(provider="ollama", model_name=model, use_live_llm=True)
    out: dict[str, set[Fact]] = {}
    for d in docs:
        (s, su), (o, ou) = ENDS[d["predicate"]]
        tbox = EnterpriseCompiledTBox(
            tenant_id="cmp",
            classes={n: OntologyClassDef(class_name=n, upper_category=u) for n, u in {s: su, o: ou}.items()},
            relations={d["predicate"]: OntologyRelationDef(predicate=d["predicate"], description=d["predicate_description"], domain_classes=[s], range_classes=[o])},
        )
        r = llm.extract_from_chunk(VectorChunkRecord(chunk_id=d["id"], kb_id="kb", doc_id=d["id"], text=d["quote"]), tbox)
        out[d["id"]] = {(t.subject_name, t.object_name) for t in r.triples if t.predicate == d["predicate"]}
    return out, dict(llm.llm_usage)


def run_ontology_anything(docs: list[dict], model: str, command: str, url: str, work: Path) -> tuple[dict[str, set[Fact]], dict]:
    # Its `ollama` provider kind made qwen3:8b write without end. This kind works, so it is the one compared.
    (work / "config.toml").write_text(
        f'[[providers]]\nname = "local"\nkind = "openai_compatible"\nbase_url = "{url}/v1"\n'
        f'text_model = "{model}"\ntimeout_secs = 120\n',
        encoding="utf-8",
    )
    out: dict[str, set[Fact]] = {}
    errors = 0
    for pred, ((s, _), (o, _)) in ENDS.items():
        part = [d for d in docs if d["predicate"] == pred]
        if not part:
            continue
        rel = {"name": pred, "source": s, "target": o, "description": part[0]["predicate_description"]}
        schema = {"entity_types": [{"name": n, "properties": {"name": {"type": "string", "required": True}}, "keys": ["name"]} for n in dict.fromkeys((s, o))], "relation_types": [rel]}
        (work / f"{pred}.json").write_text(json.dumps(schema), encoding="utf-8")
        for d in part:
            (work / f"{d['id']}.txt").write_text(d["quote"], encoding="utf-8")
            cmd = shlex.split(command.replace("{dir}", work.as_posix())) + ["extract", f"{d['id']}.txt", "--schema", f"{pred}.json", "-m", "strict", "--verifier", "exact", "--check-direction", "--provider", "local", "-f", "property_graph"]
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", cwd=work, env={**os.environ, "ONTOLOGY_CONFIG": "config.toml"})
            if p.returncode:
                errors += 1
                if errors <= 3:
                    print("ontology-anything:", p.stderr[-600:], file=sys.stderr)
                out[d["id"]] = set()
                continue
            (work / f"{d['id']}.out.json").write_text(p.stdout, encoding="utf-8")
            graph = json.loads(p.stdout)
            names = {e["id"]: str((e.get("properties") or {}).get("name") or e["id"]) for e in graph["entities"]}
            out[d["id"]] = {(names[e["source_id"]], names[e["target_id"]]) for e in graph["relations"] if e["type"] == pred}
    return out, {"errors": errors}


def norm(x: str) -> str:
    return re.sub(r"^the ", "", re.sub(r"[\W_]+", " ", x.lower()).strip())


def score(docs: list[dict], got: dict[str, set[Fact]]) -> dict:
    res: dict = {"found": 0, "stated": 0, "false": 0, "sentences": len(docs), "false_by_kind": {}, "false_facts": [], "not_found": []}
    for d in docs:
        want = (norm(d["subject"]), norm(d["object"]))
        pairs = {(norm(a), norm(b)) for a, b in got[d["id"]]}
        true_here = d["category"] == "supported"
        res["stated"] += true_here
        res["found"] += true_here and want in pairs
        if true_here and want not in pairs:
            res["not_found"].append({"sentence": d["quote"], "got": sorted(pairs)})
        bad = [p for p in pairs if set(p) == set(want) and not (true_here and p == want)]
        if bad:
            res["false"] += 1
            kind = "reversed" if true_here else d["category"]
            res["false_by_kind"][kind] = res["false_by_kind"].get(kind, 0) + 1
            res["false_facts"].append({"sentence": d["quote"], "facts": bad})
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--oa", default="", help="command that runs ontology-anything; {dir} is the working folder")
    ap.add_argument("--oa-url", default="http://localhost:11434")
    ap.add_argument("--cases", type=Path, default=CASES)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("scale_out/competitor_false_facts.json"))
    args = ap.parse_args()
    docs = documents(args.cases)[: args.limit or None]
    report: dict = {"model": args.model, "cases": args.cases.name, "systems": {}}
    runs = {"enterprise-kg-ontology-fabric": lambda: run_ours(docs, args.model)}
    if args.oa:
        work = Path(tempfile.mkdtemp(prefix="oa_cmp_"))
        runs["ontology-anything"] = lambda: run_ontology_anything(docs, args.model, args.oa, args.oa_url, work)
    for name, run in runs.items():
        t0 = time.perf_counter()
        got, info = run()
        report["systems"][name] = {**score(docs, got), "seconds": round(time.perf_counter() - t0), **info}
        print(name, {k: v for k, v in report["systems"][name].items() if k not in ("false_facts", "not_found")}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
