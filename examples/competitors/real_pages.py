"""
What does each system take from real company pages? Same passages, same model.

    python examples/competitors/real_pages.py --passages real_dev.jsonl --ontology tbox.json --out ours.jsonl
    python examples/competitors/real_pages.py --passages real_dev.jsonl --system ontology-anything \
        --oa "docker run --rm -v {dir}:/w -w /w IMAGE ontology-anything" --out oa.jsonl

`--passages` has one {case, text, kb, doc} per line. The text is a stored passage, with its
"[Domain: ... | KB: ... | Section: ...]" line. `--ontology` is the ontology a build saved
(`tbox_json` of `enterprise_tbox_registry`) and `--dsn` reads it from the database instead. Our side runs what
a build runs on a passage: the same prompts, the same checks and the same entry rules of the graph.

`--out` gets one {case, facts: [{subject, relation, object, quote}]} per line. Cases already in it are
skipped, so a stopped run can go on. With `--key` the run is compared with a key of
{case, facts: [{subject, object, aliases...}], traps: [...]}. A fact counts as found when both its ends
match. This says nothing about the relation, so it is a number for tuning and not a score.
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
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("KG_FABRIC_LLM_CONCURRENCY", "1")

SECTION = re.compile(r"^\[Domain: (?P<domain>[^|\]]*) \| KB: (?P<kb>[^|\]]*) \| Section: (?P<section>.*?)\] ", re.S)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_ontology(path: Path | None, dsn: str) -> Any:
    from enterprise_kg_fabric.models import EnterpriseCompiledTBox

    if dsn:
        import psycopg

        with psycopg.connect(dsn) as conn:
            conn.read_only = True
            row = conn.execute("select tbox_json from enterprise_tbox_registry order by updated_at desc limit 1").fetchone()
        raw = row[0] if row else {}
    else:
        raw = json.loads(path.read_text(encoding="utf-8")) if path else {}
    tbox = EnterpriseCompiledTBox.model_validate(raw)
    try:
        from enterprise_kg_fabric.core_relations import add_core_relations
    except ImportError:  # versions before the core relations
        return tbox
    add_core_relations(tbox)
    return tbox


class Ours:
    def __init__(self, model: str, tbox: Any) -> None:
        from enterprise_kg_fabric import StructuredLLMExtractorAdapter
        from enterprise_kg_fabric.promotion_policy import PromotionPolicy

        self.llm = StructuredLLMExtractorAdapter(provider="ollama", model_name=model, use_live_llm=True)
        self.tbox, self.policy = tbox, PromotionPolicy.load()

    def run(self, p: dict) -> dict:
        from enterprise_kg_fabric.models import VectorChunkRecord

        head = SECTION.match(p["text"])
        chunk = VectorChunkRecord(
            chunk_id=p.get("id") or p["case"], kb_id=p.get("kb") or "kb", doc_id=p.get("doc") or p["case"], text=p["text"],
            section_path=head["section"] if head else "", domain_tag=head["domain"].strip() if head else "general",
        )
        before = dict(self.llm.llm_usage)
        res = self.llm.extract_from_chunk(chunk, self.tbox)
        held = [
            {"subject": h.subject_name, "relation": h.predicate, "object": h.object_name, "quote": h.evidence_quote, "reason": h.hold_reason}
            for h in res.held_triples
        ]
        facts = []
        for t in res.triples:
            fact = {"subject": t.subject_name, "relation": t.predicate, "object": t.object_name, "quote": t.evidence_snippet}
            decision = self.policy.decide_graph(t, self.tbox, domain=chunk.domain_tag)
            if decision.allow:
                facts.append(fact)
            else:
                held.append({**fact, "reason": "/".join(decision.reasons).upper()})
        usage = {k: v - before.get(k, 0) for k, v in self.llm.llm_usage.items()}
        return {"facts": facts, "held": held, "usage": usage}


class OntologyAnything:
    """Its own strategy, prompts and checks. Without `schema` it induces the ontology from the passage."""

    def __init__(self, model: str, command: str, url: str, schema: Path | None) -> None:
        self.command, self.work = command, Path(tempfile.mkdtemp(prefix="oa_pages_"))
        (self.work / "config.toml").write_text(
            f'[[providers]]\nname = "local"\nkind = "openai_compatible"\nbase_url = "{url}/v1"\n'
            f'text_model = "{model}"\ntimeout_secs = 600\n',
            encoding="utf-8",
        )
        self.mode = ["-m", "auto"]
        if schema:
            (self.work / "schema.json").write_text(schema.read_text(encoding="utf-8"), encoding="utf-8")
            self.mode = ["-m", "strict", "--schema", "schema.json", "--check-direction"]

    def run(self, p: dict) -> dict:
        (self.work / "page.md").write_text(p["text"], encoding="utf-8")
        cmd = shlex.split(self.command.replace("{dir}", self.work.as_posix()))
        cmd += ["extract", "page.md", *self.mode, "--verifier", "exact", "--provider", "local", "-f", "property_graph"]
        done = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", cwd=self.work, env={**os.environ, "ONTOLOGY_CONFIG": "config.toml"}
        )
        if done.returncode:
            print(p["case"], "ontology-anything failed:", done.stderr[-400:], file=sys.stderr)
            return {"facts": [], "held": [], "usage": {}, "error": done.stderr[-400:]}
        graph = json.loads(done.stdout)
        names = {e["id"]: str((e.get("properties") or {}).get("name") or e["id"]) for e in graph["entities"]}
        facts = [
            {
                "subject": names[r["source_id"]], "relation": r["type"], "object": names[r["target_id"]],
                "quote": str((r.get("provenance") or {}).get("evidence") or r.get("evidence") or ""),
            }
            for r in graph["relations"]
        ]
        held = [{"reason": str(h.get("reason") or "held")} for h in graph.get("held") or []]
        return {"facts": facts, "held": held, "usage": {"calls": int((graph.get("meta") or {}).get("ai_calls") or 0)}}


def norm(name: str) -> str:
    return re.sub(r"^(?:the|a|an) ", "", re.sub(r"[\W_]+", " ", name.lower()).strip())


def same_name(got: str, names: list[str]) -> bool:
    """Equal, or one is the other with a few more words ('router policy' and 'router policy v2')."""
    g = norm(got)
    for n in map(norm, names):
        if g and n and (g == n or (min(len(g), len(n)) >= 4 and (f" {n} " in f" {g} " or f" {g} " in f" {n} "))):
            return True
    return False


def ends(entry: dict) -> tuple[list[str], list[str]]:
    def names(key: str) -> list[str]:
        more = entry.get(f"{key}_aliases") or []
        both = entry.get("aliases")
        if isinstance(both, dict):
            more = [*more, *(both.get(key) or both.get(str(entry.get(key))) or [])]
        return [str(entry.get(key) or ""), *map(str, more)]

    return names("subject"), names("object")


def compare(rows: list[dict], key: list[dict]) -> dict:
    by_case = {k["case"]: k for k in key}
    main = main_found = found = stated = matched = hits = traps = given = 0
    missed, trapped = [], []
    for row in rows:
        k = by_case.get(row["case"])
        if k is None:
            continue
        pairs = [(f["subject"], f["object"]) for f in row["facts"]]
        used: set[int] = set()

        def hit(entry: dict) -> list[int]:
            s, o = ends(entry)
            return [i for i, (a, b) in enumerate(pairs) if (same_name(a, s) and same_name(b, o)) or (same_name(a, o) and same_name(b, s))]

        given += len(pairs)
        for fact in k.get("facts") or []:
            stated += 1
            at = hit(fact)
            used.update(at)
            found += bool(at)
            main += fact.get("importance") == "main"
            main_found += bool(at) and fact.get("importance") == "main"
            if not at:
                missed.append({"case": row["case"], **{x: fact.get(x) for x in ("subject", "relation", "object")}})
        for trap in k.get("traps") or []:
            traps += 1
            if [i for i in hit(trap) if i not in used]:
                hits += 1
                trapped.append({"case": row["case"], **{x: trap.get(x) for x in ("subject", "relation", "object")}})
        matched += len(used)
    return {"key_facts": stated, "found": found, "main": main, "main_found": main_found, "given": given, "given_in_key": matched, "traps": traps, "traps_hit": hits, "missed": missed, "trapped": trapped}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--passages", type=Path, required=True)
    ap.add_argument("--system", choices=["ours", "ontology-anything"], default="ours")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--ontology", type=Path, help="JSON file with the ontology of a build")
    ap.add_argument("--dsn", default="", help="read the ontology from this database")
    ap.add_argument("--oa", default="ontology-anything", help="command that runs ontology-anything; {dir} is the working folder")
    ap.add_argument("--oa-url", default="http://localhost:11434")
    ap.add_argument("--oa-schema", type=Path, help="fixed schema for ontology-anything; default: it makes its own")
    ap.add_argument("--key", type=Path)
    ap.add_argument("--only", default="", help="comma-separated cases")
    ap.add_argument("--minutes", type=float, default=0, help="stop after this time; the next run goes on")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    done = read_jsonl(args.out) if args.out.exists() else []
    seen = {r["case"] for r in done}
    wanted = [p for p in read_jsonl(args.passages) if not args.only or p["case"] in args.only.split(",")]
    todo = [p for p in wanted if p["case"] not in seen]
    if todo:
        system = (
            Ours(args.model, load_ontology(args.ontology, args.dsn))
            if args.system == "ours"
            else OntologyAnything(args.model, args.oa, args.oa_url, args.oa_schema)
        )
        start = time.monotonic()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as out:
            for p in todo:
                if args.minutes and time.monotonic() - start > args.minutes * 60:
                    break
                t0 = time.monotonic()
                try:
                    row = {"case": p["case"], **system.run(p)}
                except Exception as exc:  # a failed passage gives no facts, as in a build
                    row = {"case": p["case"], "facts": [], "held": [], "usage": {}, "error": str(exc)[:400]}
                row["seconds"] = round(time.monotonic() - t0, 1)
                done.append(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(row["case"], len(row["facts"]), "facts", len(row["held"]), "held", row["usage"], row["seconds"], "s", row.get("error", ""), flush=True)

    rows = [r for r in done if r["case"] in {p["case"] for p in wanted}]
    usage: Counter = Counter()
    for r in rows:
        usage.update(r.get("usage") or {})
    print("passages", len(rows), "of", len(wanted), "failed", sum("error" in r for r in rows))
    print("facts", sum(len(r["facts"]) for r in rows), "held", sum(len(r["held"]) for r in rows))
    print("held because", Counter(h["reason"].split(":")[0] for r in rows for h in r["held"]).most_common())
    print("model", dict(usage), "seconds", round(sum(r.get("seconds", 0) for r in rows)))
    if args.key and args.key.exists():
        res = compare(rows, read_jsonl(args.key))
        print("both ends match", {k: v for k, v in res.items() if k not in ("missed", "trapped")})
        for t in res["trapped"]:
            print("  trap", t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
