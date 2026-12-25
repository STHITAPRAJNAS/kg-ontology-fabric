"""
A public test for two fact extractors: this app and ontology-anything (test C1 of the plan).

Documents, labels, schema and scoring rules come from ontology-anything. Both systems read the same
text with the same local model and the same three entity types and nine relations. The labels were
made by people for Re-DocRED, CrossRE, RED-FM and KLUE-NER, not by us.

The default model, qwen3:8b on Ollama, is a model for development. Production uses Claude Sonnet on
Amazon Bedrock, so a result with qwen3:8b is not a production result. See "A hosted model" below.

    python examples/competitors/public_bench.py ours   --data OA/datasets/open --split dev --out runs/dev
    python examples/competitors/public_bench.py theirs --data OA/datasets/open --split dev --out runs/dev
    python examples/competitors/public_bench.py score  --data OA/datasets/open --split dev --out runs/dev
    python examples/competitors/public_bench.py check  --data OA/datasets/open --split test \
        --worker worker.json --published OA/docs/open-benchmark.json --strategy grounded_v17
    python examples/competitors/public_bench.py hosted --data OA/datasets/open --split dev --out runs/dev --worker worker.json

`check` proves that our copy of their rules gives their published numbers. `hosted` adds the answers
their authors recorded with hosted models, so `score` can show how far the local model is from them.
`worker.json` comes from their own program, which replays the recorded answers without a network:
    ontology_bench --worker --strategy grounded_v17 --split dev --no-latency --out worker.json \
        --gold datasets/open/manifest.json --cassettes datasets/open/cassettes

OA is a clone of ontology-anything. Its data stays there: some labels are GPL. The held-out set
`datasets/open-holdout` runs only with `--final-run`, once, when our extractor is final.

`ours` and `theirs` write one line per document and skip documents that are done, so a stopped run
goes on where it was. A run with other settings needs another `--out`. What a system could not read
counts as not found; what it did read counts. `--retry-errors` runs documents with an error again, for
either system.

A hosted model. ontology-anything talks to OpenRouter or to any OpenAI-compatible address. Bedrock has no
such address for Claude, so both systems go through one gateway to one Bedrock model, for example LiteLLM
with `model: bedrock/converse/us.anthropic.claude-sonnet-5-5`. This costs money. It stops before the
next document when the tokens are used up, and `--limit 20` keeps it small:

    BENCH_KEY=... python examples/competitors/public_bench.py ours --provider gateway --model claude-sonnet \
        --llm-url https://GATEWAY/v1 --key-env BENCH_KEY --token-budget 500000 \
        --categories redocred --limit 20 --data OA/datasets/open --split dev --out runs/sonnet

and the same with `theirs`. Their decision model (TypeSafe Jev) is only on OpenRouter, so theirs runs
without it here, as with every other server. Their recorded hosted run has it; see `hosted`.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metered_gateway  # noqa: E402
from open_bench_scoring import paired_bootstrap, score_document, summary  # noqa: E402

Doc = dict[str, Any]


# ---------------------------------------------------------------------------------------
# Their data
# ---------------------------------------------------------------------------------------


def language(doc: Doc) -> str:
    if doc["category"] == "redfm":
        return doc["id"].split("_")[2]  # dev_redfm_de_000
    return "ko" if doc["category"] == "klue_ner" else "en"


def load(data: Path, split: str) -> tuple[list[Doc], dict[str, Any], str]:
    """Documents with their text, the schema, and the name of the data set."""
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    gold = data / manifest["splits"][split]
    docs = json.loads(gold.read_text(encoding="utf-8"))["docs"]
    for d in docs:
        # A Windows checkout may have turned the line ends; this gives the original text back
        d["text"] = (gold.parent / d["file"]).read_text(encoding="utf-8")
        d["language"] = language(d)
    schema = json.loads((data / manifest["schema"]).read_text(encoding="utf-8"))
    return docs, schema, f"{manifest['dataset_name']} {manifest['version']} / {split}"


def pick(docs: list[Doc], categories: list[str], limit: int) -> list[Doc]:
    """The first `limit` documents of every category and language, in file order."""
    out: list[Doc] = []
    seen: dict[tuple[str, str], int] = {}
    for d in docs:
        key = (d["category"], d["language"])
        if d["category"] in categories and (not limit or seen.get(key, 0) < limit):
            seen[key] = seen.get(key, 0) + 1
            out.append(d)
    return out


# ---------------------------------------------------------------------------------------
# Ours: the steps of a build, up to the graph
# ---------------------------------------------------------------------------------------


def tbox_from_schema(schema: dict[str, Any]) -> Any:
    from enterprise_kg_fabric.models import (
        EnterpriseCompiledTBox,
        OntologyClassDef,
        OntologyRelationDef,
        UpperOntologyCategory,
    )

    upper = {"Location": UpperOntologyCategory.LOCATION_OR_REGION}
    return EnterpriseCompiledTBox(
        tenant_id="bench",
        classes={
            e["name"]: OntologyClassDef(
                class_name=e["name"],
                upper_category=upper.get(e["name"], UpperOntologyCategory.ACTOR_OR_ORG),
                description=e["description"],
                synonyms=e["synonyms"],
            )
            for e in schema["entity_types"]
        },
        relations={
            r["name"]: OntologyRelationDef(
                predicate=r["name"],
                description=r["description"],
                domain_classes=[r["source"]],
                range_classes=[r["target"]],
            )
            for r in schema["relation_types"]
        },
        class_alias_to_canonical={s: e["name"] for e in schema["entity_types"] for s in e["synonyms"]},
    )


def our_runner(schema: dict[str, Any], args: argparse.Namespace) -> Callable[[Doc], dict[str, Any]]:
    from enterprise_kg_fabric import StructuredLLMExtractorAdapter
    from enterprise_kg_fabric.entity_resolution import CrossKBEntityResolver
    from enterprise_kg_fabric.llama_index_bridge import LlamaIndexHierarchicalNodeParser
    from enterprise_kg_fabric.models import OntologyStatus, RawDocumentInput
    from enterprise_kg_fabric.pii_redaction import PresidioPIIRedactor
    from enterprise_kg_fabric.promotion_policy import PromotionPolicy
    from enterprise_kg_fabric.vector_clustering import create_embedding_provider_from_env

    tbox = tbox_from_schema(schema)
    policy = PromotionPolicy.load()
    dim = int(os.getenv("KG_FABRIC_CANONICAL_DIM", "256"))
    embed = create_embedding_provider_from_env(default_dim=dim)
    # The one change from a default build: names of people stay readable. By default the app replaces
    # them with <PERSON> before anything else reads the text, and this ontology asks for people.
    redactor = PresidioPIIRedactor(entities=[e for e in PresidioPIIRedactor.DEFAULT_ENTITIES if e != "PERSON"])
    parser = LlamaIndexHierarchicalNodeParser(
        embedding_provider=embed, max_chunk_chars=args.chunk_chars, canonical_embedding_dim=dim, pii_redactor=redactor
    )

    def run(doc: Doc) -> dict[str, Any]:
        # A new adapter per document: its circuit breaker must not carry failures to the next one
        llm = StructuredLLMExtractorAdapter(
            provider="openai" if args.provider == "gateway" else "ollama", model_name=args.model, use_live_llm=True,
            ollama_base_url=args.ollama_url, ollama_timeout_sec=args.call_timeout,
        )
        chunks = parser.parse_document(
            RawDocumentInput(doc_id=doc["id"], kb_id="bench", tenant_id="bench", title=doc["id"], content=doc["text"]),
            native_kb_dim=dim,
        )
        results = asyncio.run(
            llm.extract_batch_async(chunks=chunks, tbox=tbox, max_concurrency=1, allow_dynamic_emergent=False)
        )
        done = [r for _, r in results if not isinstance(r, Exception)]
        for r in done:
            r.triples = [t for t in r.triples if policy.decide_graph(t, tbox).allow]
        # Names are merged as in a build, so one thing with two spellings is one entity
        nodes, edges, *_ = CrossKBEntityResolver(embed, canonical_embedding_dim=dim).resolve_extractions(done, tbox)
        ok = OntologyStatus.APPROVED
        entity = {
            k: {"type": n.ontology_class, "name": n.canonical_name, "aliases": [a for a in n.aliases if a != n.canonical_name]}
            for k, n in nodes.items()
            if n.governance_bucket == ok
        }
        usage = llm.llm_usage
        return {
            "entities": list(entity.values()),
            "relations": [
                {"type": e.predicate, "source": entity[e.source_entity_id], "target": entity[e.target_entity_id]}
                for e in edges
                if e.governance_bucket == ok and e.source_entity_id in entity and e.target_entity_id in entity
            ],
            "error": "; ".join(str(r)[:300] for _, r in results if isinstance(r, Exception)) or None,
            "partial": 0 < len(done) < len(results),
            "held": sum(len(r.held_triples) for r in done),
            "held_reasons": Counter(h.hold_reason for r in done for h in r.held_triples),
            "calls": usage["calls"],
            "tokens_in": usage["input_tokens"],
            "tokens_out": usage["output_tokens"],
        }

    return run


# ---------------------------------------------------------------------------------------
# Theirs: the released command line tool, one container per document
# ---------------------------------------------------------------------------------------


def their_config(args: argparse.Namespace) -> str:
    """
    Their documented local setup (README, "Run it locally"): the native Ollama kind with its default
    window of 16384 tokens. `think = false` is their documented option. Measured on 5 dev documents it is
    the best of three for them: with thinking, their limit of 2048 tokens cut the answers and four of the
    five came back empty, and the `openai_compatible` kind did no better. One call at a time, as for ours, so no call waits behind another until it
    times out. They have no decision model for this server, so their tool takes its LLM-only path.
    """
    kind = "openai_compatible" if args.provider == "gateway" else args.oa_kind
    url = (args.relay_url if args.provider == "gateway" else args.ollama_url).replace("127.0.0.1", "host.docker.internal").replace("localhost", "host.docker.internal")
    lines = [
        "[limits]", "max_concurrent_ai_calls = 1", "",
        "[[providers]]", 'name = "local"', f'kind = "{kind}"',
        f'base_url = "{url}{"/v1" if args.provider == "ollama" and kind == "openai_compatible" else ""}"',
        f'text_model = "{args.model}"', f"timeout_secs = {args.call_timeout}",
    ]
    if kind == "ollama":
        lines += ["num_ctx = 16384", *([] if args.oa_think == "default" else [f"think = {args.oa_think}"])]
    return "\n".join(lines) + "\n"


def their_output(graph: dict[str, Any]) -> dict[str, Any]:
    """Reads a property graph the way their benchmark does (`to_output` in gold_suite.rs)."""
    by_id: dict[str, dict[str, Any]] = {}
    entities = []
    for e in graph.get("entities") or []:
        name = (e.get("properties") or {}).get("name")
        item = {
            "type": e.get("type") or "",
            "name": name if isinstance(name, str) else e.get("id") or "",
            "aliases": [a for a in e.get("aliases") or [] if isinstance(a, str)],
        }
        by_id[e.get("id")] = item
        entities.append(item)
    relations = [
        {"type": r.get("type") or "", "source": by_id[r["source_id"]], "target": by_id[r["target_id"]]}
        for r in graph.get("relations") or []
        if r.get("source_id") in by_id and r.get("target_id") in by_id
    ]
    return {"entities": entities, "relations": relations}


def their_runner(schema: dict[str, Any], args: argparse.Namespace) -> Callable[[Doc], dict[str, Any]]:
    work = (args.out / "theirs_work").resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
    (work / "config.toml").write_text(their_config(args), encoding="utf-8")

    def run(doc: Doc) -> dict[str, Any]:
        (work / f"{doc['id']}.txt").write_text(doc["text"], encoding="utf-8", newline="\n")
        box = f"kgf-claude-oa-bench-{os.getpid()}"
        # The options of their own benchmark: strict mode, exact evidence check, default strategy
        cmd = [
            "docker", "run", "--rm", "--name", box, "--cpus", "4", "-v", f"{work.as_posix()}:/w:ro", "-w", "/w",
            "-e", "ONTOLOGY_CONFIG=config.toml", "-e", "NO_COLOR=1", args.oa_image, "extract", f"{doc['id']}.txt", "--schema", "schema.json",
            "--mode", "strict", "--provider", "local", "--format", "property_graph", "--title", doc["id"],
        ]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=args.doc_timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", box], capture_output=True)
            return {"entities": [], "relations": [], "error": f"no answer within {args.doc_timeout} s", "calls": None}
        # Status 3 means: part of the text could not be read, and the rest is in the output. The rest counts.
        if p.returncode not in (0, 3):
            return {"entities": [], "relations": [], "error": p.stderr.strip()[-600:] or "failed", "calls": None}
        graph = json.loads(p.stdout)
        meta = graph.get("meta") or {}
        return {
            **their_output(graph),
            "error": None,
            "partial": p.returncode == 3 or bool(meta.get("partial")),
            "warnings": meta.get("warnings") or [],
            "held": len(graph.get("held") or []),
            "strategy": meta.get("extraction_strategy"),
            "model": meta.get("model_used"),
            "calls": meta.get("ai_calls"),
            "tokens_in": meta.get("tokens_in"),
            "tokens_out": meta.get("tokens_out"),
            "own_seconds": round((meta.get("elapsed_ms") or 0) / 1000, 1),
        }

    return run


# ---------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------


def said(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=60).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def settings(system: str, dataset: str, args: argparse.Namespace) -> dict[str, Any]:
    out = {"system": system, "data": dataset, "provider": args.provider, "model": args.model, "call_timeout": args.call_timeout}
    if args.provider == "ollama":
        tags = httpx.get(f"{args.ollama_url}/api/tags", timeout=30).json()["models"]
        out["model_digest"] = next((m["digest"] for m in tags if m["name"] == args.model), None)
        out["ollama"] = httpx.get(f"{args.ollama_url}/api/version", timeout=30).json()["version"]
    else:
        out |= {"llm_url": args.llm_url, "least_output_tokens": args.least_output_tokens}
    if system == "ours":
        import enterprise_kg_fabric

        app = str(Path(enterprise_kg_fabric.__file__).resolve().parents[2])  # the checkout that really runs
        return out | {
            "src_tree": said("git", "-C", app, "rev-parse", "HEAD:src"),  # changes only when the app does
            "changed_files": said("git", "-C", app, "status", "--porcelain", "--", "src").splitlines(),
            "chunk_chars": args.chunk_chars,
            "names_of_people_redacted": False,
            "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("KG_FABRIC_") and "KEY" not in k and "PASS" not in k and "DSN" not in k},
        }
    return out | {
        "image": said("docker", "image", "inspect", args.oa_image, "--format", "{{.Id}}"),
        "version": said("docker", "run", "--rm", args.oa_image, "--version"),
        # The port of the relay is new in every run
        "config": their_config(args).replace(args.relay_url.rpartition(":")[2] or "-", "RELAY"),
        "doc_timeout": args.doc_timeout,
        "mode": "strict",
    }


def read_lines(path: Path) -> dict[str, dict[str, Any]]:
    """The last line of every document. A line cut by a crash is ignored, so its document runs again."""
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").split("\n") if path.exists() else []:
        with contextlib.suppress(json.JSONDecodeError):
            row = json.loads(line)
            rows[row["doc_id"]] = row
    return rows


class GpuTurn:
    """Shares one GPU with other jobs: a directory is the lock, held for at most `minutes` plus one document."""

    def __init__(self, lock: Path | None, minutes: float, pause: float = 60):
        self.lock, self.seconds, self.pause = lock, minutes * 60, pause
        self.since: float | None = None

    def take(self) -> None:
        if self.lock is None:
            return
        if self.since is not None and time.monotonic() - self.since < self.seconds:
            return
        if self.since is not None:
            self.give_back()
            time.sleep(self.pause)  # long enough for a waiting job to get its turn
        while True:
            try:
                self.lock.mkdir()
                self.since = time.monotonic()
                return
            except FileExistsError:
                time.sleep(2)

    def give_back(self) -> None:
        if self.lock is not None and self.since is not None:
            self.lock.rmdir()
            self.since = None


@contextlib.contextmanager
def gpu(args: argparse.Namespace) -> Iterator[GpuTurn]:
    turn = GpuTurn(args.gpu_lock, args.gpu_minutes)
    try:
        yield turn
    finally:
        turn.give_back()


def run_system(system: str, args: argparse.Namespace) -> int:
    docs, schema, dataset = load(args.data, args.split)
    if "holdout" in dataset and not args.final_run:
        print("This is the held-out set. It is run once, when our extractor is final: add --final-run.", file=sys.stderr)
        return 2
    docs = pick(docs, args.categories, args.limit)
    args.out.mkdir(parents=True, exist_ok=True)
    now, kept = settings(system, dataset, args), args.out / f"{system}.settings.json"
    if system == "ours" and args.final_run and now["changed_files"]:
        print("src/ has changes that are not committed. Commit them first, so the result names its code.", file=sys.stderr)
        return 2
    if kept.exists() and (old := json.loads(kept.read_text(encoding="utf-8"))) != now:
        changed = sorted(k for k in old.keys() | now.keys() if old.get(k) != now.get(k))
        print(f"{kept} was made with other settings ({', '.join(changed)}). Use another --out.", file=sys.stderr)
        return 2
    kept.write_text(json.dumps(now, indent=1, ensure_ascii=False), encoding="utf-8")

    lines = args.out / f"{system}.jsonl"
    done = read_lines(lines)
    todo = [d for d in docs if d["id"] not in done or (args.retry_errors and done[d["id"]]["error"])]
    print(f"{system}: {len(docs)} documents, {len(todo)} to do", flush=True)
    if not todo:
        return 0
    meter = None
    if args.provider == "gateway":
        args.relay_url, meter, _ = metered_gateway.start(
            args.llm_url, os.environ[args.key_env], args.model, args.least_output_tokens, args.call_timeout
        )
        # Our adapter reads these. The real key stays in the relay
        os.environ |= {"OPENAI_BASE_URL": args.relay_url, "OPENAI_API_KEY": "not-needed"}
    run = (our_runner if system == "ours" else their_runner)(schema, args)
    spent = sum((r.get("tokens_in") or 0) + (r.get("tokens_out") or 0) for r in done.values())
    with gpu(args) as turn, lines.open("a", encoding="utf-8") as f:
        if f.tell():
            f.write("\n")  # ends a line that a crash cut; empty lines are skipped
        for d in todo:
            if args.token_budget and spent >= args.token_budget:
                print(f"stopped: {spent} tokens used of {args.token_budget}", flush=True)
                return 3
            turn.take()
            before = meter.read() if meter else {}
            # The runner gets the text only. The labels stay here.
            t0 = time.perf_counter()
            row = {"doc_id": d["id"], **run({"id": d["id"], "text": d["text"]})}
            row["seconds"] = round(time.perf_counter() - t0, 1)
            if meter:  # counted in one place for both systems
                row |= {k: v - before[k] for k, v in meter.read().items()}
            spent += (row.get("tokens_in") or 0) + (row.get("tokens_out") or 0)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"  {d['id']}: {len(row['entities'])} entities, {len(row['relations'])} relations, "
                f"{row['calls']} calls, {row['seconds']} s" + (f", ERROR {row['error'][:200]}" if row["error"] else ""),
                flush=True,
            )
    return 0


# ---------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------


GROUPS: dict[str, Callable[[Doc], bool]] = {
    "MAIN: Re-DocRED, English": lambda d: d["category"] == "redocred",
    "CrossRE, English": lambda d: d["category"] == "crossre",
    "RED-FM, other languages": lambda d: d["category"] == "redfm",
    **{f"RED-FM {x}": (lambda d, x=x: d["category"] == "redfm" and d["language"] == x) for x in ("de", "es", "fr", "it", "zh")},
    "KLUE-NER, Korean, entities only": lambda d: d["category"] == "klue_ner",
}


def effort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def total(key: str) -> float:
        return round(sum(r.get(key) or 0 for r in rows), 1)

    return {
        **{k: total(k) for k in ("calls", "tokens_in", "tokens_out", "seconds")},
        "failed_documents": sum(bool(r["error"]) for r in rows),
        "partly_read_documents": sum(bool(r.get("partial")) for r in rows),
    }


def score_runs(args: argparse.Namespace) -> int:
    docs, _, dataset = load(args.data, args.split)
    made = {s: json.loads((args.out / f"{s}.settings.json").read_text(encoding="utf-8")) for s in ("ours", "theirs")}
    model = made["ours"].get("model")
    if any(made["ours"].get(k) != made["theirs"].get(k) for k in ("data", "provider", "model", "model_digest", "llm_url")):
        print("The two runs differ in data or model. That is no fair comparison.", file=sys.stderr)
        return 2
    note = f"model: {model}"
    if made["ours"].get("provider") != "gateway":
        note += " on Ollama, a development model. This is NOT the production result (Claude Sonnet on Amazon Bedrock)."
    rows = {s: read_lines(args.out / f"{s}.jsonl") for s in ("ours", "theirs")}
    both = [d for d in docs if all(d["id"] in r for r in rows.values())]
    left_out = {s: len(r) - len(both) for s, r in rows.items()}
    if not both:
        print("No document was read by both systems yet.", file=sys.stderr)
        return 1
    counts = {s: {d["id"]: score_document(d, d["text"], r[d["id"]]) for d in both} for s, r in rows.items()}
    report: dict[str, Any] = {"data": dataset, "note": note, "documents_in_split": len(docs), "scored": len(both), "only_one_system": left_out, "groups": {}}
    for name, belongs in GROUPS.items():
        ids = [d["id"] for d in both if belongs(d)]
        if not ids:
            continue
        mine, other = ([counts[s][i] for i in ids] for s in ("ours", "theirs"))
        report["groups"][name] = {
            "of_documents": sum(belongs(d) for d in docs),
            "ours": summary(mine) | effort([rows["ours"][i] for i in ids]),
            "theirs": summary(other) | effort([rows["theirs"][i] for i in ids]),
            "interval_95": paired_bootstrap(mine, other),
        }
    recorded = read_lines(args.out / "hosted.jsonl")
    for name, g in report["groups"].items() if recorded else ():
        g["theirs_hosted"] = summary([score_document(d, d["text"], recorded[d["id"]]) for d in both if GROUPS[name](d)])
    report["per_document"] = {s: {i: vars(c) for i, c in x.items()} for s, x in counts.items()}
    (args.out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{dataset}: {len(both)} of {len(docs)} documents read by both systems\n{note}")
    for name, g in report["groups"].items():
        print(f"\n{name} ({g['ours']['documents']} of {g['of_documents']} documents)")
        for m, label in (("entity_f1", "entity F1"), ("relation_f1", "relation F1"), ("unsupported_share", "unsupported")):
            if m == "relation_f1" and "KLUE" in name:
                continue
            lo, hi = g["interval_95"][m]["ours_minus_theirs"]
            a, b = g["ours"][m], g["theirs"][m]
            print(f"  {label:<12} ours {a:.3f}   theirs {b:.3f}   difference {a - b:+.3f}  95% [{lo:+.3f}, {hi:+.3f}]")
        for s in ("ours", "theirs"):
            x = g[s]
            print(
                f"  {s:<7} entity P/R {x['entity_precision']:.3f}/{x['entity_recall']:.3f}, relation P/R "
                f"{x['relation_precision']:.3f}/{x['relation_recall']:.3f}, unsupported {x['unsupported']}/{x['facts']}, "
                f"{x['calls']:.0f} calls, {x['tokens_in']:.0f}+{x['tokens_out']:.0f} tokens, {x['seconds']:.0f} s, "
                f"{x['failed_documents']} failed, {x['partly_read_documents']} partly read"
            )
        if h := g.get("theirs_hosted"):
            print(
                f"  theirs with hosted models, on the same documents: entity F1 {h['entity_f1']:.3f}, "
                f"relation F1 {h['relation_f1']:.3f}, unsupported {h['unsupported']}/{h['facts']}"
            )
    return 0


def hosted(args: argparse.Namespace) -> int:
    """Their recorded hosted-model run as a third file. Only `score` reads it, next to the two local runs."""
    run = json.loads(args.worker.read_text(encoding="utf-8"))
    ids = {d["id"] for d in load(args.data, args.split)[0]}
    if {d["id"] for d in run["docs"]} != ids or any(d["cassette_misses"] or d["error"] for d in run["docs"]):
        print("This replay has other documents, missing recorded answers or errors.", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "hosted.jsonl").open("w", encoding="utf-8") as f:
        for d in run["docs"]:
            row = {**d["output"], "doc_id": d["id"], "error": None, "strategy": run["strategy"], "calls": d["ai_calls"]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return 0


def check(args: argparse.Namespace) -> int:
    """
    Scores the answers of their own program with our copy of their rules, and compares every count and
    score with the table they published. `--worker` is the file that `ontology_bench --worker` writes.
    """
    docs, _, dataset = load(args.data, args.split)
    outputs = {d["id"]: d["output"] for d in json.loads(args.worker.read_text(encoding="utf-8"))["docs"]}
    published = json.loads(args.published.read_text(encoding="utf-8"))
    row = next(r for r in published["rows"] if r["strategy"] == args.strategy)
    differences = 0
    print(f"{dataset}, {args.strategy}")
    for category, want in row["by_category"].items():
        part = [d for d in docs if d["category"] == category]
        got = summary([score_document(d, d["text"], outputs[d["id"]]) for d in part])
        pairs = [("output_facts", got["facts"], want["output_facts"]), ("unsupported", got["unsupported"], want["unsupported"])]
        for ours, theirs in (("entity", "entities"), ("relation", "relations")):
            if want.get(theirs):
                pairs += [(f"{ours}_{k}", got[f"{ours[:3]}_{k}"], want[theirs][k]) for k in ("tp", "fp", "fn")]
                pairs.append((f"{ours}_f1", round(got[f"{ours}_f1"], 6), want[theirs]["f1"]))
        bad = [p for p in pairs if abs(p[1] - p[2]) > 1.5e-6]
        differences += len(bad)
        print(f"  {category:<9} {'same' if not bad else 'DIFFERENT'}: " + ", ".join(f"{n} {a}" + ("" if (n, a, b) not in bad else f" (published {b})") for n, a, b in pairs))
    print("every number matches" if not differences else f"{differences} numbers differ")
    return bool(differences)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["ours", "theirs", "score", "hosted", "check"])
    ap.add_argument("--data", type=Path, required=True, help="datasets/open or datasets/open-holdout of an ontology-anything clone")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", type=Path, default=Path("scale_out/public_bench"))
    ap.add_argument("--final-run", action="store_true", help="allow the held-out set")
    ap.add_argument("--categories", nargs="+", default=["redocred", "crossre", "redfm"], help="klue_ner is Korean and has entities only")
    ap.add_argument("--limit", type=int, default=0, help="documents per category and language; 0 is all")
    ap.add_argument("--retry-errors", action="store_true")
    ap.add_argument("--provider", default="ollama", choices=["ollama", "gateway"], help="gateway: a hosted model, costs money")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--llm-url", help="gateway: OpenAI-compatible address, ending in /v1")
    ap.add_argument("--key-env", help="gateway: NAME of the environment variable that holds the key")
    ap.add_argument("--token-budget", type=int, default=0, help="stop before the next document when a system has used this many tokens")
    ap.add_argument("--least-output-tokens", type=int, default=8000, help="gateway: raise lower answer limits to this, for both")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--call-timeout", type=int, default=600, help="seconds for one LLM call, the same for both")
    ap.add_argument("--gpu-lock", type=Path, help="a directory that jobs create while they use the GPU")
    ap.add_argument("--gpu-minutes", type=float, default=8, help="give the lock back after this time")
    ap.add_argument(
        "--chunk-chars", type=int, default=int(os.getenv("KG_FABRIC_CHUNK_CHARS", "650")),
        help="ours: size of a passage; the default is the default of the app",
    )
    ap.add_argument("--oa-image", default="kgf-claude-oa")
    ap.add_argument("--oa-kind", default="ollama", choices=["ollama", "openai_compatible"])
    ap.add_argument(
        "--oa-think", default="false", choices=["default", "true", "false"],
        help="theirs: with thinking on, qwen3:8b uses up their limit of 2048 tokens and the answer is cut",
    )
    ap.add_argument("--doc-timeout", type=int, default=3600, help="theirs: seconds for one document")
    ap.add_argument("--worker", type=Path)
    ap.add_argument("--published", type=Path)
    ap.add_argument("--strategy", default="grounded_v17")
    args = ap.parse_args()
    args.relay_url = ""
    if args.provider == "gateway" and args.step in ("ours", "theirs"):
        if not (args.llm_url and args.key_env and args.token_budget):
            ap.error("--provider gateway needs --llm-url, --key-env and --token-budget")
        if not os.environ.get(args.key_env):
            ap.error(f"the environment variable {args.key_env} is empty")
    if args.step == "score":
        return score_runs(args)
    if args.step in ("check", "hosted"):
        if not args.worker or (args.step == "check" and not args.published):
            ap.error("check needs --worker and --published, hosted needs --worker")
        return (check if args.step == "check" else hosted)(args)
    return run_system(args.step, args)


if __name__ == "__main__":
    raise SystemExit(main())
