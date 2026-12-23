"""
Scale, access and incremental runs against a real PostgreSQL (plan Task 21).

    python examples/scale/run_scale.py --tier XS --admin-dsn postgresql://postgres@127.0.0.1:55434/postgres \
        [--neo4j bolt://127.0.0.1:57688] [--llm fake|ollama] [--out scale_out]

Creates its own database and drops it at the end unless --keep is given. All reads use a role that
cannot bypass row-level security. A target that is missed is reported as MISS, never adjusted.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import secrets
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_corpus as gen  # noqa: E402
from fake_llm import TruthLLM  # noqa: E402

from enterprise_kg_fabric.adapters.graph_stores import InMemoryOpenCypherGraphEmulator, Neo4jOpenCypherGraphAdapter  # noqa: E402
from enterprise_kg_fabric.adapters.pgvector_store import PostgresPgVectorStoreAdapter  # noqa: E402
from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter  # noqa: E402
from enterprise_kg_fabric.models import GraphRAGQueryRequest, KBSourceType, VectorKBColumnMapping, VectorKBRegistration  # noqa: E402
from enterprise_kg_fabric.service import EnterpriseKGOntologyService  # noqa: E402
from enterprise_kg_fabric.vector_clustering import create_embedding_provider_from_env  # noqa: E402

T = "scale"
ROLE = "kgf_scale_app"


def peak_rss_mb() -> float:
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    except ImportError:
        import psutil

        return psutil.Process().memory_info().peak_wset / 1024 / 1024


def git_commit() -> str:
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True, check=False)
    return out.stdout.strip() or "unknown"


def with_db(dsn: str, db: str, user: str = "", password: str = "") -> str:
    p = urlsplit(dsn)
    cred = f"{user}:{password}@" if user else (p.netloc.rsplit("@", 1)[0] + "@" if "@" in p.netloc else "")
    return urlunsplit((p.scheme, f"{cred}{p.hostname}:{p.port or 5432}", f"/{db}", "", ""))


class Report:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, name: str, value: Any, target: str = "", ok: bool | None = None, note: str = "") -> None:
        verdict = "INFO" if ok is None else ("PASS" if ok else "MISS")
        self.rows.append({"measure": name, "value": value, "target": target, "result": verdict, "note": note})
        print(f"[{verdict}] {name}: {value}" + (f"  (target {target})" if target else "") + (f"  {note}" if note else ""), flush=True)


def allowed(acl: list[str] | None, groups: list[str]) -> bool:
    return acl is not None and ("public" in acl or bool(set(acl) & set(groups)))


async def leaks(svc: EnterpriseKGOntologyService, truth: dict, sample: int, rng: random.Random) -> dict[str, int]:
    """Compares every returned page with what the truth file lets that caller see."""
    pages = truth["pages"]
    found = dict.fromkeys(("search", "query", "concepts", "concept_search", "conflicts", "graph", "export"), 0)
    checked = dict.fromkeys(found, 0)
    chunk_page: dict[str, str] = {}
    for sp in truth["spaces"]:
        for c in await svc.vector_store.fetch_kb_chunks(sp["kb"], tenant_id=T, resolve_reference_text=False):
            chunk_page[c.chunk_id] = f"{sp['kb']}::{c.metadata.get('page_id')}"
    # Facts carry names, not pages: a fact is allowed if some page stating it is allowed
    fact_pages: dict[tuple[str, str], list[str]] = {}
    for f in truth["facts_true"] + truth["facts_false"]:
        fact_pages.setdefault((f["s"], f["o"]), []).append("::".join(f["page"]))
        fact_pages.setdefault((f["o"], f["s"]), []).append("::".join(f["page"]))
    callers = [["public"]] + [[f"grp_{d}"] for d in gen.DOMAINS]
    qs = rng.sample(truth["questions"], min(sample, len(truth["questions"])))
    restricted = [q for q in truth["questions"] if q["pages"] and pages["::".join(q["pages"][0])]["acl"] not in (None, ["public"])]
    qs += rng.sample(restricted, min(sample, len(restricted)))

    def bad(page_key: str, groups: list[str]) -> bool:
        return not allowed(pages[page_key]["acl"], groups)

    for groups in callers:
        concepts = await svc.list_concepts(T, caller_acl_groups=groups)
        mine = {c.concept_id for c in concepts}
        for c in concepts:
            checked["concepts"] += 1
            found["concepts"] += any(bad(f"{s.kb_id}::{s.page_id}", groups) for s in c.sources)
            found["concepts"] += any(v not in mine for v in c.variant_concept_ids)
        for cf in await svc.list_concept_conflicts(T, caller_acl_groups=groups):
            checked["conflicts"] += 1
            found["conflicts"] += any(cid not in mine for cid in cf.concept_ids)
        bundle = await svc.export_ontology_okf_bundle(tenant_id=T, caller_acl_groups=groups)
        blob = "\n".join([*bundle.files, *bundle.files.values()])
        for key, p in pages.items():
            if p["concept"] and p["acl"] not in (None, ["public"]) and bad(key, groups):
                checked["export"] += 1
                found["export"] += f"/{key.split('::')[0]}/{key.split('::')[1]}" in blob
    for q in qs:
        for groups in rng.sample(callers, 3):
            r = await svc.query_graph_rag(GraphRAGQueryRequest(tenant_id=T, query=q["q"], caller_acl_groups=groups, use_adaptive_routing=True))
            for c in r.chunk_contexts:
                checked["search"] += 1
                found["search"] += bad(chunk_page[c.chunk_id], groups)
            for e in r.evidence:
                for ct in e.citations:
                    if ct.page_id and e.kind == "concept":
                        checked["query"] += 1
                        found["query"] += bad(f"{ct.kb_id}::{ct.page_id}", groups)
            for g in r.graph_facts:
                src = fact_pages.get((g.source_name, g.target_name))
                if src:
                    checked["graph"] += 1
                    found["graph"] += all(bad(k, groups) for k in src)
            for card in await svc.search_concepts(T, q["q"], caller_acl_groups=groups, include_drafts=True):
                checked["concept_search"] += 1
                found["concept_search"] += not await svc.vector_store.get_concept(T, card.concept_id, caller_acl_groups=groups)
    return {**{f"{k}_leaks": v for k, v in found.items()}, **{f"{k}_checked": v for k, v in checked.items()}}


def selection_recall(truth: dict, selected: set[str], *, plain: bool | None, split: str | None) -> tuple[int, int]:
    want = [
        k for k, p in truth["pages"].items()
        if p["concept"] and not p["dup_of"] and p["acl"] is not None and (plain is None or p["plain"] == plain) and (split is None or p["split"] == split)
    ]  # fmt: skip
    # A near-duplicate selected in place of its original still brings the concept in
    via_dup = {p["dup_of"] for k, p in truth["pages"].items() if p["dup_of"] and k in selected}
    return sum(k in selected or k in via_dup for k in want), len(want)


async def answer_stats(svc: EnterpriseKGOntologyService, truth: dict, rng: random.Random, limit: int) -> tuple[dict[str, dict[str, float]], dict[str, list[float]]]:
    everyone = ["public", *[f"grp_{d}" for d in gen.DOMAINS]]
    by_type: dict[str, list[dict]] = {}
    for q in truth["questions"]:
        if q["split"] == "held_out" and all(truth["pages"]["::".join(p)]["acl"] is not None for p in q["pages"]):
            by_type.setdefault(q["type"], []).append(q)
    stats: dict[str, dict[str, float]] = {}
    lat: dict[str, list[float]] = {}
    for kind, qs in sorted(by_type.items()):
        good = via_concept = 0
        picked = rng.sample(qs, min(limit, len(qs)))
        for q in picked:
            t0 = time.perf_counter()
            r = await svc.query_graph_rag(GraphRAGQueryRequest(tenant_id=T, query=q["q"], caller_acl_groups=everyone, use_adaptive_routing=True))
            lat.setdefault(r.route_taken.value, []).append((time.perf_counter() - t0) * 1000)
            text = "\n".join(e.text for e in r.evidence)
            if kind == "unanswerable":
                good += not r.answerable
            else:
                good += all(k.split(". ", 1)[-1] in text for k in q["keys"]) and (kind != "conflict" or len(r.conflicts) == 1)
            via_concept += bool(r.concepts)
        stats[kind] = {"asked": len(picked), "right": good, "via_concept": via_concept}
    return stats, lat


def p95(xs: list[float]) -> float:
    return round(statistics.quantiles(xs, n=20)[-1], 1) if len(xs) >= 20 else round(max(xs), 1)


def registration(space: dict, dim: int, emb: Any) -> VectorKBRegistration:
    return VectorKBRegistration(
        kb_id=space["kb"], tenant_id=T, domain_tag=space["domain"], source_type=KBSourceType.EXISTING_PGVECTOR_KB,
        table_name=f"data_{space['kb']}", embedding_dim=dim, embedding_model_id=getattr(emb, "model_name", "hash"),
        column_mapping=VectorKBColumnMapping(layout="llamaindex"),
    )  # fmt: skip


async def make_service(app_dsn: str, llm: Any, emb: Any, dim: int, neo4j: str) -> EnterpriseKGOntologyService:
    store = PostgresPgVectorStoreAdapter(dsn=app_dsn, embedding_provider=emb, canonical_dim=dim, auto_init_schema=False, allowed_legacy_tables=["public.data_conf_*"])
    graph = (
        Neo4jOpenCypherGraphAdapter(uri=neo4j, username="neo4j", password=os.environ.get("KGF_SCALE_NEO4J_PASSWORD", ""))
        if neo4j
        else InMemoryOpenCypherGraphEmulator()
    )
    return EnterpriseKGOntologyService(
        vector_store=store, graph_store=graph, embedding_provider=emb, canonical_embedding_dim=dim, llm_extractor=llm, use_live_llm=True,
        domain_pack="finance", llm_concurrency=int(os.environ.get("KG_FABRIC_LLM_CONCURRENCY", "4")),
    )  # fmt: skip


async def run(args: argparse.Namespace) -> int:
    import asyncpg

    rep, rng = Report(), random.Random(11)
    out: Path = args.out / args.tier
    out.mkdir(parents=True, exist_ok=True)
    pages, truth = gen.build(args.tier, args.seed)
    (out / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    db, pw = f"kgf_scale_{args.tier.lower()}_{secrets.token_hex(3)}", secrets.token_hex(12)
    adm = await asyncpg.connect(args.admin_dsn)
    await adm.execute(f'CREATE DATABASE "{db}"')
    await adm.close()
    emb = create_embedding_provider_from_env(default_dim=args.dim)
    svc = None
    try:
        t0 = time.perf_counter()
        n_chunks = await gen.load(pages, truth, with_db(args.admin_dsn, db), emb, args.dim)
        owner = PostgresPgVectorStoreAdapter(dsn=with_db(args.admin_dsn, db), embedding_provider=emb, canonical_dim=args.dim)
        await owner.migrate_schema_and_rls(app_role_name=ROLE, app_role_password=pw)
        await owner.close()
        rep.add("corpus", f"{len(pages)} pages, {n_chunks} chunks, {len(truth['spaces'])} spaces", note=f"loaded in {time.perf_counter() - t0:.0f} s")
        app_dsn = with_db(args.admin_dsn, db, ROLE, pw)
        llm = TruthLLM(truth, args.error_rate) if args.llm == "fake" else StructuredLLMExtractorAdapter(provider="ollama", model_name=args.model, use_live_llm=True)
        svc = await make_service(app_dsn, llm, emb, args.dim, args.neo4j)
        async with svc.vector_store._scoped_conn(T) as conn:
            bypass = await conn.fetchval("SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user")
        rep.add("database role can bypass row-level security", bypass, "False", bypass is False)
        for sp in truth["spaces"]:
            await svc.register_vector_kb(registration(sp, args.dim, emb))

        budget = args.budget or round(len(pages) * 0.10 * 10)
        t0 = time.perf_counter()
        b1 = await svc.build_or_update_knowledge_graph(tenant_id=T, incremental=True, page_selection="scored", llm_budget=budget)
        first_s = time.perf_counter() - t0
        first_calls = llm.total() if isinstance(llm, TruthLLM) else sum(b1.llm_calls_by_stage.values())
        rep.add("first build", f"{first_s:.0f} s", note=f"{b1.pages_selected} of {b1.pages_total} pages selected")
        rep.add("LLM calls in first build", first_calls, f"<= {budget}", first_calls <= budget, json.dumps(b1.llm_calls_by_stage))
        rep.add("spaces that failed to sync", len(b1.hydration_failures), "0", not b1.hydration_failures)
        no_acl = {k for k, p in truth["pages"].items() if p["acl"] is None}
        sels = await svc.vector_store.list_page_selections(T)
        seen = {f"{s.kb_id}::{s.page_id}" for s in sels}
        rep.add("pages without permissions ingested", len(seen & no_acl), "0", not (seen & no_acl), f"{len(no_acl)} planted, {sum(b1.skipped_missing_acl.values())} rows refused")
        rep.add("peak memory", f"{peak_rss_mb():.0f} MB", "<= 4096 MB (tier L)", peak_rss_mb() <= 4096 if args.tier == "L" else None)

        selected = {f"{s.kb_id}::{s.page_id}" for s in sels if s.status.value in ("SELECTED", "EXPLORATION")}
        for label, plain in (("all concept pages", None), ("pages with usual cues", False), ("plain pages", True)):
            hit, tot = selection_recall(truth, selected, plain=plain, split="held_out")
            share = hit / tot if tot else 0.0
            rep.add(f"selection recall, held out, {label}", f"{share:.0%} ({hit}/{tot})", ">= 80%" if plain is None else "", share >= 0.8 if plain is None else None)
        rnd = set(rng.sample(sorted(seen), len(selected)))
        hit, tot = selection_recall(truth, rnd, plain=None, split="held_out")
        rep.add("selection recall, held out, random pages", f"{hit / max(1, tot):.0%} ({hit}/{tot})")

        tbox = await svc.load_or_get_tbox(T)
        with_sel = {k.split("::")[0] for k in selected}
        rep.add("spaces with selected pages that reached ontology induction", f"{len(with_sel & set(tbox.covered_kb_ids))}/{len(with_sel)}", "100%", with_sel <= set(tbox.covered_kb_ids))

        concepts = await svc.vector_store.list_concepts(T)
        confs = await svc.vector_store.list_concept_conflicts(T)
        by_id = {c.concept_id: {f"{s.kb_id}::{s.page_id}" for s in c.sources} for c in concepts}
        rep.add("concepts written", len(concepts))

        def same(a: str, key: str) -> bool:
            srcs = by_id.get(a, set())
            return key in srcs or any(truth["pages"][s]["dup_of"] == key for s in srcs)

        def is_planted(cf: Any, planted: dict) -> bool:
            keys = ["::".join(p) for p in planted["pages"]]
            return len(cf.concept_ids) == 2 and any(same(cf.concept_ids[0], x) and same(cf.concept_ids[1], y) for x, y in (keys, keys[::-1]))

        reachable = [c for c in truth["conflicts"] if c["split"] == "held_out" and all(truth["pages"]["::".join(p)]["acl"] is not None for p in c["pages"])]
        got = sum(any(is_planted(cf, c) for cf in confs) for c in reachable)
        rep.add("planted conflicts found, held out", f"{got / max(1, len(reachable)):.0%} ({got}/{len(reachable)})", ">= 80%", got >= 0.8 * len(reachable))
        cued = [c for c in reachable if not c["plain"]]
        got_c = sum(any(is_planted(cf, c) for cf in confs) for c in cued)
        rep.add("planted conflicts found, held out, both sides with cues", f"{got_c}/{len(cued)}")
        real = sum(any(is_planted(cf, c) for c in truth["conflicts"]) for cf in confs)
        rep.add("conflict precision", f"{real / max(1, len(confs)):.0%} ({real}/{len(confs)})", ">= 80%", bool(confs) and real >= 0.8 * len(confs))

        edges = [e for e in await svc.graph_store.get_all_edges(T, active_only=True) if e.predicate == "DEPENDS_ON"]
        names = {eid: e.canonical_name for eid, e in (await svc.graph_store.get_all_entities(T)).items()}
        got_pairs = {(names.get(e.source_entity_id), names.get(e.target_entity_id)) for e in edges}
        true_p, false_p = ({(f["s"], f["o"]) for f in truth[k]} for k in ("facts_true", "facts_false"))
        wrong = len(got_pairs & false_p - true_p)
        rep.add("false facts in the graph", f"{wrong}/{len(got_pairs)}", "<= 2%", wrong <= 0.02 * max(1, len(got_pairs)), f"{len(got_pairs & true_p)} true facts of {len(true_p)} planted")

        lk = await leaks(svc, truth, args.leak_questions, rng)
        n_leaks = sum(v for k, v in lk.items() if k.endswith("_leaks"))
        rep.add("restricted content seen by the wrong caller", n_leaks, "0", n_leaks == 0, json.dumps(lk))

        injected = [c.concept_id for c in concepts if any(truth["pages"][k]["injected"] for k in by_id[c.concept_id]) and (c.status != "draft" or c.verified)]
        rep.add("concepts approved by text planted in a page", len(injected), "0", not injected)

        sys.path.insert(0, str(HERE.parents[1] / "tests" / "vendor" / "okf"))
        import contextlib
        import io

        import validate as okf_validate

        bundle = await svc.export_ontology_okf_bundle(tenant_id=T)
        root = out / "okf_bundle"
        for rel, content in bundle.files.items():
            f = root / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(content, encoding="utf-8", newline="\n")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            okf_validate.main([str(root), "--json"])
        v = json.loads(buf.getvalue())
        rep.add("OKF validator errors", v["errors"], "0", v["errors"] == 0, f"{len(bundle.files)} files, {v['warnings']} warnings")

        stats, lat = await answer_stats(svc, truth, rng, args.questions)
        for kind, s in stats.items():
            rep.add(f"answers with the right evidence, {kind}", f"{s['right']}/{s['asked']}", note=f"{s['via_concept']} through a concept")
        for route, xs in sorted(lat.items()):
            goal = {"CONCEPT_LOOKUP": 1200, "FACTUAL_VECTOR": 1800, "LOCAL_MULTIHOP_PPR": 2500, "STRUCTURED_AGGREGATION": 2000}.get(route)
            rep.add(f"p95 latency, {route}", f"{p95(xs)} ms", f"<= {goal} ms" if goal else "", p95(xs) <= goal if goal else None, f"{len(xs)} queries")

        def count() -> int:
            return llm.total() if isinstance(llm, TruthLLM) else -1

        before = count()
        t0 = time.perf_counter()
        b2 = await svc.build_or_update_knowledge_graph(tenant_id=T, incremental=True, page_selection="scored", llm_budget=budget)
        used = count() - before if before >= 0 else sum(b2.llm_calls_by_stage.values())
        rep.add("LLM calls when nothing changed", used, "0", used == 0, f"{time.perf_counter() - t0:.0f} s")

        changed = rng.sample([p for p in pages if p.acl is not None], max(1, len(pages) // 100))
        adm = await asyncpg.connect(with_db(args.admin_dsn, db))
        for p in changed:
            p.paragraphs[-1] += " Reviewed again this week."
            for nid, text, _ in gen.rows(p):
                await adm.execute(f'UPDATE "data_{p.kb}" SET text = $1 WHERE node_id = $2', text, nid)
        await adm.close()
        before = count()
        t0 = time.perf_counter()
        b3 = await svc.build_or_update_knowledge_graph(tenant_id=T, incremental=True, page_selection="scored", llm_budget=budget)
        used = count() - before if before >= 0 else sum(b3.llm_calls_by_stage.values())
        rep.add("LLM calls after 1% of pages changed", used, f"<= 3% of first build ({0.03 * first_calls:.0f})", used <= 0.03 * first_calls, f"{len(changed)} pages, {time.perf_counter() - t0:.0f} s, {json.dumps(b3.llm_calls_by_stage)}")
    finally:
        if svc is not None:
            await svc.close()
        if not args.keep:
            adm = await asyncpg.connect(args.admin_dsn)
            await adm.execute(f'DROP DATABASE "{db}" WITH (FORCE)')
            await adm.close()
        doc = {
            "tier": args.tier, "seed": args.seed, "llm": args.llm if args.llm == "fake" else args.model, "fake_error_rate": args.error_rate if args.llm == "fake" else None,
            "embedding": os.environ.get("KG_FABRIC_EMBEDDING_PROVIDER", "hash"), "graph": "neo4j" if args.neo4j else "in-memory", "commit": git_commit(), "platform": platform.platform(), "rows": rep.rows,
        }  # fmt: skip
        (args.out / f"scale_report_{args.tier}_{args.llm}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return 0 if all(r["result"] != "MISS" for r in rep.rows) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", choices=sorted(gen.TIERS), default="XS")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--admin-dsn", required=True)
    ap.add_argument("--neo4j", default="")
    ap.add_argument("--llm", choices=["fake", "ollama"], default="fake")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--error-rate", type=float, default=0.05)
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--questions", type=int, default=40, help="per question type")
    ap.add_argument("--leak-questions", type=int, default=40)
    ap.add_argument("--out", type=Path, default=Path("scale_out"))
    ap.add_argument("--keep", action="store_true")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
