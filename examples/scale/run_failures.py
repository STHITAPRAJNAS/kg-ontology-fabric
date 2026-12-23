"""
Failure runs (plan Task 21): kill, starve and restart a build, then check that the result matches a clean one.

    python examples/scale/run_failures.py --tier S --admin-dsn postgresql://... --neo4j bolt://... \
        [--restart-pg "docker restart kgf-claude-pg"] [--restart-neo4j "docker restart kgf-claude-neo4j"]

Needs a real Neo4j, because an in-memory graph dies with the killed process.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import secrets
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_corpus as gen  # noqa: E402
import run_scale as rs  # noqa: E402

from enterprise_kg_fabric.adapters.pgvector_store import PostgresPgVectorStoreAdapter  # noqa: E402

STAGES = ["PLANNED", "PROVENANCE_RETRACTED", "GRAPH_UPSERTED", "ENTITY_EMBEDDINGS_SYNCED", "WATERMARKS_COMMITTED"]
EXIT_KILLED = 77


async def build(svc: Any, budget: int) -> Any:
    return await svc.build_or_update_knowledge_graph(tenant_id=rs.T, incremental=True, page_selection="scored", llm_budget=budget)


async def fingerprint(svc: Any) -> dict[str, Any]:
    names = {k: e.canonical_name for k, e in (await svc.graph_store.get_all_entities(rs.T)).items()}
    edges = [(names.get(e.source_entity_id), e.predicate, names.get(e.target_entity_id)) for e in await svc.graph_store.get_all_edges(rs.T, active_only=True)]
    concepts = await svc.vector_store.list_concepts(rs.T)
    return {
        "edges": sorted(set(edges)),
        "duplicate_edges": len(edges) - len(set(edges)),
        "duplicate_entities": len(names) - len(set(names.values())),
        "concepts": sorted((c.concept_id, tuple(cl.text for s in c.sections for cl in s.claims)) for c in concepts),
        "conflicts": sorted(tuple(sorted(c.concept_ids)) for c in await svc.vector_store.list_concept_conflicts(rs.T)),
        "selected": sorted((s.kb_id, s.page_id) for s in await svc.vector_store.list_page_selections(rs.T) if s.status.value in ("SELECTED", "EXPLORATION")),
    }


class Env:
    """One database and one tenant per scenario, so runs cannot help or harm each other."""

    def __init__(self, args: argparse.Namespace, pages: list, truth: dict) -> None:
        self.args, self.pages, self.truth = args, pages, truth
        self.emb = rs.create_embedding_provider_from_env(default_dim=args.dim)

    async def __aenter__(self) -> Env:
        import asyncpg

        self.db, self.pw = f"kgf_fail_{secrets.token_hex(3)}", secrets.token_hex(12)
        rs.T = f"fail_{secrets.token_hex(3)}"
        adm = await asyncpg.connect(self.args.admin_dsn)
        await adm.execute(f'CREATE DATABASE "{self.db}"')
        await adm.close()
        await gen.load(self.pages, self.truth, rs.with_db(self.args.admin_dsn, self.db), self.emb, self.args.dim)
        owner = PostgresPgVectorStoreAdapter(dsn=rs.with_db(self.args.admin_dsn, self.db), embedding_provider=self.emb, canonical_dim=self.args.dim)
        # Each scenario sets a new password on the shared test role, so keep one per run
        self.pw = os.environ.setdefault("KGF_FAIL_ROLE_PW", self.pw)
        await owner.migrate_schema_and_rls(app_role_name=rs.ROLE, app_role_password=self.pw)
        await owner.close()
        self.app_dsn = rs.with_db(self.args.admin_dsn, self.db, rs.ROLE, self.pw)
        svc = await self.service()
        for sp in self.truth["spaces"]:
            await svc.register_vector_kb(rs.registration(sp, self.args.dim, self.emb))
        await svc.close()
        return self

    async def service(self, fail_rate: float = 0.0) -> Any:
        return await rs.make_service(self.app_dsn, rs.TruthLLM(self.truth, 0.0, fail_rate), self.emb, self.args.dim, self.args.neo4j)

    async def __aexit__(self, *_: object) -> None:
        import asyncpg

        svc = await self.service()
        await svc.graph_store.purge_tenant(rs.T)
        await svc.close()
        adm = await asyncpg.connect(self.args.admin_dsn)
        await adm.execute(f'DROP DATABASE "{self.db}" WITH (FORCE)')
        await adm.close()


async def settle(env: Env, budget: int) -> dict[str, Any]:
    """What an operator does after an incident: reconcile, then build until there is nothing left."""
    svc = await env.service()
    try:
        await svc.reconcile_build_sagas(rs.T, stale_timeout_sec=0.0)
        for _ in range(4):
            r = await build(svc, budget)
            if r.delta_chunks_attempted == 0:
                break
        return await fingerprint(svc)
    finally:
        await svc.close()


def child(env: Env, stage: str) -> int:
    code = [sys.executable, __file__, "--child", stage, "--tier", env.args.tier, "--dim", str(env.args.dim), "--admin-dsn", env.app_dsn, "--neo4j", env.args.neo4j, "--tenant", rs.T]
    return subprocess.run(code, capture_output=True, text=True, check=False).returncode


async def run_child(args: argparse.Namespace) -> None:
    """Runs a build that dies, without any cleanup, right after `args.child` is recorded."""
    rs.T = args.tenant
    _, truth = gen.build(args.tier, 7)
    emb = rs.create_embedding_provider_from_env(default_dim=args.dim)
    svc = await rs.make_service(args.admin_dsn, rs.TruthLLM(truth, 0.0), emb, args.dim, args.neo4j)
    save = svc.vector_store.save_build_saga

    async def save_then_die(saga: Any) -> None:
        await save(saga)
        if saga.stage.value == args.child:
            os._exit(EXIT_KILLED)

    svc.vector_store.save_build_saga = save_then_die
    await build(svc, 10**6)


def compare(clean: dict, got: dict) -> tuple[bool, str]:
    notes = []
    for key in ("edges", "concepts", "conflicts", "selected"):
        a, b = {json.dumps(x) for x in clean[key]}, {json.dumps(x) for x in got[key]}
        if a != b:
            notes.append(f"{key}: {len(a - b)} missing, {len(b - a)} extra")
    for key in ("duplicate_edges", "duplicate_entities"):
        if got[key]:
            notes.append(f"{got[key]} {key.replace('_', ' ')}")
    return not notes, "; ".join(notes) or f"{len(got['edges'])} edges, {len(got['concepts'])} concepts"


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", default="S")
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--admin-dsn", required=True)
    ap.add_argument("--neo4j", required=True)
    ap.add_argument("--restart-pg", default="")
    ap.add_argument("--restart-neo4j", default="")
    ap.add_argument("--out", type=Path, default=Path("scale_out"))
    ap.add_argument("--child", default="", help=argparse.SUPPRESS)
    ap.add_argument("--tenant", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        await run_child(args)
        return 0
    rep = rs.Report()
    pages, truth = gen.build(args.tier, 7)
    big = 10**6

    async with Env(args, pages, truth) as env:
        clean = await settle(env, big)
    rep.add("clean run", f"{len(clean['edges'])} edges, {len(clean['concepts'])} concepts, {len(clean['conflicts'])} conflicts", "edges and concepts exist", bool(clean["edges"] and clean["concepts"]))

    for stage in STAGES:
        async with Env(args, pages, truth) as env:
            rc = await asyncio.to_thread(child, env, stage)
            ok, note = compare(clean, await settle(env, big))
        rep.add(f"killed after {stage}", "same as clean run" if ok else "different", "same as clean run", ok and rc == EXIT_KILLED, note if rc == EXIT_KILLED else f"the build was not killed (exit {rc}); {note}")

    async with Env(args, pages, truth) as env:
        svc = await env.service(fail_rate=0.2)
        try:
            r = await build(svc, big)
            shown = f"{r.delta_chunks_attempted - r.delta_chunks_extracted} chunks reported as not extracted"
        except Exception as exc:
            shown = f"build stopped: {type(exc).__name__}"
        await svc.close()
        ok, note = compare(clean, await settle(env, big))
    rep.add("20% of LLM calls failed", "same as clean run" if ok else "different", "same as clean run", ok, f"{shown}; {note}")

    async with Env(args, pages, truth) as env:
        one, two = await env.service(), await env.service()
        res = await asyncio.gather(build(one, big), build(two, big), return_exceptions=True)
        await one.close()
        await two.close()
        ok, note = compare(clean, await settle(env, big))
        errs = [type(x).__name__ for x in res if isinstance(x, BaseException)]
    rep.add("two builds at once", "same as clean run" if ok else "different", "same as clean run", ok, f"{note}; errors: {errs or 'none'}")

    for label, cmd in (("PostgreSQL", args.restart_pg), ("Neo4j", args.restart_neo4j)):
        if not cmd:
            continue
        async with Env(args, pages, truth) as env:
            svc = await env.service()
            started = asyncio.create_task(build(svc, big))
            await asyncio.sleep(3)
            still_running = not started.done()
            await asyncio.to_thread(subprocess.run, shlex.split(cmd), check=True, capture_output=True)
            outcome = (await asyncio.gather(started, return_exceptions=True))[0]
            try:
                await svc.close()
            except Exception as exc:
                print(f"closing after the restart: {type(exc).__name__}")
            for _ in range(60):
                try:
                    probe = await env.service()
                    await probe.vector_store.list_registered_kbs(tenant_id=rs.T)
                    await probe.graph_store.count_entities(rs.T)
                    await probe.close()
                    break
                except Exception:
                    time.sleep(2)
            ok, note = compare(clean, await settle(env, big))
        how = f"build {'failed with ' + type(outcome).__name__ if isinstance(outcome, BaseException) else 'finished'}"
        rep.add(f"{label} restarted during a build", "same as clean run" if ok else "different", "same as clean run", ok and still_running, f"{how}; {note}" + ("" if still_running else "; the build had already finished"))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"failure_report_{args.tier}.json").write_text(json.dumps({"tier": args.tier, "commit": rs.git_commit(), "rows": rep.rows}, indent=1), encoding="utf-8")
    return 0 if all(r["result"] != "MISS" for r in rep.rows) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
