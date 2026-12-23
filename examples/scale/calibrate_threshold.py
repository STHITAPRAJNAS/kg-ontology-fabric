"""
Picks the evidence threshold on the calibration half of the questions (plan Task 18).

    python examples/scale/calibrate_threshold.py --tier S --admin-dsn postgresql://...

Prints, for each threshold, how many answerable questions keep their right passage and how many
questions about absent topics are refused. Never uses the held-out half.
"""
from __future__ import annotations

import argparse
import asyncio
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_corpus as gen  # noqa: E402
import run_scale as rs  # noqa: E402

from enterprise_kg_fabric.concept_flow import chunk_relevance  # noqa: E402
from enterprise_kg_fabric.models import ChunkSearchRequest  # noqa: E402


async def main() -> None:
    import asyncpg

    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", default="S")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--admin-dsn", required=True)
    a = ap.parse_args()
    pages, truth = gen.build(a.tier, a.seed)
    db, pw = f"kgf_cal_{secrets.token_hex(3)}", secrets.token_hex(12)
    adm = await asyncpg.connect(a.admin_dsn)
    await adm.execute(f'CREATE DATABASE "{db}"')
    emb = rs.create_embedding_provider_from_env(default_dim=a.dim)
    try:
        await gen.load(pages, truth, rs.with_db(a.admin_dsn, db), emb, a.dim)
        owner = rs.PostgresPgVectorStoreAdapter(dsn=rs.with_db(a.admin_dsn, db), embedding_provider=emb, canonical_dim=a.dim)
        await owner.migrate_schema_and_rls(app_role_name=rs.ROLE, app_role_password=pw)
        await owner.close()
        svc = await rs.make_service(rs.with_db(a.admin_dsn, db, rs.ROLE, pw), rs.TruthLLM(truth), emb, a.dim, "")
        for sp in truth["spaces"]:
            await svc.register_vector_kb(rs.registration(sp, a.dim, emb))
        await svc.hydrate_from_registered_legacy_kbs(tenant_id=rs.T)
        good, absent = [], []
        for q in truth["questions"]:
            if q["split"] != "calibration" or q["type"] in ("conflict", "relationship"):
                continue
            hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id=rs.T, query=q["q"], top_k=6))
            rel = [(chunk_relevance(q["q"], h, svc.query.reranker), h.text) for h in hits]
            if q["type"] == "unanswerable":
                absent.append(max((r for r, _ in rel), default=0.0))
            elif all(truth["pages"]["::".join(p)]["acl"] is not None for p in q["pages"]):
                key = q["keys"][0].split(". ", 1)[-1]
                good.append(max((r for r, t in rel if key in t), default=-1.0))
        found = [g for g in good if g >= 0]
        print(f"{len(good)} answerable, right passage retrieved for {len(found)}; {len(absent)} about absent topics")
        for t in (0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0):
            print(f"threshold {t:.2f}: keeps {sum(g >= t for g in found)}/{len(found)}, refuses {sum(x < t for x in absent)}/{len(absent)}")
        await svc.close()
    finally:
        await adm.execute(f'DROP DATABASE IF EXISTS "{db}" WITH (FORCE)')
        await adm.close()


if __name__ == "__main__":
    asyncio.run(main())
