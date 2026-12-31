"""
Finding documents: this project against Redis, with the same passages, the same vectors and the same questions.

    docker run -d --name bench-redis -p 127.0.0.1:6390:6379 redis:8
    pip install "redisvl>=0.35" ".[rerank]"
    export PGVECTOR_DSN=... KG_FABRIC_EMBEDDING_PROVIDER=... (as for examples/enterprise_bench/load.py, which fills the database)
    python redis_search.py --questions questions.jsonl --out redis.json

Redis is used as its Python library RedisVL shows it: one index with a text and a vector field, and `HybridQuery`
(command FT.HYBRID). It is measured with the defaults of the library, and with the best of the settings below, chosen
on every second question. No LLM is used.
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

T, KEEP = "bench", 40


class Forgetful(dict[str, Any]):
    """In place of the memory for vectors of questions: real people do not repeat the same 470 questions."""

    def __setitem__(self, *_: Any) -> None:
        return None


DEFAULTS: dict[str, Any] = {}
TUNE = [
    *({"combination_method": "RRF", "rrf_window": w, "knn_ef_runtime": 200} for w in (20, 40, 100, 200)),
    *({"combination_method": "RRF", "rrf_window": 100, "rrf_constant": c, "knn_ef_runtime": 200} for c in (10, 30)),
    *({"combination_method": "LINEAR", "linear_alpha": a, "knn_ef_runtime": 200} for a in (0.1, 0.3, 0.5, 0.7, 0.9)),
]


async def fill(svc: Any, url: str) -> Any:
    from redisvl.index import AsyncSearchIndex
    from redisvl.redis.utils import array_to_buffer

    st = svc.vector_store
    index = AsyncSearchIndex.from_dict(
        {
            "index": {"name": "bench", "prefix": "bench"},
            "fields": [
                {"name": "page", "type": "tag"},
                {"name": "text", "type": "text"},
                {"name": "vec", "type": "vector", "attrs": {"dims": st.canonical_dim, "algorithm": "hnsw", "distance_metric": "cosine", "datatype": "float32"}},
            ],
        },
        redis_url=url,
    )
    async with st._scoped_conn(T) as c:
        await c.execute("SET LOCAL statement_timeout = 0")
        rows = await c.fetch("SELECT chunk_id, metadata->>'page_id' AS page, text, canonical_embedding::text AS v FROM unified_rag_chunks WHERE tenant_id = $1", T)
    t = time.perf_counter()
    await index.create(overwrite=True, drop=True)
    data = ({"id": r["chunk_id"], "page": r["page"], "text": r["text"], "vec": array_to_buffer(json.loads(r["v"]), "float32")} for r in rows)
    while part := list(itertools.islice(data, 1000)):
        await index.load(part, id_field="id")
    while float((await index.info())["percent_indexed"]) < 1:
        await asyncio.sleep(0.5)
    print(len(rows), "passages in Redis in", round(time.perf_counter() - t, 1), "s", flush=True)
    return index


def interval(d: list[float]) -> str:
    rnd = random.Random(1)
    m = sorted(statistics.mean(rnd.choices(d, k=len(d))) for _ in range(5000))
    return f"{100 * statistics.mean(d):+.1f} points, 95%: {100 * m[125]:+.1f} to {100 * m[4875]:+.1f}"


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--redis", default="redis://127.0.0.1:6390")
    p.add_argument("--out", type=Path, default=Path("redis.json"))
    p.add_argument("--people", type=int, default=20)
    a = p.parse_args()
    from redisvl.query import HybridQuery

    from enterprise_kg_fabric.models import ChunkSearchRequest
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService

    qs = [q for q in map(json.loads, a.questions.read_text(encoding="utf-8").splitlines()) if q["expected_doc_ids"]]
    svc = EnterpriseKGOntologyService.from_env()
    index = await fill(svc, a.redis)
    emb, dim = svc.vector_store.embedding_provider, svc.vector_store.canonical_dim

    async def ours(q: str) -> list[str]:
        return [h.metadata.get("page_id") or h.doc_id for h in await svc.search_vector_chunks(ChunkSearchRequest(tenant_id=T, query=q, top_k=KEEP, caller_acl_groups=["public"]))]

    def redis_with(settings: dict[str, Any]) -> Any:
        async def run(q: str) -> list[str]:
            vec = await asyncio.to_thread(emb.embed_text, q, dim)
            return [r["page"] for r in await index.query(HybridQuery(q, "text", vec, "vec", num_results=KEEP, return_fields=["page"], **settings))]

        return run

    async def ask(run: Any, some: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for q in some:
            t = time.perf_counter()
            found = await run(q["question"])
            ms, gold = 1000 * (time.perf_counter() - t), set(q["expected_doc_ids"])
            out.append({"id": q["question_id"], "ms": ms, "r5": len(gold & set(found[:5])) / len(gold), "r10": len(gold & set(list(dict.fromkeys(found))[:10])) / len(gold), "given": len(set(found))})
        return out

    async def crowd(run: Any) -> dict[str, float]:
        """So many people ask without a pause for 30 seconds, each a different question."""
        ms: list[float] = []
        end, order = time.perf_counter() + 30, itertools.cycle(qs)

        async def one() -> None:
            while time.perf_counter() < end:
                t = time.perf_counter()
                await run(next(order)["question"])
                ms.append(1000 * (time.perf_counter() - t))

        await asyncio.gather(*(one() for _ in range(a.people)))
        ms.sort()
        return {"questions_per_second": round(len(ms) / 30, 1), "median_ms": round(ms[len(ms) // 2]), "p95_ms": round(ms[int(0.95 * len(ms))])}

    mean = lambda rows, k: round(100 * statistics.mean(r[k] for r in rows), 1)  # noqa: E731
    report: dict[str, Any] = {"tuning": []}
    dev = qs[::2]
    await ask(ours, qs[:20])
    for s in TUNE:
        rows = await ask(redis_with(s), dev)
        report["tuning"].append({"settings": s, "first5": mean(rows, "r5"), "first10": mean(rows, "r10")})
        print(report["tuning"][-1], flush=True)
    best = max(report["tuning"], key=lambda x: (x["first5"], x["first10"]))["settings"]
    ways = {"ours": ours, "redis, defaults": redis_with(DEFAULTS), "redis, tuned": redis_with(best)}
    report["best"] = best
    async with svc.vector_store._scoped_conn(T) as c:
        report["login"] = dict(await c.fetchrow("SELECT current_user::text AS name, rolsuper OR rolbypassrls AS sees_everything FROM pg_roles WHERE rolname = current_user"))
    print(report["login"], flush=True)
    for name, run in ways.items():
        emb._text_vec_cache = Forgetful()
        rows = await ask(run, qs)
        ms = sorted(r["ms"] for r in rows)
        whole = await crowd(run)
        emb._text_vec_cache = {}
        for q in qs:
            emb.embed_text(q["question"], dim)
        report[name] = {
            "first5": mean(rows, "r5"), "first10": mean(rows, "r10"), "first5_other_half": mean(rows[1::2], "r5"), "documents_given": round(statistics.mean(r["given"] for r in rows), 1),
            "median_ms": round(ms[len(ms) // 2]), "p95_ms": round(ms[int(0.95 * len(ms))]), "crowd": whole, "crowd_vectors_ready": await crowd(run), "rows": rows,
        }
        print(name, {k: v for k, v in report[name].items() if k != "rows"}, flush=True)
    for name in ("redis, defaults", "redis, tuned"):
        for k in ("r5", "r10"):
            report[f"ours minus {name}, {k}"] = interval([x[k] - y[k] for x, y in zip(report["ours"]["rows"], report[name]["rows"], strict=True)])
            print(f"ours minus {name}, {k}:", report[f"ours minus {name}, {k}"])
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    await svc.close()


if __name__ == "__main__":
    asyncio.run(main())
