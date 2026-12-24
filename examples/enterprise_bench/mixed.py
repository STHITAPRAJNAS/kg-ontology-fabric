"""
One tenant with everything: the documents of EnterpriseRAG-Bench (nine knowledge bases, already loaded by
load.py) and the tables of 19 public databases (BIRD mini-dev, Spider dev, Chinook), one knowledge base
per database. Questions about documents and questions about tables go to the same endpoints, without
saying which kind they are. No LLM is used.

    python examples/enterprise_bench/mixed.py --bench erb --sql-data <folder> --out mixed.json

`--sql-data` is the folder that live_docker_simulated_warehouses_real_schemas_ablation.py describes.
A table counts as found when its catalog page is among the first k results, or its full name is in the
context pack. The metadata is read from the database files; nothing is queried to answer.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
T = "bench"


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--sql-data", type=Path, required=True)
    ap.add_argument("--loaded", action="store_true", help="the tables are in the database already")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("bench_mixed.json"))
    a = ap.parse_args()
    from live_docker_simulated_warehouses_real_schemas_ablation import gold_tables, read_sqlite_schema

    from enterprise_kg_fabric.catalog_ingestor import CatalogColumnSpec, CatalogForeignKeySpec, CatalogIngestionRequest, CatalogTableSpec
    from enterprise_kg_fabric.models import ChunkSearchRequest
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService
    from enterprise_kg_fabric.services.context_service import ContextRequest

    svc = EnterpriseKGOntologyService.from_env()
    d = a.sql_data
    dbs = {p.stem: p for g in ("bird_minidev_2026/dev_databases/*/*.sqlite", "spider_dev/database/*/*.sqlite", "Chinook_Sqlite.sqlite") for p in sorted(d.glob(g))}
    schema = {n: read_sqlite_schema(p) for n, p in dbs.items()}
    table_q = [(j["db_id"], j["question"], j["SQL"]) for j in map(json.loads, filter(str.strip, (d / "bird_minidev_2026/mini_dev_sqlite.jsonl").read_text(encoding="utf-8").splitlines()))]
    table_q += [(j["db_id"], j["question"], j["query"]) for j in json.loads((d / "spider_dev/dev.json").read_text(encoding="utf-8"))]
    table_q = [(n, q, {f"lake.{n}.{t}".lower() for t in gold_tables(sql, list(schema[n]))}) for n, q, sql in table_q if n in schema]
    table_q = [x for x in table_q if x[2]][:: a.every]
    doc_q = [q for q in map(json.loads, (a.bench / "questions.jsonl").open(encoding="utf-8")) if q["expected_doc_ids"]][:: a.every]
    report: dict[str, Any] = {"databases": len(schema), "tables": sum(map(len, schema.values())), "document_questions": len(doc_q), "table_questions": len(table_q)}

    async def documents() -> dict[str, float]:
        r5, ctx = [], []
        for q in doc_q:
            gold = set(q["expected_doc_ids"])
            hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id=T, query=q["question"], top_k=40))
            r5.append(len(gold & {h.metadata.get("page_id") or h.doc_id for h in hits[:5]}) / len(gold))
            p = await svc.get_context(ContextRequest(tenant_id=T, query=q["question"], max_tokens=6000, depth="wide"))
            ctx.append(len(gold & {s.page_id for i in p.items for s in i.sources}) / len(gold))
        return {"search recall@5": round(100 * statistics.mean(r5), 1), "get_context recall": round(100 * statistics.mean(ctx), 1)}

    if not a.loaded:
        report["documents alone"] = await documents()
        print("documents alone", report["documents alone"], flush=True)
    t0 = time.perf_counter()
    for n, tables in (() if a.loaded else schema.items()):
        specs = [
            CatalogTableSpec(
                catalog_name="lake", schema_name=n, table_name=t,
                columns=[CatalogColumnSpec(name=c[0], data_type=c[1], nullable=c[2], is_primary_key=c[3]) for c in s["columns"]],
                foreign_keys=[CatalogForeignKeySpec(from_column=f, to_table=f"lake.{n}.{to}", to_column=c) for f, to, c in s["fks"]],
            )
            for t, s in tables.items()
        ]
        await svc.ingest_data_platform_catalog(CatalogIngestionRequest(tenant_id=T, kb_id=f"kb_lake_{n}", tables=specs))
    report["tables loaded in s"] = round(time.perf_counter() - t0)
    print("loaded", report["tables loaded in s"], "s", flush=True)
    report["documents with tables beside them"] = await documents()
    print("documents with tables", report["documents with tables beside them"], flush=True)

    page = {f"cat_databricks_lake_{n}_{t}".replace(".", "_").lower(): f"lake.{n}.{t}".lower() for n, tabs in schema.items() for t in tabs}
    rows = []
    for n, q, gold in table_q:
        hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id=T, query=q, top_k=40))
        found = [page.get(h.doc_id.lower(), "") for h in hits]
        t1 = time.perf_counter()
        p = await svc.get_context(ContextRequest(tenant_id=T, query=q, max_tokens=6000, depth="wide"))
        low = p.text.lower()
        rows.append({
            "db": n, "ms": (time.perf_counter() - t1) * 1000, "first5": len(gold & set(found[:5])) / len(gold), "first10": len(gold & set(found[:10])) / len(gold),
            "context": sum(g in low for g in gold) / len(gold), "all": all(g in low for g in gold), "tables_in_first5": sum(bool(f) for f in found[:5]),
            "right_db_first": bool(found and found[0].startswith(f"lake.{n}.".lower())),
        })  # fmt: skip
    m = lambda k: round(100 * statistics.mean(r[k] for r in rows), 1)  # noqa: E731
    report["table questions"] = {
        "search recall@5": m("first5"), "search recall@10": m("first10"), "get_context recall": m("context"), "all right tables in the context": m("all"),
        "first result is from the right database": m("right_db_first"), "table pages among the first 5": round(statistics.mean(r["tables_in_first5"] for r in rows), 1),
        "get_context p50 ms": round(statistics.median(r["ms"] for r in rows)),
    }
    print("table questions", report["table questions"], flush=True)
    a.out.write_text(json.dumps({**report, "rows": rows}, indent=1), encoding="utf-8")
    await svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
