"""
Loads EnterpriseRAG-Bench (github.com/onyx-dot-app/EnterpriseRAG-Bench) through the folder source, one
knowledge base per kind of source. `--docs N` takes all 722 gold documents and N others, picked at
random with a fixed seed and nested: a larger set contains the smaller ones. 0 takes all 512,000.

    set PGVECTOR_DSN to an EMPTY throwaway database, then
    python examples/enterprise_bench/load.py --bench erb --docs 5000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path
from typing import Any

T = "bench"


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--docs", type=int, default=5000)
    ap.add_argument("--index-last", action="store_true", help="build the vector index once, after the load")
    ap.add_argument("--out", type=Path, default=Path("bench_load.json"))
    a = ap.parse_args()
    root = (a.bench / "generated_data" / "sources").resolve()
    os.environ["KG_FABRIC_CONN_BENCH"] = str(root)

    from enterprise_kg_fabric.connectors import ContentSourceConfig, SourceItem
    from enterprise_kg_fabric.connectors.folder import Folder
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService

    index = json.loads((a.bench / "generated_data" / "uuid_index.json").read_text(encoding="utf-8"))
    gold = {d for line in (a.bench / "questions.jsonl").open(encoding="utf-8") for d in json.loads(line)["expected_doc_ids"]}
    rest = sorted(set(index) - gold)
    random.Random(7).shuffle(rest)
    take = {index[d] for d in [*gold, *(rest if not a.docs else rest[: a.docs])] if d in index}

    walk = Folder._walk

    def some(self: Folder) -> list[SourceItem]:
        return [i for i in walk(self) if i.item_id in take]

    Folder._walk = some  # type: ignore[method-assign]
    svc = EnterpriseKGOntologyService.from_env()
    if hasattr(svc.vector_store, "migrate_schema_and_rls"):
        await svc.vector_store.migrate_schema_and_rls()
    if a.index_last:
        await svc.vector_store.suspend_vector_index()  # type: ignore[attr-defined]
    report: dict[str, Any] = {"documents": len(take), "sources": {}}
    t0 = time.perf_counter()
    for kind in sorted(p.name for p in root.iterdir() if p.is_dir()):
        await svc.sources.register(
            ContentSourceConfig(
                source_id=kind, tenant_id=T, kind="folder", kb_id=f"kb_{kind}", base_url_env="KG_FABRIC_CONN_BENCH", spaces=[kind],
                default_readers=["public"], options={"json_id": "dataset_doc_uuid"},
            )
        )
        t = time.perf_counter()
        r = await svc.sources.sync(T, kind)
        report["sources"][kind] = {"added": r["added"], "failed": r["failed_count"], "skipped": r["skipped"], "seconds": round(time.perf_counter() - t)}
        print(kind, report["sources"][kind], flush=True)
    report["load_seconds"] = round(time.perf_counter() - t0)
    if a.index_last:
        await svc.vector_store.build_vector_index()  # type: ignore[attr-defined]
    report["seconds"] = round(time.perf_counter() - t0)
    print({k: v for k, v in report.items() if k != "sources"})
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    await svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
