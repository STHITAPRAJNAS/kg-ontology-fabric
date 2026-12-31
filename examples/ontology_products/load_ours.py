"""
Loads the databases of the test into this project, one knowledge base for each, with the column descriptions that
come with the data. No language model is used.

    python examples/ontology_products/load_ours.py --databases <folder with NAME/NAME.sqlite and NAME/metadata.json>

`metadata.json` is written from the description files of BIRD by NVIDIA's own script (`seed_bird.py`), so both products
get the same text. The settings of the service are read from the environment, as always.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

TENANT = "onto"


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--databases", type=Path, required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    from enterprise_kg_fabric.catalog_ingestor import CatalogIngestionRequest, DataPlatformCatalogIngestor
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService

    svc = EnterpriseKGOntologyService.from_env()
    for file in sorted(a.databases.glob("*/*.sqlite")):
        db = file.stem
        if a.only and db not in a.only:
            continue
        t0 = time.perf_counter()
        tables = await DataPlatformCatalogIngestor.fetch_sqlite_catalog(file, catalog_name=db, example_values=True)
        told = {n.lower(): t for n, t in json.loads((file.parent / "metadata.json").read_text(encoding="utf-8")).items()}
        for t in tables:
            about = told.get(t.table_name.lower()) or {}
            t.comment = about.get("description") or ""
            texts = {c["name"].lower(): c.get("description") or "" for c in about.get("columns", [])}
            for c in t.columns:
                c.comment = texts.get(c.name.lower(), "")
        r = await svc.ingest_data_platform_catalog(CatalogIngestionRequest(tenant_id=TENANT, kb_id=db, platform="sqlite", tables=tables))
        described = sum(bool(c.comment) for t in tables for c in t.columns)
        print(json.dumps({"db": db, "tables": r.tables_ingested, "columns": sum(len(t.columns) for t in tables), "described": described, "seconds": round(time.perf_counter() - t0, 1)}), flush=True)
    await svc.close()


if __name__ == "__main__":
    asyncio.run(main())
