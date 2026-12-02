"""
Simulated Warehouses, Real Schemas: Connector Fidelity + Retrieval Ablation (no cloud accounts needed)

Proves the data-platform layer WITHOUT a Databricks or Snowflake account, on the live Docker stack
(PostgreSQL 16 + pgvector, Neo4j 5):

  1. Serves the REAL schemas of public SQL benchmarks (BIRD mini-dev, Spider dev, Chinook: real tables,
     columns, primary keys, foreign keys) through
       - a fake Databricks Unity Catalog REST API (OAuth M2M token exchange + paginated list APIs),
       - a stub Snowflake driver (INFORMATION_SCHEMA + SHOW PRIMARY KEYS / SHOW IMPORTED KEYS),
       - the real SQLite connector,
     so the fabric's ACTUAL crawlers run end to end. Only the network socket is replaced.
  2. Checks crawl fidelity against the source databases (tables, columns, primary keys, foreign keys).
  3. Answers "does the ontology/graph earn its place?" with an ablation over the benchmarks' real
     questions. Half of each database's gold SQL is mined as query history; the other half is held out:
       A. schema text only        (hybrid vector + BM25 over catalog documents: a plain vector DB of DDL)
       B. + induced domain ontology documents
       C. GraphRAG                (chunks + graph facts)
       D. GraphRAG after mining the query-history half
     Metrics: gold-table recall, all-gold-tables-found, and for multi-table questions whether the
     returned context also carries the join evidence that connects the gold tables.

Data: point --data-root (or KG_FABRIC_SQL_BENCH_ROOT) at a folder holding
  bird_minidev_2026/{mini_dev_sqlite.jsonl,dev_databases/<db>/<db>.sqlite},
  spider_dev/{dev.json,database/<db>/<db>.sqlite} and optionally Chinook_Sqlite.sqlite.
Writes only tenant `t_sim_warehouses` (purged at start, and at the end unless --keep).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import json
import os
import re
import sqlite3
import statistics
import sys
import time
import types
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from enterprise_kg_fabric import (  # noqa: E402
    ChunkSearchRequest,
    DataPlatformCatalogIngestor,
    EnterpriseKGOntologyService,
    FederatedEmbeddingModelRouter,
    GraphRAGQueryRequest,
    Neo4jOpenCypherGraphAdapter,
    PostgresPgVectorStoreAdapter,
    SentenceTransformerEmbeddingProvider,
    SqlQueryHistoryRecord,
    SqlQueryMiningRequest,
    WarehouseConnectorConfig,
)

PG_PASS = os.getenv("KG_FABRIC_PG_PASS", "kg_platform_" + "secret")
PG_DSN = (
    f"postgresql://{os.getenv('KG_FABRIC_PG_USER', 'kg_admin')}:{PG_PASS}"
    f"@{os.getenv('PGHOST', '127.0.0.1')}:{os.getenv('PGPORT', '5434')}/{os.getenv('PGDATABASE', 'enterprise_kg_fabric')}"
)
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7688")
NEO4J_PASS = os.getenv("KG_FABRIC_NEO4J_PASS", PG_PASS)
TENANT = "t_sim_warehouses"
DBX_CATALOG, SF_DATABASE = "bird_lakehouse", "SPIDER_DW"
SIM_CLIENT_ID, SIM_CLIENT_SECRET, SIM_ACCESS_TOKEN = "sim-sp-client", "sim-sp-secret", "sim-access-token"


# ----------------------------------------------------------------------------- real schemas
def read_sqlite_schema(db: Path) -> dict[str, dict[str, Any]]:
    """{table: {"columns": [(name, type, nullable, is_pk)], "fks": [(from_col, to_table, to_col)]}}"""
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        out: dict[str, dict[str, Any]] = {}
        names = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        for t in names:
            cols = [
                (str(r[1]), str(r[2] or "TEXT").upper(), int(r[3] or 0) == 0 and int(r[5] or 0) == 0, int(r[5] or 0) > 0)
                for r in conn.execute(f'PRAGMA table_info("{t}")')
            ]
            fks = [
                (str(r[3]), str(r[2]), str(r[4] or "id")) for r in conn.execute(f'PRAGMA foreign_key_list("{t}")')
            ]
            out[t] = {"columns": cols, "fks": fks}
        return out
    finally:
        conn.close()


# ----------------------------------------------------------------------------- fake Databricks
def build_fake_unity_catalog(schemas: dict[str, dict[str, dict[str, Any]]], page_size: int = 4) -> tuple[FastAPI, dict[str, int]]:
    """Unity Catalog REST look-alike: `/oidc/v1/token`, paginated `/schemas` and `/tables`."""
    app = FastAPI()
    stats = {"token_exchanges": 0, "list_calls": 0, "pages_with_next_token": 0, "rejected_auth": 0}

    def _page(items: list[dict[str, Any]], key: str, token: str) -> dict[str, Any]:
        start = int(token or 0)
        body: dict[str, Any] = {key: items[start : start + page_size]}
        if start + page_size < len(items):
            body["next_page_token"] = str(start + page_size)
            stats["pages_with_next_token"] += 1
        stats["list_calls"] += 1
        return body

    def _authorized(request: Request) -> bool:
        ok = request.headers.get("authorization") == f"Bearer {SIM_ACCESS_TOKEN}"
        stats["rejected_auth"] += 0 if ok else 1
        return ok

    @app.post("/oidc/v1/token")
    async def token(request: Request) -> JSONResponse:
        form = parse_qs((await request.body()).decode())
        basic = "Basic " + base64.b64encode(f"{SIM_CLIENT_ID}:{SIM_CLIENT_SECRET}".encode()).decode()
        if request.headers.get("authorization") != basic or form.get("grant_type") != ["client_credentials"]:
            return JSONResponse({"error": "invalid_client"}, status_code=401)
        stats["token_exchanges"] += 1
        return JSONResponse({"access_token": SIM_ACCESS_TOKEN, "token_type": "Bearer", "expires_in": 3600})

    @app.get("/api/2.1/unity-catalog/schemas")
    async def list_schemas(request: Request, catalog_name: str, page_token: str = "") -> JSONResponse:
        if not _authorized(request):
            return JSONResponse({"error_code": "UNAUTHENTICATED"}, status_code=401)
        items = [{"name": "information_schema", "catalog_name": catalog_name}] + [
            {"name": s, "catalog_name": catalog_name} for s in sorted(schemas)
        ]
        return JSONResponse(_page(items, "schemas", page_token))

    @app.get("/api/2.1/unity-catalog/tables")
    async def list_tables(request: Request, catalog_name: str, schema_name: str, page_token: str = "") -> JSONResponse:
        if not _authorized(request):
            return JSONResponse({"error_code": "UNAUTHENTICATED"}, status_code=401)
        items = []
        for t, spec in sorted(schemas.get(schema_name, {}).items()):
            constraints: list[dict[str, Any]] = []
            pk_cols = [c[0] for c in spec["columns"] if c[3]]
            if pk_cols:
                constraints.append({"primary_key_constraint": {"name": f"pk_{t}", "child_columns": pk_cols}})
            for from_col, to_table, to_col in spec["fks"]:
                constraints.append(
                    {
                        "foreign_key_constraint": {
                            "name": f"fk_{t}_{from_col}",
                            "child_columns": [from_col],
                            "parent_table": f"{catalog_name}.{schema_name}.{to_table}",
                            "parent_columns": [to_col],
                        }
                    }
                )
            items.append(
                {
                    "name": t,
                    "catalog_name": catalog_name,
                    "schema_name": schema_name,
                    "table_type": "MANAGED",
                    "data_source_format": "DELTA",
                    "updated_at": 1764633600000,
                    "columns": [
                        {"name": c[0], "type_text": c[1], "type_name": c[1], "nullable": c[2], "position": i}
                        for i, c in enumerate(spec["columns"])
                    ],
                    "table_constraints": constraints,
                }
            )
        return JSONResponse(_page(items, "tables", page_token))

    return app, stats


@contextlib.contextmanager
def route_httpx_to(app: FastAPI):
    """Send every `httpx.AsyncClient` created inside the block to `app` (replaces the socket only)."""
    real = httpx.AsyncClient

    class _Routed(real):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("transport", httpx.ASGITransport(app=app))
            super().__init__(*args, **kwargs)

    httpx.AsyncClient = _Routed  # type: ignore[misc]
    try:
        yield
    finally:
        httpx.AsyncClient = real  # type: ignore[misc]


# ----------------------------------------------------------------------------- fake Snowflake
def install_fake_snowflake_driver(schemas: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Registers a stand-in `snowflake.connector` answering the exact statements the crawler issues.
    Identifiers are upper-cased, as Snowflake does for unquoted names."""
    stats: dict[str, Any] = {"connect_kwargs": None, "statements": []}

    class _Cursor:
        def __init__(self) -> None:
            self._rows: list[dict[str, Any]] = []

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            stats["statements"].append(" ".join(sql.split())[:80])
            only_schema = params[0] if params and "TABLE_SCHEMA = %s" in sql else None
            rows: list[dict[str, Any]] = []
            for sch, tables in schemas.items():
                s_up = sch.upper()
                if only_schema and s_up != only_schema:
                    continue
                for t, spec in tables.items():
                    t_up = t.upper()
                    if "INFORMATION_SCHEMA.TABLES" in sql:
                        rows.append({"TABLE_CATALOG": SF_DATABASE, "TABLE_SCHEMA": s_up, "TABLE_NAME": t_up,
                                     "TABLE_TYPE": "BASE TABLE", "COMMENT": None, "TABLE_OWNER": "SYSADMIN"})
                    elif "INFORMATION_SCHEMA.COLUMNS" in sql:
                        rows += [{"TABLE_CATALOG": SF_DATABASE, "TABLE_SCHEMA": s_up, "TABLE_NAME": t_up,
                                  "COLUMN_NAME": c[0].upper(), "DATA_TYPE": c[1], "IS_NULLABLE": "YES" if c[2] else "NO",
                                  "COMMENT": None} for c in spec["columns"]]
                    elif sql.startswith("SHOW PRIMARY KEYS"):
                        rows += [{"database_name": SF_DATABASE, "schema_name": s_up, "table_name": t_up,
                                  "column_name": c[0].upper(), "key_sequence": i + 1, "constraint_name": f"PK_{t_up}"}
                                 for i, c in enumerate(x for x in spec["columns"] if x[3])]
                    elif sql.startswith("SHOW IMPORTED KEYS"):
                        rows += [{"pk_database_name": SF_DATABASE, "pk_schema_name": s_up, "pk_table_name": to_t.upper(),
                                  "pk_column_name": to_c.upper(), "fk_database_name": SF_DATABASE, "fk_schema_name": s_up,
                                  "fk_table_name": t_up, "fk_column_name": f.upper(), "key_sequence": 1,
                                  "fk_name": f"FK_{t_up}_{f.upper()}"} for f, to_t, to_c in spec["fks"]]
            self._rows = rows

        def fetchall(self) -> list[dict[str, Any]]:
            return self._rows

        def close(self) -> None:
            return None

    class _Conn:
        def cursor(self, _cursor_cls: Any = None) -> _Cursor:
            return _Cursor()

        def close(self) -> None:
            return None

    def connect(**kwargs: Any) -> _Conn:
        stats["connect_kwargs"] = {k: ("***" if k in {"password", "private_key"} else v) for k, v in kwargs.items()}
        return _Conn()

    pkg, mod = types.ModuleType("snowflake"), types.ModuleType("snowflake.connector")
    mod.connect, mod.DictCursor = connect, object  # type: ignore[attr-defined]
    pkg.connector = mod  # type: ignore[attr-defined]
    sys.modules["snowflake"], sys.modules["snowflake.connector"] = pkg, mod
    return stats


# ----------------------------------------------------------------------------- evaluation helpers
def gold_tables(sql: str, tables: list[str]) -> set[str]:
    low = sql.lower()
    return {t.lower() for t in tables if re.search(r"(?<!\w)[`\"\[]?" + re.escape(t.lower()) + r"[`\"\]]?(?!\w)", low)}


def joined(gold: set[str], pairs: set[frozenset[str]]) -> bool:
    """True when the gold tables form one connected component through `pairs`."""
    seen, todo = set(), [next(iter(gold))]
    while todo:
        cur = todo.pop()
        if cur in seen:
            continue
        seen.add(cur)
        todo += [o for p in pairs if cur in p for o in p if o != cur and o in gold]
    return seen == gold


def pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


async def main() -> None:
    ap = argparse.ArgumentParser(description="Simulated warehouses, real schemas: connector fidelity + retrieval ablation")
    ap.add_argument("--data-root", default=os.getenv("KG_FABRIC_SQL_BENCH_ROOT", str(ROOT.parent / "adk-auto-ontology-nl2sql" / "benchmarks" / ".cache")))
    ap.add_argument("--limit", type=int, default=0, help="Evaluate at most N held-out questions (0 = all)")
    ap.add_argument("--keep", action="store_true", help="Keep tenant t_sim_warehouses after the run")
    ap.add_argument("--out", default=str(ROOT / "simulated_warehouse_ablation_report.json"))
    args = ap.parse_args()
    data = Path(args.data_root)
    bird_dbs = {p.stem: p for p in sorted(data.glob("bird_minidev_2026/dev_databases/*/*.sqlite"))}
    spider_dbs = {p.stem: p for p in sorted(data.glob("spider_dev/database/*/*.sqlite"))}
    chinook = data / "Chinook_Sqlite.sqlite"
    if not bird_dbs or not spider_dbs:
        raise SystemExit(f"No benchmark databases under {data}. See the module docstring for the expected layout.")

    bird = {d: read_sqlite_schema(p) for d, p in bird_dbs.items()}
    spider = {d: read_sqlite_schema(p) for d, p in spider_dbs.items()}
    lite = {"chinook": read_sqlite_schema(chinook)} if chinook.exists() else {}
    truth = {**bird, **spider, **lite}
    fqn_of: dict[str, tuple[str, str]] = {}  # lower fqn -> (db, lower table)
    for d, tabs in bird.items():
        fqn_of.update({f"{DBX_CATALOG}.{d}.{t}".lower(): (d, t.lower()) for t in tabs})
    for d, tabs in spider.items():
        fqn_of.update({f"{SF_DATABASE}.{d}.{t}".lower(): (d, t.lower()) for t in tabs})
    for d, tabs in lite.items():
        fqn_of.update({f"{d}.main.{t}".lower(): (d, t.lower()) for t in tabs})

    def counts(group: dict[str, dict[str, dict[str, Any]]]) -> dict[str, int]:
        return {
            "tables": sum(len(t) for t in group.values()),
            "columns": sum(len(s["columns"]) for t in group.values() for s in t.values()),
            "primary_key_columns": sum(1 for t in group.values() for s in t.values() for c in s["columns"] if c[3]),
            "foreign_keys": sum(len(s["fks"]) for t in group.values() for s in t.values()),
        }

    questions: list[tuple[str, str, str]] = []
    for line in (data / "bird_minidev_2026" / "mini_dev_sqlite.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            j = json.loads(line)
            questions.append((j["db_id"], j["question"], j["SQL"]))
    for j in json.loads((data / "spider_dev" / "dev.json").read_text(encoding="utf-8")):
        questions.append((j["db_id"], j["question"], j["query"]))
    questions = [q for q in questions if q[0] in truth]
    print("=" * 100)
    print(" SIMULATED WAREHOUSES, REAL SCHEMAS: CONNECTOR FIDELITY + RETRIEVAL ABLATION")
    print("=" * 100)
    print(f"source: {len(truth)} real databases, {counts(truth)}, {len(questions)} real questions with gold SQL")

    embedder = SentenceTransformerEmbeddingProvider(default_dim=256, model_name="all-MiniLM-L6-v2", fallback_on_error=False, batch_size=128)
    embedder.embed_text("warmup", dim=384)
    router = FederatedEmbeddingModelRouter(embedder)
    router.register_model_provider("all-MiniLM-L6-v2", embedder, 384)
    svc = EnterpriseKGOntologyService(
        vector_store=PostgresPgVectorStoreAdapter(dsn=PG_DSN, embedding_provider=embedder, canonical_dim=256, model_router=router),
        graph_store=Neo4jOpenCypherGraphAdapter(uri=NEO4J_URI, username="neo4j", password=NEO4J_PASS),
        embedding_provider=embedder,
        model_router=router,
        min_kb_support_for_approval=1,
        min_chunk_support_for_approval=1,
    )
    report: dict[str, Any] = {"source": counts(truth), "platforms": {}, "ablation": {}}
    failures: list[str] = []
    try:
        await svc.purge_tenant(TENANT)

        # ------------------------------------------------------------------ 1. crawl through the real crawlers
        fake_uc, uc_stats = build_fake_unity_catalog(bird)
        sf_stats = install_fake_snowflake_driver(spider)
        os.environ.update(
            KG_FABRIC_CONN_SIM_DBX_HOST="https://sim-workspace.cloud.databricks.test",
            KG_FABRIC_CONN_SIM_DBX_CLIENT_ID=SIM_CLIENT_ID,
            KG_FABRIC_CONN_SIM_DBX_CLIENT_SECRET=SIM_CLIENT_SECRET,
            KG_FABRIC_CONN_SIM_SF_PASSWORD="sim-snowflake-password",
        )
        connectors = [
            (WarehouseConnectorConfig(connector_id="sim_databricks", tenant_id=TENANT, kb_id="kb_dbx", platform="databricks",
                                      host_or_dsn_env="KG_FABRIC_CONN_SIM_DBX_HOST", client_id_env="KG_FABRIC_CONN_SIM_DBX_CLIENT_ID",
                                      client_secret_env="KG_FABRIC_CONN_SIM_DBX_CLIENT_SECRET", catalog_name=DBX_CATALOG), bird),
            (WarehouseConnectorConfig(connector_id="sim_snowflake", tenant_id=TENANT, kb_id="kb_sf", platform="snowflake",
                                      token_or_password_env="KG_FABRIC_CONN_SIM_SF_PASSWORD", account="sim_account",
                                      user="SVC_KG_FABRIC", catalog_name=SF_DATABASE), spider),
        ]
        if lite:
            connectors.append((WarehouseConnectorConfig(connector_id="real_sqlite", tenant_id=TENANT, kb_id="kb_sqlite", platform="sqlite",
                                                        sqlite_path=str(chinook), catalog_name="chinook", schema_names=["main"]), lite))
        t0 = time.perf_counter()
        for cfg, group in connectors:
            await svc.register_warehouse_connector(cfg)
            with route_httpx_to(fake_uc) if cfg.platform == "databricks" else contextlib.nullcontext():
                crawled = await DataPlatformCatalogIngestor.crawl_connector(cfg)
            got = {
                "tables": len(crawled),
                "columns": sum(len(t.columns) for t in crawled),
                "primary_key_columns": sum(1 for t in crawled for c in t.columns if c.is_primary_key),
                "foreign_keys": sum(len(t.foreign_keys) for t in crawled),
            }
            want = counts(group)
            with route_httpx_to(fake_uc) if cfg.platform == "databricks" else contextlib.nullcontext():
                rep = await svc.sync_warehouse_connector(TENANT, cfg.connector_id, auto_build_graph=False)
            report["platforms"][cfg.platform] = {
                "source": want, "crawled": got, "exact_match": got == want,
                "domain_classes_induced": rep.domain_classes_induced, "domain_relations_induced": rep.domain_relations_induced,
            }
            print(f"[1] {cfg.platform:<10} source={want}\n               crawled={got}  -> {'EXACT' if got == want else 'MISMATCH'}"
                  f" | classes={rep.domain_classes_induced} relations={rep.domain_relations_induced}")
            if got != want:
                failures.append(f"{cfg.platform} crawl does not match the source schema: {got} != {want}")
        print(f"    Databricks simulator: OAuth exchanges={uc_stats['token_exchanges']} list calls={uc_stats['list_calls']} "
              f"paginated pages followed={uc_stats['pages_with_next_token']} rejected auth={uc_stats['rejected_auth']}")
        print(f"    Snowflake stub: connect({sf_stats['connect_kwargs']}) statements={len(sf_stats['statements'])}")
        report["simulators"] = {"databricks": uc_stats, "snowflake_statements": sf_stats["statements"]}
        if uc_stats["token_exchanges"] < 1 or uc_stats["pages_with_next_token"] < 1:
            failures.append("Databricks crawl did not exercise OAuth and pagination")
        build = await svc.build_or_update_knowledge_graph(tenant_id=TENANT, incremental=True)
        print(f"[2] ingest + graph build in {time.perf_counter() - t0:.1f}s: {build.model_dump().get('total_chunks_inspected')} chunks, "
              f"{build.model_dump().get('canonical_entities_after_er')} entities")

        # ------------------------------------------------------------------ 2. ablation on held-out questions
        platform_of = {**{d: "databricks" for d in bird}, **{d: "snowflake" for d in spider}, **{d: "sqlite" for d in lite}}
        doc_table: dict[str, tuple[str, str]] = {}
        for fqn, (d, t) in fqn_of.items():
            for pre in ("cat", "schema_onto", "sqllog"):
                doc_table[f"{pre}_{platform_of[d]}_{fqn.replace('.', '_')}".lower()] = (d, t)
        per_db: dict[str, list[tuple[str, str, str]]] = {}
        for q in questions:
            per_db.setdefault(q[0], []).append(q)
        history = [q for qs in per_db.values() for q in qs[0::2]]
        held_out = [q for qs in per_db.values() for q in qs[1::2]]
        if args.limit:
            held_out = held_out[:: max(1, len(held_out) // args.limit)][: args.limit]
        cat_kbs = ["kb_dbx", "kb_sf", "kb_sqlite"]
        onto_kbs = [f"{k}_domain_onto" for k in cat_kbs]

        def tables_in(texts: list[str], doc_ids: list[str], fact_pairs: list[tuple[str, str]], db: str) -> tuple[set[str], set[frozenset[str]]]:
            found = {doc_table[d.lower()][1] for d in doc_ids if d.lower() in doc_table and doc_table[d.lower()][0] == db}
            pairs: set[frozenset[str]] = set()
            db_fqns = {f: t for f, (d, t) in fqn_of.items() if d == db}
            for text in texts:  # a chunk that names two tables of this database is join evidence
                low = text.lower()
                named = {t for f, t in db_fqns.items() if f in low}
                pairs |= {frozenset((a, b)) for a in named for b in named if a < b}
            for a, b in fact_pairs:
                ta, tb = fqn_of.get(a.lower()), fqn_of.get(b.lower())
                if ta and tb and ta[0] == tb[0] == db and ta[1] != tb[1]:
                    found |= {ta[1], tb[1]}
                    pairs.add(frozenset((ta[1], tb[1])))
            return found, pairs

        async def run_arm(name: str, k: int) -> dict[str, Any]:
            rec, full, multi_full, multi_join, lat, ctx = [], 0, 0, 0, [], []
            n_multi = 0
            for db, question, sql in held_out:
                gold = gold_tables(sql, list(truth[db]))
                if not gold:
                    continue
                t1 = time.perf_counter()
                if name.startswith("C") or name.startswith("D"):
                    res = await svc.query_graph_rag(GraphRAGQueryRequest(tenant_id=TENANT, query=question, top_k_chunks=k))
                    texts = [c.text for c in res.chunk_contexts]
                    docs = [c.doc_id for c in res.chunk_contexts]
                    facts = [(f.source_name, f.target_name) for f in res.graph_facts]
                else:
                    kbs = cat_kbs if name.startswith("A") else cat_kbs + onto_kbs
                    chunks = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id=TENANT, query=question, top_k=k, kb_filter=kbs))
                    texts, docs, facts = [c.text for c in chunks], [c.doc_id for c in chunks], []
                lat.append((time.perf_counter() - t1) * 1000)
                ctx.append(sum(len(t) for t in texts) + sum(len(a) + len(b) for a, b in facts))
                found, pairs = tables_in(texts, docs, facts, db)
                hit = len(found & gold) / len(gold)
                rec.append(hit)
                full += hit == 1.0
                if len(gold) >= 2:
                    n_multi += 1
                    multi_full += hit == 1.0
                    multi_join += hit == 1.0 and joined(gold, pairs)
            return {
                "questions": len(rec), "mean_table_recall_pct": pct(sum(rec), len(rec)), "all_gold_tables_found_pct": pct(full, len(rec)),
                "multi_table_questions": n_multi, "multi_table_all_found_pct": pct(multi_full, n_multi),
                "multi_table_all_found_with_join_evidence_pct": pct(multi_join, n_multi),
                "latency_p50_ms": round(statistics.median(lat)), "mean_context_chars": round(statistics.mean(ctx)),
            }

        def show(arm: str, k: int, r: dict[str, Any]) -> None:
            print(f"    {arm:<44} k={k:<2} recall={r['mean_table_recall_pct']:>5}%  all-found={r['all_gold_tables_found_pct']:>5}%  "
                  f"multi-table all-found={r['multi_table_all_found_pct']:>5}%  +join evidence={r['multi_table_all_found_with_join_evidence_pct']:>5}%  "
                  f"p50={r['latency_p50_ms']}ms ctx={r['mean_context_chars']}ch")

        print(f"[3] ablation on {len(held_out)} held-out real questions ({len(fqn_of)} real tables in one tenant)")
        arms = ["A. schema text only (vector+BM25)", "B. + induced domain ontology docs", "C. GraphRAG (chunks + graph facts)"]
        for k in (3, 5, 10):
            for arm in arms:
                r = await run_arm(arm, k)
                report["ablation"].setdefault(arm, {})[f"k={k}"] = r
                show(arm, k, r)

        # ------------------------------------------------------------------ 3. mine the history half, re-run GraphRAG
        mined = {"queries": 0, "joins": 0}
        by_db: dict[str, list[SqlQueryHistoryRecord]] = {}
        for db, _q, sql in history:
            cat, sch = {"databricks": (DBX_CATALOG, db), "snowflake": (SF_DATABASE, db), "sqlite": (db, "main")}[platform_of[db]]
            by_db.setdefault(db, []).append(SqlQueryHistoryRecord(query_text=sql, default_catalog=cat, default_schema=sch))
        for db, recs in by_db.items():
            m = await svc.ingest_sql_query_history(SqlQueryMiningRequest(
                tenant_id=TENANT, kb_id={"databricks": "kb_dbx", "snowflake": "kb_sf", "sqlite": "kb_sqlite"}[platform_of[db]] + "_sql",
                platform=platform_of[db], queries=recs, auto_build_graph=False))
            mined["queries"] += m.queries_analyzed
            mined["joins"] += m.implicit_joins_discovered
            mined["engine"] = m.parser_engine
        await svc.build_or_update_knowledge_graph(tenant_id=TENANT, incremental=True)
        print(f"[4] mined {mined['queries']} history queries ({mined.get('engine')}): {mined['joins']} join paths; re-running GraphRAG on the held-out half")
        report["sql_mining"] = mined
        arm_d = "D. GraphRAG + mined query history"
        for k in (3, 5, 10):
            r = await run_arm(arm_d, k)
            report["ablation"].setdefault(arm_d, {})[f"k={k}"] = r
            show(arm_d, k, r)
    finally:
        try:
            if not args.keep:
                await svc.purge_tenant(TENANT)
        finally:
            await svc.close()
    report["failures"] = failures
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=" * 100)
    print(f"report written to {args.out}")
    if failures:
        raise SystemExit("FAILED: " + "; ".join(failures))
    print("connector fidelity: PASS (every simulated platform returned the source schema exactly)")


if __name__ == "__main__":
    asyncio.run(main())
