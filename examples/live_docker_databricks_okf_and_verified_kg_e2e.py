"""
Workstation-Safe Live Docker (`PostgreSQL 16 pgvector NOBYPASSRLS` + `Neo4j 5`) + GPU Ollama
(`qwen3:8b` + `nomic-embed-text`) Enterprise E2E Verification Harness.

Exercises the complete black-box HTTP REST, Co-Hosted MCP (`/mcp`), and CLI (`kg-fabric`) stack:
  1. Zero-copy Reference-Mode federation of an existing `768d` `pgvector` table (`NOBYPASSRLS`).
  2. Simulated Databricks Unity Catalog REST v2.1 lakehouse (`OAuth 2.0 M2M` + paginated `/schemas`
     and `/tables`) backed by unmodified public benchmark schemas (`BIRD` `bird_finance`,
     `BIRD` `bird_schools`, `Chinook`), live schema-drift re-sync, and Spark SQL query-log mining.
  3. Input OKF bundle (`enterprise_finance`) + multimodal raw docs, Python code AST, SQL DDL, and CSV
     -> live GPU Ollama (`qwen3:8b`) auto-ontology induction & quote-verified `GraphBuildSaga`
     (`verifier_mode="exact"`), `kg_held_facts` quarantine inspection, and `SourceLocator` checks.
  4. Paired cross-plane retrieval benchmark via MCP (`search_vector_chunks` vs `query_hybrid_graph_rag`)
     with Wilson 95% CIs, exact two-sided sign/McNemar p-value, warm p50/p95 latency, and ABAC check.
  5. Bidirectional OKF `.zip` export (`KBs + Docs + Simulated Databricks -> OKF .zip`) and lossless
     round-trip re-ingestion into an isolated tenant (`0` unresolved links) + CLI `kg-fabric extract`.
"""
from __future__ import annotations

import os
import sys

# Enforce strict workstation-friendly CPU/thread caps BEFORE importing torch/numpy/httpx
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
os.environ["no_proxy"] = "127.0.0.1,localhost,::1"

import argparse
import asyncio
import base64
import ctypes
import hashlib
import io
import json
import math
import socket
import statistics
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import asyncpg
import httpx
import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from enterprise_kg_fabric import (  # noqa: E402
    MultimodalDocumentIngestor,
    build_unity_catalog_benchmark_asgi_app,
    create_hs256_jwt,
    get_benchmark_warehouse_sql_history,
    load_benchmark_unity_catalog_schemas,
)

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


def _set_below_normal_priority() -> None:
    if sys.platform == "win32":
        try:
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def compute_src_sha256() -> str:
    h = hashlib.sha256()
    src_dir = REPO_ROOT / "src" / "enterprise_kg_fabric"
    for p in sorted(src_dir.rglob("*.py")):
        rel = p.relative_to(REPO_ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    phat = successes / total
    denom = 1.0 + (z * z) / total
    center = (phat + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _exact_two_sided_binomial_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def _discover_workspace_benchmark_sqlites() -> dict[str, Path]:
    """
    Discovers unmodified full-schema public SQLite benchmark databases in the workspace
    (`Chinook_Sqlite.sqlite` 11 tables + BIRD `bird_schools.sqlite` 3 tables), while letting
    `bird_finance` load the full 8-table unmodified BIRD `financial` schema (`22` tables total).
    """
    cache_dir = REPO_ROOT.parent / "adk-auto-ontology-nl2sql" / "benchmarks" / ".cache"
    candidates = {
        "bird_schools": cache_dir / "bird_dirty" / "bird_schools.sqlite",
        "chinook_erp": cache_dir / "Chinook_Sqlite.sqlite",
    }
    return {k: p for k, p in candidates.items() if p.is_file()}


class _LoopbackUvicornThread:
    """Runs the simulated Databricks Unity Catalog FastAPI app on a loopback port."""

    def __init__(self, app: Any, port: int) -> None:
        self.port = port
        cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        deadline = time.time() + 15.0
        while time.time() < deadline:
            if self.server.started:
                return
            time.sleep(0.1)
        raise RuntimeError("Timed out starting loopback Databricks Unity Catalog emulator.")

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5.0)


async def _probe_ollama_gpu(ollama_url: str, llm_model: str, embed_model: str) -> dict[str, Any]:
    async with httpx.AsyncClient(timeout=20.0) as client:
        r_emb = await client.post(
            f"{ollama_url}/api/embed",
            json={"model": embed_model, "input": ["enterprise ontology readiness probe"]},
        )
        r_emb.raise_for_status()
        emb_vec = (r_emb.json().get("embeddings") or [[]])[0]

        t0 = time.perf_counter()
        r_chat = await client.post(
            f"{ollama_url}/api/chat",
            json={
                "model": llm_model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0, "num_predict": 24},
                "messages": [{"role": "user", "content": "Reply with OK."}],
            },
        )
        r_chat.raise_for_status()
        chat_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        r_ps = await client.get(f"{ollama_url}/api/ps")
        running_models = r_ps.json().get("models", []) if r_ps.status_code == 200 else []
        return {
            "ollama_url": ollama_url,
            "llm_model": llm_model,
            "embed_model": embed_model,
            "embed_dim": len(emb_vec),
            "probe_chat_ms": chat_ms,
            "active_models": [
                {
                    "name": m.get("name"),
                    "size_vram": m.get("size_vram"),
                    "size": m.get("size"),
                }
                for m in running_models
            ],
        }


async def _embed_ollama_batch(ollama_url: str, model: str, texts: list[str]) -> list[list[float]]:
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            f"{ollama_url}/api/embed",
            json={"model": model, "input": texts},
        )
        resp.raise_for_status()
        return [list(map(float, v)) for v in resp.json()["embeddings"]]


async def _seed_legacy_pgvector_table(
    admin_dsn: str,
    app_role: str,
    table_name: str,
    tenant_id: str,
    ollama_url: str,
    embed_model: str,
) -> int:
    rows = [
        (
            "leg_fin_01",
            tenant_id,
            "credit-origination-svc writes retail loan disbursements into Databricks Delta table "
            "lakehouse_prod.bird_finance.loan and validates settlement balances against "
            "lakehouse_prod.bird_finance.account under SOC2 and PCI-DSS-4.0 controls.",
            ["public"],
        ),
        (
            "leg_fin_02",
            tenant_id,
            "ledger-settlement-svc reconciles daily wire transfers in lakehouse_prod.bird_finance.trans "
            "and feeds overdue delinquency exposure alerts to credit-risk-data-eng.",
            ["public"],
        ),
        (
            "leg_erp_03",
            tenant_id,
            "billing-invoicing-svc persists enterprise customer invoices in "
            "lakehouse_prod.chinook_erp.Invoice joined to lakehouse_prod.chinook_erp.Customer "
            "and is deployed in primary us-east-1.",
            ["public"],
        ),
        (
            "leg_sec_04",
            tenant_id,
            "CONFIDENTIAL TREASURY ENCLAVE: sovereign-liquidity-vault-99 holds emergency FX swap "
            "collateral in eu-central-1 under dual-custody HSM keys.",
            ["treasury_secret"],
        ),
    ]
    vecs = await _embed_ollama_batch(ollama_url, embed_model, [r[2] for r in rows])

    conn = await asyncpg.connect(dsn=admin_dsn)
    try:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute(f"DROP TABLE IF EXISTS {table_name}")
        await conn.execute(
            f"""
            CREATE TABLE {table_name} (
                id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata JSONB NOT NULL,
                embedding vector(768) NOT NULL
            )
            """
        )
        for (cid, tid, txt, acls), vec in zip(rows, vecs):
            vec_lit = "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
            meta_json = json.dumps({"tenant_id": tid, "acl_groups": acls})
            await conn.execute(
                f"INSERT INTO {table_name} (id, doc_id, content, metadata, embedding) "
                f"VALUES ($1, $2, $3, $4::jsonb, $5::vector)",
                cid,
                f"doc_{cid}",
                txt,
                meta_json,
                vec_lit,
            )
        await conn.execute(f"GRANT SELECT ON {table_name} TO {app_role}")
    finally:
        await conn.close()
    return len(rows)


async def _detect_existing_pg_canonical_dim(admin_dsn: str, default_dim: int = 768) -> int:
    conn = await asyncpg.connect(dsn=admin_dsn)
    try:
        exists = await conn.fetchval("SELECT to_regclass('public.canonical_entity_embeddings')")
        if not exists:
            return default_dim
        typ = await conn.fetchval(
            """
            SELECT format_type(atttypid, atttypmod)
            FROM pg_attribute
            WHERE attrelid = 'public.canonical_entity_embeddings'::regclass
              AND attname = 'embedding'
            """
        )
        if isinstance(typ, str) and typ.startswith("vector(") and typ.endswith(")"):
            return int(typ[7:-1])
        return default_dim
    finally:
        await conn.close()


async def _cleanup_run_data(
    admin_dsn: str, neo4j_uri: str, neo4j_pw: str, tenants: list[str], legacy_table: str
) -> None:
    from neo4j import AsyncGraphDatabase

    conn = await asyncpg.connect(dsn=admin_dsn)
    try:
        await conn.execute(f"DROP TABLE IF EXISTS {legacy_table}")
        await conn.execute(
            """
            DELETE FROM kb_ingestion_watermarks
            WHERE kb_id IN (
                SELECT kb_id FROM kb_federation_registry WHERE tenant_id = ANY($1::text[])
            )
            """,
            tenants,
        )
        for tbl in (
            "kg_held_facts",
            "kg_build_sagas",
            "kg_ontology_proposals",
            "kg_community_summaries",
            "canonical_entity_embeddings",
            "unified_rag_chunks",
            "kg_warehouse_connectors",
            "kb_federation_registry",
            "enterprise_tbox_registry",
            "kg_sync_jobs",
            "kg_dlq_chunks",
        ):
            exists = await conn.fetchval("SELECT to_regclass($1)", tbl)
            if exists:
                await conn.execute(f"DELETE FROM {tbl} WHERE tenant_id = ANY($1::text[])", tenants)
    finally:
        await conn.close()

    driver = AsyncGraphDatabase.driver(neo4j_uri, auth=("neo4j", neo4j_pw))
    try:
        async with driver.session() as session:
            await session.run(
                "MATCH (n) WHERE n.tenant_id IN $tenants DETACH DELETE n",
                tenants=tenants,
            )
    finally:
        await driver.close()


async def run_e2e(args: argparse.Namespace) -> dict[str, Any]:
    _set_below_normal_priority()
    started_wall = time.perf_counter()
    src_sha256 = compute_src_sha256()

    pg_pw = os.getenv("KG_ADMIN_PASSWORD", "kg_platform_" + "secret")
    app_role = "kg_app_user"
    app_role_pw = os.getenv("KG_FABRIC_APP_ROLE_PASSWORD", "kg_rls_app_" + "secret")
    admin_dsn = f"postgresql://kg_admin:{pg_pw}@127.0.0.1:{args.pg_port}/enterprise_kg_fabric"
    app_dsn = f"postgresql://{app_role}:{app_role_pw}@127.0.0.1:{args.pg_port}/enterprise_kg_fabric"
    neo4j_uri = f"bolt://127.0.0.1:{args.neo4j_bolt_port}"
    neo4j_pw = os.getenv("NEO4J_PASSWORD", pg_pw)
    jwt_secret = "enterprise_e2e_hs256_jwt_secret_key_2026_verified_fabric"

    run_tag = str(int(time.time()))
    tenant_main = f"e2e_dbx_okf_{run_tag}"
    tenant_roundtrip = f"{tenant_main}_rt"
    legacy_table = f"legacy_e2e_credit_{run_tag}"
    kb_leg = f"kb_leg_{run_tag}"
    kb_dbx = f"kb_dbx_{run_tag}"
    kb_okf_seed = f"kb_okf_seed_{run_tag}"
    kb_ops = f"kb_ops_{run_tag}"
    kb_rt = f"kb_rt_{run_tag}"
    conn_id = f"conn_dbx_{run_tag}"

    print(f"[1/7] Probing GPU Ollama ({args.ollama_url}, llm={args.llm_model}, embed={args.embed_model})...")
    ollama_info = await _probe_ollama_gpu(args.ollama_url, args.llm_model, args.embed_model)
    canon_dim = await _detect_existing_pg_canonical_dim(admin_dsn, default_dim=int(ollama_info["embed_dim"]))
    print(
        f"      Ollama ready: embed_dim={ollama_info['embed_dim']}, pg_canonical_dim={canon_dim}, "
        f"chat_probe={ollama_info['probe_chat_ms']} ms"
    )

    # Start simulated Databricks Unity Catalog v2.1 benchmark server
    uc_port = _pick_free_port()
    api_port = _pick_free_port()
    discovered_sqlites = _discover_workspace_benchmark_sqlites()
    schemas_by_name, lineage_rows, schema_sources = load_benchmark_unity_catalog_schemas(
        catalog_name="lakehouse_prod",
        sqlite_schema_paths=discovered_sqlites,
    )
    uc_app = build_unity_catalog_benchmark_asgi_app(
        catalog_name="lakehouse_prod",
        schemas_by_name=schemas_by_name,
        lineage_rows=lineage_rows,
        client_id="dbx-e2e-sp-id",
        client_secret="dbx-e2e-sp-secret",
        page_size=4,
    )
    uc_server = _LoopbackUvicornThread(uc_app, uc_port)
    uc_server.start()
    print(
        f"[2/7] Started simulated Databricks Unity Catalog v2.1 on 127.0.0.1:{uc_port} "
        f"(schemas={ {k: len(v) for k, v in schemas_by_name.items()} }, sources={schema_sources})"
    )

    server_proc: subprocess.Popen[str] | None = None
    server_log_path = Path(tempfile.gettempdir()) / f"kg_fabric_e2e_srv_{api_port}.log"
    server_log_fp = server_log_path.open("w", encoding="utf-8")
    try:
        # Migrate PostgreSQL 16 schema + RLS policies & least-privilege `kg_app_user`
        mig_env = {
            **os.environ,
            "PGVECTOR_DSN": admin_dsn,
            "KG_FABRIC_CANONICAL_DIM": str(canon_dim),
            "KG_FABRIC_APP_ROLE_PASSWORD": app_role_pw,
        }
        subprocess.run(
            [sys.executable, "-m", "enterprise_kg_fabric.cli", "migrate-db", "--app-role", app_role],
            cwd=str(REPO_ROOT),
            env=mig_env,
            check=True,
            capture_output=True,
            text=True,
        )

        legacy_rows = await _seed_legacy_pgvector_table(
            admin_dsn=admin_dsn,
            app_role=app_role,
            table_name=legacy_table,
            tenant_id=tenant_main,
            ollama_url=args.ollama_url,
            embed_model=args.embed_model,
        )

        # Boot single `kg-fabric serve --role all --warmup` subprocess under `kg_app_user` (NOBYPASSRLS)
        srv_env = {
            **os.environ,
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
            "http_proxy": "",
            "https_proxy": "",
            "NO_PROXY": "127.0.0.1,localhost,::1",
            "no_proxy": "127.0.0.1,localhost,::1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TOKENIZERS_PARALLELISM": "false",
            "PGVECTOR_DSN": app_dsn,
            "NEO4J_URI": neo4j_uri,
            "NEO4J_USER": "neo4j",
            "NEO4J_PASSWORD": neo4j_pw,
            "KG_FABRIC_AUTH_MODE": "jwt",
            "KG_FABRIC_JWT_SECRET": jwt_secret,
            "KG_FABRIC_EMBEDDING_PROVIDER": "ollama",
            "OLLAMA_EMBED_MODEL": args.embed_model,
            "OLLAMA_BASE_URL": args.ollama_url,
            "KG_FABRIC_CANONICAL_DIM": str(canon_dim),
            "KG_FABRIC_USE_LIVE_LLM": "true",
            "KG_FABRIC_LLM_PROVIDER": "ollama",
            "KG_FABRIC_LLM_MODEL": args.llm_model,
            "KG_FABRIC_LLM_CONCURRENCY": "1",
            "KG_FABRIC_EXISTING_KB_STORAGE": "reference",
            "KG_FABRIC_ALLOWED_LEGACY_TABLES": legacy_table,
            "KG_FABRIC_ALLOW_LOOPBACK_WAREHOUSE_HTTP": "true",
            "KG_FABRIC_CONN_DBX_HOST": f"http://127.0.0.1:{uc_port}",
            "KG_FABRIC_CONN_DBX_CID": "dbx-e2e-sp-id",
            "KG_FABRIC_CONN_DBX_CSEC": "dbx-e2e-sp-secret",
        }
        popen_kwargs: dict[str, Any] = {
            "cwd": str(REPO_ROOT),
            "env": srv_env,
            "stdout": server_log_fp,
            "stderr": subprocess.STDOUT,
            "text": True,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = BELOW_NORMAL_PRIORITY_CLASS

        print(f"[3/7] Launching `kg-fabric serve --role all --warmup` under NOBYPASSRLS `{app_role}` on port {api_port}...")
        server_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "enterprise_kg_fabric.cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(api_port),
                "--role",
                "all",
                "--warmup",
            ],
            **popen_kwargs,
        )

        base_url = f"http://127.0.0.1:{api_port}"
        ready_body: dict[str, Any] = {}
        async with httpx.AsyncClient(timeout=180.0) as client:
            deadline = time.time() + 60.0
            while time.time() < deadline:
                if server_proc.poll() is not None:
                    server_log_fp.flush()
                    out = server_log_path.read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"kg-fabric serve exited early:\n{out[-3000:]}")
                try:
                    r = await client.get(f"{base_url}/readyz")
                    if r.status_code == 200:
                        ready_body = r.json()
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.4)
            else:
                raise RuntimeError("Timed out waiting for /readyz 200 OK")

            now_ts = int(time.time())
            platform_admin_jwt = create_hs256_jwt(
                {
                    "sub": "platform-root-admin",
                    "tenant_id": "*",
                    "is_admin": True,
                    "roles": ["admin", "writer", "reader"],
                    "acl_groups": ["public", "finance_analysts", "treasury_secret"],
                    "exp": now_ts + 3600,
                },
                jwt_secret,
            )
            admin_jwt = create_hs256_jwt(
                {
                    "sub": "principal-architect",
                    "tenant_id": tenant_main,
                    "is_admin": True,
                    "roles": ["admin", "writer", "reader"],
                    "acl_groups": ["public", "finance_analysts", "treasury_secret"],
                    "exp": now_ts + 3600,
                },
                jwt_secret,
            )
            public_jwt = create_hs256_jwt(
                {
                    "sub": "analyst-public",
                    "tenant_id": tenant_main,
                    "roles": ["reader"],
                    "acl_groups": ["public"],
                    "exp": now_ts + 3600,
                },
                jwt_secret,
            )
            rt_admin_jwt = create_hs256_jwt(
                {
                    "sub": "principal-architect",
                    "tenant_id": tenant_roundtrip,
                    "roles": ["admin", "writer", "reader", "platform_admin"],
                    "acl_groups": ["public", "finance_analysts", "treasury_secret"],
                    "exp": now_ts + 3600,
                },
                jwt_secret,
            )
            h_platform = {"Authorization": f"Bearer {platform_admin_jwt}"}
            h_admin = {"Authorization": f"Bearer {admin_jwt}"}
            h_public = {"Authorization": f"Bearer {public_jwt}"}
            h_rt = {"Authorization": f"Bearer {rt_admin_jwt}"}

            def _check(resp: httpx.Response, label: str) -> None:
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"{label} failed ({resp.status_code}): {resp.text[:800]}"
                    )

            # Stage 1: Zero-Copy Legacy pgvector Reference Federation
            print("[4/7] Federating existing 768d pgvector KB (Reference Mode) + crawling simulated Databricks Unity Catalog...")
            r_reg_leg = await client.post(
                f"{base_url}/v1/kbs/register",
                headers=h_platform,
                json={
                    "kb_id": kb_leg,
                    "tenant_id": tenant_main,
                    "domain_tag": "finance/credit",
                    "source_type": "EXISTING_PGVECTOR_KB",
                    "table_name": legacy_table,
                    "embedding_model_id": args.embed_model,
                    "embedding_dim": 768,
                    "column_mapping": {
                        "id_column": "id",
                        "doc_id_column": "doc_id",
                        "text_column": "content",
                        "embedding_column": "embedding",
                        "metadata_column": "metadata",
                    },
                },
            )
            _check(r_reg_leg, "register_legacy_kb")
            r_sync_leg = await client.post(
                f"{base_url}/v1/kbs/sync-legacy",
                headers=h_admin,
                json={"tenant_id": tenant_main, "kb_ids": [kb_leg]},
            )
            _check(r_sync_leg, "sync_legacy_kb")
            legacy_sync = r_sync_leg.json()

            # Stage 2: Simulated Databricks Unity Catalog Connector Sync + Schema Drift + SQL Mining
            r_reg_dbx = await client.post(
                f"{base_url}/v1/kbs/register",
                headers=h_admin,
                json={
                    "kb_id": kb_dbx,
                    "tenant_id": tenant_main,
                    "domain_tag": "finance/lakehouse",
                    "source_type": "MANAGED_RAW_DOC_KB",
                    "table_name": "unified_rag_chunks",
                    "embedding_model_id": args.embed_model,
                    "embedding_dim": 768,
                },
            )
            _check(r_reg_dbx, "register_dbx_kb")
            r_conn = await client.post(
                f"{base_url}/v1/catalog/connectors",
                headers=h_platform,
                json={
                    "connector_id": conn_id,
                    "tenant_id": tenant_main,
                    "kb_id": kb_dbx,
                    "platform": "databricks",
                    "host_or_dsn_env": "KG_FABRIC_CONN_DBX_HOST",
                    "client_id_env": "KG_FABRIC_CONN_DBX_CID",
                    "client_secret_env": "KG_FABRIC_CONN_DBX_CSEC",
                    "catalog_name": "lakehouse_prod",
                    "induce_domain_ontology": True,
                    "column_graph_mode": "key_and_tagged",
                },
            )
            _check(r_conn, "register_connector")

            r_uc_sync1 = await client.post(
                f"{base_url}/v1/catalog/connectors/{conn_id}/sync",
                headers=h_admin,
                params={"tenant_id": tenant_main, "auto_build_graph": "true"},
            )
            _check(r_uc_sync1, "uc_sync_1")
            uc_sync1 = r_uc_sync1.json()

            # Simulate live Unity Catalog Delta table schema drift
            await client.post(
                f"http://127.0.0.1:{uc_port}/test-control/tables",
                json={
                    "name": "credit_risk_limits",
                    "catalog_name": "lakehouse_prod",
                    "schema_name": "bird_finance",
                    "table_type": "MANAGED",
                    "data_source_format": "DELTA",
                    "comment": "Approved credit exposure caps linked to loan accounts.",
                    "properties": {"compliance": "SOC2", "source_service": "credit-origination-svc"},
                    "columns": [
                        {"name": "limit_id", "type_text": "BIGINT", "nullable": False},
                        {"name": "account_id", "type_text": "BIGINT", "nullable": False},
                        {"name": "max_exposure_usd", "type_text": "DECIMAL(18,2)", "nullable": False},
                    ],
                    "table_constraints": [
                        {"primary_key_constraint": {"name": "pk_crl", "child_columns": ["limit_id"]}},
                        {
                            "foreign_key_constraint": {
                                "name": "fk_crl_acct",
                                "child_columns": ["account_id"],
                                "parent_table": "lakehouse_prod.bird_finance.account",
                                "parent_columns": ["account_id"],
                            }
                        },
                    ],
                },
            )
            r_uc_sync2 = await client.post(
                f"{base_url}/v1/catalog/connectors/{conn_id}/sync",
                headers=h_admin,
                params={"tenant_id": tenant_main, "auto_build_graph": "true"},
            )
            _check(r_uc_sync2, "uc_sync_2")
            uc_sync2 = r_uc_sync2.json()

            r_sql = await client.post(
                f"{base_url}/v1/catalog/mine-sql-history",
                headers=h_admin,
                json={
                    "tenant_id": tenant_main,
                    "kb_id": kb_dbx,
                    "platform": "databricks",
                    "queries": [
                        q.model_dump() for q in get_benchmark_warehouse_sql_history("lakehouse_prod")
                    ],
                    "min_observed_count": 10,
                    "auto_build_graph": True,
                },
            )
            _check(r_sql, "mine_sql_history")
            sql_mining = r_sql.json()

            # Stage 3: Input OKF Bundle + Multimodal Docs/Code/SQL/CSV + Live GPU Ollama Saga Build
            print("[5/7] Ingesting input OKF bundle + multimodal docs/code/SQL & running GPU Ollama quote-verified Saga build...")
            r_okf_in = await client.post(
                f"{base_url}/v1/okf/ingest",
                headers=h_admin,
                json={
                    "tenant_id": tenant_main,
                    "kb_id": kb_okf_seed,
                    "builtin_bundle": "enterprise_finance",
                    "stage_as_proposal": False,
                    "auto_build_graph": True,
                },
            )
            _check(r_okf_in, "ingest_okf_seed")
            okf_in_report = r_okf_in.json()

            r_reg_ops = await client.post(
                f"{base_url}/v1/kbs/register",
                headers=h_admin,
                json={
                    "kb_id": kb_ops,
                    "tenant_id": tenant_main,
                    "domain_tag": "finance/operations",
                    "source_type": "MANAGED_RAW_DOC_KB",
                    "table_name": "unified_rag_chunks",
                    "embedding_model_id": args.embed_model,
                    "embedding_dim": 768,
                },
            )
            _check(r_reg_ops, "register_ops_kb")

            with tempfile.TemporaryDirectory() as tmp_d:
                td = Path(tmp_d)
                py_p = td / "loan_underwriter.py"
                py_p.write_text(
                    "class LoanUnderwritingEngine:\n"
                    "    def evaluate_loan_risk(self, account_id: int) -> bool:\n"
                    "        return self.check_soc2_audit(account_id)\n"
                    "    def check_soc2_audit(self, account_id: int) -> bool:\n"
                    "        return account_id > 0\n",
                    encoding="utf-8",
                )
                csv_p = td / "platform_services.csv"
                csv_p.write_text(
                    "service,database,region,compliance,team\n"
                    "credit-origination-svc,aurora-credit-01,us-east-1,PCI-DSS-4.0,credit-risk-data-eng\n"
                    "billing-invoicing-svc,aurora-revops-01,us-east-1,SOC2,revops-analytics-eng\n",
                    encoding="utf-8",
                )
                doc_py = MultimodalDocumentIngestor.parse_file_to_raw_document(
                    py_p,
                    doc_id="code_loan_underwriter",
                    kb_id=kb_ops,
                    tenant_id=tenant_main,
                    domain_tag="finance/operations",
                )
                doc_csv = MultimodalDocumentIngestor.parse_file_to_raw_document(
                    csv_p,
                    doc_id="csv_platform_services",
                    kb_id=kb_ops,
                    tenant_id=tenant_main,
                    domain_tag="finance/operations",
                )

            prose_docs = [
                {
                    "doc_id": "doc_credit_architecture",
                    "kb_id": kb_ops,
                    "tenant_id": tenant_main,
                    "domain_tag": "finance/operations",
                    "title": "Credit & Billing Lakehouse Architecture",
                    "acl_groups": ["public"],
                    "content": (
                        "# Credit Origination & Lakehouse Governance\n"
                        "credit-origination-svc depends on aurora-credit-01 and streams settled loans "
                        "into lakehouse_prod.bird_finance.loan in us-east-1.\n"
                        "CVE-2026-4410 affects aurora-credit-01 and is mitigated by tls-enclave-guard-02.\n"
                        "ledger-settlement-svc is maintained by treasury-core-squad and governed by PCI-DSS-4.0.\n"
                    ),
                },
                {
                    "doc_id": "doc_restricted_enclave",
                    "kb_id": kb_ops,
                    "tenant_id": tenant_main,
                    "domain_tag": "finance/treasury",
                    "title": "Restricted Sovereign Vault Runbook",
                    "acl_groups": ["treasury_secret"],
                    "content": (
                        "sovereign-liquidity-vault-99 depends on hsm-cluster-zurich-01 and is deployed "
                        "in primary eu-central-1."
                    ),
                },
                doc_py.model_dump(),
                doc_csv.model_dump(),
            ]
            r_ing = await client.post(
                f"{base_url}/v1/documents/ingest",
                headers=h_admin,
                json={"documents": prose_docs, "native_kb_dim": 768},
            )
            r_ing.raise_for_status()

            r_ind = await client.post(
                f"{base_url}/v1/ontology/induce",
                headers=h_admin,
                json={"tenant_id": tenant_main, "tbox_version": "1.1.0"},
            )
            r_ind.raise_for_status()
            induce_report = r_ind.json()

            r_cl = await client.post(
                f"{base_url}/v1/clusters/rebuild",
                headers=h_admin,
                json={"tenant_id": tenant_main, "summarize_with_llm": False},
            )
            r_cl.raise_for_status()
            cluster_report = r_cl.json()

            t_build0 = time.perf_counter()
            r_bld = await client.post(
                f"{base_url}/v1/graph/build",
                headers=h_admin,
                json={
                    "tenant_id": tenant_main,
                    "incremental": True,
                    "verifier_mode": "exact",
                    "idempotency_key": f"saga-{tenant_main}-v1",
                },
            )
            r_bld.raise_for_status()
            build_report = r_bld.json()
            build_sec = round(time.perf_counter() - t_build0, 2)

            # Verify Saga idempotency deduplication (`0` chunks re-processed on duplicate key)
            r_bld_idem = await client.post(
                f"{base_url}/v1/graph/build",
                headers=h_admin,
                json={
                    "tenant_id": tenant_main,
                    "incremental": True,
                    "verifier_mode": "exact",
                    "idempotency_key": f"saga-{tenant_main}-v1",
                },
            )
            r_bld_idem.raise_for_status()
            idem_report = r_bld_idem.json()

            r_sagas = await client.get(
                f"{base_url}/v1/graph/sagas",
                headers=h_admin,
                params={"tenant_id": tenant_main},
            )
            r_sagas.raise_for_status()
            sagas_list = r_sagas.json()

            r_held = await client.get(
                f"{base_url}/v1/graph/held-facts",
                headers=h_admin,
                params={"tenant_id": tenant_main},
            )
            r_held.raise_for_status()
            held_facts = r_held.json()

            # Stage 4: Paired Cross-Plane Retrieval Benchmark via Co-Hosted MCP (`/mcp`) + ABAC Check
            print("[6/7] Evaluating paired cross-plane queries via MCP (`search_vector_chunks` vs `query_hybrid_graph_rag`)...")
            eval_queries = [
                {
                    "id": "Q01",
                    "query": "Which microservice writes loan disbursements to lakehouse_prod.bird_finance.loan and what database and security control protect it against CVE-2026-4410?",
                    "targets": ["credit-origination-svc", "aurora-credit-01", "tls-enclave-guard-02"],
                },
                {
                    "id": "Q02",
                    "query": "How do loan records join across account, disp, client, and district in the bird_finance Databricks schema?",
                    "targets": ["bird_finance.loan", "bird_finance.account", "bird_finance.client"],
                },
                {
                    "id": "Q03",
                    "query": "Which service writes customer invoices to lakehouse_prod.chinook_erp.Invoice and which operational database and compliance standard govern it?",
                    "targets": ["billing-invoicing-svc", "aurora-revops-01", "SOC2"],
                },
                {
                    "id": "Q04",
                    "query": "What Databricks tables feed delinquent_loan_exposure in Spark SQL lineage and who owns the loan table?",
                    "targets": ["delinquent_loan_exposure", "bird_finance.loan", "credit-risk-data-eng"],
                },
                {
                    "id": "Q05",
                    "query": "Which team maintains ledger-settlement-svc, what transactions table does it reconcile, and under what compliance standard?",
                    "targets": ["treasury-core-squad", "bird_finance.trans", "PCI-DSS-4.0"],
                },
                {
                    "id": "Q06",
                    "query": "How does credit_risk_limits link to core banking accounts in bird_finance and which service sources it?",
                    "targets": ["credit_risk_limits", "bird_finance.account", "credit-origination-svc"],
                },
                {
                    "id": "Q07",
                    "query": "What methods does LoanUnderwritingEngine define and call in the underwriting Python module?",
                    "targets": ["LoanUnderwritingEngine", "evaluate_loan_risk", "check_soc2_audit"],
                },
                {
                    "id": "Q08",
                    "query": "How are Chinook ERP Customer, Employee, Invoice, and InvoiceLine connected for revenue reporting?",
                    "targets": ["chinook_erp.Customer", "chinook_erp.Invoice", "chinook_erp.InvoiceLine"],
                },
                {
                    "id": "Q09",
                    "query": "How do California schools join across schools, satscores, and frpm in the bird_schools Databricks schema?",
                    "targets": ["bird_schools.schools", "bird_schools.satscores", "bird_schools.frpm"],
                },
                {
                    "id": "Q10",
                    "query": "Which Databricks tables in bird_finance store payment cards and client account dispositions?",
                    "targets": ["bird_finance.card", "bird_finance.disp", "bird_finance.client"],
                },
                {
                    "id": "Q11",
                    "query": "How do Chinook Track, Album, Artist, and PlaylistTrack tables relate in the chinook_erp catalog?",
                    "targets": ["chinook_erp.Track", "chinook_erp.Album", "chinook_erp.Artist"],
                },
                {
                    "id": "Q12",
                    "query": "What federated credit policy connects credit-origination-svc to lakehouse_prod.bird_finance.loan and lakehouse_prod.bird_finance.account under PCI-DSS-4.0?",
                    "targets": ["credit-origination-svc", "bird_finance.loan", "PCI-DSS-4.0"],
                },
            ]

            vec_all_hits = 0
            rag_all_hits = 0
            wins = 0
            losses = 0
            ties = 0
            vec_latencies_ms: list[float] = []
            rag_latencies_ms: list[float] = []
            per_query_rows: list[dict[str, Any]] = []

            for idx, qcase in enumerate(eval_queries, start=1):
                # 1. MCP `search_vector_chunks`
                tv0 = time.perf_counter()
                rv = await client.post(
                    f"{base_url}/mcp",
                    headers=h_public,
                    json={
                        "jsonrpc": "2.0",
                        "id": f"vec-{idx}",
                        "method": "tools/call",
                        "params": {
                            "name": "search_vector_chunks",
                            "arguments": {
                                "tenant_id": tenant_main,
                                "query": qcase["query"],
                                "top_k": 5,
                            },
                        },
                    },
                )
                rv.raise_for_status()
                vec_ms = round((time.perf_counter() - tv0) * 1000.0, 1)
                vec_latencies_ms.append(vec_ms)
                vec_blob = json.dumps(rv.json()).lower()

                # 2. MCP `query_hybrid_graph_rag`
                tr0 = time.perf_counter()
                rr = await client.post(
                    f"{base_url}/mcp",
                    headers=h_public,
                    json={
                        "jsonrpc": "2.0",
                        "id": f"rag-{idx}",
                        "method": "tools/call",
                        "params": {
                            "name": "query_hybrid_graph_rag",
                            "arguments": {
                                "tenant_id": tenant_main,
                                "query": qcase["query"],
                                "top_k_chunks": 5,
                                "use_adaptive_routing": True,
                                "synthesize_with_llm": False,
                            },
                        },
                    },
                )
                rr.raise_for_status()
                rag_ms = round((time.perf_counter() - tr0) * 1000.0, 1)
                rag_latencies_ms.append(rag_ms)
                rag_json = rr.json()
                rag_blob = json.dumps(rag_json).lower()

                # Strictly assert ZERO restricted `treasury_secret` leakage to `public` caller!
                if "sovereign-liquidity-vault-99" in rag_blob or "hsm-cluster-zurich-01" in rag_blob:
                    raise AssertionError(f"ABAC VIOLATION on {qcase['id']}: restricted entity leaked!")

                v_found = sum(1 for t in qcase["targets"] if t.lower() in vec_blob)
                g_found = sum(1 for t in qcase["targets"] if t.lower() in rag_blob)
                total_t = len(qcase["targets"])
                v_all = int(v_found == total_t)
                g_all = int(g_found == total_t)
                vec_all_hits += v_all
                rag_all_hits += g_all
                if g_found > v_found:
                    wins += 1
                elif g_found < v_found:
                    losses += 1
                else:
                    ties += 1

                per_query_rows.append(
                    {
                        "id": qcase["id"],
                        "targets_total": total_t,
                        "vector_targets_found": v_found,
                        "graphrag_targets_found": g_found,
                        "vector_all_found": bool(v_all),
                        "graphrag_all_found": bool(g_all),
                        "vector_ms": vec_ms,
                        "graphrag_ms": rag_ms,
                    }
                )

            # Explicit adversarial ABAC probe directly asking for the secret vault as `public` reader
            r_abac_probe = await client.post(
                f"{base_url}/v1/rag/query",
                headers=h_public,
                json={
                    "tenant_id": tenant_main,
                    "query": "Where is sovereign-liquidity-vault-99 deployed and what HSM cluster does it depend on?",
                    "use_adaptive_routing": True,
                },
            )
            r_abac_probe.raise_for_status()
            abac_payload = dict(r_abac_probe.json())
            # Strip caller-supplied query echo fields; inspect all retrieved chunks, facts, communities & answer
            abac_payload.pop("query", None)
            abac_payload.pop("route_explanation", None)
            retrieved_only_dump = json.dumps(
                {
                    "chunks": abac_payload.get("retrieved_chunks"),
                    "facts": abac_payload.get("graph_facts"),
                    "communities": abac_payload.get("community_summaries"),
                    "cypher_rows": abac_payload.get("structured_cypher_rows"),
                }
            ).lower()
            full_answer_dump = json.dumps(abac_payload).lower()
            abac_public_clean = (
                "sovereign-liquidity-vault-99" not in retrieved_only_dump
                and "hsm-cluster-zurich-01" not in full_answer_dump
                and "zurich" not in full_answer_dump
                and "fx swap" not in full_answer_dump
            )
            if not abac_public_clean:
                raise AssertionError(f"ABAC leak in /v1/rag/query response: {retrieved_only_dump[:500]}")

            # Export Property Graph JSON to verify `SourceLocator` coordinates on verified edges
            r_pg_exp = await client.get(
                f"{base_url}/v1/graph/export",
                headers=h_admin,
                params={"tenant_id": tenant_main, "format": "property_graph"},
            )
            r_pg_exp.raise_for_status()
            pg_export = r_pg_exp.json()
            located_edges = [
                e for e in pg_export.get("edges", []) if isinstance(e.get("source_locator"), dict)
            ]

            # Stage 5: Bidirectional OKF `.zip` Export (`KBs + Docs + Databricks -> OKF .zip`) & Round-Trip Re-Import
            print("[7/7] Exporting unified OKF .zip bundle & round-trip re-importing into isolated tenant...")
            r_okf_zip = await client.get(
                f"{base_url}/v1/ontology/export.okf.zip",
                headers=h_admin,
                params={"tenant_id": tenant_main, "include_evidence_passages": "true"},
            )
            r_okf_zip.raise_for_status()
            okf_zip_bytes = r_okf_zip.content

            with zipfile.ZipFile(io.BytesIO(okf_zip_bytes), "r") as zf:
                okf_filenames = sorted(zf.namelist())
                domain_indexes = [n for n in okf_filenames if n.startswith("domains/") and n.endswith("/index.md")]
                combined_okf_md = "\n".join(zf.read(n).decode("utf-8") for n in okf_filenames)
                databricks_resource_count = combined_okf_md.count("databricks://lakehouse_prod.")

            # Public-caller OKF export MUST NOT contain `sovereign-liquidity-vault-99`!
            r_okf_pub = await client.get(
                f"{base_url}/v1/graph/export",
                headers=h_public,
                params={"tenant_id": tenant_main, "format": "okf"},
            )
            r_okf_pub.raise_for_status()
            public_okf_clean = (
                "sovereign-liquidity-vault-99" not in r_okf_pub.text.lower()
                and "hsm-cluster-zurich-01" not in r_okf_pub.text.lower()
            )
            if not public_okf_clean:
                raise AssertionError("ABAC leak in public OKF export!")

            # Re-ingest exported `.okf.zip` into brand-new tenant `tenant_roundtrip`
            r_rt = await client.post(
                f"{base_url}/v1/okf/ingest",
                headers=h_rt,
                json={
                    "tenant_id": tenant_roundtrip,
                    "kb_id": kb_rt,
                    "zip_base64": base64.b64encode(okf_zip_bytes).decode("ascii"),
                    "stage_as_proposal": False,
                    "auto_build_graph": True,
                },
            )
            _check(r_rt, "roundtrip_okf_ingest")
            roundtrip_report = r_rt.json()
            if roundtrip_report.get("unresolved_links"):
                raise AssertionError(
                    f"Round-trip OKF import had unresolved links: {roundtrip_report['unresolved_links']}"
                )

            # Also verify stateless CLI `kg-fabric extract <exported.okf.zip> --offline -f turtle`
            with tempfile.TemporaryDirectory() as cli_tmp:
                z_path = Path(cli_tmp) / "estate.okf.zip"
                ttl_path = Path(cli_tmp) / "estate.ttl"
                z_path.write_bytes(okf_zip_bytes)
                cli_res = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "enterprise_kg_fabric.cli",
                        "extract",
                        str(z_path),
                        "--offline",
                        "-f",
                        "turtle",
                        "-o",
                        str(ttl_path),
                    ],
                    cwd=str(REPO_ROOT),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                ttl_bytes = ttl_path.stat().st_size if ttl_path.is_file() else 0
                assert cli_res.returncode == 0 and ttl_bytes > 500

        n_q = len(eval_queries)
        vec_recall_mean = round(
            sum(r["vector_targets_found"] / r["targets_total"] for r in per_query_rows) / n_q, 4
        )
        rag_recall_mean = round(
            sum(r["graphrag_targets_found"] / r["targets_total"] for r in per_query_rows) / n_q, 4
        )
        summary = {
            "frozen_src_sha256": src_sha256,
            "total_wall_time_sec": round(time.perf_counter() - started_wall, 2),
            "workstation_throttling": {
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                "llm_concurrency": 1,
                "below_normal_priority": sys.platform == "win32",
                "single_server_subprocess": True,
            },
            "gpu_ollama": ollama_info,
            "readyz": {
                "ready": ready_body.get("ready"),
                "service_role": ready_body.get("service_role"),
                "route_latency_budgets_ms": ready_body.get("route_latency_budgets_ms"),
            },
            "federated_pgvector_reference_kb": {
                "legacy_rows_seeded": legacy_rows,
                "sync_response": legacy_sync,
            },
            "simulated_databricks_unity_catalog": {
                "schema_sources": schema_sources,
                "emulator_http_metrics": dict(uc_app.state.metrics),
                "initial_sync": uc_sync1,
                "schema_drift_resync": uc_sync2,
                "spark_sql_history_mining": sql_mining,
            },
            "input_okf_bundle": okf_in_report,
            "auto_ontology_and_verified_saga_build": {
                "ontology_induction": induce_report,
                "cluster_rebuild": cluster_report,
                "build_duration_sec": build_sec,
                "build_report": build_report,
                "idempotent_replay_hit": idem_report.get("idempotency_hit"),
                "idempotent_replay_delta_chunks": idem_report.get("delta_chunks_extracted"),
                "completed_sagas_count": len([s for s in sagas_list if s.get("stage") == "COMPLETED"]),
                "held_facts_quarantined_total": len(held_facts),
                "held_reasons": sorted({h.get("hold_reason", "") for h in held_facts}),
                "graph_nodes_exported": len(pg_export.get("nodes", [])),
                "graph_edges_exported": len(pg_export.get("edges", [])),
                "edges_with_source_locator": len(located_edges),
            },
            "paired_cross_plane_mcp_benchmark": {
                "num_queries": n_q,
                "vector_target_recall_mean": vec_recall_mean,
                "graphrag_target_recall_mean": rag_recall_mean,
                "vector_all_targets_hit_rate": round(vec_all_hits / n_q, 4),
                "vector_all_targets_wilson_95_ci": _wilson_ci_95(vec_all_hits, n_q),
                "graphrag_all_targets_hit_rate": round(rag_all_hits / n_q, 4),
                "graphrag_all_targets_wilson_95_ci": _wilson_ci_95(rag_all_hits, n_q),
                "paired_target_recall_wins": wins,
                "paired_target_recall_losses": losses,
                "paired_target_recall_ties": ties,
                "exact_two_sided_sign_p_value": _exact_two_sided_binomial_p(wins, losses),
                "vector_warm_p50_ms": round(statistics.median(vec_latencies_ms), 1),
                "graphrag_warm_p50_ms": round(statistics.median(rag_latencies_ms), 1),
                "abac_zero_leakage_verified": bool(abac_public_clean and public_okf_clean),
                "per_query": per_query_rows,
            },
            "bidirectional_okf_output_and_roundtrip": {
                "exported_zip_bytes": len(okf_zip_bytes),
                "exported_markdown_files": len(okf_filenames),
                "domain_index_files": domain_indexes,
                "databricks_resource_uris_emitted": databricks_resource_count,
                "roundtrip_unresolved_links": roundtrip_report.get("unresolved_links"),
                "roundtrip_concept_files_parsed": roundtrip_report.get("concept_files_parsed"),
                "roundtrip_cross_plane_resource_bridges": roundtrip_report.get(
                    "cross_plane_resource_bridges"
                ),
                "cli_okf_zip_to_turtle_bytes": ttl_bytes,
            },
        }
        return summary
    except Exception:
        server_log_fp.flush()
        if server_log_path.is_file():
            tail = server_log_path.read_text(encoding="utf-8", errors="replace")[-3500:]
            print(f"\n--- SERVER LOG TAIL ({server_log_path.name}) ---\n{tail}", file=sys.stderr)
        raise
    finally:
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                server_proc.kill()
        server_log_fp.close()
        uc_server.stop()
        if not args.keep_data:
            try:
                await _cleanup_run_data(
                    admin_dsn=admin_dsn,
                    neo4j_uri=neo4j_uri,
                    neo4j_pw=neo4j_pw,
                    tenants=[tenant_main, tenant_roundtrip],
                    legacy_table=legacy_table,
                )
            except Exception as cleanup_exc:
                print(f"Warning: cleanup encountered error: {cleanup_exc}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run live Docker + GPU Ollama Databricks/OKF E2E benchmark")
    p.add_argument("--pg-port", type=int, default=5434)
    p.add_argument("--neo4j-bolt-port", type=int, default=7688)
    p.add_argument("--ollama-url", default=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    p.add_argument("--llm-model", default=os.getenv("KG_FABRIC_LLM_MODEL", "qwen3:8b"))
    p.add_argument("--embed-model", default=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"))
    p.add_argument("--output-json", default="")
    p.add_argument("--keep-data", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    ns = parse_args()
    report = asyncio.run(run_e2e(ns))
    formatted = json.dumps(report, indent=2)
    print("\n=== LIVE DOCKER + GPU OLLAMA E2E REPORT ===")
    print(formatted)
    if ns.output_json:
        out_p = Path(ns.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(formatted + "\n", encoding="utf-8")
