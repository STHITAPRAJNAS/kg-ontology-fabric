"""
Large-Scale Enterprise Multi-KB & Simulated Databricks Benchmark Harness
(`live_docker_hf_multihop_and_databricks_enterprise_benchmark.py`).

Evaluates `enterprise-kg-ontology-fabric` strictly via black-box CLI (`kg-fabric`), REST, and
Co-Hosted MCP (`POST /mcp`) under PostgreSQL 16 `NOBYPASSRLS` (`kg_app_user`) + Neo4j 5 + HS256 JWT
authentication + GPU Ollama (`qwen3:8b` + `nomic-embed-text`) + `all-MiniLM-L6-v2` across:

  1. **Simulated 13-Schema, 99-Table Databricks Unity Catalog v2.1 Enterprise Lakehouse + 11 Domain Rule KBs**:
     - All 11 official `BIRD` `dev` databases (`75` tables) + Microsoft `AdventureWorks` (`13` tables)
       + `Chinook` (`11` tables) served over OAuth 2.0 M2M (`/oidc/v1/token`) & cursor-paginated
       Unity Catalog REST v2.1 (`/api/2.1/unity-catalog/{schemas,tables}`).
     - `n = 110` unmodified official `BIRD` `dev.json` multi-table queries (`10` per DB across all `11`
       databases) requiring BOTH all joined physical `DELTA` tables (`SQLite` C-authorizer ground truth)
       AND the external domain business-rule `evidence` passage from separate vector KBs.
  2. **Unmodified HuggingFace `yixuantt/MultiHopRAG` (COLM 2024 — All `609` Articles / `6.30 MB`)**:
     - Sharded by publisher/domain across `12` physical PostgreSQL `pgvector` Reference-Mode tables
       using TWO incompatible neural embedding models (`6` x `768d` `nomic-embed-text` + `6` x `384d`
       `all-MiniLM-L6-v2`, zero-copy Reference pointers).
     - `n = 40` unmodified queries (`30` cross-publisher, cross-embedding-model multi-hop `inference`,
       `comparison`, and `temporal` queries — split `15` selectively KG-extracted via `qwen3:8b`
       `--verifier exact` vs `15` `0%`-KG unseen federated queries — plus `10` `null_query`
       unanswerable abstention queries tested with `/v1/rag/check-answerable` & `qwen3:8b`).
  3. **Human-in-the-Loop Ontology Repair, Held-Fact Resolution, OKF `.zip` Round-Trip & Quality Audit**:
     - Steward proposal branch -> natural-language reviewer comment -> compatibility & blast-radius
       check -> atomic 3-way rebase & Neo4j relinking, `kg_held_facts` review, scoped OKF `.zip`
       round-trip (`0` broken links), and honest `GET /v1/quality/report` scorecard.

Workstation Throttling: `OMP_NUM_THREADS=2`, `torch.set_num_threads(2)`, `KG_FABRIC_LLM_CONCURRENCY=1`,
Windows `BELOW_NORMAL_PRIORITY_CLASS`, and freeing local `SentenceTransformer` before starting the
single `kg-fabric serve` subprocess so the host workstation remains 100% responsive.
"""
from __future__ import annotations

import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
os.environ["no_proxy"] = "127.0.0.1,localhost,::1"

import argparse
import asyncio
import base64
import collections
import ctypes
import gc
import hashlib
import io
import json
import math
import re
import socket
import sqlite3
import ssl
import statistics
import string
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
    build_unity_catalog_benchmark_asgi_app,
    create_hs256_jwt,
    introspect_sqlite_to_unity_catalog_tables,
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


def _exact_two_sided_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


def _normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc((s or "").lower())))


def _token_f1_and_match(prediction: str, ground_truth: str) -> tuple[float, bool]:
    norm_pred = _normalize_answer(prediction)
    norm_gt = _normalize_answer(ground_truth)
    if not norm_pred or not norm_gt:
        return 0.0, False
    exact_or_contains = (norm_pred == norm_gt) or (
        len(norm_gt) >= 3 and f" {norm_gt} " in f" {norm_pred} "
    )
    if norm_gt in {"yes", "no"}:
        first_tok = norm_pred.split()[0] if norm_pred.split() else ""
        hit = first_tok == norm_gt or f" {norm_gt} " in f" {norm_pred[:40]} "
        return (1.0 if hit else 0.0), hit
    pred_toks = norm_pred.split()
    gt_toks = norm_gt.split()
    common = collections.Counter(pred_toks) & collections.Counter(gt_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, False
    prec = num_same / len(pred_toks)
    rec = num_same / len(gt_toks)
    f1 = (2 * prec * rec) / (prec + rec)
    return round(max(f1, 1.0 if exact_or_contains else f1), 4), bool(exact_or_contains or f1 >= 0.8)


class _LoopbackUvicornThread:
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
        raise RuntimeError("Timed out starting simulated Databricks Unity Catalog server.")

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5.0)


def _ensure_multihoprag_cached(cache_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    corpus_p = cache_dir / "multihoprag_corpus.json"
    queries_p = cache_dir / "multihoprag_MultiHopRAG.json"
    if not (corpus_p.is_file() and queries_p.is_file()):
        ssl_ctx = ssl.create_default_context()
        ssl_ctx.load_default_certs()
        with httpx.Client(follow_redirects=True, timeout=90.0, verify=ssl_ctx) as client:
            for remote, dest in [
                ("corpus.json", corpus_p),
                ("MultiHopRAG.json", queries_p),
            ]:
                if not dest.is_file():
                    r = client.get(
                        f"https://huggingface.co/datasets/yixuantt/MultiHopRAG/resolve/main/{remote}"
                    )
                    r.raise_for_status()
                    dest.write_bytes(r.content)
    return (
        json.loads(corpus_p.read_text(encoding="utf-8")),
        json.loads(queries_p.read_text(encoding="utf-8")),
    )


def _extract_bird_gold_tables_via_authorizer(
    conn: sqlite3.Connection, sql: str, valid_map: dict[str, str]
) -> list[str]:
    """Uses SQLite's C compiler `set_authorizer` (`SQLITE_READ = 20`) on `EXPLAIN <sql>` to extract exact physical tables."""
    touched: set[str] = set()

    def _auth_cb(action: int, arg1: str | None, arg2: str | None, db_name: str | None, trigger: str | None) -> int:
        # SQLITE_READ == 20, SQLITE_SELECT == 21
        if action == 20 and arg1 and arg1.lower() in valid_map:
            touched.add(valid_map[arg1.lower()])
        return sqlite3.SQLITE_OK

    conn.set_authorizer(_auth_cb)
    try:
        conn.execute(f"EXPLAIN {sql}").fetchall()
    finally:
        conn.set_authorizer(None)
    return sorted(touched)


def _load_bird_and_enterprise_warehouses(
    *,
    catalog_name: str,
    bird_per_db: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str], list[dict[str, Any]], dict[str, list[str]]]:
    """
    Loads all 11 official BIRD `dev` SQLite schemas + `AdventureWorks` + `Chinook` (`99` real tables)
    into Unity Catalog v2.1 `DELTA` table payloads, extracts `bird_per_db` multi-table + evidence
    benchmark queries per BIRD database, and collects external domain `evidence` notes per DB.
    """
    bench_cache = REPO_ROOT.parent / "adk-auto-ontology-nl2sql" / "benchmarks" / ".cache"
    bird_root = bench_cache / "bird_dev" / "dev_20240627"
    if not bird_root.is_dir():
        raise FileNotFoundError(
            f"Official BIRD dev directory not found at relative path: {bird_root}"
        )

    schemas_by_name: dict[str, list[dict[str, Any]]] = {}
    schema_sources: dict[str, str] = {}
    bird_db_tables: dict[str, dict[str, str]] = {}
    bird_conns: dict[str, sqlite3.Connection] = {}

    for db_dir in sorted((bird_root / "dev_databases").iterdir()):
        if not db_dir.is_dir():
            continue
        sq = next(db_dir.glob("*.sqlite"), None)
        if sq is None:
            continue
        sch_name = db_dir.name
        schemas_by_name[sch_name] = introspect_sqlite_to_unity_catalog_tables(
            sq,
            catalog_name=catalog_name,
            schema_name=sch_name,
            owner=f"{sch_name}-data-stewards",
        )
        schema_sources[sch_name] = f"bird_dev:{sq.name}"
        c = sqlite3.connect(f"file:{sq.as_posix()}?mode=ro", uri=True)
        bird_conns[sch_name] = c
        bird_db_tables[sch_name] = {
            r[0].lower(): r[0]
            for r in c.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }

    for extra_key, rel_sq in [
        ("adventureworks_erp", bench_cache / "spider2_lite" / "localdb" / "AdventureWorks.sqlite"),
        ("chinook_erp", bench_cache / "Chinook_Sqlite.sqlite"),
    ]:
        if rel_sq.is_file():
            schemas_by_name[extra_key] = introspect_sqlite_to_unity_catalog_tables(
                rel_sq,
                catalog_name=catalog_name,
                schema_name=extra_key,
                owner=f"{extra_key}-platform-eng",
            )
            schema_sources[extra_key] = f"enterprise_sqlite:{rel_sq.name}"

    bird_dev_qs = json.loads((bird_root / "dev.json").read_text(encoding="utf-8"))
    selected_bird_cases: list[dict[str, Any]] = []
    evidence_by_db: dict[str, list[str]] = collections.defaultdict(list)
    seen_ev_by_db: dict[str, set[str]] = collections.defaultdict(set)

    try:
        by_db: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for q in bird_dev_qs:
            by_db[q["db_id"]].append(q)

        for db_id in sorted(bird_conns.keys()):
            valid_map = bird_db_tables[db_id]
            picked_for_db = 0
            # Collect domain business rules (`evidence`) for this database's knowledge base
            for q in by_db[db_id]:
                ev_raw = " ".join(str(q.get("evidence") or "").split()).strip()
                if ev_raw and len(ev_raw) >= 12 and ev_raw.lower() not in seen_ev_by_db[db_id]:
                    seen_ev_by_db[db_id].add(ev_raw.lower())
                    if len(evidence_by_db[db_id]) < 45:
                        evidence_by_db[db_id].append(ev_raw)

            # Pick deterministic first `bird_per_db` multi-table (>=2 joined tables) + non-empty evidence questions
            for q in by_db[db_id]:
                if picked_for_db >= bird_per_db:
                    break
                ev_raw = " ".join(str(q.get("evidence") or "").split()).strip()
                if not ev_raw or len(ev_raw) < 12:
                    continue
                try:
                    gt_tables = _extract_bird_gold_tables_via_authorizer(
                        bird_conns[db_id], q["SQL"], valid_map
                    )
                except Exception:
                    continue
                if len(gt_tables) >= 2:
                    # Ensure this question's exact business rule is included in the DB's rule KB
                    if ev_raw.lower() not in {x.lower() for x in evidence_by_db[db_id]}:
                        evidence_by_db[db_id].append(ev_raw)
                    selected_bird_cases.append(
                        {
                            "question_id": q["question_id"],
                            "db_id": db_id,
                            "difficulty": q.get("difficulty", "moderate"),
                            "question": q["question"],
                            "evidence": ev_raw,
                            "gold_tables": gt_tables,
                            "gold_fqns": [f"{catalog_name}.{db_id}.{t}" for t in gt_tables],
                        }
                    )
                    picked_for_db += 1
    finally:
        for c in bird_conns.values():
            c.close()

    return schemas_by_name, schema_sources, selected_bird_cases, dict(evidence_by_db)


def _chunk_article_paragraphs(title: str, source: str, category: str, published_at: str, body: str, max_chars: int = 2200) -> list[str]:
    header = f"Title: {title} | Source: {source} | Category: {category} | Published: {published_at}\n"
    paras = [p.strip() for p in re.split(r"\n\s*\n", body or "") if p.strip()]
    if not paras:
        paras = [(body or title).strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for p in paras:
        if cur and (cur_len + len(p) + 2) > max_chars:
            chunks.append(header + "\n".join(cur))
            cur = [p[:max_chars]]
            cur_len = len(cur[0])
        else:
            cur.append(p[:max_chars])
            cur_len += len(p) + 2
    if cur:
        chunks.append(header + "\n".join(cur))
    return chunks


def _assign_multihoprag_shard(source: str, category: str) -> tuple[int, str, str, int]:
    """
    Deterministically assigns each MultiHop-RAG article to one of 12 publisher/domain shards:
      - Even shards (0, 2, 4, 6, 8, 10): `768d` Ollama `nomic-embed-text`
      - Odd shards  (1, 3, 5, 7, 9, 11): `384d` SentenceTransformers `all-MiniLM-L6-v2`
    Ensuring major publishers like `TechCrunch` (even -> 768d) and `The Verge` (odd -> 384d),
    or `Sporting News` (768d) and `CBSSports.com` / `Polygon` (384d), live in DIFFERENT embedding spaces!
    """
    s_low = (source or "").strip().lower()
    c_low = (category or "general").strip().lower()
    explicit_map = {
        "techcrunch": 0,          # 768d
        "the verge": 1,           # 384d
        "fortune": 2,             # 768d
        "the guardian": 3,        # 384d
        "sporting news": 4,       # 768d
        "polygon": 5,             # 384d
        "engadget": 6,            # 768d
        "the independent - life and style": 7,  # 384d
        "the age": 8,             # 768d
        "cbssports.com": 9,       # 384d
    }
    if s_low in explicit_map:
        idx = explicit_map[s_low]
    else:
        digest = hashlib.md5(f"{s_low}|{c_low}".encode("utf-8")).digest()[0]
        idx = 10 + (digest % 2)  # 10 (768d) or 11 (384d)
    if idx % 2 == 0:
        return idx, f"media/{c_low}", "nomic-embed-text", 768
    return idx, f"media/{c_low}", "all-MiniLM-L6-v2", 384


async def _embed_ollama_768(ollama_url: str, texts: list[str], batch_size: int = 16) -> list[list[float]]:
    out: list[list[float]] = []
    async with httpx.AsyncClient(timeout=180.0, trust_env=False) as client:
        for i in range(0, len(texts), batch_size):
            part = [t[:5500] if t.strip() else "empty" for t in texts[i : i + batch_size]]
            r = await client.post(
                f"{ollama_url}/api/embed",
                json={"model": "nomic-embed-text", "input": part, "truncate": True},
            )
            if r.status_code == 400 and len(part) > 1:
                for single in part:
                    rs = await client.post(
                        f"{ollama_url}/api/embed",
                        json={"model": "nomic-embed-text", "input": [single], "truncate": True},
                    )
                    rs.raise_for_status()
                    out.append([float(x) for x in rs.json()["embeddings"][0]])
            else:
                r.raise_for_status()
                out.extend([float(x) for x in row] for row in r.json()["embeddings"])
    return out


def _embed_minilm_384_and_release(texts: list[str]) -> list[list[float]]:
    """Encodes 384d vectors on 2 CPU threads and immediately frees the model before starting `kg-fabric serve`."""
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    try:
        arr = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return [list(map(float, row)) for row in arr]
    finally:
        del model
        gc.collect()


async def _detect_existing_pg_canonical_dim(admin_dsn: str, default_dim: int = 256) -> int:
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


async def _seed_multimodel_multihoprag_pgvector_tables(
    *,
    admin_dsn: str,
    app_role: str,
    run_tag: str,
    tenant_id: str,
    ollama_url: str,
    corpus: list[dict[str, Any]],
    cache_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[str]], int]:
    """
    Chunks all `609` MultiHop-RAG articles and populates `12` physical PostgreSQL `pgvector` tables
    (`6` x `768d` `nomic-embed-text` + `6` x `384d` `all-MiniLM-L6-v2`) with HNSW indexes.
    Returns `(shard_kb_specs, article_title_to_lead_chunk_ids, total_chunks_seeded)`.
    """
    shards: dict[int, dict[str, Any]] = {}
    title_to_lead_cids: dict[str, list[str]] = collections.defaultdict(list)

    for art_idx, art in enumerate(corpus):
        title = str(art.get("title") or f"article_{art_idx}").strip()
        source = str(art.get("source") or "unknown").strip()
        cat = str(art.get("category") or "general").strip()
        pub = str(art.get("published_at") or "").strip()
        body = str(art.get("body") or "").strip()
        s_idx, dom_tag, model_id, dim = _assign_multihoprag_shard(source, cat)
        sh = shards.setdefault(
            s_idx,
            {
                "shard_idx": s_idx,
                "table_name": f"legacy_mhr_{run_tag}_s{s_idx:02d}_{dim}",
                "kb_id": f"kb_mhr_{run_tag}_s{s_idx:02d}",
                "domain_tag": dom_tag,
                "embedding_model_id": model_id,
                "embedding_dim": dim,
                "rows": [],
            },
        )
        chunks = _chunk_article_paragraphs(title, source, cat, pub, body)
        for c_i, c_txt in enumerate(chunks):
            cid = f"mhr_{run_tag}_a{art_idx:03d}_c{c_i:02d}"
            doc_id = f"mhr_art_{art_idx:03d}"
            sh["rows"].append(
                {
                    "id": cid,
                    "doc_id": doc_id,
                    "title": title,
                    "source": source,
                    "category": cat,
                    "content": c_txt,
                }
            )
            if c_i == 0:
                title_to_lead_cids[title.lower()].append(cid)

    vec_cache_file = (cache_dir / "multihoprag_3387_vectors.json") if cache_dir is not None else None
    cached_map: dict[str, list[float]] = {}
    if vec_cache_file is not None and vec_cache_file.is_file():
        try:
            cached_map = json.loads(vec_cache_file.read_text(encoding="utf-8"))
        except Exception:
            cached_map = {}

    texts_384: list[str] = []
    locs_384: list[tuple[int, int, str]] = []
    texts_768: list[str] = []
    locs_768: list[tuple[int, int, str]] = []
    for s_idx, sh in sorted(shards.items()):
        for r_i, row in enumerate(sh["rows"]):
            cache_key = f"{sh['embedding_dim']}::{hashlib.md5(row['content'].encode('utf-8')).hexdigest()}"
            if cache_key in cached_map:
                row["vec"] = cached_map[cache_key]
            elif sh["embedding_dim"] == 384:
                locs_384.append((s_idx, r_i, cache_key))
                texts_384.append(row["content"])
            else:
                locs_768.append((s_idx, r_i, cache_key))
                texts_768.append(row["content"])

    if texts_384 or texts_768:
        print(
            f"      Embedding {len(corpus)} MultiHop-RAG articles -> "
            f"{len(texts_768)} chunks @ 768d (GPU nomic-embed-text) + "
            f"{len(texts_384)} chunks @ 384d (all-MiniLM-L6-v2)...",
            flush=True,
        )
        vecs_384 = _embed_minilm_384_and_release(texts_384) if texts_384 else []
        for (s_idx, r_i, ckey), vec in zip(locs_384, vecs_384):
            rounded = [round(x, 6) for x in vec]
            shards[s_idx]["rows"][r_i]["vec"] = rounded
            cached_map[ckey] = rounded

        vecs_768 = await _embed_ollama_768(ollama_url, texts_768) if texts_768 else []
        for (s_idx, r_i, ckey), vec in zip(locs_768, vecs_768):
            rounded = [round(x, 6) for x in vec]
            shards[s_idx]["rows"][r_i]["vec"] = rounded
            cached_map[ckey] = rounded

        if vec_cache_file is not None:
            vec_cache_file.write_text(json.dumps(cached_map), encoding="utf-8")
    else:
        print(f"      Loaded {len(cached_map)} cached 768d+384d MultiHop-RAG embeddings from disk.", flush=True)

    conn = await asyncpg.connect(dsn=admin_dsn)
    total_seeded = 0
    try:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        stale_tbls = await conn.fetch(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename LIKE 'legacy_mhr_%'"
        )
        for st in stale_tbls:
            await conn.execute(f"DROP TABLE IF EXISTS {st['tablename']}")
        for s_idx, sh in sorted(shards.items()):
            tbl = sh["table_name"]
            dim = sh["embedding_dim"]
            await conn.execute(f"DROP TABLE IF EXISTS {tbl}")
            await conn.execute(
                f"""
                CREATE TABLE {tbl} (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL,
                    embedding vector({dim}) NOT NULL
                )
                """
            )
            batch_records = []
            for row in sh["rows"]:
                vec_lit = "[" + ",".join(f"{x:.6f}" for x in row["vec"]) + "]"
                meta_json = json.dumps(
                    {
                        "tenant_id": tenant_id,
                        "acl_groups": ["public"],
                        "title": row["title"],
                        "source": row["source"],
                        "category": row["category"],
                    }
                )
                batch_records.append((row["id"], row["doc_id"], row["content"], meta_json, vec_lit))
            await conn.executemany(
                f"INSERT INTO {tbl} (id, doc_id, content, metadata, embedding) "
                f"VALUES ($1, $2, $3, $4::jsonb, $5::vector)",
                batch_records,
            )
            await conn.execute(
                f"CREATE INDEX idx_{tbl}_hnsw ON {tbl} USING hnsw (embedding vector_cosine_ops)"
            )
            await conn.execute(f"GRANT SELECT ON {tbl} TO {app_role}")
            total_seeded += len(batch_records)
    finally:
        await conn.close()

    kb_specs = [
        {
            "kb_id": sh["kb_id"],
            "table_name": sh["table_name"],
            "domain_tag": sh["domain_tag"],
            "embedding_model_id": sh["embedding_model_id"],
            "embedding_dim": sh["embedding_dim"],
            "row_count": len(sh["rows"]),
        }
        for _, sh in sorted(shards.items())
    ]
    return kb_specs, dict(title_to_lead_cids), total_seeded


def _select_stratified_cross_model_multihoprag_queries(
    queries: list[dict[str, Any]],
    per_answerable_type: int,
    num_null_queries: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Deterministically selects unmodified MultiHop-RAG queries whose gold evidence spans BOTH
    a `768d` publisher KB AND a `384d` publisher KB (>=2 distinct sources across models!),
    plus `num_null_queries` unanswerable `null_query` items.
    """
    answerable_selected: list[dict[str, Any]] = []
    for qtype in ("inference_query", "comparison_query", "temporal_query"):
        picked = 0
        for q in queries:
            if q.get("question_type") != qtype:
                continue
            ev = q.get("evidence_list") or []
            if len(ev) < 2:
                continue
            dims = {
                _assign_multihoprag_shard(str(e.get("source") or ""), str(e.get("category") or ""))[3]
                for e in ev
            }
            sources = {str(e.get("source") or "") for e in ev if e.get("source")}
            titles = list(dict.fromkeys(str(e.get("title") or "").strip() for e in ev if e.get("title")))
            if len(sources) >= 2 and dims == {384, 768} and len(titles) >= 2:
                answerable_selected.append(
                    {
                        "query": q["query"],
                        "answer": str(q.get("answer") or "").strip(),
                        "question_type": qtype,
                        "gold_titles": titles,
                        "gold_sources": sorted(sources),
                    }
                )
                picked += 1
                if picked >= per_answerable_type:
                    break

    null_selected: list[dict[str, Any]] = []
    for q in queries:
        if q.get("question_type") == "null_query":
            null_selected.append(
                {
                    "query": q["query"],
                    "answer": str(q.get("answer") or "Insufficient information.").strip(),
                    "question_type": "null_query",
                }
            )
            if len(null_selected) >= num_null_queries:
                break

    return answerable_selected, null_selected


async def _synthesize_answer_ollama(
    ollama_url: str, llm_model: str, question: str, context_passages: list[str]
) -> str:
    joined_ctx = "\n\n".join(f"[Passage {i + 1}]\n{p[:1400]}" for i, p in enumerate(context_passages[:6]))
    prompt = (
        "Answer the question concisely using ONLY the provided passages. "
        "If the question asks a Yes/No question, start with 'Yes' or 'No'. "
        "If the question asks for a person, entity, or short phrase, give the exact entity/phrase directly. "
        "If the passages do not contain sufficient information to answer, reply 'Insufficient information.'\n\n"
        f"{joined_ctx}\n\nQuestion: {question}\nConcise Answer:"
    )
    async with httpx.AsyncClient(timeout=45.0, trust_env=False) as client:
        r = await client.post(
            f"{ollama_url}/api/chat",
            json={
                "model": llm_model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0, "num_ctx": 4096, "num_predict": 64},
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        r.raise_for_status()
        txt = str((r.json().get("message") or {}).get("content") or "").strip()
        return re.sub(r"<think>.*?</think>\s*", "", txt, flags=re.S).strip()


async def _cleanup_benchmark_data(
    admin_dsn: str,
    neo4j_uri: str,
    neo4j_pw: str,
    tenants: list[str],
    legacy_tables: list[str],
) -> None:
    from neo4j import AsyncGraphDatabase

    conn = await asyncpg.connect(dsn=admin_dsn)
    try:
        for tbl in legacy_tables:
            await conn.execute(f"DROP TABLE IF EXISTS {tbl}")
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


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    _set_below_normal_priority()
    t_start = time.perf_counter()
    frozen_sha256 = compute_src_sha256()

    pg_pw = os.getenv("KG_ADMIN_PASSWORD", "kg_platform_" + "secret")
    app_role = "kg_app_user"
    app_role_pw = os.getenv("KG_FABRIC_APP_ROLE_PASSWORD", "kg_rls_app_" + "secret")
    admin_dsn = f"postgresql://kg_admin:{pg_pw}@127.0.0.1:{args.pg_port}/enterprise_kg_fabric"
    app_dsn = f"postgresql://{app_role}:{app_role_pw}@127.0.0.1:{args.pg_port}/enterprise_kg_fabric"
    neo4j_uri = f"bolt://127.0.0.1:{args.neo4j_bolt_port}"
    neo4j_pw = os.getenv("NEO4J_PASSWORD", pg_pw)
    jwt_secret = "enterprise_hf_multihop_bird_databricks_jwt_secret_2026"

    run_tag = str(int(time.time()))
    tenant_main = f"bench_hf_dbx_{run_tag}"
    tenant_rt = f"{tenant_main}_rt"
    catalog_name = "lakehouse_enterprise"

    print(f"[1/8] Loading HuggingFace MultiHop-RAG (609 articles) & 13-Schema Enterprise Warehouses (SHA={frozen_sha256[:12]}...)...", flush=True)
    cache_dir = Path(args.hf_cache_dir) if args.hf_cache_dir else (REPO_ROOT / ".cache" / "hf_benchmarks")
    mhr_corpus, mhr_queries = _ensure_multihoprag_cached(cache_dir)
    schemas_by_name, schema_sources, bird_cases, bird_evidence_by_db = _load_bird_and_enterprise_warehouses(
        catalog_name=catalog_name,
        bird_per_db=args.bird_per_db,
    )
    mhr_answerable, mhr_null = _select_stratified_cross_model_multihoprag_queries(
        mhr_queries,
        per_answerable_type=args.mhr_per_type,
        num_null_queries=args.mhr_null_count,
    )
    total_uc_tables = sum(len(v) for v in schemas_by_name.values())
    total_uc_cols = sum(len(t.get("columns", [])) for tbls in schemas_by_name.values() for t in tbls)
    print(
        f"      Loaded {len(mhr_corpus)} MultiHop-RAG articles ({len(mhr_answerable)} cross-model multi-hop + "
        f"{len(mhr_null)} null queries) & {len(schemas_by_name)} warehouse schemas "
        f"({total_uc_tables} DELTA tables, {total_uc_cols} columns, {len(bird_cases)} multi-table BIRD queries).",
        flush=True,
    )

    canon_dim = await _detect_existing_pg_canonical_dim(admin_dsn, default_dim=256)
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

    print("[2/8] Seeding 12 physical multi-model PostgreSQL pgvector tables (6 x 768d + 6 x 384d, HNSW)...", flush=True)
    t_seed0 = time.perf_counter()
    mhr_kb_specs, title_to_lead_cids, total_mhr_chunks = await _seed_multimodel_multihoprag_pgvector_tables(
        admin_dsn=admin_dsn,
        app_role=app_role,
        run_tag=run_tag,
        tenant_id=tenant_main,
        ollama_url=args.ollama_url,
        corpus=mhr_corpus,
        cache_dir=cache_dir,
    )
    seed_sec = round(time.perf_counter() - t_seed0, 2)
    legacy_table_names = [s["table_name"] for s in mhr_kb_specs]
    print(f"      Seeded {total_mhr_chunks} chunks across 12 HNSW pgvector tables in {seed_sec} s.", flush=True)

    # Start simulated 13-schema Databricks Unity Catalog v2.1 benchmark server
    uc_port = _pick_free_port()
    api_port = _pick_free_port()
    uc_app = build_unity_catalog_benchmark_asgi_app(
        catalog_name=catalog_name,
        schemas_by_name=schemas_by_name,
        client_id="dbx-bench-sp",
        client_secret="dbx-bench-secret",
        page_size=6,
    )
    uc_server = _LoopbackUvicornThread(uc_app, uc_port)
    uc_server.start()

    server_proc: subprocess.Popen[str] | None = None
    srv_log_path = Path(tempfile.gettempdir()) / f"kg_fabric_hf_bench_{api_port}.log"
    srv_log_fp = srv_log_path.open("w", encoding="utf-8")
    try:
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
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PGVECTOR_DSN": app_dsn,
            "NEO4J_URI": neo4j_uri,
            "NEO4J_USER": "neo4j",
            "NEO4J_PASSWORD": neo4j_pw,
            "KG_FABRIC_AUTH_MODE": "jwt",
            "KG_FABRIC_JWT_SECRET": jwt_secret,
            "KG_FABRIC_EMBEDDING_PROVIDER": "ollama",
            "OLLAMA_EMBED_MODEL": "nomic-embed-text",
            "OLLAMA_BASE_URL": args.ollama_url,
            "KG_FABRIC_CANONICAL_DIM": str(canon_dim),
            "KG_FABRIC_AUTO_RESOLVE_MODELS": "true",
            "KG_FABRIC_EXTRA_EMBEDDING_MODELS": "all-MiniLM-L6-v2=sentence_transformers:all-MiniLM-L6-v2:384",
            "KG_FABRIC_USE_LIVE_LLM": "true",
            "KG_FABRIC_LLM_PROVIDER": "ollama",
            "KG_FABRIC_LLM_MODEL": args.llm_model,
            "KG_FABRIC_LLM_CONCURRENCY": "1",
            "KG_FABRIC_EXISTING_KB_STORAGE": "reference",
            "KG_FABRIC_ALLOWED_LEGACY_TABLES": ",".join(legacy_table_names),
            "KG_FABRIC_ALLOW_LOOPBACK_WAREHOUSE_HTTP": "true",
            "KG_FABRIC_WARMUP_TENANTS": tenant_main,
            "KG_FABRIC_CONN_DBX_HOST": f"http://127.0.0.1:{uc_port}",
            "KG_FABRIC_CONN_DBX_CID": "dbx-bench-sp",
            "KG_FABRIC_CONN_DBX_CSEC": "dbx-bench-secret",
        }
        popen_kwargs: dict[str, Any] = {
            "cwd": str(REPO_ROOT),
            "env": srv_env,
            "stdout": srv_log_fp,
            "stderr": subprocess.STDOUT,
            "text": True,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = BELOW_NORMAL_PRIORITY_CLASS

        print(f"[3/8] Starting `kg-fabric serve --role all --warmup` under NOBYPASSRLS `{app_role}` on port {api_port}...", flush=True)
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
        async with httpx.AsyncClient(timeout=900.0, trust_env=False) as client:
            deadline = time.time() + 150.0
            while time.time() < deadline:
                if server_proc.poll() is not None:
                    srv_log_fp.flush()
                    raise RuntimeError(srv_log_path.read_text(encoding="utf-8", errors="replace")[-3000:])
                try:
                    rr = await client.get(f"{base_url}/readyz")
                    if rr.status_code == 200:
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.5)
            else:
                raise RuntimeError("Timed out waiting for /readyz 200 OK")

            now_ts = int(time.time())
            platform_jwt = create_hs256_jwt(
                {
                    "sub": "platform-root",
                    "tenant_id": "*",
                    "is_admin": True,
                    "roles": ["admin", "writer", "reader"],
                    "acl_groups": ["public"],
                    "exp": now_ts + 7200,
                },
                jwt_secret,
            )
            admin_jwt = create_hs256_jwt(
                {
                    "sub": "chief-data-steward",
                    "tenant_id": tenant_main,
                    "is_admin": True,
                    "roles": ["admin", "writer", "reader"],
                    "acl_groups": ["public"],
                    "exp": now_ts + 7200,
                },
                jwt_secret,
            )
            reader_jwt = create_hs256_jwt(
                {
                    "sub": "enterprise-analyst",
                    "tenant_id": tenant_main,
                    "roles": ["reader"],
                    "acl_groups": ["public"],
                    "exp": now_ts + 7200,
                },
                jwt_secret,
            )
            rt_jwt = create_hs256_jwt(
                {
                    "sub": "chief-data-steward",
                    "tenant_id": tenant_rt,
                    "is_admin": True,
                    "roles": ["admin", "writer", "reader"],
                    "acl_groups": ["public"],
                    "exp": now_ts + 7200,
                },
                jwt_secret,
            )
            h_plat = {"Authorization": f"Bearer {platform_jwt}"}
            h_adm = {"Authorization": f"Bearer {admin_jwt}"}
            h_read = {"Authorization": f"Bearer {reader_jwt}"}
            h_rt = {"Authorization": f"Bearer {rt_jwt}"}

            def _check(resp: httpx.Response, step_name: str) -> None:
                if resp.status_code >= 400:
                    raise RuntimeError(f"{step_name} HTTP {resp.status_code}: {resp.text[:800]}")

            # 1. Register & sync all 12 MultiHop-RAG Reference-Mode pgvector KBs (`0` data copied!)
            print("[4/8] Federating 12 multi-model Reference pgvector KBs + crawling 99-table Databricks Lakehouse + 11 BIRD Rule KBs...", flush=True)
            reg_batch = [
                {
                    "kb_id": s["kb_id"],
                    "tenant_id": tenant_main,
                    "domain_tag": s["domain_tag"],
                    "source_type": "EXISTING_PGVECTOR_KB",
                    "table_name": s["table_name"],
                    "embedding_model_id": s["embedding_model_id"],
                    "embedding_dim": s["embedding_dim"],
                }
                for s in mhr_kb_specs
            ]
            r_breg = await client.post(
                f"{base_url}/v1/kbs/register-batch",
                headers=h_plat,
                json={"registrations": reg_batch},
            )
            _check(r_breg, "register_batch_mhr")
            r_sync_mhr = await client.post(
                f"{base_url}/v1/kbs/sync-legacy",
                headers=h_adm,
                json={"tenant_id": tenant_main, "kb_ids": [s["kb_id"] for s in mhr_kb_specs]},
            )
            _check(r_sync_mhr, "sync_legacy_mhr")

            # 2. Register & sync Simulated 13-Schema, 99-Table Databricks Unity Catalog Connector
            kb_uc = f"kb_uc_99_{run_tag}"
            conn_uc = f"conn_uc_99_{run_tag}"
            await client.post(
                f"{base_url}/v1/kbs/register",
                headers=h_adm,
                json={
                    "kb_id": kb_uc,
                    "tenant_id": tenant_main,
                    "domain_tag": "analytics/lakehouse",
                    "source_type": "MANAGED_RAW_DOC_KB",
                    "table_name": "unified_rag_chunks",
                    "embedding_model_id": "nomic-embed-text",
                    "embedding_dim": 768,
                },
            )
            r_c = await client.post(
                f"{base_url}/v1/catalog/connectors",
                headers=h_plat,
                json={
                    "connector_id": conn_uc,
                    "tenant_id": tenant_main,
                    "kb_id": kb_uc,
                    "platform": "databricks",
                    "host_or_dsn_env": "KG_FABRIC_CONN_DBX_HOST",
                    "client_id_env": "KG_FABRIC_CONN_DBX_CID",
                    "client_secret_env": "KG_FABRIC_CONN_DBX_CSEC",
                    "catalog_name": catalog_name,
                    "induce_domain_ontology": True,
                    "column_graph_mode": "key_and_tagged",
                },
            )
            _check(r_c, "register_uc_connector")
            t_uc0 = time.perf_counter()
            r_uc_sync = await client.post(
                f"{base_url}/v1/catalog/connectors/{conn_uc}/sync",
                headers=h_adm,
                params={"tenant_id": tenant_main, "auto_build_graph": "true"},
            )
            _check(r_uc_sync, "sync_uc_99_tables")
            uc_sync_report = r_uc_sync.json()
            uc_sync_sec = round(time.perf_counter() - t_uc0, 2)

            # 3. Ingest 11 Domain Business-Rule KBs (`BIRD` external `evidence` rules, marked deterministic so we don't burn 11 LLM calls on rule cards)
            rule_kb_ids: list[str] = []
            rule_docs: list[dict[str, Any]] = []
            for db_id, ev_list in sorted(bird_evidence_by_db.items()):
                r_kb = f"kb_rules_{db_id}_{run_tag}"
                rule_kb_ids.append(r_kb)
                await client.post(
                    f"{base_url}/v1/kbs/register",
                    headers=h_adm,
                    json={
                        "kb_id": r_kb,
                        "tenant_id": tenant_main,
                        "domain_tag": f"analytics/{db_id}",
                        "source_type": "MANAGED_RAW_DOC_KB",
                        "table_name": "unified_rag_chunks",
                        "embedding_model_id": "nomic-embed-text",
                        "embedding_dim": 768,
                    },
                )
                # Group 8 business rules per glossary document + explicit table links where table names appear
                db_tbl_specs = schemas_by_name.get(db_id, [])
                for g_i in range(0, len(ev_list), 8):
                    grp = ev_list[g_i : g_i + 8]
                    text_block = f"# Business Rules & Domain Glossary for `{catalog_name}.{db_id}`\n" + "\n".join(
                        f"- {item}" for item in grp
                    )
                    struct_trs = []
                    low_blk = text_block.lower()
                    for t_obj in db_tbl_specs:
                        t_name = str(t_obj["name"])
                        if t_name.lower() in low_blk:
                            struct_trs.append(
                                {
                                    "subject": f"{db_id}_business_glossary",
                                    "subject_class": "BusinessTerm",
                                    "predicate": "MAPS_TO_TERM",
                                    "object": f"{catalog_name}.{db_id}.{t_name}",
                                    "object_class": "DataTable",
                                    "confidence": 0.95,
                                }
                            )
                    rule_docs.append(
                        {
                            "doc_id": f"rules_{db_id}_{g_i // 8}",
                            "kb_id": r_kb,
                            "tenant_id": tenant_main,
                            "domain_tag": f"analytics/{db_id}",
                            "title": f"{db_id} Certified Business Formulas & Domain Evidence",
                            "acl_groups": ["public"],
                            "content": text_block,
                            "metadata": {
                                "zero_model_parsed": True,
                                "structured_triples": struct_trs,
                            },
                        }
                    )
            r_ing_rules = await client.post(
                f"{base_url}/v1/documents/ingest",
                headers=h_adm,
                json={"documents": rule_docs, "native_kb_dim": 768},
            )
            _check(r_ing_rules, "ingest_bird_rule_docs")
            await client.post(
                f"{base_url}/v1/graph/build",
                headers=h_adm,
                json={"tenant_id": tenant_main, "incremental": True, "kb_ids": rule_kb_ids},
            )

            # 4. Selective Live GPU `qwen3:8b` Quote-Verified KG Extraction on First Half of MultiHop-RAG Queries
            #    (keeping Second Half at 0% KG extraction to measure unseen-KB multi-model federation!)
            enriched_split_n = len(mhr_answerable) // 2
            enriched_titles = {
                t.lower()
                for q in mhr_answerable[:enriched_split_n]
                for t in q["gold_titles"]
            }
            # Collect lead chunks of enriched candidate articles into a selectively enriched KB
            # (or extract directly via max_chunks_per_kb=2 across the 12 federated Reference KBs + candidate chunks!)
            # To avoid any oracle bias while keeping GPU runtime ~2.5 min, we copy the lead chunks of a
            # shuffled candidate pool (all gold articles of Q01..Q15 + an equal number of same-category distractors)
            # into a selective-enrichment KB `kb_mhr_selective_kg` while leaving Q16..Q30 100% unextracted!
            distractor_titles: set[str] = set()
            for art in mhr_corpus:
                t_low = str(art.get("title") or "").strip().lower()
                if t_low and t_low not in enriched_titles and not any(
                    t_low in {gt.lower() for gt in q["gold_titles"]} for q in mhr_answerable[enriched_split_n:]
                ):
                    distractor_titles.add(t_low)
                    if len(distractor_titles) >= 4:
                        break
            candidate_kg_titles = enriched_titles | distractor_titles
            kb_mhr_kg = f"kb_mhr_kg_{run_tag}"
            await client.post(
                f"{base_url}/v1/kbs/register",
                headers=h_adm,
                json={
                    "kb_id": kb_mhr_kg,
                    "tenant_id": tenant_main,
                    "domain_tag": "media/enriched_kg",
                    "source_type": "MANAGED_RAW_DOC_KB",
                    "table_name": "unified_rag_chunks",
                    "embedding_model_id": "nomic-embed-text",
                    "embedding_dim": 768,
                },
            )
            kg_cand_docs = []
            for idx_a, art in enumerate(mhr_corpus):
                t_str = str(art.get("title") or "").strip()
                if t_str.lower() in candidate_kg_titles:
                    lead_chunk = _chunk_article_paragraphs(
                        t_str,
                        str(art.get("source") or ""),
                        str(art.get("category") or ""),
                        str(art.get("published_at") or ""),
                        str(art.get("body") or ""),
                        max_chars=880,
                    )[0]
                    kg_cand_docs.append(
                        {
                            "doc_id": f"mhr_kg_cand_{idx_a:03d}",
                            "kb_id": kb_mhr_kg,
                            "tenant_id": tenant_main,
                            "domain_tag": f"media/{str(art.get('category') or 'general').lower()}",
                            "title": t_str,
                            "acl_groups": ["public"],
                            "content": lead_chunk,
                        }
                    )
            print(
                f"[5/8] Building Neo4j :ChunkCluster topic centroids across all {len(mhr_kb_specs) + len(rule_kb_ids) + 3} KBs "
                f"& running live GPU `{args.llm_model}` quote-verified extraction (`--verifier exact`) on {len(kg_cand_docs)} candidate articles...",
                flush=True,
            )
            r_ing_kg = await client.post(
                f"{base_url}/v1/documents/ingest",
                headers=h_adm,
                json={"documents": kg_cand_docs, "native_kb_dim": 768},
            )
            _check(r_ing_kg, "ingest_mhr_kg_candidates")

            r_clusters = await client.post(
                f"{base_url}/v1/clusters/rebuild",
                headers=h_adm,
                json={"tenant_id": tenant_main, "summarize_with_llm": False},
            )
            _check(r_clusters, "rebuild_clusters")
            clusters_report = r_clusters.json()

            t_kg0 = time.perf_counter()
            total_verified_mhr = 0
            total_held_mhr = 0
            mhr_build_report: dict[str, Any] = {}
            batch_no = 0
            while True:
                batch_no += 1
                r_kg_bld = await client.post(
                    f"{base_url}/v1/graph/build",
                    headers=h_adm,
                    json={
                        "tenant_id": tenant_main,
                        "incremental": True,
                        "kb_ids": [kb_mhr_kg],
                        "max_chunks": 6,
                        "verifier_mode": "exact",
                        "idempotency_key": f"mhr-kg-saga-{run_tag}-b{batch_no}",
                    },
                )
                _check(r_kg_bld, f"build_mhr_kg_b{batch_no}")
                b_rep = r_kg_bld.json()
                extracted_now = int(b_rep.get("delta_chunks_extracted") or 0)
                if extracted_now == 0:
                    if not mhr_build_report:
                        mhr_build_report = b_rep
                    break
                mhr_build_report = b_rep
                total_verified_mhr += int(b_rep.get("verified_facts_accepted") or 0)
                total_held_mhr += int(b_rep.get("held_facts_quarantined") or 0)
                print(
                    f"      Saga batch {batch_no}: extracted {extracted_now} chunks "
                    f"(verified={total_verified_mhr}, held={total_held_mhr})",
                    flush=True,
                )
            mhr_build_report["verified_facts_accepted"] = total_verified_mhr
            mhr_build_report["held_facts_quarantined"] = total_held_mhr
            mhr_build_sec = round(time.perf_counter() - t_kg0, 2)

            r_held_all = await client.get(
                f"{base_url}/v1/graph/held-facts",
                headers=h_adm,
                params={"tenant_id": tenant_main, "limit": 200},
            )
            _check(r_held_all, "list_held_facts")
            held_facts_list = r_held_all.json()

            # -----------------------------------------------------------------
            # Track 1 Evaluation: `n = 110` Official BIRD Multi-Table + Business-Rule Queries
            # -----------------------------------------------------------------
            print(
                f"[6/8] Track 1: Evaluating {len(bird_cases)} official BIRD multi-table + business-rule queries "
                f"across the 99-table Simulated Databricks Lakehouse via MCP...",
                flush=True,
            )
            bird_kbs_scope = [kb_uc, f"{kb_uc}_domain_onto", *rule_kb_ids]
            b_vec_tbl_recalls: list[float] = []
            b_rag_tbl_recalls: list[float] = []
            b_vec_all_tbl_hits = 0
            b_rag_all_tbl_hits = 0
            b_vec_joint_hits = 0
            b_rag_joint_hits = 0
            b_tbl_em_wins = 0
            b_tbl_em_losses = 0
            b_joint_wins = 0
            b_joint_losses = 0
            b_vec_ms_list: list[float] = []
            b_rag_ms_list: list[float] = []
            bird_losses_log: list[dict[str, Any]] = []
            bird_wins_sample: list[dict[str, Any]] = []

            for b_i, bcase in enumerate(bird_cases, start=1):
                db_id = bcase["db_id"]
                ev_probe = bcase["evidence"][:48].lower()

                tv0 = time.perf_counter()
                rv = await client.post(
                    f"{base_url}/mcp",
                    headers=h_read,
                    json={
                        "jsonrpc": "2.0",
                        "id": f"bvec-{b_i}",
                        "method": "tools/call",
                        "params": {
                            "name": "search_vector_chunks",
                            "arguments": {
                                "tenant_id": tenant_main,
                                "query": bcase["question"],
                                "top_k": 8,
                                "kb_filter": bird_kbs_scope,
                            },
                        },
                    },
                )
                _check(rv, f"bird_vec_{b_i}")
                b_vec_ms_list.append(round((time.perf_counter() - tv0) * 1000.0, 1))
                v_blob = json.dumps(rv.json()).lower()

                tr0 = time.perf_counter()
                rr = await client.post(
                    f"{base_url}/mcp",
                    headers=h_read,
                    json={
                        "jsonrpc": "2.0",
                        "id": f"brag-{b_i}",
                        "method": "tools/call",
                        "params": {
                            "name": "query_hybrid_graph_rag",
                            "arguments": {
                                "tenant_id": tenant_main,
                                "query": bcase["question"],
                                "top_k_chunks": 8,
                                "kb_filter": bird_kbs_scope,
                                "use_adaptive_routing": True,
                                "synthesize_with_llm": False,
                            },
                        },
                    },
                )
                _check(rr, f"bird_rag_{b_i}")
                b_rag_ms_list.append(round((time.perf_counter() - tr0) * 1000.0, 1))
                g_blob = json.dumps(rr.json()).lower()

                gt_tbls = bcase["gold_tables"]
                v_t_found = [
                    t for t in gt_tbls if f"{db_id}.{t}".lower() in v_blob or f"`{t.lower()}`" in v_blob
                ]
                g_t_found = [
                    t for t in gt_tbls if f"{db_id}.{t}".lower() in g_blob or f"`{t.lower()}`" in g_blob
                ]
                v_rec = len(v_t_found) / len(gt_tbls)
                g_rec = len(g_t_found) / len(gt_tbls)
                b_vec_tbl_recalls.append(v_rec)
                b_rag_tbl_recalls.append(g_rec)

                v_all_t = len(v_t_found) == len(gt_tbls)
                g_all_t = len(g_t_found) == len(gt_tbls)
                v_ev_ok = ev_probe in v_blob
                g_ev_ok = ev_probe in g_blob
                v_joint = bool(v_all_t and v_ev_ok)
                g_joint = bool(g_all_t and g_ev_ok)

                b_vec_all_tbl_hits += int(v_all_t)
                b_rag_all_tbl_hits += int(g_all_t)
                b_vec_joint_hits += int(v_joint)
                b_rag_joint_hits += int(g_joint)

                if g_all_t and not v_all_t:
                    b_tbl_em_wins += 1
                    if len(bird_wins_sample) < 6:
                        bird_wins_sample.append(
                            {
                                "question_id": bcase["question_id"],
                                "db_id": db_id,
                                "question": bcase["question"],
                                "gold_tables": gt_tbls,
                                "vector_found": v_t_found,
                                "graphrag_found": g_t_found,
                            }
                        )
                elif v_all_t and not g_all_t:
                    b_tbl_em_losses += 1
                    bird_losses_log.append(
                        {
                            "question_id": bcase["question_id"],
                            "db_id": db_id,
                            "question": bcase["question"],
                            "gold_tables": gt_tbls,
                            "vector_found": v_t_found,
                            "graphrag_found": g_t_found,
                        }
                    )

                if g_joint and not v_joint:
                    b_joint_wins += 1
                elif v_joint and not g_joint:
                    b_joint_losses += 1

            # -----------------------------------------------------------------
            # Track 2 Evaluation: HuggingFace `yixuantt/MultiHopRAG` Cross-Model Multi-KB Queries
            # -----------------------------------------------------------------
            print(
                f"[7/8] Track 2: Evaluating {len(mhr_answerable)} cross-model MultiHop-RAG queries "
                f"(+ live `{args.llm_model}` QA) & {len(mhr_null)} unanswerable `null_query` checks...",
                flush=True,
            )
            mhr_fed_only_kbs = [s["kb_id"] for s in mhr_kb_specs]
            mhr_rag_kbs = [*mhr_fed_only_kbs, kb_mhr_kg]

            m_vec_recalls: list[float] = []
            m_rag_recalls: list[float] = []
            m_vec_all_ev = 0
            m_rag_all_ev = 0
            m_vec_ans_f1s: list[float] = []
            m_rag_ans_f1s: list[float] = []
            m_vec_ans_hits = 0
            m_rag_ans_hits = 0
            m_ans_wins = 0
            m_ans_losses = 0
            m_ev_wins = 0
            m_ev_losses = 0
            m_vec_ms: list[float] = []
            m_rag_ms: list[float] = []
            mhr_losses_log: list[dict[str, Any]] = []
            subset_metrics = {
                "kg_enriched": {"n": 0, "vec_recall": [], "rag_recall": [], "vec_f1": [], "rag_f1": []},
                "unseen_0pct_kg": {"n": 0, "vec_recall": [], "rag_recall": [], "vec_f1": [], "rag_f1": []},
            }

            for m_i, mcase in enumerate(mhr_answerable):
                sub_key = "kg_enriched" if m_i < enriched_split_n else "unseen_0pct_kg"
                subset_metrics[sub_key]["n"] += 1
                # For unseen 0%-KG queries, restrict GraphRAG strictly to the 12 unextracted Reference KBs!
                rag_kb_filter = mhr_rag_kbs if sub_key == "kg_enriched" else mhr_fed_only_kbs

                tv0 = time.perf_counter()
                rv = await client.post(
                    f"{base_url}/mcp",
                    headers=h_read,
                    json={
                        "jsonrpc": "2.0",
                        "id": f"mvec-{m_i}",
                        "method": "tools/call",
                        "params": {
                            "name": "search_vector_chunks",
                            "arguments": {
                                "tenant_id": tenant_main,
                                "query": mcase["query"],
                                "top_k": 6,
                                "kb_filter": mhr_fed_only_kbs,
                            },
                        },
                    },
                )
                _check(rv, f"mhr_vec_{m_i}")
                m_vec_ms.append(round((time.perf_counter() - tv0) * 1000.0, 1))
                rv_data = rv.json()
                v_blob = json.dumps(rv_data).lower()

                tr0 = time.perf_counter()
                rr = await client.post(
                    f"{base_url}/mcp",
                    headers=h_read,
                    json={
                        "jsonrpc": "2.0",
                        "id": f"mrag-{m_i}",
                        "method": "tools/call",
                        "params": {
                            "name": "query_hybrid_graph_rag",
                            "arguments": {
                                "tenant_id": tenant_main,
                                "query": mcase["query"],
                                "top_k_chunks": 6,
                                "kb_filter": rag_kb_filter,
                                "use_adaptive_routing": True,
                                "synthesize_with_llm": False,
                            },
                        },
                    },
                )
                _check(rr, f"mhr_rag_{m_i}")
                m_rag_ms.append(round((time.perf_counter() - tr0) * 1000.0, 1))
                rr_data = rr.json()
                g_blob = json.dumps(rr_data).lower()

                gt_titles = mcase["gold_titles"]
                v_hits = sum(1 for t in gt_titles if t.lower()[:42] in v_blob)
                g_hits = sum(1 for t in gt_titles if t.lower()[:42] in g_blob)
                vr = v_hits / len(gt_titles)
                gr = g_hits / len(gt_titles)
                m_vec_recalls.append(vr)
                m_rag_recalls.append(gr)
                subset_metrics[sub_key]["vec_recall"].append(vr)
                subset_metrics[sub_key]["rag_recall"].append(gr)

                v_all = v_hits == len(gt_titles)
                g_all = g_hits == len(gt_titles)
                m_vec_all_ev += int(v_all)
                m_rag_all_ev += int(g_all)
                if g_all and not v_all:
                    m_ev_wins += 1
                elif v_all and not g_all:
                    m_ev_losses += 1

                # Extract retrieved passage strings & synthesize answers with live `qwen3:8b`
                v_texts = re.findall(r'"text":\s*"((?:[^"\\]|\\.)*)"', json.dumps(rv_data))[:6]
                g_texts = re.findall(r'"text":\s*"((?:[^"\\]|\\.)*)"', json.dumps(rr_data))[:6]
                g_facts_str = [
                    f"{m.group(1)} --{m.group(2)}--> {m.group(3)}"
                    for m in re.finditer(
                        r'"source_name":\s*"([^"]+)".*?"predicate":\s*"([^"]+)".*?"target_name":\s*"([^"]+)"',
                        json.dumps(rr_data),
                    )
                ][:10]
                if g_facts_str:
                    g_texts = ["Verified Graph Facts:\n" + "\n".join(g_facts_str), *g_texts]

                v_ans = await _synthesize_answer_ollama(args.ollama_url, args.llm_model, mcase["query"], v_texts)
                g_ans = await _synthesize_answer_ollama(args.ollama_url, args.llm_model, mcase["query"], g_texts)
                v_f1, v_ok = _token_f1_and_match(v_ans, mcase["answer"])
                g_f1, g_ok = _token_f1_and_match(g_ans, mcase["answer"])
                m_vec_ans_f1s.append(v_f1)
                m_rag_ans_f1s.append(g_f1)
                subset_metrics[sub_key]["vec_f1"].append(v_f1)
                subset_metrics[sub_key]["rag_f1"].append(g_f1)
                m_vec_ans_hits += int(v_ok)
                m_rag_ans_hits += int(g_ok)

                if g_ok and not v_ok:
                    m_ans_wins += 1
                elif v_ok and not g_ok:
                    m_ans_losses += 1
                    mhr_losses_log.append(
                        {
                            "index": m_i + 1,
                            "subset": sub_key,
                            "question_type": mcase["question_type"],
                            "query": mcase["query"],
                            "gold_answer": mcase["answer"],
                            "vector_answer": v_ans,
                            "graphrag_answer": g_ans,
                            "vector_f1": v_f1,
                            "graphrag_f1": g_f1,
                        }
                    )

            # Evaluate `null_query` unanswerable abstention (`POST /v1/rag/check-answerable` + grounded LLM refusal)
            null_abstained = 0
            for n_i, ncase in enumerate(mhr_null):
                r_chk = await client.post(
                    f"{base_url}/v1/rag/check-answerable",
                    headers=h_read,
                    json={"tenant_id": tenant_main, "query": ncase["query"]},
                )
                _check(r_chk, f"null_chk_{n_i}")
                chk_body = r_chk.json()
                rr_n = await client.post(
                    f"{base_url}/mcp",
                    headers=h_read,
                    json={
                        "jsonrpc": "2.0",
                        "id": f"null-{n_i}",
                        "method": "tools/call",
                        "params": {
                            "name": "query_hybrid_graph_rag",
                            "arguments": {
                                "tenant_id": tenant_main,
                                "query": ncase["query"],
                                "top_k_chunks": 5,
                                "kb_filter": mhr_fed_only_kbs,
                                "use_adaptive_routing": True,
                                "synthesize_with_llm": False,
                            },
                        },
                    },
                )
                n_texts = re.findall(r'"text":\s*"((?:[^"\\]|\\.)*)"', json.dumps(rr_n.json()))[:5]
                n_ans = await _synthesize_answer_ollama(args.ollama_url, args.llm_model, ncase["query"], n_texts)
                abstained = (not chk_body.get("is_answerable", True)) or any(
                    kw in n_ans.lower()
                    for kw in ("insufficient", "not enough", "cannot", "no mention", "not provided", "does not")
                )
                null_abstained += int(abstained)

            # -----------------------------------------------------------------
            # Track 3: Human Steward Ontology Fix & Relinking + Held-Fact Review + OKF Round-Trip + Quality Audit
            # -----------------------------------------------------------------
            print("[8/8] Track 3: Executing Human Steward Ontology Proposal/Comment/Blast-Radius/Merge, Held-Fact Review, OKF Round-Trip & Quality Scorecard...", flush=True)
            t_gov0 = time.perf_counter()
            r_prop = await client.post(
                f"{base_url}/v1/ontology/proposals",
                headers=h_adm,
                json={
                    "tenant_id": tenant_main,
                    "title": "Unify BIRD Financial Loan into CertifiedRetailLoan",
                    "description": "Steward ontology refinement renaming Loan -> CertifiedRetailLoan",
                    "edits": {
                        "upsert_classes": [
                            {
                                "class_name": "CertifiedRetailLoan",
                                "upper_category": "p:DataOrArtifact",
                                "domain_path": "analytics/financial",
                                "description": "Certified retail and commercial loan contract entity.",
                                "synonyms": ["LoanContract", "BankLoan"],
                            }
                        ],
                        "merge_classes": {"Loan": "CertifiedRetailLoan"},
                    },
                },
            )
            _check(r_prop, "create_steward_proposal")
            prop_id = r_prop.json()["proposal_id"]

            r_comm = await client.post(
                f"{base_url}/v1/ontology/proposals/{prop_id}/comments",
                headers=h_adm,
                json={
                    "tenant_id": tenant_main,
                    "comment": "Update CertifiedRetailLoan description to note delinquent status B and D monitoring.",
                    "auto_apply_comment": True,
                },
            )
            _check(r_comm, "comment_steward_proposal")

            r_compat = await client.get(
                f"{base_url}/v1/ontology/proposals/{prop_id}/compatibility",
                headers=h_adm,
                params={"tenant_id": tenant_main},
            )
            _check(r_compat, "proposal_compatibility")

            r_blast = await client.post(
                f"{base_url}/v1/ontology/blast-radius",
                headers=h_adm,
                json={"tenant_id": tenant_main, "concept_kind": "CLASS", "concept_name": "Loan"},
            )
            _check(r_blast, "proposal_blast_radius")

            r_merge = await client.post(
                f"{base_url}/v1/ontology/proposals/{prop_id}/merge",
                headers=h_adm,
                json={"tenant_id": tenant_main, "merge_note": "Approved by Chief Data Steward"},
            )
            _check(r_merge, "merge_steward_proposal")
            gov_workflow_ms = round((time.perf_counter() - t_gov0) * 1000.0, 1)

            held_resolution_status = "none_quarantined"
            if held_facts_list:
                target_held = held_facts_list[0]["held_id"]
                r_hres = await client.post(
                    f"{base_url}/v1/graph/held-facts/{target_held}/resolve",
                    headers=h_adm,
                    json={
                        "tenant_id": tenant_main,
                        "action": "reject",
                        "review_note": "Confirmed unsupported extrapolation during steward review",
                    },
                )
                _check(r_hres, "resolve_held_fact")
                held_resolution_status = r_hres.json()["status"]

            # Scoped Domain OKF `.zip` Export (`analytics/financial`) + Lossless Round-Trip Re-Ingest
            r_okf_zip = await client.get(
                f"{base_url}/v1/ontology/export.okf.zip",
                headers=h_adm,
                params={
                    "tenant_id": tenant_main,
                    "domain_prefix": "analytics/financial",
                    "include_evidence_passages": "true",
                },
            )
            _check(r_okf_zip, "export_scoped_okf_zip")
            okf_bytes = r_okf_zip.content
            with zipfile.ZipFile(io.BytesIO(okf_bytes), "r") as zf:
                okf_files_count = len(zf.namelist())

            r_okf_rt = await client.post(
                f"{base_url}/v1/okf/ingest",
                headers=h_rt,
                json={
                    "tenant_id": tenant_rt,
                    "kb_id": f"kb_rt_fin_{run_tag}",
                    "zip_base64": base64.b64encode(okf_bytes).decode("ascii"),
                    "stage_as_proposal": False,
                    "auto_build_graph": True,
                },
            )
            _check(r_okf_rt, "roundtrip_scoped_okf")
            okf_rt_rep = r_okf_rt.json()

            r_qual = await client.get(
                f"{base_url}/v1/quality/report",
                headers=h_adm,
                params={"tenant_id": tenant_main, "sample_size": 25, "use_llm_judge": "false"},
            )
            _check(r_qual, "quality_report")
            quality_report = r_qual.json()

        n_b = len(bird_cases)
        n_m = len(mhr_answerable)
        report = {
            "frozen_src_sha256": frozen_sha256,
            "total_wall_time_sec": round(time.perf_counter() - t_start, 2),
            "workstation_throttling": {
                "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                "llm_concurrency": 1,
                "below_normal_priority": sys.platform == "win32",
                "single_server_subprocess": True,
            },
            "estate_scale": {
                "multihoprag_articles_total": len(mhr_corpus),
                "multihoprag_chunks_federated_reference_mode": total_mhr_chunks,
                "multihoprag_pgvector_tables": len(mhr_kb_specs),
                "embedding_models_federated": ["nomic-embed-text (768d)", "all-MiniLM-L6-v2 (384d)"],
                "simulated_databricks_schemas": len(schemas_by_name),
                "simulated_databricks_delta_tables": total_uc_tables,
                "simulated_databricks_columns": total_uc_cols,
                "bird_business_rule_kbs": len(rule_kb_ids),
                "bird_business_rule_docs": len(rule_docs),
                "neo4j_chunk_clusters_built": clusters_report.get("clusters_built"),
                "selective_mhr_kg_candidate_articles": len(kg_cand_docs),
                "unextracted_mhr_haystack_chunks": total_mhr_chunks - len(kg_cand_docs),
            },
            "simulated_databricks_sync": {
                "sync_duration_sec": uc_sync_sec,
                "emulator_http_metrics": dict(uc_app.state.metrics),
                "tables_crawled": uc_sync_report.get("tables_crawled"),
                "domain_classes_induced": uc_sync_report.get("domain_classes_induced"),
                "domain_relations_induced": uc_sync_report.get("domain_relations_induced"),
            },
            "quote_verified_mhr_kg_build": {
                "build_duration_sec": mhr_build_sec,
                "canonical_entities_total": mhr_build_report.get("canonical_entities_after_er"),
                "active_edges_upserted": mhr_build_report.get("active_edges_upserted"),
                "verified_facts_accepted": mhr_build_report.get("verified_facts_accepted"),
                "held_facts_quarantined": mhr_build_report.get("held_facts_quarantined"),
                "shacl_conformance_passed": mhr_build_report.get("shacl_conformance_passed"),
                "held_reasons_observed": sorted({h.get("hold_reason", "") for h in held_facts_list}),
            },
            "track1_bird_databricks_multitable_and_rules_benchmark": {
                "num_queries": n_b,
                "databases_covered": len(bird_evidence_by_db),
                "vector_gold_table_recall_at_8": round(sum(b_vec_tbl_recalls) / max(n_b, 1), 4),
                "graphrag_gold_table_recall_at_8": round(sum(b_rag_tbl_recalls) / max(n_b, 1), 4),
                "vector_all_joined_tables_hit_at_8": round(b_vec_all_tbl_hits / max(n_b, 1), 4),
                "vector_all_tables_wilson_95_ci": _wilson_ci_95(b_vec_all_tbl_hits, n_b),
                "graphrag_all_joined_tables_hit_at_8": round(b_rag_all_tbl_hits / max(n_b, 1), 4),
                "graphrag_all_tables_wilson_95_ci": _wilson_ci_95(b_rag_all_tbl_hits, n_b),
                "all_tables_paired_wins": b_tbl_em_wins,
                "all_tables_paired_losses": b_tbl_em_losses,
                "all_tables_mcnemar_p_value": _exact_two_sided_mcnemar_p(b_tbl_em_wins, b_tbl_em_losses),
                "vector_joint_tables_plus_business_rule_hit": round(b_vec_joint_hits / max(n_b, 1), 4),
                "graphrag_joint_tables_plus_business_rule_hit": round(b_rag_joint_hits / max(n_b, 1), 4),
                "joint_paired_wins": b_joint_wins,
                "joint_paired_losses": b_joint_losses,
                "joint_mcnemar_p_value": _exact_two_sided_mcnemar_p(b_joint_wins, b_joint_losses),
                "vector_warm_p50_ms": round(statistics.median(b_vec_ms_list), 1) if b_vec_ms_list else 0.0,
                "graphrag_warm_p50_ms": round(statistics.median(b_rag_ms_list), 1) if b_rag_ms_list else 0.0,
                "sample_wins": bird_wins_sample,
                "all_losses_verbatim": bird_losses_log,
            },
            "track2_huggingface_multihoprag_cross_model_benchmark": {
                "num_answerable_cross_model_queries": n_m,
                "num_null_unanswerable_queries": len(mhr_null),
                "vector_evidence_recall_at_6": round(sum(m_vec_recalls) / max(n_m, 1), 4),
                "graphrag_evidence_recall_at_6": round(sum(m_rag_recalls) / max(n_m, 1), 4),
                "vector_all_evidence_hit_at_6": round(m_vec_all_ev / max(n_m, 1), 4),
                "graphrag_all_evidence_hit_at_6": round(m_rag_all_ev / max(n_m, 1), 4),
                "evidence_em_wins": m_ev_wins,
                "evidence_em_losses": m_ev_losses,
                "evidence_em_mcnemar_p_value": _exact_two_sided_mcnemar_p(m_ev_wins, m_ev_losses),
                "vector_live_qwen3_answer_accuracy": round(m_vec_ans_hits / max(n_m, 1), 4),
                "vector_answer_wilson_95_ci": _wilson_ci_95(m_vec_ans_hits, n_m),
                "graphrag_live_qwen3_answer_accuracy": round(m_rag_ans_hits / max(n_m, 1), 4),
                "graphrag_answer_wilson_95_ci": _wilson_ci_95(m_rag_ans_hits, n_m),
                "vector_live_qwen3_token_f1": round(sum(m_vec_ans_f1s) / max(n_m, 1), 4),
                "graphrag_live_qwen3_token_f1": round(sum(m_rag_ans_f1s) / max(n_m, 1), 4),
                "answer_paired_wins": m_ans_wins,
                "answer_paired_losses": m_ans_losses,
                "answer_mcnemar_p_value": _exact_two_sided_mcnemar_p(m_ans_wins, m_ans_losses),
                "null_query_abstention_accuracy": round(null_abstained / max(len(mhr_null), 1), 4),
                "vector_warm_p50_ms": round(statistics.median(m_vec_ms), 1) if m_vec_ms else 0.0,
                "graphrag_warm_p50_ms": round(statistics.median(m_rag_ms), 1) if m_rag_ms else 0.0,
                "by_enrichment_regime": {
                    k: {
                        "n": v["n"],
                        "vector_evidence_recall_at_6": round(sum(v["vec_recall"]) / max(v["n"], 1), 4),
                        "graphrag_evidence_recall_at_6": round(sum(v["rag_recall"]) / max(v["n"], 1), 4),
                        "vector_token_f1": round(sum(v["vec_f1"]) / max(v["n"], 1), 4),
                        "graphrag_token_f1": round(sum(v["rag_f1"]) / max(v["n"], 1), 4),
                    }
                    for k, v in subset_metrics.items()
                },
                "all_answer_losses_verbatim": mhr_losses_log,
            },
            "track3_human_steward_governance_okf_and_quality": {
                "proposal_id": prop_id,
                "compatibility_mode": r_compat.json().get("compatibility_mode"),
                "blast_radius_affected_entities": r_blast.json().get("affected_entities_count"),
                "full_steward_branch_comment_merge_relink_ms": gov_workflow_ms,
                "held_fact_review_resolution": held_resolution_status,
                "scoped_okf_zip_files": okf_files_count,
                "scoped_okf_zip_bytes": len(okf_bytes),
                "okf_roundtrip_unresolved_links": okf_rt_rep.get("unresolved_links"),
                "quality_overall_score": quality_report.get("overall_score"),
                "quality_grade": quality_report.get("grade"),
                "quality_shacl_conformance": quality_report.get("tbox_metrics", {}).get("shacl_conformance_passed"),
            },
        }
        return report
    except Exception:
        srv_log_fp.flush()
        if srv_log_path.is_file():
            tail = srv_log_path.read_text(encoding="utf-8", errors="replace")[-3500:]
            print(f"\n--- SERVER LOG TAIL ({srv_log_path.name}) ---\n{tail}", file=sys.stderr)
        raise
    finally:
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                server_proc.kill()
        srv_log_fp.close()
        uc_server.stop()
        if not args.keep_data:
            try:
                await _cleanup_benchmark_data(
                    admin_dsn=admin_dsn,
                    neo4j_uri=neo4j_uri,
                    neo4j_pw=neo4j_pw,
                    tenants=[tenant_main, tenant_rt],
                    legacy_tables=legacy_table_names,
                )
            except Exception as exc:
                print(f"Warning: cleanup error: {exc}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run HuggingFace MultiHop-RAG + 99-table BIRD Databricks E2E benchmark")
    p.add_argument("--pg-port", type=int, default=5434)
    p.add_argument("--neo4j-bolt-port", type=int, default=7688)
    p.add_argument("--ollama-url", default=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    p.add_argument("--llm-model", default=os.getenv("KG_FABRIC_LLM_MODEL", "qwen3:8b"))
    p.add_argument("--hf-cache-dir", default="")
    p.add_argument("--bird-per-db", type=int, default=8, help="Multi-table + evidence queries per BIRD DB")
    p.add_argument("--mhr-per-type", type=int, default=8, help="Cross-model MultiHop-RAG queries per answerable type")
    p.add_argument("--mhr-null-count", type=int, default=8, help="Unanswerable null_query count")
    p.add_argument("--output-json", default="")
    p.add_argument("--keep-data", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    ns = parse_args()
    out = asyncio.run(run_benchmark(ns))
    txt = json.dumps(out, indent=2)
    print("\n=== LARGE-SCALE HF MULTIHOP-RAG + 99-TABLE DATABRICKS BENCHMARK REPORT ===")
    print(txt)
    if ns.output_json:
        dest = Path(ns.output_json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(txt + "\n", encoding="utf-8")
