"""
100% Black-Box Standalone CLI + FastAPI REST (`/v1/...`) + MCP JSON-RPC (`POST /mcp`)
Multi-GB (>4.3 GB Indexed Postgres `pgvector`), 1,015,000+ Passage, 217-KB, 3-Embedding-Model
Federated Benchmark & Unmodified Public `HotpotQA` Multi-Hop Paired Evaluation.

Zero In-Process Service Calls:
  1. Provisions PostgreSQL schema, RLS policies, and `kg_app_user` (`NOSUPERUSER NOBYPASSRLS`)
     strictly via the CLI subprocess: `python -m enterprise_kg_fabric.cli migrate-db --app-role kg_app_user`.
  2. Launches `python -m enterprise_kg_fabric.cli serve` as an isolated OS subprocess configured
     SOLELY via environment variables (`PGVECTOR_DSN` as `kg_app_user`, `KG_FABRIC_AUTH_MODE=jwt`,
     `KG_FABRIC_EMBEDDING_PROVIDER=ollama`, `KG_FABRIC_EXTRA_EMBEDDING_MODELS=...`,
     `KG_FABRIC_LLM_PROVIDER=ollama`, `KG_FABRIC_EXISTING_KB_STORAGE=reference`).
  3. Drives EVERY ingestion, 208-table Reference-Mode sync (`1,010,000` pointer rows), streaming
     `:ChunkCluster` build (`1,015,000+` passages), live `qwen3:8b` Knowledge Graph extraction,
     SQLite warehouse connector crawl, OKF v0.2 `.zip` round-trip, ABAC/RLS isolation probe,
     KG Quality Audit, and `n = 60` (`30 bridge + 30 comparison`) unmodified `HotpotQA` paired
     multi-hop queries strictly over HTTP TCP sockets using signed HS256 Bearer JWTs across
     both REST (`/v1/...`) and MCP JSON-RPC (`POST /mcp` `tools/call`).
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import ctypes
from ctypes import wintypes
import hashlib
import hmac
import json
import math
import os
import random
import re
import secrets
import socket
import sqlite3
import statistics
import string
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from pathlib import Path
from typing import Any

import asyncpg
import httpx

try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]

PG_HOST_PORT_DB = (
    f"{os.getenv('PGHOST', '127.0.0.1')}:{os.getenv('PGPORT', '5434')}/"
    f"{os.getenv('PGDATABASE', 'enterprise_kg_fabric')}"
)
ADMIN_DSN = (
    f"postgresql://{os.getenv('KG_FABRIC_PG_USER', 'kg_admin')}:"
    f"{os.getenv('KG_FABRIC_PG_PASS', 'local_dev_only')}@{PG_HOST_PORT_DB}"
)
APP_ROLE = "kg_app_user"
APP_PASS = os.getenv("KG_FABRIC_APP_ROLE_PASSWORD") or f"rls_mgb_{secrets.token_hex(10)}"
APP_DSN = f"postgresql://{APP_ROLE}:{APP_PASS}@{PG_HOST_PORT_DB}"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("KG_FABRIC_NEO4J_PASS", "local_dev_only")

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_LLM = os.getenv("KG_FABRIC_LLM_MODEL", "qwen3:8b")
OLLAMA_EMB = os.getenv("KG_FABRIC_EMBEDDING_MODEL", "nomic-embed-text")
CANONICAL_DIM = 256
SHARED_TENANT_ID = "__shared__"

RUN_ID = uuid.uuid4().hex[:6]
T_MGB = f"t_mgb_{RUN_ID}"
T_PARTNER = f"t_mgb_partner_{RUN_ID}"
T_RT = f"t_mgb_rt_{RUN_ID}"
JWT_SECRET = f"mgb-enterprise-jwt-signing-secret-{secrets.token_hex(24)}"

HPQA_SUBDOMAINS: list[str] = [
    "knowledge/culture/film_tv",
    "knowledge/history/politics",
    "knowledge/science/technology",
    "knowledge/geography/regions",
    "knowledge/culture/music_arts",
    "knowledge/sports/venues_teams",
    "knowledge/history/biography",
    "knowledge/society/organizations",
    "knowledge/culture/literature",
    "knowledge/geography/landmarks",
    "knowledge/science/natural_world",
    "knowledge/society/media_events",
]

ARCHIVE_SUBDOMAINS: list[str] = [
    "web_archive/general/prose",
    "web_archive/science/reference",
    "web_archive/history/chronicles",
    "web_archive/geography/gazetteer",
    "web_archive/culture/entertainment",
    "web_archive/commerce/consumer",
    "web_archive/technology/computing",
    "web_archive/health/public_info",
    "web_archive/civic/administration",
    "web_archive/education/humanities",
]


# ---------------------------------------------------------------------------
# Pure Stdlib JWT Signer, Frozen Code Hash, Memory Probe & Statistics
# ---------------------------------------------------------------------------


def sign_hs256_jwt(claims: dict[str, Any], secret: str) -> str:
    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    hdr = _b64u(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    pay = _b64u(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    sig_in = f"{hdr}.{pay}".encode("ascii")
    sig = _b64u(hmac.new(secret.encode("utf-8"), sig_in, hashlib.sha256).digest())
    return f"{hdr}.{pay}.{sig}"


def compute_code_tree_sha256() -> str:
    h = hashlib.sha256()
    src_dir = ROOT / "src" / "enterprise_kg_fabric"
    for py_file in sorted(src_dir.rglob("*.py")):
        rel = py_file.relative_to(ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(py_file.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def get_process_memory_mb(pid: int | None = None) -> tuple[float, float]:
    """Returns `(current_rss_mb, peak_rss_mb)` for `pid` (or current process when None)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        if pid is None:
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            close_after = False
        else:
            # PROCESS_QUERY_LIMITED_INFORMATION (0x1000) | PROCESS_VM_READ (0x0010)
            handle = ctypes.windll.kernel32.OpenProcess(0x1010, False, int(pid))
            close_after = bool(handle)
        if not handle:
            return (0.0, 0.0)
        try:
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                cur_mb = round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
                peak_mb = round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
                return (cur_mb, peak_mb)
            return (0.0, 0.0)
        finally:
            if close_after:
                ctypes.windll.kernel32.CloseHandle(handle)
    else:
        if pid is not None:
            try:
                out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
                cur = round(int(out) / 1024.0, 2)
                return (cur, cur)
            except Exception:
                return (0.0, 0.0)
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
        mb = round(usage / divisor, 2)
        return (mb, mb)


def wilson_95_ci(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    phat = successes / total
    denom = 1.0 + (z * z) / total
    center = (phat + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar_p_value(b_wins: int, c_losses: int) -> float:
    n = b_wins + c_losses
    if n == 0:
        return 1.0
    k = min(b_wins, c_losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return round(min(1.0, 2.0 * tail), 6)


# ---------------------------------------------------------------------------
# Official Unmodified HotpotQA Reference Scorer (`hotpot_evaluate_v1.py`)
# ---------------------------------------------------------------------------


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def hotpot_f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    if not prediction or not prediction.strip():
        return (0.0, 0.0, 0.0)
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    if not normalized_prediction or not normalized_ground_truth:
        return (0.0, 0.0, 0.0)

    if (
        normalized_prediction in ["yes", "no", "noanswer"]
        and normalized_prediction != normalized_ground_truth
    ):
        return (0.0, 0.0, 0.0)
    if (
        normalized_ground_truth in ["yes", "no", "noanswer"]
        and normalized_prediction != normalized_ground_truth
    ):
        return (0.0, 0.0, 0.0)

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = collections.Counter(prediction_tokens) & collections.Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return (0.0, 0.0, 0.0)
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return (f1, precision, recall)


def hotpot_exact_match_score(prediction: str, ground_truth: str) -> float:
    if not prediction or not prediction.strip():
        return 0.0
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)
    if not norm_pred or not norm_gt:
        return 0.0
    return 1.0 if norm_pred == norm_gt else 0.0


# ---------------------------------------------------------------------------
# Unmodified HotpotQA Validation Split Downloader & External Fixture Builders
# ---------------------------------------------------------------------------


def fetch_hotpotqa_validation_rows(target_rows: int = 1550) -> list[dict[str, Any]]:
    cache_path = Path(tempfile.gettempdir()) / f"hotpotqa_distractor_val_{target_rows}.json"
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, list) and len(cached) >= target_rows:
                print(f"  [Cache] Loaded {len(cached)} unmodified HotpotQA validation rows from {cache_path.name}")
                return cached[:target_rows]
        except Exception:
            pass

    rows: list[dict[str, Any]] = []
    batch_len = 100
    with httpx.Client(timeout=45.0) as client:
        for offset in range(0, target_rows, batch_len):
            take = min(batch_len, target_rows - offset)
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=hotpotqa/hotpot_qa&config=distractor&split=validation"
                f"&offset={offset}&length={take}"
            )
            last_err: Exception | None = None
            for attempt in range(5):
                try:
                    resp = client.get(url)
                    if resp.status_code == 429:
                        time.sleep(2.5 * (attempt + 1))
                        continue
                    resp.raise_for_status()
                    payload = resp.json()
                    batch_rows = [item["row"] for item in payload.get("rows", [])]
                    if not batch_rows:
                        raise RuntimeError(f"Empty rows payload at offset={offset}")
                    rows.extend(batch_rows)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(1.5 * (attempt + 1))
            if last_err is not None:
                raise RuntimeError(f"Failed downloading HotpotQA at offset={offset}: {last_err}") from last_err
            if (offset // batch_len) % 5 == 4:
                print(f"    Downloaded {len(rows)}/{target_rows} HotpotQA validation rows...")

    try:
        cache_path.write_text(json.dumps(rows), encoding="utf-8")
    except Exception:
        pass
    return rows


def make_article_doc_id(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48] or "article"
    digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:10]
    return f"hpqa_{slug}_{digest}"


def build_sqlite_enterprise_warehouse(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE regions (
                region_id TEXT PRIMARY KEY,
                region_name TEXT NOT NULL,
                sovereignty_regime TEXT NOT NULL
            );
            CREATE TABLE legal_entities (
                entity_code TEXT PRIMARY KEY,
                legal_name TEXT NOT NULL,
                region_id TEXT NOT NULL REFERENCES regions(region_id),
                regulator TEXT NOT NULL
            );
            CREATE TABLE payment_corridors (
                corridor_id TEXT PRIMARY KEY,
                source_entity_code TEXT NOT NULL REFERENCES legal_entities(entity_code),
                settlement_rail TEXT NOT NULL,
                daily_limit_usd NUMERIC NOT NULL
            );
            CREATE TABLE merchant_accounts (
                merchant_id TEXT PRIMARY KEY,
                merchant_name TEXT NOT NULL,
                entity_code TEXT NOT NULL REFERENCES legal_entities(entity_code),
                risk_tier TEXT NOT NULL
            );
            CREATE TABLE settlement_batches (
                batch_id TEXT PRIMARY KEY,
                corridor_id TEXT NOT NULL REFERENCES payment_corridors(corridor_id),
                merchant_id TEXT NOT NULL REFERENCES merchant_accounts(merchant_id),
                settled_amount_usd NUMERIC NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE risk_exposures (
                exposure_id TEXT PRIMARY KEY,
                entity_code TEXT NOT NULL REFERENCES legal_entities(entity_code),
                corridor_id TEXT NOT NULL REFERENCES payment_corridors(corridor_id),
                basel_rwa_usd NUMERIC NOT NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def get_general_encyclopedic_seed_payload() -> dict[str, Any]:
    all_cls_names = [
        "Person",
        "Organization",
        "CreativeWork",
        "Location",
        "FacilityOrVenue",
        "EventOrAward",
        "RoleOrCategory",
    ]
    return {
        "classes": [
            {
                "class_name": "Person",
                "upper_category": "p:ActorOrOrg",
                "domain_path": "knowledge",
                "description": "Individual person such as a director, actor, author, politician, athlete, or scientist.",
                "synonyms": ["Individual", "Artist", "Figure"],
            },
            {
                "class_name": "Organization",
                "upper_category": "p:ActorOrOrg",
                "domain_path": "knowledge",
                "description": "Company, band, musical group, sports team, university, government agency, or institution.",
                "synonyms": ["Company", "Band", "SportsTeam", "Institution"],
            },
            {
                "class_name": "CreativeWork",
                "upper_category": "p:DataOrArtifact",
                "domain_path": "knowledge",
                "description": "Film, book, album, song, television series, magazine, publication, or artwork.",
                "synonyms": ["Film", "Movie", "Book", "Album", "Series", "Publication"],
            },
            {
                "class_name": "Location",
                "upper_category": "p:LocationOrRegion",
                "domain_path": "knowledge",
                "description": "Country, sovereign state, city, town, state, province, or geographic feature.",
                "synonyms": ["Country", "City", "Region", "Place"],
            },
            {
                "class_name": "FacilityOrVenue",
                "upper_category": "p:SystemOrAsset",
                "domain_path": "knowledge",
                "description": "Arena, stadium, building, airport, hotel, museum, theater, or physical structure.",
                "synonyms": ["Arena", "Stadium", "Building", "Venue"],
            },
            {
                "class_name": "EventOrAward",
                "upper_category": "p:ProcessOrEvent",
                "domain_path": "knowledge",
                "description": "Historical event, tournament, war, election, festival, or award.",
                "synonyms": ["Event", "Competition", "Award"],
            },
            {
                "class_name": "RoleOrCategory",
                "upper_category": "p:PolicyOrStandard",
                "domain_path": "knowledge",
                "description": "Public office, profession, nationality, genre, species, or quantitative attribute.",
                "synonyms": ["Office", "Position", "Genre", "Concept"],
            },
        ],
        "relations": [
            {
                "predicate": "CREATED_OR_DIRECTED",
                "domain_classes": ["Person", "Organization", "CreativeWork"],
                "range_classes": ["Person", "Organization", "CreativeWork"],
                "domain_path": "knowledge",
                "description": "Subject directed, wrote, composed, produced, founded, or authored the target (or inverse).",
                "synonyms": ["DIRECTED_BY", "WRITTEN_BY", "FOUNDED_BY", "AUTHORED"],
            },
            {
                "predicate": "PERFORMED_OR_FEATURED_IN",
                "domain_classes": ["Person", "Organization", "CreativeWork"],
                "range_classes": ["Person", "Organization", "CreativeWork", "RoleOrCategory"],
                "domain_path": "knowledge",
                "description": "Person or group portrayed a character, starred, or appeared in a work.",
                "synonyms": ["STARRED_IN", "PORTRAYED", "APPEARED_IN"],
            },
            {
                "predicate": "LOCATED_OR_BASED_IN",
                "domain_classes": all_cls_names,
                "range_classes": ["Location", "FacilityOrVenue"],
                "domain_path": "knowledge",
                "description": "Entity, venue, team, or event is located in, headquartered in, or played at a place or venue.",
                "synonyms": ["LOCATED_IN", "HEADQUARTERED_IN", "HOME_VENUE"],
            },
            {
                "predicate": "ORIGIN_OR_NATIONALITY",
                "domain_classes": ["Person", "Organization", "CreativeWork"],
                "range_classes": ["Location", "RoleOrCategory"],
                "domain_path": "knowledge",
                "description": "Country of citizenship, nationality, birthplace, or country of origin.",
                "synonyms": ["NATIONALITY", "BORN_IN", "FROM_COUNTRY"],
            },
            {
                "predicate": "HELD_ROLE_OR_OFFICE",
                "domain_classes": ["Person", "Organization"],
                "range_classes": ["RoleOrCategory", "Organization", "EventOrAward"],
                "domain_path": "knowledge",
                "description": "Official government position, title, occupation, or award held by a person or group.",
                "synonyms": ["HELD_POSITION", "SERVED_AS", "WON_AWARD"],
            },
            {
                "predicate": "MEMBER_OR_PART_OF",
                "domain_classes": all_cls_names,
                "range_classes": all_cls_names,
                "domain_path": "knowledge",
                "description": "Membership, subsidiary, series affiliation, or structural containment.",
                "synonyms": ["MEMBER_OF", "PART_OF", "AFFILIATED_WITH"],
            },
            {
                "predicate": "ASSOCIATED_WITH",
                "domain_classes": all_cls_names,
                "range_classes": all_cls_names,
                "domain_path": "knowledge",
                "description": "General factual relationship linking two entities mentioned together in evidence.",
                "synonyms": ["RELATED_TO", "CONNECTED_TO"],
            },
        ],
    }


# ---------------------------------------------------------------------------
# External Client Helpers: MCP JSON-RPC & Direct Ollama QA Evaluation Judge
# ---------------------------------------------------------------------------

_QA_ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "short_answer": {"type": "string"},
    },
    "required": ["reasoning", "short_answer"],
    "additionalProperties": False,
}

_QA_SYSTEM_PROMPT = (
    "You answer multi-hop factual questions strictly using the provided retrieved context. "
    "Return JSON with brief `reasoning` (1-2 sentences combining the facts) and `short_answer`. "
    "Rules for `short_answer`:\n"
    "1. For yes/no questions (e.g. 'Were X and Y...', 'Are both...', 'Did...'), output ONLY 'yes' or 'no'.\n"
    "2. For entity/fact/number/date questions, output ONLY the exact concise entity name, title, "
    "role, date, or number (no full sentence wrapper, no trailing period).\n"
    "3. If the context genuinely lacks the answer, output your best grounded entity span from the context."
)


async def mcp_call_tool(
    http: httpx.AsyncClient,
    bearer_jwt: str,
    tool_name: str,
    arguments: dict[str, Any],
    req_id: int = 1,
) -> dict[str, Any]:
    resp = await http.post(
        "/mcp",
        headers={
            "Authorization": f"Bearer {bearer_jwt}",
            "MCP-Protocol-Version": "2025-11-25",
        },
        json={
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        },
    )
    resp.raise_for_status()
    body = resp.json()
    if "error" in body:
        raise RuntimeError(f"MCP error calling {tool_name}: {body['error']}")
    res = body.get("result") or {}
    if res.get("isError"):
        raise RuntimeError(f"MCP tool error in {tool_name}: {res}")
    return dict(res.get("structuredContent") or {})


async def generate_qa_short_answer_ollama(
    ollama_http: httpx.AsyncClient,
    question: str,
    chunks: list[dict[str, Any]],
    graph_facts: list[dict[str, Any]] | None = None,
) -> str:
    if not chunks and not graph_facts:
        return ""
    ctx_lines: list[str] = []
    if graph_facts:
        ctx_lines.append("Structured Knowledge Graph Facts:")
        for gf in graph_facts[:10]:
            ctx_lines.append(
                f"- {gf.get('source_name')} ({gf.get('source_class')}) "
                f"--[{gf.get('predicate')}]--> {gf.get('target_name')} ({gf.get('target_class')})"
            )
        ctx_lines.append("")
    ctx_lines.append("Retrieved Evidence Passages:")
    for idx, chk in enumerate(chunks[:5], start=1):
        txt = re.sub(r"\s+", " ", str(chk.get("text", ""))).strip()[:1100]
        ctx_lines.append(f"[Passage {idx} | KB={chk.get('kb_id')}]: {txt}")

    user_prompt = (
        "\n".join(ctx_lines)
        + f"\n\nQuestion: {question}\n"
        + "Respond with JSON containing `reasoning` and the concise `short_answer`."
    )
    resp = await ollama_http.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": OLLAMA_LLM,
            "stream": False,
            "think": False,
            "format": _QA_ANSWER_SCHEMA,
            "options": {"temperature": 0.0, "num_predict": 220, "repeat_penalty": 1.05},
            "messages": [
                {"role": "system", "content": _QA_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
    )
    resp.raise_for_status()
    raw = str((resp.json().get("message") or {}).get("content") or "").strip()
    if not raw:
        return ""
    try:
        parsed = json.loads(raw)
        return str(parsed.get("short_answer", "")).strip()
    except Exception:
        return raw[:120]


# ---------------------------------------------------------------------------
# Main Pure Black-Box CLI + REST + MCP Multi-GB Benchmark
# ---------------------------------------------------------------------------


async def run_benchmark(
    n_bridge: int = 30,
    n_comparison: int = 30,
    target_hotpot_rows: int = 1550,
    output_json: str = "",
) -> dict[str, Any]:
    t_bench_start = time.perf_counter()
    code_sha256 = compute_code_tree_sha256()
    api_port = find_free_port()
    base_url = f"http://127.0.0.1:{api_port}"

    print("=" * 94)
    print("BLACK-BOX CLI + REST API + MCP MULTI-GB (1.015M+ PASSAGE / 217-KB / 3-MODEL) HOTPOTQA BENCHMARK")
    print(f"  Frozen src/ SHA-256 : {code_sha256}")
    print(f"  Server Endpoint     : {base_url} (`kg-fabric serve` subprocess, JWT Auth, `{APP_ROLE}` RLS)")
    print(f"  Run ID / Tenants    : {RUN_ID} | {T_MGB} | {T_PARTNER} | {SHARED_TENANT_ID}")
    print(f"  Evaluation Split    : Unmodified HotpotQA validation ({n_bridge} bridge + {n_comparison} comparison)")
    print("=" * 94)

    # Verify Ollama models upfront (fail loud)
    with httpx.Client(timeout=15.0) as client:
        tags_resp = client.get(f"{OLLAMA_URL}/api/tags")
        tags_resp.raise_for_status()
        installed_models = [m.get("name", "") for m in tags_resp.json().get("models", [])]
    if not any(OLLAMA_LLM in m for m in installed_models):
        raise RuntimeError(f"Required Ollama LLM '{OLLAMA_LLM}' not installed: {installed_models}")
    if not any(OLLAMA_EMB in m for m in installed_models):
        raise RuntimeError(f"Required Ollama embedder '{OLLAMA_EMB}' not installed: {installed_models}")

    # Phase 1: Test `kg-fabric version` & `kg-fabric migrate-db --app-role kg_app_user` via real CLI subprocess!
    py_env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1"}
    ver_out = subprocess.check_output(
        [sys.executable, "-m", "enterprise_kg_fabric.cli", "version"],
        env=py_env,
        text=True,
    ).strip()
    mig_env = {
        **py_env,
        "PGVECTOR_DSN": ADMIN_DSN,
        "KG_FABRIC_APP_ROLE_PASSWORD": APP_PASS,
    }
    mig_out = subprocess.check_output(
        [sys.executable, "-m", "enterprise_kg_fabric.cli", "migrate-db", "--app-role", APP_ROLE],
        env=mig_env,
        text=True,
    ).strip()
    print(f"[Phase 1a] CLI `kg-fabric version` -> {ver_out}")
    print(f"[Phase 1b] CLI `kg-fabric migrate-db` -> {mig_out}")

    # Load external data-owner SentenceTransformers ONLY to populate the 8 external legacy 384-d pgvector tables
    # (simulating pre-existing department vector databases; `kg-fabric serve` loads its own encoders in its own OS process!)
    from sentence_transformers import SentenceTransformer  # type: ignore

    ext_minilm = SentenceTransformer("all-MiniLM-L6-v2")
    ext_bge = SentenceTransformer("BAAI/bge-small-en-v1.5")

    admin_conn = await asyncpg.connect(ADMIN_DSN)
    created_hpqa_tables: list[str] = []
    shared_kb_ids_created: list[str] = []
    server_proc: subprocess.Popen[str] | None = None
    server_log_file = tempfile.NamedTemporaryFile(
        mode="w+", prefix=f"kg_fabric_serve_{RUN_ID}_", suffix=".log", delete=False, encoding="utf-8"
    )
    sqlite_tmpdir = tempfile.TemporaryDirectory()

    try:
        msm_table_rows = await admin_conn.fetch(
            """
            SELECT tablename
            FROM pg_tables
            WHERE schemaname = 'public' AND tablename LIKE 'legacy_msm_%'
            ORDER BY tablename ASC
            """
        )
        msm_tables = [str(r["tablename"]) for r in msm_table_rows]
        if len(msm_tables) < 200:
            raise RuntimeError(f"Expected >=200 `legacy_msm_*` tables, found {len(msm_tables)}")

        # Verify `kg_app_user` created by CLI `kg-fabric migrate-db` is NOSUPERUSER + NOBYPASSRLS
        app_check_conn = await asyncpg.connect(APP_DSN)
        try:
            role_row = await app_check_conn.fetchrow(
                "SELECT rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user"
            )
            assert role_row is not None
            assert role_row["rolsuper"] is False, "kg_app_user must NOT be superuser!"
            assert role_row["rolbypassrls"] is False, "kg_app_user must enforce NOBYPASSRLS!"
        finally:
            await app_check_conn.close()

        # Phase 2: Download unmodified HotpotQA validation split & stratify first 30 bridge + 30 comparison
        t_dl = time.perf_counter()
        raw_hpqa_rows = fetch_hotpotqa_validation_rows(target_rows=target_hotpot_rows)
        eval_bridge: list[dict[str, Any]] = []
        eval_comparison: list[dict[str, Any]] = []
        for row in raw_hpqa_rows:
            q_type = str(row.get("type", "")).strip().lower()
            if q_type == "bridge" and len(eval_bridge) < n_bridge:
                eval_bridge.append(row)
            elif q_type == "comparison" and len(eval_comparison) < n_comparison:
                eval_comparison.append(row)
            if len(eval_bridge) >= n_bridge and len(eval_comparison) >= n_comparison:
                break
        if len(eval_bridge) < n_bridge or len(eval_comparison) < n_comparison:
            raise RuntimeError("Insufficient stratified HotpotQA items")
        eval_questions = eval_bridge + eval_comparison

        eval_articles_by_title: dict[str, str] = {}
        gold_titles_union: set[str] = set()
        for q_row in eval_questions:
            sup_titles = set(q_row["supporting_facts"]["title"])
            gold_titles_union.update(sup_titles)
            for title, sents in zip(q_row["context"]["title"], q_row["context"]["sentences"]):
                t_clean = str(title).strip()
                para = " ".join(str(s).strip() for s in sents if str(s).strip())
                if t_clean and para:
                    if t_clean not in eval_articles_by_title or len(para) > len(eval_articles_by_title[t_clean]):
                        eval_articles_by_title[t_clean] = para

        haystack_articles_by_title: dict[str, str] = {}
        for row in raw_hpqa_rows:
            for title, sents in zip(row["context"]["title"], row["context"]["sentences"]):
                t_clean = str(title).strip()
                if not t_clean or t_clean in eval_articles_by_title or t_clean in haystack_articles_by_title:
                    continue
                para = " ".join(str(s).strip() for s in sents if str(s).strip())
                if para:
                    haystack_articles_by_title[t_clean] = para

        doc_id_to_title: dict[str, str] = {}
        title_to_doc_id: dict[str, str] = {}
        title_to_bucket: dict[str, int] = {}
        for title in list(eval_articles_by_title.keys()) + list(haystack_articles_by_title.keys()):
            did = make_article_doc_id(title)
            doc_id_to_title[did] = title
            title_to_doc_id[title] = did
            title_to_bucket[title] = zlib.crc32(title.encode("utf-8")) % 12

        eval_titles_shuffled = list(eval_articles_by_title.keys())
        random.Random(42).shuffle(eval_titles_shuffled)
        print(
            f"[Phase 2] Prepared {len(eval_questions)} HotpotQA questions ({len(eval_articles_by_title)} shuffled "
            f"candidate articles: {len(gold_titles_union)} gold + {len(eval_articles_by_title) - len(gold_titles_union)} "
            f"hard distractors) + {len(haystack_articles_by_title)} background Wikipedia articles ({time.perf_counter() - t_dl:.2f}s)"
        )

        # Create the 8 external physical 384-d legacy pgvector tables (Buckets 4..7 MiniLM, 8..11 BGE)
        t_phys = time.perf_counter()
        hpqa_table_by_bucket: dict[int, str] = {}
        for b_idx in range(4, 12):
            m_tag = "minilm" if b_idx < 8 else "bge"
            tbl = f"legacy_hpqa_{m_tag}_{b_idx:02d}_{RUN_ID}"
            hpqa_table_by_bucket[b_idx] = tbl
            created_hpqa_tables.append(tbl)
            await admin_conn.execute(
                f"""
                CREATE TABLE public."{tbl}" (
                    id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    body TEXT NOT NULL,
                    emb vector(384) NOT NULL,
                    meta JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                GRANT SELECT ON TABLE public."{tbl}" TO "{APP_ROLE}";
                """
            )

        async def _populate_external_hpqa_tables(
            titles_list: list[str],
            ts_iso: str,
            minilm_model: Any,
            bge_model: Any,
        ) -> int:
            inserted = 0
            for b_idx in range(4, 12):
                b_titles = [t for t in titles_list if title_to_bucket[t] == b_idx]
                if not b_titles:
                    continue
                st_model = minilm_model if b_idx < 8 else bge_model
                texts = [
                    f"{t}: {eval_articles_by_title.get(t) or haystack_articles_by_title[t]}"
                    for t in b_titles
                ]
                vecs = st_model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
                rows_to_insert = []
                for t, body_txt, vec in zip(b_titles, texts, vecs.tolist()):
                    did = title_to_doc_id[t]
                    vec_lit = "[" + ",".join(f"{v:.6f}" for v in vec) + "]"
                    meta_lit = json.dumps({"title": t, "acl_groups": ["public"]})
                    rows_to_insert.append((f"{did}_c0", did, body_txt, vec_lit, meta_lit, ts_iso))
                tbl = hpqa_table_by_bucket[b_idx]
                await admin_conn.executemany(
                    f"""
                    INSERT INTO public."{tbl}" (id, doc_id, body, emb, meta, updated_at)
                    VALUES ($1, $2, $3, $4::vector, $5::jsonb, $6::text::timestamptz)
                    ON CONFLICT (id) DO NOTHING
                    """,
                    rows_to_insert,
                )
                inserted += len(rows_to_insert)
            return inserted

        eval_phys_cnt = await _populate_external_hpqa_tables(
            eval_titles_shuffled, "2026-01-10T00:00:00+00:00", ext_minilm, ext_bge
        )
        # Release external fixture encoders before starting the server subprocess to save host RAM
        del ext_minilm
        del ext_bge
        print(
            f"[Phase 2b] Populated {eval_phys_cnt} shuffled candidate rows into 8 external 384-d pgvector tables "
            f"in {time.perf_counter() - t_phys:.2f}s"
        )

        # Phase 3: Launch standalone `kg-fabric serve` OS subprocess configured 100% via env vars!
        serve_env = {
            **py_env,
            "PGVECTOR_DSN": APP_DSN,
            "KG_FABRIC_AUTO_INIT_SCHEMA": "false",
            "NEO4J_URI": NEO4J_URI,
            "NEO4J_USER": NEO4J_USER,
            "KG_FABRIC_NEO4J_PASS": NEO4J_PASS,
            "KG_FABRIC_AUTH_MODE": "jwt",
            "KG_FABRIC_JWT_SECRET": JWT_SECRET,
            "KG_FABRIC_RATE_LIMIT_RPM": "0",
            "KG_FABRIC_CANONICAL_DIM": str(CANONICAL_DIM),
            "KG_FABRIC_EMBEDDING_PROVIDER": "ollama",
            "KG_FABRIC_EMBEDDING_MODEL": OLLAMA_EMB,
            "OLLAMA_BASE_URL": OLLAMA_URL,
            "KG_FABRIC_EXTRA_EMBEDDING_MODELS": (
                "all-MiniLM-L6-v2=sentence_transformers:all-MiniLM-L6-v2:384,"
                "bge-small-en-v1.5=sentence_transformers:BAAI/bge-small-en-v1.5:384"
            ),
            "KG_FABRIC_USE_LIVE_LLM": "true",
            "KG_FABRIC_LLM_PROVIDER": "ollama",
            "KG_FABRIC_LLM_MODEL": OLLAMA_LLM,
            "KG_FABRIC_LLM_CONCURRENCY": "4",
            "KG_FABRIC_ALLOWED_LEGACY_TABLES": f"public.legacy_msm_*,public.legacy_hpqa_*_{RUN_ID}",
            "KG_FABRIC_EXISTING_KB_STORAGE": "reference",
            "KG_FABRIC_FANOUT_MAX_KBS": "16",
            "KG_FABRIC_FANOUT_CONCURRENCY": "8",
            "KG_FABRIC_DOMAIN_PACK": "unified",
            "KG_FABRIC_MIN_KB_SUPPORT": "1",
            "KG_FABRIC_MIN_CHUNK_SUPPORT": "1",
        }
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
            ],
            env=serve_env,
            stdout=server_log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )

        # Mint signed HS256 Bearer JWTs for 5 distinct enterprise personas
        exp_ts = int(time.time()) + 14400
        jwt_platform_admin = sign_hs256_jwt(
            {
                "sub": "platform-superadmin",
                "tenant_id": "*",
                "roles": ["admin", "writer", "reader"],
                "is_admin": True,
                "acl_groups": ["public", "clinical", "treasury", "secops"],
                "exp": exp_ts,
            },
            JWT_SECRET,
        )
        jwt_tenant_admin = sign_hs256_jwt(
            {
                "sub": "mgb-tenant-admin",
                "tenant_id": T_MGB,
                "roles": ["admin", "writer", "reader"],
                "acl_groups": ["public", "clinical", "treasury", "secops"],
                "exp": exp_ts,
            },
            JWT_SECRET,
        )
        jwt_public_reader = sign_hs256_jwt(
            {
                "sub": "mgb-public-reader",
                "tenant_id": T_MGB,
                "roles": ["reader"],
                "acl_groups": ["public"],
                "exp": exp_ts,
            },
            JWT_SECRET,
        )
        jwt_partner_reader = sign_hs256_jwt(
            {
                "sub": "partner-reader",
                "tenant_id": T_PARTNER,
                "roles": ["reader"],
                "acl_groups": ["public"],
                "exp": exp_ts,
            },
            JWT_SECRET,
        )
        jwt_rt_admin = sign_hs256_jwt(
            {
                "sub": "roundtrip-admin",
                "tenant_id": T_RT,
                "roles": ["admin", "writer", "reader"],
                "acl_groups": ["public"],
                "exp": exp_ts,
            },
            JWT_SECRET,
        )

        async with (
            httpx.AsyncClient(base_url=base_url, timeout=1800.0) as api_http,
            httpx.AsyncClient(timeout=180.0) as ollama_http,
        ):
            # Poll `/health` until the standalone `kg-fabric serve` subprocess is ready
            health_payload: dict[str, Any] = {}
            for _ in range(90):
                if server_proc.poll() is not None:
                    server_log_file.flush()
                    log_txt = Path(server_log_file.name).read_text(encoding="utf-8", errors="replace")
                    raise RuntimeError(f"`kg-fabric serve` exited early ({server_proc.returncode}):\n{log_txt}")
                try:
                    h_res = await api_http.get("/health")
                    if h_res.status_code == 200:
                        health_payload = h_res.json()
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.5)
            if not health_payload:
                raise RuntimeError("Timed out waiting for `kg-fabric serve` /health")

            # Verify unauthenticated requests are rejected with 401 & MCP JSON-RPC handshake succeeds
            unauth_res = await api_http.get("/v1/kbs", params={"tenant_id": T_MGB})
            assert unauth_res.status_code == 401, f"Expected 401 without JWT, got {unauth_res.status_code}"

            # Tenant-bound admin must NOT be allowed to register physical legacy tables (403 platform_admin check!)
            non_plat_res = await api_http.post(
                "/v1/kbs/register",
                headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                json={
                    "kb_id": f"kb_forbidden_{RUN_ID}",
                    "tenant_id": T_MGB,
                    "domain_tag": "test",
                    "source_type": "EXISTING_PGVECTOR_KB",
                    "schema_name": "public",
                    "table_name": msm_tables[0],
                    "embedding_dim": 384,
                    "embedding_model_id": "all-MiniLM-L6-v2",
                },
            )
            assert non_plat_res.status_code == 403, (
                f"Expected 403 when tenant-bound admin registers physical legacy table, got {non_plat_res.status_code}"
            )

            mcp_init_res = await api_http.post(
                "/mcp",
                headers={"Authorization": f"Bearer {jwt_public_reader}", "MCP-Protocol-Version": "2025-11-25"},
                json={"jsonrpc": "2.0", "id": 100, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
            )
            mcp_init_res.raise_for_status()
            mcp_tools_res = await api_http.post(
                "/mcp",
                headers={"Authorization": f"Bearer {jwt_public_reader}", "MCP-Protocol-Version": "2025-11-25"},
                json={"jsonrpc": "2.0", "id": 101, "method": "tools/list", "params": {}},
            )
            mcp_tools_res.raise_for_status()
            mcp_tools_count = len(mcp_tools_res.json()["result"]["tools"])
            print(
                f"[Phase 3] `kg-fabric serve` PID={server_proc.pid} healthy on {base_url} "
                f"(auth_mode={health_payload.get('auth_mode')}, mcp_tools={mcp_tools_count}, 401/403 guards verified)"
            )

            # Phase 4: Ontology Seed (`POST /v1/ontology/seed`), 4 OKF Bundles (`POST /mcp` `ingest_okf_bundle`),
            # and Physical 6-Table SQLite Warehouse (`POST /v1/catalog/connectors` + `/sync`)
            t_ent = time.perf_counter()
            seed_body = {"tenant_id": T_MGB, "reason": "Encyclopedic multi-hop seed", **get_general_encyclopedic_seed_payload()}
            seed_res = await api_http.post(
                "/v1/ontology/seed",
                headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                json=seed_body,
            )
            seed_res.raise_for_status()

            okf_fin = await mcp_call_tool(
                api_http,
                jwt_tenant_admin,
                "ingest_okf_bundle",
                {
                    "tenant_id": T_MGB,
                    "kb_id": f"kb_okf_finance_{RUN_ID}",
                    "domain_path": "finance",
                    "builtin_bundle": "enterprise_finance",
                    "stage_as_proposal": False,
                },
            )
            okf_risk = await mcp_call_tool(
                api_http,
                jwt_tenant_admin,
                "ingest_okf_bundle",
                {
                    "tenant_id": T_MGB,
                    "kb_id": f"kb_okf_risk_{RUN_ID}",
                    "domain_path": "finance/risk/basel",
                    "builtin_bundle": "financial_risk",
                    "default_acl_groups": ["treasury"],
                    "stage_as_proposal": False,
                },
            )
            okf_clin = await mcp_call_tool(
                api_http,
                jwt_tenant_admin,
                "ingest_okf_bundle",
                {
                    "tenant_id": T_MGB,
                    "kb_id": f"kb_okf_clinical_{RUN_ID}",
                    "domain_path": "healthcare/clinical",
                    "builtin_bundle": "healthcare_clinical",
                    "default_acl_groups": ["clinical"],
                    "stage_as_proposal": False,
                },
            )
            shared_okf_kb = f"kb_shared_sre_{RUN_ID}"
            shared_kb_ids_created.append(shared_okf_kb)
            await mcp_call_tool(
                api_http,
                jwt_platform_admin,
                "ingest_okf_bundle",
                {
                    "tenant_id": SHARED_TENANT_ID,
                    "kb_id": shared_okf_kb,
                    "domain_path": "sre/payments",
                    "shared_across_tenants": True,
                    "builtin_bundle": "payments_sre",
                    "stage_as_proposal": False,
                },
            )

            sqlite_file = Path(sqlite_tmpdir.name) / "enterprise_settlement.sqlite"
            build_sqlite_enterprise_warehouse(sqlite_file)
            conn_id = f"conn_sqlite_{RUN_ID}"
            reg_conn_res = await api_http.post(
                "/v1/catalog/connectors",
                headers={"Authorization": f"Bearer {jwt_platform_admin}"},
                json={
                    "tenant_id": T_MGB,
                    "connector_id": conn_id,
                    "kb_id": f"kb_wh_sqlite_{RUN_ID}",
                    "platform": "sqlite",
                    "sqlite_path": str(sqlite_file),
                    "induce_domain_ontology": True,
                    "default_acl_groups": ["public"],
                },
            )
            reg_conn_res.raise_for_status()
            sync_conn_res = await api_http.post(
                f"/v1/catalog/connectors/{conn_id}/sync",
                params={"tenant_id": T_MGB, "auto_build_graph": "true"},
                headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
            )
            sync_conn_res.raise_for_status()
            wh_sync_data = sync_conn_res.json()
            print(
                f"[Phase 4] REST+MCP seeded ontology, ingested 4 OKF bundles "
                f"({okf_fin['entities_staged'] + okf_risk['entities_staged'] + okf_clin['entities_staged']}+ concepts), "
                f"and crawled {wh_sync_data['tables_crawled']}-table SQLite warehouse in {time.perf_counter() - t_ent:.2f}s"
            )

            # Phase 5: Register 12 Multi-Model HotpotQA KBs via MCP `register_vector_kbs`, ingest Managed
            # `nomic-embed-text` candidate articles via REST `POST /v1/documents/ingest`, and run live `qwen3:8b`
            # KG extraction over ALL ~585 candidate articles via MCP `build_or_update_knowledge_graph`!
            legacy_col_map_dict = {
                "id_column": "id",
                "doc_id_column": "doc_id",
                "text_column": "body",
                "embedding_column": "emb",
                "metadata_column": "meta",
                "updated_at_column": "updated_at",
            }
            hpqa_kb_ids: list[str] = []
            hpqa_legacy_kb_ids: list[str] = []
            hpqa_reg_payloads: list[dict[str, Any]] = []
            for b_idx in range(12):
                kb_id = f"kb_hpqa_{b_idx:02d}_{RUN_ID}"
                hpqa_kb_ids.append(kb_id)
                dom_path = HPQA_SUBDOMAINS[b_idx]
                if b_idx < 4:
                    hpqa_reg_payloads.append(
                        {
                            "kb_id": kb_id,
                            "tenant_id": T_MGB,
                            "domain_tag": dom_path,
                            "source_type": "MANAGED_RAW_DOC_KB",
                            "table_name": f"pgvec_raw_{kb_id}",
                            "embedding_dim": 768,
                            "embedding_model_id": "nomic-embed-text",
                        }
                    )
                else:
                    hpqa_legacy_kb_ids.append(kb_id)
                    m_id = "all-MiniLM-L6-v2" if b_idx < 8 else "bge-small-en-v1.5"
                    hpqa_reg_payloads.append(
                        {
                            "kb_id": kb_id,
                            "tenant_id": T_MGB,
                            "domain_tag": dom_path,
                            "source_type": "EXISTING_PGVECTOR_KB",
                            "schema_name": "public",
                            "table_name": hpqa_table_by_bucket[b_idx],
                            "embedding_dim": 384,
                            "embedding_model_id": m_id,
                            "column_mapping": legacy_col_map_dict,
                        }
                    )
            await mcp_call_tool(
                api_http,
                jwt_platform_admin,
                "register_vector_kbs",
                {"registrations": hpqa_reg_payloads, "sync_legacy": True},
            )

            managed_eval_docs = [
                {
                    "doc_id": title_to_doc_id[t],
                    "kb_id": hpqa_kb_ids[title_to_bucket[t]],
                    "tenant_id": T_MGB,
                    "domain_tag": HPQA_SUBDOMAINS[title_to_bucket[t]],
                    "title": t,
                    "acl_groups": ["public"],
                    "content": f"{t}: {eval_articles_by_title[t]}",
                }
                for t in eval_titles_shuffled
                if title_to_bucket[t] < 4
            ]
            ing_eval_res = await api_http.post(
                "/v1/documents/ingest",
                headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                json={"documents": managed_eval_docs, "native_kb_dim": 768},
            )
            ing_eval_res.raise_for_status()

            t_kg_build = time.perf_counter()
            print(
                f"[Phase 5] Running live `{OLLAMA_LLM}` KG extraction via MCP `build_or_update_knowledge_graph` "
                f"across all {len(eval_articles_by_title)} shuffled candidate articles (12 multi-model KBs in 6 batches)..."
            )
            total_delta_extracted = 0
            total_cross_kb_merges = 0
            last_kg_rep: dict[str, Any] = {}
            for b_start in range(0, 12, 2):
                batch_kbs = hpqa_kb_ids[b_start : b_start + 2]
                t_b0 = time.perf_counter()
                kg_rep = await mcp_call_tool(
                    api_http,
                    jwt_tenant_admin,
                    "build_or_update_knowledge_graph",
                    {
                        "tenant_id": T_MGB,
                        "incremental": True,
                        "validate_shacl": True,
                        "allow_dynamic_emergent": True,
                        "kb_ids": batch_kbs,
                    },
                    req_id=200 + b_start,
                )
                total_delta_extracted += int(kg_rep.get("delta_chunks_extracted", 0))
                total_cross_kb_merges += int(kg_rep.get("cross_kb_entity_merges", 0))
                last_kg_rep = kg_rep
                print(
                    f"    MCP KG batch {b_start + 2:02d}/12 ({batch_kbs[0]}, {batch_kbs[1]}): "
                    f"+{kg_rep['delta_chunks_extracted']} chunks -> "
                    f"{kg_rep['canonical_entities_after_er']} entities / {kg_rep['active_edges_upserted']} edges "
                    f"({time.perf_counter() - t_b0:.1f}s)"
                )
            # Refresh Leiden community summaries once across the assembled multi-KB graph via REST
            comm_res = await api_http.post(
                "/v1/graph/communities/refresh",
                headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                json={"tenant_id": T_MGB},
            )
            comm_res.raise_for_status()
            kg_extract_sec = round(time.perf_counter() - t_kg_build, 2)
            print(
                f"[Phase 5] Live `{OLLAMA_LLM}` KG build complete in {kg_extract_sec:.2f}s "
                f"(extracted={total_delta_extracted}, entities={last_kg_rep.get('canonical_entities_after_er')}, "
                f"edges={last_kg_rep.get('active_edges_upserted')}, shacl={last_kg_rep.get('shacl_conforms')})"
            )

            # Phase 6: Expand to Full 1,015,000+ Passage (>4.3 GB) Haystack via REST & MCP!
            t_haystack = time.perf_counter()
            haystack_titles = list(haystack_articles_by_title.keys())

            # 6a. Ingest ~4,800 Managed `nomic-embed-text` Wikipedia haystack articles via REST `/v1/documents/ingest`
            t_nomic_hay = time.perf_counter()
            managed_hay_docs = [
                {
                    "doc_id": title_to_doc_id[t],
                    "kb_id": hpqa_kb_ids[title_to_bucket[t]],
                    "tenant_id": T_MGB,
                    "domain_tag": HPQA_SUBDOMAINS[title_to_bucket[t]],
                    "title": t,
                    "acl_groups": ["public"],
                    "content": f"{t}: {haystack_articles_by_title[t]}",
                }
                for t in haystack_titles
                if title_to_bucket[t] < 4
            ]
            managed_hay_chunks = 0
            for start in range(0, len(managed_hay_docs), 500):
                b_docs = managed_hay_docs[start : start + 500]
                r_ing = await api_http.post(
                    "/v1/documents/ingest",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={"documents": b_docs, "native_kb_dim": 768},
                )
                r_ing.raise_for_status()
                managed_hay_chunks += int(r_ing.json()["chunks_created"])
            nomic_hay_sec = round(time.perf_counter() - t_nomic_hay, 2)
            print(
                f"[Phase 6a] REST `/v1/documents/ingest` embedded {managed_hay_chunks} `nomic-embed-text` "
                f"Wikipedia chunks in {nomic_hay_sec:.2f}s ({managed_hay_chunks / max(nomic_hay_sec, 0.1):.1f} chunks/s)"
            )

            # 6b. Populate remaining ~9,600 external 384-d MiniLM/BGE Wikipedia rows + HNSW indexes + REST `/v1/kbs/sync-legacy`
            t_cdc = time.perf_counter()
            ext_minilm_2 = SentenceTransformer("all-MiniLM-L6-v2")
            ext_bge_2 = SentenceTransformer("BAAI/bge-small-en-v1.5")
            phys_hay_cnt = await _populate_external_hpqa_tables(
                haystack_titles, "2026-06-15T00:00:00+00:00", ext_minilm_2, ext_bge_2
            )
            del ext_minilm_2, ext_bge_2
            for tbl in created_hpqa_tables:
                await admin_conn.execute(
                    f'CREATE INDEX IF NOT EXISTS "idx_{tbl}_hnsw" ON public."{tbl}" USING hnsw (emb vector_cosine_ops);'
                )
            sync_leg_res = await api_http.post(
                "/v1/kbs/sync-legacy",
                headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                json={"tenant_id": T_MGB, "kb_ids": hpqa_legacy_kb_ids},
            )
            sync_leg_res.raise_for_status()
            cdc_synced_cnt = int(sync_leg_res.json()["chunks_synced"])
            print(
                f"[Phase 6b] Built 8 HNSW indexes on {phys_hay_cnt} new 384-d rows & REST `/v1/kbs/sync-legacy` "
                f"CDC-synced {cdc_synced_cnt} delta pointers in {time.perf_counter() - t_cdc:.2f}s"
            )

            # 6c. Register & Reference-Sync all 200 physical MS MARCO HNSW tables (1,000,000 passages, 4.04 GB)
            # via MCP `register_vector_kbs(sync_legacy=True)` in batches of 25 KBs!
            t_msm = time.perf_counter()
            msm_reg_payloads: list[dict[str, Any]] = []
            for idx_tbl, tbl_name in enumerate(msm_tables):
                is_bge = "_b" in tbl_name
                m_id = "bge-small-en-v1.5" if is_bge else "all-MiniLM-L6-v2"
                msm_reg_payloads.append(
                    {
                        "kb_id": f"kb_msm_{idx_tbl:03d}_{RUN_ID}",
                        "tenant_id": T_MGB,
                        "domain_tag": ARCHIVE_SUBDOMAINS[idx_tbl % len(ARCHIVE_SUBDOMAINS)],
                        "source_type": "EXISTING_PGVECTOR_KB",
                        "schema_name": "public",
                        "table_name": tbl_name,
                        "embedding_dim": 384,
                        "embedding_model_id": m_id,
                        "column_mapping": legacy_col_map_dict,
                    }
                )
            msm_pointers_synced = 0
            for start in range(0, len(msm_reg_payloads), 25):
                batch_regs = msm_reg_payloads[start : start + 25]
                reg_out = await mcp_call_tool(
                    api_http,
                    jwt_platform_admin,
                    "register_vector_kbs",
                    {"registrations": batch_regs, "sync_legacy": True},
                    req_id=300 + start,
                )
                msm_pointers_synced += int(reg_out.get("chunks_synced", 0))
                if (start // 25) % 2 == 1 or start + 25 >= len(msm_reg_payloads):
                    srv_cur_mb, srv_peak_mb = get_process_memory_mb(server_proc.pid)
                    print(
                        f"    MCP `register_vector_kbs(sync_legacy=True)` {min(start + 25, len(msm_reg_payloads))}/{len(msm_reg_payloads)} KBs "
                        f"-> {msm_pointers_synced:,} pointers synced (server RSS={srv_cur_mb:.0f}MB, peak={srv_peak_mb:.0f}MB)"
                    )
            msm_sync_sec = round(time.perf_counter() - t_msm, 2)
            print(
                f"[Phase 6c] Federated 200 MS MARCO HNSW tables ({msm_pointers_synced:,} passages, 0 text/vectors copied!) "
                f"via MCP in {msm_sync_sec:.2f}s ({msm_pointers_synced / max(msm_sync_sec, 0.1):,.0f} rows/s)"
            )

            # 6d. Stream-build Neo4j `:ChunkCluster` topic centroids across ALL 1,015,000+ passages via REST `/v1/clusters/rebuild`
            t_clust = time.perf_counter()
            clust_res = await api_http.post(
                "/v1/clusters/rebuild",
                headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                json={"tenant_id": T_MGB, "target_cluster_size": 100, "summarize_with_llm": False},
            )
            clust_res.raise_for_status()
            cluster_rep = clust_res.json()
            cluster_sec = round(time.perf_counter() - t_clust, 2)
            haystack_total_sec = round(time.perf_counter() - t_haystack, 2)
            srv_cur_mb, srv_peak_mb = get_process_memory_mb(server_proc.pid)
            print(
                f"[Phase 6d] REST `/v1/clusters/rebuild` clustered {cluster_rep['chunks_clustered']:,} passages "
                f"across {cluster_rep['kbs_clustered']} KBs into {cluster_rep['clusters_built']:,} Neo4j `:ChunkCluster` "
                f"centroids in {cluster_sec:.2f}s (`kg-fabric serve` RSS={srv_cur_mb:.1f}MB, Peak={srv_peak_mb:.1f}MB)"
            )

            # Measure exact physical PostgreSQL `pgvector` disk footprint
            storage_row = await admin_conn.fetchrow(
                """
                SELECT
                    round(sum(CASE WHEN c.relname LIKE 'legacy_msm_%' OR c.relname LIKE 'legacy_hpqa_%'
                                   THEN pg_total_relation_size(c.oid) ELSE 0 END) / 1048576.0, 2) AS legacy_tables_mb,
                    round(sum(CASE WHEN c.relname IN (
                                       'unified_rag_chunks', 'canonical_entity_embeddings',
                                       'kb_federation_registry', 'kb_ingestion_watermarks',
                                       'enterprise_tbox_registry', 'kg_community_summaries'
                                   )
                                   THEN pg_total_relation_size(c.oid) ELSE 0 END) / 1048576.0, 2) AS fabric_tables_mb,
                    count(*) FILTER (WHERE c.relname LIKE 'legacy_msm_%' OR c.relname LIKE 'legacy_hpqa_%') AS physical_legacy_table_count
                FROM pg_class c
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public' AND c.relkind = 'r'
                """
            )
            pointer_bytes_row = await admin_conn.fetchrow(
                """
                SELECT
                    count(*) AS total_tenant_rows,
                    count(*) FILTER (WHERE canonical_embedding IS NULL) AS pointer_rows,
                    count(*) FILTER (WHERE canonical_embedding IS NOT NULL) AS managed_rows,
                    round(coalesce(sum(pg_column_size(u.*)) FILTER (WHERE canonical_embedding IS NULL), 0) / 1048576.0, 2) AS pointer_payload_mb
                FROM unified_rag_chunks u
                WHERE tenant_id = $1
                """,
                T_MGB,
            )
            legacy_mb = float(storage_row["legacy_tables_mb"])
            fabric_mb = float(storage_row["fabric_tables_mb"])
            total_active_pg_mb = round(legacy_mb + fabric_mb, 2)
            total_active_pg_gb = round(total_active_pg_mb / 1024.0, 3)

            # Count visible KBs via paginated REST `GET /v1/kbs`
            visible_kbs: list[dict[str, Any]] = []
            for kb_off in range(0, 400, 200):
                k_res = await api_http.get(
                    "/v1/kbs",
                    params={"tenant_id": T_MGB, "limit": 200, "offset": kb_off, "include_shared": "true"},
                    headers={"Authorization": f"Bearer {jwt_public_reader}"},
                )
                k_res.raise_for_status()
                page = k_res.json()
                visible_kbs.extend(page)
                if len(page) < 200:
                    break

            # Verify MCP `discover_knowledge` & `search_topic_clusters` under Public Reader JWT at 1.015M scale!
            t_disc = time.perf_counter()
            disc_out = await mcp_call_tool(
                api_http,
                jwt_public_reader,
                "discover_knowledge",
                {"tenant_id": T_MGB, "query": "cross-border payment corridor settlement failover", "top_k": 5},
                req_id=500,
            )
            discover_latency_ms = round((time.perf_counter() - t_disc) * 1000.0, 2)
            assert len(disc_out.get("topics", [])) > 0 and len(disc_out.get("passages", [])) > 0

            print(
                f"[Storage] Active Indexed Postgres Estate = {total_active_pg_mb:,.2f} MB ({total_active_pg_gb:.3f} GB) "
                f"across {len(visible_kbs)} KBs | Tenant rows = {int(pointer_bytes_row['total_tenant_rows']):,} "
                f"(Reference pointers = {int(pointer_bytes_row['pointer_rows']):,} = "
                f"{float(pointer_bytes_row['pointer_payload_mb']):.2f} MB payload vs {legacy_mb:,.2f} MB source tables) | "
                f"MCP `discover_knowledge` = {discover_latency_ms:.1f}ms"
            )

            # Phase 7: Paired Unmodified HotpotQA Multi-Hop Evaluation STRICTLY over MCP JSON-RPC (`POST /mcp`)
            # with signed Public Reader Bearer JWT (`acl_groups=["public"]`), plus REST vs MCP parity check!
            per_question_records: list[dict[str, Any]] = []
            vec_latencies_ms: list[float] = []
            grag_latencies_ms: list[float] = []
            rest_parity_matches = 0
            rest_parity_checked = 0

            print(
                f"\n[Phase 7] Running Paired MCP Evaluation (`search_vector_chunks` vs `query_hybrid_graph_rag`) "
                f"on {len(eval_questions)} Unmodified HotpotQA Questions over HTTP `{base_url}/mcp`..."
            )
            for q_idx, q_row in enumerate(eval_questions, start=1):
                question = str(q_row["question"]).strip()
                gold_answer = str(q_row["answer"]).strip()
                q_type = str(q_row["type"]).strip().lower()
                gold_titles = sorted(set(str(t).strip() for t in q_row["supporting_facts"]["title"]))
                gold_buckets = [title_to_bucket[t] for t in gold_titles if t in title_to_bucket]
                gold_models = sorted(
                    {
                        "nomic-embed-text"
                        if b < 4
                        else ("all-MiniLM-L6-v2" if b < 8 else "bge-small-en-v1.5")
                        for b in gold_buckets
                    }
                )
                is_cross_model = len(gold_models) >= 2

                # Arm 1: MCP `search_vector_chunks` (`top_k=5`)
                t_v0 = time.perf_counter()
                try:
                    vec_mcp = await mcp_call_tool(
                        api_http,
                        jwt_public_reader,
                        "search_vector_chunks",
                        {"tenant_id": T_MGB, "query": question, "top_k": 5},
                        req_id=1000 + q_idx,
                    )
                    vec_chunks = list(vec_mcp.get("chunks") or [])[:5]
                except Exception as exc:
                    print(f"  [WARN] MCP search_vector_chunks failed on Q{q_idx}: {exc}")
                    vec_chunks = []
                vec_ms = round((time.perf_counter() - t_v0) * 1000.0, 2)
                vec_latencies_ms.append(vec_ms)

                # Arm 2: MCP `query_hybrid_graph_rag` (`top_k_chunks=5`, `use_adaptive_routing=False`, `synthesize_with_llm=False`)
                t_g0 = time.perf_counter()
                try:
                    grag_mcp = await mcp_call_tool(
                        api_http,
                        jwt_public_reader,
                        "query_hybrid_graph_rag",
                        {
                            "tenant_id": T_MGB,
                            "query": question,
                            "top_k_chunks": 5,
                            "max_graph_hops": 2,
                            "use_adaptive_routing": False,
                            "synthesize_with_llm": False,
                        },
                        req_id=2000 + q_idx,
                    )
                    grag_chunks = list(grag_mcp.get("chunk_contexts") or [])[:5]
                    grag_facts = list(grag_mcp.get("graph_facts") or [])[:10]
                except Exception as exc:
                    print(f"  [WARN] MCP query_hybrid_graph_rag failed on Q{q_idx}: {exc}")
                    grag_chunks = []
                    grag_facts = []
                grag_ms = round((time.perf_counter() - t_g0) * 1000.0, 2)
                grag_latencies_ms.append(grag_ms)

                # Spot-check REST `/v1/rag/query` == MCP `query_hybrid_graph_rag` chunk parity on every 6th question (10 queries)
                if q_idx % 6 == 1:
                    rest_rag = await api_http.post(
                        "/v1/rag/query",
                        headers={"Authorization": f"Bearer {jwt_public_reader}"},
                        json={
                            "tenant_id": T_MGB,
                            "query": question,
                            "top_k_chunks": 5,
                            "max_graph_hops": 2,
                            "use_adaptive_routing": False,
                            "synthesize_with_llm": False,
                        },
                    )
                    rest_rag.raise_for_status()
                    rest_cids = [c["chunk_id"] for c in rest_rag.json().get("chunk_contexts", [])[:5]]
                    mcp_cids = [c["chunk_id"] for c in grag_chunks[:5]]
                    rest_parity_checked += 1
                    if set(rest_cids) == set(mcp_cids):
                        rest_parity_matches += 1

                vec_titles = [
                    doc_id_to_title[str(c.get("doc_id", ""))]
                    for c in vec_chunks
                    if str(c.get("doc_id", "")) in doc_id_to_title
                ]
                grag_titles = [
                    doc_id_to_title[str(c.get("doc_id", ""))]
                    for c in grag_chunks
                    if str(c.get("doc_id", "")) in doc_id_to_title
                ]
                vec_title_set = set(vec_titles)
                grag_title_set = set(grag_titles)
                gold_set = set(gold_titles)

                vec_sup_rec = len(vec_title_set & gold_set) / max(1, len(gold_set))
                grag_sup_rec = len(grag_title_set & gold_set) / max(1, len(gold_set))
                vec_sup_em = 1 if gold_set and gold_set.issubset(vec_title_set) else 0
                grag_sup_em = 1 if gold_set and gold_set.issubset(grag_title_set) else 0

                vec_ans = await generate_qa_short_answer_ollama(ollama_http, question, vec_chunks, None)
                grag_ans = await generate_qa_short_answer_ollama(ollama_http, question, grag_chunks, grag_facts)

                vec_em = int(hotpot_exact_match_score(vec_ans, gold_answer))
                grag_em = int(hotpot_exact_match_score(grag_ans, gold_answer))
                vec_f1, _, _ = hotpot_f1_score(vec_ans, gold_answer)
                grag_f1, _, _ = hotpot_f1_score(grag_ans, gold_answer)

                per_question_records.append(
                    {
                        "q_idx": q_idx,
                        "id": str(q_row.get("_id", f"q_{q_idx}")),
                        "type": q_type,
                        "question": question,
                        "gold_answer": gold_answer,
                        "gold_titles": gold_titles,
                        "gold_models": gold_models,
                        "cross_model_bridge": is_cross_model,
                        "vec_retrieved_titles": list(dict.fromkeys(vec_titles)),
                        "grag_retrieved_titles": list(dict.fromkeys(grag_titles)),
                        "grag_facts_count": len(grag_facts),
                        "vec_sup_recall_at_5": round(vec_sup_rec, 4),
                        "grag_sup_recall_at_5": round(grag_sup_rec, 4),
                        "vec_sup_em_at_5": vec_sup_em,
                        "grag_sup_em_at_5": grag_sup_em,
                        "vec_answer": vec_ans,
                        "grag_answer": grag_ans,
                        "vec_em": vec_em,
                        "grag_em": grag_em,
                        "vec_f1": round(vec_f1, 4),
                        "grag_f1": round(grag_f1, 4),
                        "vec_latency_ms": vec_ms,
                        "grag_latency_ms": grag_ms,
                    }
                )
                if q_idx % 10 == 0 or q_idx == len(eval_questions):
                    cur_v_sup = sum(r["vec_sup_em_at_5"] for r in per_question_records)
                    cur_g_sup = sum(r["grag_sup_em_at_5"] for r in per_question_records)
                    cur_v_f1 = statistics.mean(r["vec_f1"] for r in per_question_records)
                    cur_g_f1 = statistics.mean(r["grag_f1"] for r in per_question_records)
                    print(
                        f"  Progress {q_idx:02d}/{len(eval_questions)} | "
                        f"SupEM@5: Vec={cur_v_sup}/{q_idx} vs GraphRAG={cur_g_sup}/{q_idx} | "
                        f"Mean F1: Vec={cur_v_f1:.3f} vs GraphRAG={cur_g_f1:.3f}"
                    )

            # Phase 8: Enterprise Security, Multi-Tenant RLS, Scoped OKF `.zip` Export & Quality Audit via REST + MCP!
            # 8a. ABAC trim check: public reader JWT must NOT receive `clinical`-restricted chunks even if it asks for them!
            clin_res = await api_http.post(
                "/v1/search/chunks",
                headers={"Authorization": f"Bearer {jwt_public_reader}"},
                json={
                    "tenant_id": T_MGB,
                    "query": "sepsis protocol vancomycin clinical ICU dosage",
                    "top_k": 10,
                    "caller_acl_groups": ["public", "clinical"],  # adversarial attempt to escalate ACL in body!
                },
            )
            clin_res.raise_for_status()
            abac_zero_leak = all("clinical" not in c.get("acl_groups", []) for c in clin_res.json())

            # 8b. Cross-tenant smuggling rejection (403 when Partner JWT tries to query T_MGB)
            smuggle_res = await api_http.post(
                "/v1/search/chunks",
                headers={"Authorization": f"Bearer {jwt_partner_reader}"},
                json={"tenant_id": T_MGB, "query": "Scott Derrickson", "top_k": 5},
            )
            jwt_cross_tenant_blocked = smuggle_res.status_code == 403

            # 8c. Partner tenant sees `__shared__` KB but ZERO `T_MGB` private KBs/chunks under Postgres RLS
            p_kbs_res = await api_http.get(
                "/v1/kbs",
                params={"tenant_id": T_PARTNER, "limit": 200, "include_shared": "true"},
                headers={"Authorization": f"Bearer {jwt_partner_reader}"},
            )
            p_kbs_res.raise_for_status()
            p_kbs = p_kbs_res.json()
            partner_sees_shared = any(k["tenant_id"] == SHARED_TENANT_ID for k in p_kbs)
            partner_sees_mgb_private = any(k["tenant_id"] == T_MGB for k in p_kbs)
            p_chunks_res = await api_http.post(
                "/v1/search/chunks",
                headers={"Authorization": f"Bearer {jwt_partner_reader}"},
                json={"tenant_id": T_PARTNER, "query": "Scott Derrickson payment settlement failover runbook", "top_k": 10},
            )
            p_chunks_res.raise_for_status()
            rls_zero_cross_tenant_leak = (
                jwt_cross_tenant_blocked
                and (not partner_sees_mgb_private)
                and all(not str(c["chunk_id"]).startswith(f"{T_MGB}::") for c in p_chunks_res.json())
            )

            # 8d. Domain-scoped `GET /v1/ontology/export.okf.zip` inside 1.015M-chunk / 10k-cluster tenant + MCP round-trip import
            t_okf_exp = time.perf_counter()
            okf_zip_res = await api_http.get(
                "/v1/ontology/export.okf.zip",
                params={
                    "tenant_id": T_MGB,
                    "domain_prefix": "finance",
                    "include_evidence_passages": "true",
                },
                headers={"Authorization": f"Bearer {jwt_public_reader}"},
            )
            okf_zip_res.raise_for_status()
            fin_zip_bytes = okf_zip_res.content
            scoped_okf_export_ms = round((time.perf_counter() - t_okf_exp) * 1000.0, 2)

            rt_import = await mcp_call_tool(
                api_http,
                jwt_rt_admin,
                "ingest_okf_bundle",
                {
                    "tenant_id": T_RT,
                    "kb_id": f"kb_rt_fin_{RUN_ID}",
                    "zip_base64": base64.b64encode(fin_zip_bytes).decode("ascii"),
                    "stage_as_proposal": False,
                },
                req_id=9001,
            )

            # 8e. Quality Scorecard via MCP `audit_kg_quality` + Prometheus `/metrics` via REST
            scorecard = await mcp_call_tool(
                api_http,
                jwt_tenant_admin,
                "audit_kg_quality",
                {"tenant_id": T_MGB, "sample_size_faithfulness": 25, "use_llm_judge": False},
                req_id=9002,
            )
            prom_res = await api_http.get(
                "/metrics", headers={"Authorization": f"Bearer {jwt_tenant_admin}"}
            )
            prom_res.raise_for_status()
            assert "kg_fabric_" in prom_res.text

            _, server_final_peak_mb = get_process_memory_mb(server_proc.pid)
            _, client_peak_mb = get_process_memory_mb(None)

            # Clean up benchmark tenants over HTTP REST (`DELETE /v1/tenants/{tid}` & `DELETE /v1/kbs/{skb}`)
            for tid_clean, tok_clean in (
                (T_MGB, jwt_tenant_admin),
                (T_PARTNER, jwt_platform_admin),
                (T_RT, jwt_rt_admin),
            ):
                await api_http.delete(
                    f"/v1/tenants/{tid_clean}",
                    headers={"Authorization": f"Bearer {tok_clean}"},
                )
            for skb in shared_kb_ids_created:
                await api_http.delete(
                    f"/v1/kbs/{skb}",
                    params={"tenant_id": SHARED_TENANT_ID},
                    headers={"Authorization": f"Bearer {jwt_platform_admin}"},
                )
            shared_kb_ids_created.clear()

        # -----------------------------------------------------------------------
        # Phase 9: Paired Statistical Summary (Wilson 95% CIs, Exact McNemar, Wins & Losses)
        # -----------------------------------------------------------------------
        n_total = len(per_question_records)

        def _summarize_subset(recs: list[dict[str, Any]]) -> dict[str, Any]:
            m = len(recs)
            if m == 0:
                return {"n": 0}
            v_sup_em = sum(r["vec_sup_em_at_5"] for r in recs)
            g_sup_em = sum(r["grag_sup_em_at_5"] for r in recs)
            sup_em_wins = [r for r in recs if r["grag_sup_em_at_5"] == 1 and r["vec_sup_em_at_5"] == 0]
            sup_em_losses = [r for r in recs if r["grag_sup_em_at_5"] == 0 and r["vec_sup_em_at_5"] == 1]

            v_em = sum(r["vec_em"] for r in recs)
            g_em = sum(r["grag_em"] for r in recs)
            em_wins = [r for r in recs if r["grag_em"] == 1 and r["vec_em"] == 0]
            em_losses = [r for r in recs if r["grag_em"] == 0 and r["vec_em"] == 1]

            f1_wins = [r for r in recs if r["grag_f1"] > r["vec_f1"] + 1e-6]
            f1_losses = [r for r in recs if r["vec_f1"] > r["grag_f1"] + 1e-6]
            sup_rec_wins = [r for r in recs if r["grag_sup_recall_at_5"] > r["vec_sup_recall_at_5"] + 1e-6]
            sup_rec_losses = [r for r in recs if r["vec_sup_recall_at_5"] > r["grag_sup_recall_at_5"] + 1e-6]

            return {
                "n": m,
                "vec_sup_recall_at_5_mean": round(statistics.mean(r["vec_sup_recall_at_5"] for r in recs), 4),
                "grag_sup_recall_at_5_mean": round(statistics.mean(r["grag_sup_recall_at_5"] for r in recs), 4),
                "sup_recall_wins": len(sup_rec_wins),
                "sup_recall_losses": len(sup_rec_losses),
                "sup_recall_sign_p": exact_mcnemar_p_value(len(sup_rec_wins), len(sup_rec_losses)),
                "vec_sup_em_at_5": v_sup_em,
                "vec_sup_em_at_5_rate": round(v_sup_em / m, 4),
                "vec_sup_em_at_5_wilson_95_ci": list(wilson_95_ci(v_sup_em, m)),
                "grag_sup_em_at_5": g_sup_em,
                "grag_sup_em_at_5_rate": round(g_sup_em / m, 4),
                "grag_sup_em_at_5_wilson_95_ci": list(wilson_95_ci(g_sup_em, m)),
                "sup_em_wins": len(sup_em_wins),
                "sup_em_losses": len(sup_em_losses),
                "sup_em_mcnemar_p": exact_mcnemar_p_value(len(sup_em_wins), len(sup_em_losses)),
                "vec_answer_em": v_em,
                "vec_answer_em_rate": round(v_em / m, 4),
                "vec_answer_em_wilson_95_ci": list(wilson_95_ci(v_em, m)),
                "grag_answer_em": g_em,
                "grag_answer_em_rate": round(g_em / m, 4),
                "grag_answer_em_wilson_95_ci": list(wilson_95_ci(g_em, m)),
                "answer_em_wins": len(em_wins),
                "answer_em_losses": len(em_losses),
                "answer_em_mcnemar_p": exact_mcnemar_p_value(len(em_wins), len(em_losses)),
                "vec_answer_f1_mean": round(statistics.mean(r["vec_f1"] for r in recs), 4),
                "grag_answer_f1_mean": round(statistics.mean(r["grag_f1"] for r in recs), 4),
                "answer_f1_wins": len(f1_wins),
                "answer_f1_losses": len(f1_losses),
                "answer_f1_sign_p": exact_mcnemar_p_value(len(f1_wins), len(f1_losses)),
            }

        overall_stats = _summarize_subset(per_question_records)
        bridge_stats = _summarize_subset([r for r in per_question_records if r["type"] == "bridge"])
        comparison_stats = _summarize_subset([r for r in per_question_records if r["type"] == "comparison"])
        cross_model_stats = _summarize_subset([r for r in per_question_records if r["cross_model_bridge"]])

        vec_sorted_lat = sorted(vec_latencies_ms)
        grag_sorted_lat = sorted(grag_latencies_ms)
        p50_idx = max(0, int(0.50 * (n_total - 1)))
        p95_idx = max(0, int(0.95 * (n_total - 1)))

        retrieval_wins_detail = [
            r for r in per_question_records if r["grag_sup_recall_at_5"] > r["vec_sup_recall_at_5"] + 1e-6
        ]
        retrieval_losses_detail = [
            r for r in per_question_records if r["vec_sup_recall_at_5"] > r["grag_sup_recall_at_5"] + 1e-6
        ]
        f1_wins_detail = [r for r in per_question_records if r["grag_f1"] > r["vec_f1"] + 1e-6]
        f1_losses_detail = [r for r in per_question_records if r["vec_f1"] > r["grag_f1"] + 1e-6]

        report: dict[str, Any] = {
            "benchmark": "live_docker_multigb_hotpotqa_federated_benchmark",
            "execution_mode": "100% black-box CLI (`kg-fabric migrate-db`, `kg-fabric serve`) + HTTP REST (`/v1/...`) + MCP JSON-RPC (`POST /mcp`)",
            "frozen_code_tree_sha256": code_sha256,
            "cli_version_output": ver_out,
            "run_id": RUN_ID,
            "total_elapsed_sec": round(time.perf_counter() - t_bench_start, 2),
            "server_peak_rss_mb": server_final_peak_mb,
            "client_peak_rss_mb": client_peak_mb,
            "estate_scale": {
                "active_indexed_postgres_mb": total_active_pg_mb,
                "active_indexed_postgres_gb": total_active_pg_gb,
                "legacy_pgvector_tables_mb": legacy_mb,
                "fabric_control_and_managed_mb": fabric_mb,
                "reference_pointer_payload_mb": float(pointer_bytes_row["pointer_payload_mb"]),
                "physical_legacy_hnsw_tables": int(storage_row["physical_legacy_table_count"]),
                "total_registered_kbs_visible": len(visible_kbs),
                "total_tenant_passages_indexed": int(pointer_bytes_row["total_tenant_rows"]),
                "reference_mode_passages": int(pointer_bytes_row["pointer_rows"]),
                "managed_mode_passages": int(pointer_bytes_row["managed_rows"]),
                "embedding_models_federated": [
                    "nomic-embed-text (768d->256d GPU Ollama)",
                    "all-MiniLM-L6-v2 (384d SentenceTransformers HNSW)",
                    "bge-small-en-v1.5 (384d SentenceTransformers HNSW)",
                ],
                "neo4j_chunk_clusters": int(cluster_rep["clusters_built"]),
                "neo4j_canonical_entities": int(last_kg_rep.get("canonical_entities_after_er", 0)),
                "neo4j_active_edges": int(last_kg_rep.get("active_edges_upserted", 0)),
                "cross_kb_entity_merges": total_cross_kb_merges,
                "hotpotqa_candidate_articles_kg_extracted": len(eval_articles_by_title),
                "hotpotqa_background_wikipedia_articles": len(haystack_articles_by_title),
                "msmarco_passages_federated": msm_pointers_synced,
            },
            "timings_sec": {
                "kg_extraction_qwen3_8b_sec": kg_extract_sec,
                "nomic_gpu_haystack_embed_sec": nomic_hay_sec,
                "msmarco_1m_reference_sync_sec": msm_sync_sec,
                "streaming_1m_cluster_build_sec": cluster_sec,
                "haystack_total_build_sec": haystack_total_sec,
                "mcp_discover_knowledge_ms": discover_latency_ms,
                "mcp_vec_retrieval_p50_ms": vec_sorted_lat[p50_idx],
                "mcp_vec_retrieval_p95_ms": vec_sorted_lat[p95_idx],
                "mcp_grag_retrieval_p50_ms": grag_sorted_lat[p50_idx],
                "mcp_grag_retrieval_p95_ms": grag_sorted_lat[p95_idx],
                "rest_scoped_finance_okf_export_ms": scoped_okf_export_ms,
            },
            "security_and_surface_checks": {
                "app_role": APP_ROLE,
                "nosuperuser_nobypassrls_verified": True,
                "jwt_unauthenticated_401_verified": True,
                "platform_admin_403_guard_verified": True,
                "abac_escalation_attempt_blocked": abac_zero_leak,
                "rls_and_jwt_zero_cross_tenant_leak": rls_zero_cross_tenant_leak,
                "shared_tenant_kb_visible_to_partner": partner_sees_shared,
                "rest_vs_mcp_rag_parity": f"{rest_parity_matches}/{rest_parity_checked}",
                "scoped_finance_okf_zip_bytes": len(fin_zip_bytes),
                "scoped_finance_okf_roundtrip_concepts": int(rt_import["concept_files_parsed"]),
                "scoped_finance_okf_unresolved_links": list(rt_import["unresolved_links"]),
                "shacl_conforms": bool(last_kg_rep.get("shacl_conforms", False)),
                "quality_scorecard_overall": scorecard.get("overall_quality_score"),
                "quality_scorecard_grade": scorecard.get("grade"),
                "quality_findings": scorecard.get("findings", []),
            },
            "hotpotqa_overall": overall_stats,
            "hotpotqa_bridge": bridge_stats,
            "hotpotqa_comparison": comparison_stats,
            "hotpotqa_cross_model_subset": cross_model_stats,
            "retrieval_wins": retrieval_wins_detail,
            "retrieval_losses": retrieval_losses_detail,
            "answer_f1_wins": f1_wins_detail,
            "answer_f1_losses": f1_losses_detail,
            "per_question": per_question_records,
        }

        print("\n" + "=" * 94)
        print("FINAL BLACK-BOX CLI / REST / MCP MULTI-GB HOTPOTQA PAIRED EVALUATION SUMMARY")
        print("=" * 94)
        print(
            f"  Estate Indexed       : {total_active_pg_gb:.3f} GB ({total_active_pg_mb:,.1f} MB) | "
            f"{int(pointer_bytes_row['total_tenant_rows']):,} passages | {len(visible_kbs)} KBs | "
            f"{int(cluster_rep['clusters_built']):,} Neo4j clusters | Server Peak RSS={server_final_peak_mb:.1f} MB"
        )
        print(
            f"  SupRecall@5 (n={n_total})   : MCP Vector+BM25={overall_stats['vec_sup_recall_at_5_mean']*100:.1f}% "
            f"vs MCP Hybrid GraphRAG={overall_stats['grag_sup_recall_at_5_mean']*100:.1f}% "
            f"(+{overall_stats['sup_recall_wins']}W / -{overall_stats['sup_recall_losses']}L, p={overall_stats['sup_recall_sign_p']})"
        )
        print(
            f"  SupEM@5 (Both Gold)  : MCP Vector+BM25={overall_stats['vec_sup_em_at_5']}/{n_total} "
            f"({overall_stats['vec_sup_em_at_5_rate']*100:.1f}%, CI={overall_stats['vec_sup_em_at_5_wilson_95_ci']}) "
            f"vs MCP Hybrid GraphRAG={overall_stats['grag_sup_em_at_5']}/{n_total} "
            f"({overall_stats['grag_sup_em_at_5_rate']*100:.1f}%, CI={overall_stats['grag_sup_em_at_5_wilson_95_ci']}) "
            f"[+{overall_stats['sup_em_wins']}W / -{overall_stats['sup_em_losses']}L, McNemar p={overall_stats['sup_em_mcnemar_p']}]"
        )
        print(
            f"  Qwen3:8b Answer EM   : MCP Vector+BM25={overall_stats['vec_answer_em']}/{n_total} "
            f"({overall_stats['vec_answer_em_rate']*100:.1f}%, CI={overall_stats['vec_answer_em_wilson_95_ci']}) "
            f"vs MCP Hybrid GraphRAG={overall_stats['grag_answer_em']}/{n_total} "
            f"({overall_stats['grag_answer_em_rate']*100:.1f}%, CI={overall_stats['grag_answer_em_wilson_95_ci']}) "
            f"[+{overall_stats['answer_em_wins']}W / -{overall_stats['answer_em_losses']}L, McNemar p={overall_stats['answer_em_mcnemar_p']}]"
        )
        print(
            f"  Qwen3:8b Answer F1   : MCP Vector+BM25={overall_stats['vec_answer_f1_mean']*100:.1f}% "
            f"vs MCP Hybrid GraphRAG={overall_stats['grag_answer_f1_mean']*100:.1f}% "
            f"[+{overall_stats['answer_f1_wins']}W / -{overall_stats['answer_f1_losses']}L, sign p={overall_stats['answer_f1_sign_p']}]"
        )
        print(
            f"  Bridge (n={bridge_stats['n']})       : SupEM@5 {bridge_stats['vec_sup_em_at_5_rate']*100:.1f}% -> "
            f"{bridge_stats['grag_sup_em_at_5_rate']*100:.1f}% | F1 {bridge_stats['vec_answer_f1_mean']*100:.1f}% -> "
            f"{bridge_stats['grag_answer_f1_mean']*100:.1f}%"
        )
        print(
            f"  Comparison (n={comparison_stats['n']})   : SupEM@5 {comparison_stats['vec_sup_em_at_5_rate']*100:.1f}% -> "
            f"{comparison_stats['grag_sup_em_at_5_rate']*100:.1f}% | F1 {comparison_stats['vec_answer_f1_mean']*100:.1f}% -> "
            f"{comparison_stats['grag_answer_f1_mean']*100:.1f}%"
        )
        if cross_model_stats.get("n", 0) > 0:
            print(
                f"  Cross-Model (n={cross_model_stats['n']})  : SupEM@5 {cross_model_stats['vec_sup_em_at_5_rate']*100:.1f}% -> "
                f"{cross_model_stats['grag_sup_em_at_5_rate']*100:.1f}% | F1 {cross_model_stats['vec_answer_f1_mean']*100:.1f}% -> "
                f"{cross_model_stats['grag_answer_f1_mean']*100:.1f}%"
            )
        print(
            f"  MCP HTTP Latency     : Vector p50={vec_sorted_lat[p50_idx]:.1f}ms p95={vec_sorted_lat[p95_idx]:.1f}ms | "
            f"GraphRAG p50={grag_sorted_lat[p50_idx]:.1f}ms p95={grag_sorted_lat[p95_idx]:.1f}ms | "
            f"REST/MCP Parity={rest_parity_matches}/{rest_parity_checked}"
        )
        print(
            f"  Governance & Safety  : RLS={rls_zero_cross_tenant_leak} | ABAC={abac_zero_leak} | "
            f"SharedKB={partner_sees_shared} | Scoped OKF Export={scoped_okf_export_ms:.1f}ms "
            f"({len(rt_import['unresolved_links'])} broken links)"
        )
        print(f"  Retrieval Losses ({len(retrieval_losses_detail)}):")
        for loss in retrieval_losses_detail:
            print(
                f"    - Q{loss['q_idx']} [{loss['type']}] {loss['question']} | Gold={loss['gold_titles']} | "
                f"Vec={loss['vec_retrieved_titles']} vs GraphRAG={loss['grag_retrieved_titles']}"
            )
        print("=" * 94)

        if output_json:
            out_p = Path(output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[Saved] Full JSON benchmark report written to {out_p}")

        assert abac_zero_leak, "ABAC clinical isolation check failed!"
        assert rls_zero_cross_tenant_leak, "PostgreSQL RLS / JWT cross-tenant isolation check failed!"
        assert partner_sees_shared, "Shared __shared__ reference KB was not visible to partner tenant!"
        assert len(rt_import["unresolved_links"]) == 0, f"Scoped OKF round-trip had broken links: {rt_import['unresolved_links']}"
        assert rest_parity_matches == rest_parity_checked, (
            f"REST vs MCP parity mismatch: {rest_parity_matches}/{rest_parity_checked}"
        )
        return report

    finally:
        print("[Cleanup] Stopping `kg-fabric serve` subprocess & dropping temporary external HotpotQA tables...")
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=10)
            except Exception:
                server_proc.kill()
        try:
            server_log_file.close()
            os.unlink(server_log_file.name)
        except Exception:
            pass
        # Ensure zero leftover benchmark rows even if an early exception fired before REST DELETE
        for tbl in created_hpqa_tables:
            try:
                await admin_conn.execute(f'DROP TABLE IF EXISTS public."{tbl}" CASCADE;')
            except Exception:
                pass
        try:
            await admin_conn.execute(
                "DELETE FROM unified_rag_chunks WHERE tenant_id = ANY($1::text[])",
                [T_MGB, T_PARTNER, T_RT],
            )
            await admin_conn.execute(
                "DELETE FROM kb_federation_registry WHERE tenant_id = ANY($1::text[])",
                [T_MGB, T_PARTNER, T_RT],
            )
        except Exception:
            pass
        await admin_conn.close()
        sqlite_tmpdir.cleanup()
        print("[Cleanup] Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Black-Box CLI/REST/MCP Multi-GB Federated HotpotQA Benchmark")
    parser.add_argument("--n-bridge", type=int, default=30)
    parser.add_argument("--n-comparison", type=int, default=30)
    parser.add_argument("--target-hotpot-rows", type=int, default=1550)
    parser.add_argument("--output-json", type=str, default=os.getenv("KG_FABRIC_BENCH_JSON", ""))
    args = parser.parse_args()
    asyncio.run(
        run_benchmark(
            n_bridge=args.n_bridge,
            n_comparison=args.n_comparison,
            target_hotpot_rows=args.target_hotpot_rows,
            output_json=args.output_json,
        )
    )


if __name__ == "__main__":
    main()
