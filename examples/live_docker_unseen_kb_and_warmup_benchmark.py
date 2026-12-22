"""
100% Black-Box CLI + REST (`/v1/...`) + MCP JSON-RPC (`POST /mcp`) Expanded Multi-GB Validation:
  1. Sharpened Selective-Graph vs Unseen-KB Benchmark across 2,118,000+ Passages (~10.2 GB Postgres,
     258 KBs, 3 Neural Embedding Models: `nomic-embed-text`, `all-MiniLM-L6-v2`, `bge-small-en-v1.5`):
       - Cohort A (`n = 30` NEW held-out unmodified HotpotQA validation questions, `15 bridge + 15 comparison`,
         disjoint from the first 60-question run): uniform live `qwen3:8b` KG extraction across all ~292
         shuffled candidate articles -> expands graph-enriched HotpotQA validation to `60 + 30 = 90` questions.
       - Cohort B (`n = 50` unseen-KB unmodified HotpotQA validation questions, `25 bridge + 25 comparison`):
         federated into 6 separate multi-model KBs (`0%` KG-extracted, Reference sync + `:ChunkCluster` only)
         inside the SAME 2.12M-passage tenant with an active 2,500+-entity KG, comparing:
           * Arm 1: MCP `search_vector_chunks`
           * Arm 2: MCP `query_hybrid_graph_rag(use_adaptive_routing=False)` (forced `LOCAL_MULTIHOP_PPR`)
           * Arm 3: MCP `query_hybrid_graph_rag(use_adaptive_routing=True)` (confidence-gated router)
  2. Operational Readiness & First-Query Latency Proof:
       - Launches a dedicated role-scoped Query Pod (`kg-fabric serve --role query --warmup`), verifies
         `GET /readyz == 200` with 21,000+ cached Neo4j `:ChunkCluster`s + 3 warmed neural encoders,
         confirms bounded-context isolation (`POST /v1/graph/build -> 404` on query pod), and measures
         first-query latency immediately after `/readyz` (verifying elimination of the 40.3s cold stall).
  3. Live Durable `GraphBuildSaga` Idempotency, Decoupled Targeted Ontology Invalidation, 50-Query
     Paraphrase Router Evaluation (`POST /v1/eval/router`), and Per-Route `p50`/`p95` Latency Budgets.

Zero imports from `enterprise_kg_fabric` — 100% external OS subprocess + TCP HTTP/MCP client.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import collections
import ctypes
from ctypes import wintypes
import gc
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
APP_PASS = os.getenv("KG_FABRIC_APP_ROLE_PASSWORD") or f"rls_ukb_{secrets.token_hex(10)}"
APP_DSN = f"postgresql://{APP_ROLE}:{APP_PASS}@{PG_HOST_PORT_DB}"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("KG_FABRIC_NEO4J_PASS", "local_dev_only")

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_LLM = os.getenv("KG_FABRIC_LLM_MODEL", "qwen3:8b")
OLLAMA_EMB = os.getenv("KG_FABRIC_EMBEDDING_MODEL", "nomic-embed-text")
CANONICAL_DIM = 256

RUN_ID = uuid.uuid4().hex[:6]
T_MAIN = f"t_ukb_{RUN_ID}"
JWT_SECRET = f"ukb-enterprise-jwt-signing-secret-{secrets.token_hex(24)}"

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

UNSEEN_SUBDOMAINS: list[str] = [
    "unseen_dept/research/notes_a",
    "unseen_dept/research/notes_b",
    "unseen_dept/regional/emea_minilm",
    "unseen_dept/regional/apac_minilm",
    "unseen_dept/acquisitions/bge_a",
    "unseen_dept/acquisitions/bge_b",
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


def sign_hs256_jwt(claims: dict[str, Any], secret: str) -> str:
    def _b64u(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")

    hdr = _b64u(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode("utf-8"))
    pay = _b64u(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    sig = _b64u(
        hmac.new(secret.encode("utf-8"), f"{hdr}.{pay}".encode("ascii"), hashlib.sha256).digest()
    )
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
        handle = (
            ctypes.windll.kernel32.GetCurrentProcess()
            if pid is None
            else ctypes.windll.kernel32.OpenProcess(0x1010, False, int(pid))
        )
        close_after = pid is not None and bool(handle)
        if not handle:
            return (0.0, 0.0)
        try:
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return (
                    round(pmc.WorkingSetSize / 1048576.0, 2),
                    round(pmc.PeakWorkingSetSize / 1048576.0, 2),
                )
            return (0.0, 0.0)
        finally:
            if close_after:
                ctypes.windll.kernel32.CloseHandle(handle)
    return (0.0, 0.0)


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


def normalize_answer(s: str) -> str:
    text = s.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def hotpot_f1_score(prediction: str, ground_truth: str) -> tuple[float, float, float]:
    if not prediction or not prediction.strip():
        return (0.0, 0.0, 0.0)
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)
    if not norm_pred or not norm_gt:
        return (0.0, 0.0, 0.0)
    if norm_pred in ["yes", "no", "noanswer"] and norm_pred != norm_gt:
        return (0.0, 0.0, 0.0)
    if norm_gt in ["yes", "no", "noanswer"] and norm_pred != norm_gt:
        return (0.0, 0.0, 0.0)
    pred_toks = norm_pred.split()
    gt_toks = norm_gt.split()
    common = collections.Counter(pred_toks) & collections.Counter(gt_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return (0.0, 0.0, 0.0)
    prec = num_same / len(pred_toks)
    rec = num_same / len(gt_toks)
    return ((2 * prec * rec) / (prec + rec), prec, rec)


def hotpot_exact_match_score(prediction: str, ground_truth: str) -> float:
    if not prediction or not prediction.strip():
        return 0.0
    norm_pred = normalize_answer(prediction)
    norm_gt = normalize_answer(ground_truth)
    if not norm_pred or not norm_gt:
        return 0.0
    return 1.0 if norm_pred == norm_gt else 0.0


def fetch_hotpotqa_validation_rows(target_rows: int = 1550) -> list[dict[str, Any]]:
    cache_path = Path(tempfile.gettempdir()) / f"hotpotqa_distractor_val_{target_rows}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(cached, list) and len(cached) >= target_rows:
            print(
                f"  [Cache] Loaded {len(cached)} unmodified HotpotQA validation rows from {cache_path.name}"
            )
            return cached[:target_rows]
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
            resp = client.get(url)
            resp.raise_for_status()
            rows.extend(item["row"] for item in resp.json().get("rows", []))
    cache_path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def make_article_doc_id(title: str, prefix: str = "hpqa") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:44] or "article"
    digest = hashlib.sha1(title.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{slug}_{digest}"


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
        return str(json.loads(raw).get("short_answer", "")).strip()
    except Exception:
        return raw[:120]


def _extract_title_from_chunk(chk: dict[str, Any], doc_id_to_title: dict[str, str]) -> str:
    did = str(chk.get("doc_id") or "").strip()
    if did in doc_id_to_title:
        return doc_id_to_title[did]
    txt = str(chk.get("text") or "").strip()
    if ":" in txt:
        cand = txt.split(":", 1)[0].strip()
        if cand:
            return cand
    return did


def _summarize_paired_cohort(
    records: list[dict[str, Any]],
    arm_a_key: str,
    arm_b_key: str,
) -> dict[str, Any]:
    n = len(records)
    a_sup_rec = [float(r[arm_a_key]["sup_recall"]) for r in records]
    b_sup_rec = [float(r[arm_b_key]["sup_recall"]) for r in records]
    a_sup_em = [int(r[arm_a_key]["sup_em"]) for r in records]
    b_sup_em = [int(r[arm_b_key]["sup_em"]) for r in records]
    a_ans_em = [int(round(float(r[arm_a_key]["ans_em"]))) for r in records]
    b_ans_em = [int(round(float(r[arm_b_key]["ans_em"]))) for r in records]
    a_ans_f1 = [float(r[arm_a_key]["ans_f1"]) for r in records]
    b_ans_f1 = [float(r[arm_b_key]["ans_f1"]) for r in records]

    sup_em_wins = sum(1 for a, b in zip(a_sup_em, b_sup_em) if b == 1 and a == 0)
    sup_em_losses = sum(1 for a, b in zip(a_sup_em, b_sup_em) if b == 0 and a == 1)
    ans_em_wins = sum(1 for a, b in zip(a_ans_em, b_ans_em) if b == 1 and a == 0)
    ans_em_losses = sum(1 for a, b in zip(a_ans_em, b_ans_em) if b == 0 and a == 1)
    f1_wins = sum(1 for a, b in zip(a_ans_f1, b_ans_f1) if b > a + 1e-6)
    f1_losses = sum(1 for a, b in zip(a_ans_f1, b_ans_f1) if a > b + 1e-6)

    loss_details = [
        {
            "question": r["question"],
            "type": r["type"],
            "gold_answer": r["gold_answer"],
            f"{arm_a_key}_pred": r[arm_a_key]["pred"],
            f"{arm_a_key}_f1": round(r[arm_a_key]["ans_f1"], 4),
            f"{arm_b_key}_pred": r[arm_b_key]["pred"],
            f"{arm_b_key}_f1": round(r[arm_b_key]["ans_f1"], 4),
            "route_taken": r[arm_b_key].get("route_taken"),
        }
        for r in records
        if r[arm_a_key]["ans_f1"] > r[arm_b_key]["ans_f1"] + 1e-6
    ]

    a_lats = sorted(float(r[arm_a_key]["latency_ms"]) for r in records)
    b_lats = sorted(float(r[arm_b_key]["latency_ms"]) for r in records)

    return {
        "n_questions": n,
        arm_a_key: {
            "sup_recall_at_5": round(sum(a_sup_rec) / max(n, 1), 4),
            "sup_em_at_5": round(sum(a_sup_em) / max(n, 1), 4),
            "sup_em_wilson_95_ci": list(wilson_95_ci(sum(a_sup_em), n)),
            "answer_em": round(sum(a_ans_em) / max(n, 1), 4),
            "answer_em_wilson_95_ci": list(wilson_95_ci(sum(a_ans_em), n)),
            "answer_f1": round(sum(a_ans_f1) / max(n, 1), 4),
            "latency_p50_ms": round(statistics.median(a_lats), 2) if a_lats else 0.0,
            "latency_p95_ms": round(a_lats[int(0.95 * (len(a_lats) - 1))], 2) if a_lats else 0.0,
        },
        arm_b_key: {
            "sup_recall_at_5": round(sum(b_sup_rec) / max(n, 1), 4),
            "sup_em_at_5": round(sum(b_sup_em) / max(n, 1), 4),
            "sup_em_wilson_95_ci": list(wilson_95_ci(sum(b_sup_em), n)),
            "answer_em": round(sum(b_ans_em) / max(n, 1), 4),
            "answer_em_wilson_95_ci": list(wilson_95_ci(sum(b_ans_em), n)),
            "answer_f1": round(sum(b_ans_f1) / max(n, 1), 4),
            "latency_p50_ms": round(statistics.median(b_lats), 2) if b_lats else 0.0,
            "latency_p95_ms": round(b_lats[int(0.95 * (len(b_lats) - 1))], 2) if b_lats else 0.0,
        },
        "paired_significance": {
            "sup_em_wins_losses": [sup_em_wins, sup_em_losses],
            "sup_em_mcnemar_p": exact_mcnemar_p_value(sup_em_wins, sup_em_losses),
            "answer_em_wins_losses": [ans_em_wins, ans_em_losses],
            "answer_em_mcnemar_p": exact_mcnemar_p_value(ans_em_wins, ans_em_losses),
            "answer_f1_wins_losses": [f1_wins, f1_losses],
            "answer_f1_sign_test_p": exact_mcnemar_p_value(f1_wins, f1_losses),
        },
        "answer_f1_losses_full_disclosure": loss_details,
    }


async def _wait_for_server_health(
    base_url: str, proc: subprocess.Popen[str], log_path: Path, timeout_sec: float = 120.0
) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_sec
    async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
        while time.perf_counter() < deadline:
            if proc.poll() is not None:
                txt = log_path.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"Server exited early ({proc.returncode}):\n{txt[-3000:]}")
            try:
                r = await client.get("/health")
                if r.status_code == 200:
                    return r.json()
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {base_url}/health")


async def run_expanded_benchmark(
    heldout_per_type: int = 15,
    unseen_per_type: int = 25,
    output_json: str = "",
) -> dict[str, Any]:
    t_start = time.perf_counter()
    code_sha256 = compute_code_tree_sha256()
    main_port = find_free_port()
    query_pod_port = find_free_port()
    main_url = f"http://127.0.0.1:{main_port}"
    query_pod_url = f"http://127.0.0.1:{query_pod_port}"

    print("=" * 98)
    print("BLACK-BOX CLI + REST + MCP EXPANDED VALIDATION: HELD-OUT KG + UNSEEN-KB + WARMUP/READYZ + SAGAS")
    print(f"  Frozen src/ SHA-256 : {code_sha256}")
    print(f"  Primary Server      : {main_url} (`kg-fabric serve`, JWT Auth, `{APP_ROLE}` NOBYPASSRLS)")
    print(f"  Query-Only Pod      : {query_pod_url} (`kg-fabric serve --role query --warmup`)")
    print(
        f"  Cohort A (Held-Out) : {2 * heldout_per_type} NEW HotpotQA questions (100% shuffled candidate KG extraction)"
    )
    print(
        f"  Cohort B (Unseen-KB): {2 * unseen_per_type}+ candidate HotpotQA questions in 6 unseen KBs (0% KG extraction!)"
    )
    print("=" * 98)

    # Workstation resource safety caps: 2 CPU threads, single-stream GPU LLM, BELOW_NORMAL OS priority
    for thread_var in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_MAX_THREADS",
    ):
        os.environ[thread_var] = "2"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if sys.platform == "win32":
        try:
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000
            )
        except Exception:
            pass
    popen_extra: dict[str, Any] = {"creationflags": 0x00004000} if sys.platform == "win32" else {}

    py_env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "NUMEXPR_MAX_THREADS": "2",
        "TOKENIZERS_PARALLELISM": "false",
    }
    mig_out = subprocess.check_output(
        [sys.executable, "-m", "enterprise_kg_fabric.cli", "migrate-db", "--app-role", APP_ROLE],
        env={**py_env, "PGVECTOR_DSN": ADMIN_DSN, "KG_FABRIC_APP_ROLE_PASSWORD": APP_PASS},
        text=True,
    ).strip()
    print(f"[Phase 1] CLI `kg-fabric migrate-db` -> {mig_out}")

    import torch  # type: ignore

    torch.set_num_threads(2)
    from sentence_transformers import SentenceTransformer  # type: ignore

    ext_minilm = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    ext_bge = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")

    admin_conn = await asyncpg.connect(ADMIN_DSN)
    created_tables: list[str] = []
    main_proc: subprocess.Popen[str] | None = None
    query_proc: subprocess.Popen[str] | None = None
    main_log = tempfile.NamedTemporaryFile(
        mode="w+", prefix=f"kg_main_{RUN_ID}_", suffix=".log", delete=False, encoding="utf-8"
    )
    query_log = tempfile.NamedTemporaryFile(
        mode="w+", prefix=f"kg_query_{RUN_ID}_", suffix=".log", delete=False, encoding="utf-8"
    )
    sqlite_tmpdir = tempfile.TemporaryDirectory()

    try:
        msm_rows = await admin_conn.fetch(
            "SELECT tablename FROM pg_tables WHERE schemaname='public' AND tablename LIKE 'legacy_msm_%' ORDER BY tablename"
        )
        msm_tables = [str(r["tablename"]) for r in msm_rows]
        if len(msm_tables) < 200:
            raise RuntimeError(f"Expected >= 200 MS MARCO tables, found {len(msm_tables)}")

        raw_rows = fetch_hotpotqa_validation_rows(target_rows=1550)
        all_bridge = [r for r in raw_rows if str(r.get("type", "")).lower() == "bridge"]
        all_comp = [r for r in raw_rows if str(r.get("type", "")).lower() == "comparison"]

        # Skip indices 0..29 (Run 1) so Cohort A & Cohort B are 100% unseen validation rows!
        h_start = 30
        h_end = h_start + heldout_per_type
        heldout_questions = all_bridge[h_start:h_end] + all_comp[h_start:h_end]

        def _collect_articles(q_list: list[dict[str, Any]]) -> tuple[dict[str, str], set[str]]:
            arts: dict[str, str] = {}
            golds: set[str] = set()
            for qr in q_list:
                golds.update(str(t).strip() for t in qr["supporting_facts"]["title"])
                for title, sents in zip(qr["context"]["title"], qr["context"]["sentences"]):
                    tc = str(title).strip()
                    para = " ".join(str(s).strip() for s in sents if str(s).strip())
                    if tc and para and (tc not in arts or len(para) > len(arts[tc])):
                        arts[tc] = para
            return arts, golds

        heldout_articles, heldout_golds = _collect_articles(heldout_questions)

        # Select exactly `unseen_per_type` bridge + `unseen_per_type` comparison questions from offset 100..
        # whose 10 context articles have ZERO overlap with `heldout_articles`!
        unseen_bridge: list[dict[str, Any]] = []
        unseen_comp: list[dict[str, Any]] = []
        for qr in all_bridge[100:]:
            if len(unseen_bridge) >= unseen_per_type:
                break
            titles_q = {str(t).strip() for t in qr["context"]["title"]}
            if titles_q.isdisjoint(heldout_articles.keys()):
                unseen_bridge.append(qr)
        for qr in all_comp[100:]:
            if len(unseen_comp) >= unseen_per_type:
                break
            titles_q = {str(t).strip() for t in qr["context"]["title"]}
            if titles_q.isdisjoint(heldout_articles.keys()):
                unseen_comp.append(qr)
        unseen_questions = unseen_bridge + unseen_comp
        unseen_articles, unseen_golds = _collect_articles(unseen_questions)

        haystack_articles: dict[str, str] = {}
        for qr in raw_rows:
            if len(haystack_articles) >= 400:
                break
            for title, sents in zip(qr["context"]["title"], qr["context"]["sentences"]):
                if len(haystack_articles) >= 400:
                    break
                tc = str(title).strip()
                if not tc or tc in heldout_articles or tc in unseen_articles or tc in haystack_articles:
                    continue
                para = " ".join(str(s).strip() for s in sents if str(s).strip())
                if para:
                    haystack_articles[tc] = para

        doc_id_to_title: dict[str, str] = {}
        heldout_doc_ids: dict[str, str] = {}
        heldout_buckets: dict[str, int] = {}
        for t in heldout_articles:
            did = make_article_doc_id(t, "hpqa")
            doc_id_to_title[did] = t
            heldout_doc_ids[t] = did
            heldout_buckets[t] = zlib.crc32(t.encode("utf-8")) % 12

        unseen_doc_ids: dict[str, str] = {}
        unseen_buckets: dict[str, int] = {}
        for t in unseen_articles:
            did = make_article_doc_id(t, "ukb")
            doc_id_to_title[did] = t
            unseen_doc_ids[t] = did
            unseen_buckets[t] = zlib.crc32(t.encode("utf-8")) % 6

        haystack_doc_ids: dict[str, str] = {}
        haystack_buckets: dict[str, int] = {}
        for t in haystack_articles:
            did = make_article_doc_id(t, "hay")
            doc_id_to_title[did] = t
            haystack_doc_ids[t] = did
            haystack_buckets[t] = zlib.crc32(t.encode("utf-8")) % 2

        print(
            f"[Phase 2] Disjoint cohorts prepared:\n"
            f"  - Cohort A (Held-Out 100% KG-Extracted): {len(heldout_questions)} questions "
            f"({len(heldout_articles)} candidate articles: {len(heldout_golds)} gold + {len(heldout_articles) - len(heldout_golds)} distractors)\n"
            f"  - Cohort B (Unseen-KB 0% KG-Extracted) : {len(unseen_questions)} questions "
            f"({len(unseen_articles)} unseen articles: {len(unseen_golds)} gold + {len(unseen_articles) - len(unseen_golds)} distractors)\n"
            f"  - Vector Haystack (0% KG-Extracted)    : {len(haystack_articles):,} Wiki articles + {len(msm_tables)} MS MARCO HNSW tables (2.10M rows)"
        )

        async def _create_ext_table(tbl: str) -> None:
            created_tables.append(tbl)
            await admin_conn.execute(
                f"""
                CREATE TABLE public."{tbl}" (
                    id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, body TEXT NOT NULL,
                    emb vector(384) NOT NULL, meta JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                GRANT SELECT ON TABLE public."{tbl}" TO "{APP_ROLE}";
                """
            )

        heldout_tbl_by_b: dict[int, str] = {}
        for b_idx in range(4, 12):
            m_tag = "minilm" if b_idx < 8 else "bge"
            tbl = f"legacy_hpqa_{m_tag}_{b_idx:02d}_{RUN_ID}"
            heldout_tbl_by_b[b_idx] = tbl
            await _create_ext_table(tbl)

        unseen_tbl_by_b: dict[int, str] = {}
        for u_idx in range(2, 6):
            m_tag = "minilm" if u_idx < 4 else "bge"
            tbl = f"legacy_ukb_{m_tag}_{u_idx:02d}_{RUN_ID}"
            unseen_tbl_by_b[u_idx] = tbl
            await _create_ext_table(tbl)

        hay_tbl_by_b: dict[int, str] = {}
        for h_idx in range(2):
            m_tag = "minilm" if h_idx == 0 else "bge"
            tbl = f"legacy_hay_{m_tag}_{h_idx:02d}_{RUN_ID}"
            hay_tbl_by_b[h_idx] = tbl
            await _create_ext_table(tbl)

        async def _populate_tables(
            titles: list[str],
            bucket_map: dict[str, int],
            tbl_map: dict[int, str],
            doc_map: dict[str, str],
            text_lookup: dict[str, str],
            b_range: range,
            minilm_cutoff: int,
            minilm_enc: Any,
            bge_enc: Any,
        ) -> int:
            cnt = 0
            for b_i in b_range:
                bt = [t for t in titles if bucket_map[t] == b_i]
                if not bt:
                    continue
                enc = minilm_enc if b_i < minilm_cutoff else bge_enc
                txts = [f"{t}: {text_lookup[t]}" for t in bt]
                vecs = enc.encode(txts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
                rows_ins = [
                    (
                        f"{doc_map[t]}_c0",
                        doc_map[t],
                        body,
                        "[" + ",".join(f"{v:.6f}" for v in vec) + "]",
                        json.dumps({"title": t, "acl_groups": ["public"]}),
                    )
                    for t, body, vec in zip(bt, txts, vecs.tolist())
                ]
                await admin_conn.executemany(
                    f'INSERT INTO public."{tbl_map[b_i]}" (id, doc_id, body, emb, meta) '
                    "VALUES ($1, $2, $3, $4::vector, $5::jsonb) ON CONFLICT (id) DO NOTHING",
                    rows_ins,
                )
                cnt += len(rows_ins)
            return cnt

        t_phys = time.perf_counter()
        heldout_shuffled = list(heldout_articles.keys())
        random.Random(101).shuffle(heldout_shuffled)
        unseen_shuffled = list(unseen_articles.keys())
        random.Random(202).shuffle(unseen_shuffled)

        await _populate_tables(
            heldout_shuffled,
            heldout_buckets,
            heldout_tbl_by_b,
            heldout_doc_ids,
            heldout_articles,
            range(4, 12),
            8,
            ext_minilm,
            ext_bge,
        )
        await _populate_tables(
            unseen_shuffled,
            unseen_buckets,
            unseen_tbl_by_b,
            unseen_doc_ids,
            unseen_articles,
            range(2, 6),
            4,
            ext_minilm,
            ext_bge,
        )
        await _populate_tables(
            list(haystack_articles.keys()),
            haystack_buckets,
            hay_tbl_by_b,
            haystack_doc_ids,
            haystack_articles,
            range(2),
            1,
            ext_minilm,
            ext_bge,
        )
        del ext_minilm, ext_bge
        gc.collect()
        for tbl in created_tables:
            await admin_conn.execute(
                f'CREATE INDEX IF NOT EXISTS "idx_{tbl}_hnsw" ON public."{tbl}" USING hnsw (emb vector_cosine_ops);'
            )
        print(
            f"[Phase 2b] Populated & HNSW-indexed {len(created_tables)} external 384-d tables in {time.perf_counter() - t_phys:.2f}s"
        )

        common_serve_env = {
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
            "KG_FABRIC_LLM_CONCURRENCY": "1",
            "KG_FABRIC_VERIFIER_MODE": "exact",
            "KG_FABRIC_ALLOWED_LEGACY_TABLES": (
                f"public.legacy_msm_*,public.legacy_hpqa_*_{RUN_ID},"
                f"public.legacy_ukb_*_{RUN_ID},public.legacy_hay_*_{RUN_ID}"
            ),
            "KG_FABRIC_EXISTING_KB_STORAGE": "reference",
            "KG_FABRIC_FANOUT_MAX_KBS": "16",
            "KG_FABRIC_FANOUT_CONCURRENCY": "2",
            "KG_FABRIC_DOMAIN_PACK": "unified",
            "KG_FABRIC_MIN_KB_SUPPORT": "1",
            "KG_FABRIC_MIN_CHUNK_SUPPORT": "1",
        }
        main_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "enterprise_kg_fabric.cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(main_port),
            ],
            env=common_serve_env,
            stdout=main_log,
            stderr=subprocess.STDOUT,
            text=True,
            **popen_extra,
        )
        h_main = await _wait_for_server_health(main_url, main_proc, Path(main_log.name))
        print(
            f"[Phase 3] `kg-fabric serve` PID={main_proc.pid} healthy on {main_url} "
            f"(service_role={h_main.get('service_role')}, auth_mode={h_main.get('auth_mode')})"
        )

        exp_ts = int(time.time()) + 21600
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
                "sub": "tenant-admin",
                "tenant_id": T_MAIN,
                "roles": ["admin", "writer", "reader"],
                "acl_groups": ["public", "clinical", "treasury", "secops"],
                "exp": exp_ts,
            },
            JWT_SECRET,
        )
        jwt_public_reader = sign_hs256_jwt(
            {
                "sub": "public-reader",
                "tenant_id": T_MAIN,
                "roles": ["reader"],
                "acl_groups": ["public"],
                "exp": exp_ts,
            },
            JWT_SECRET,
        )

        legacy_col_map = {
            "id_column": "id",
            "doc_id_column": "doc_id",
            "text_column": "body",
            "embedding_column": "emb",
            "metadata_column": "meta",
            "updated_at_column": "updated_at",
        }

        async with (
            httpx.AsyncClient(base_url=main_url, timeout=1800.0) as api_http,
            httpx.AsyncClient(timeout=180.0) as ollama_http,
        ):
            # Phase 4: Seed encyclopedic ontology + 3 enterprise OKF bundles + 6-table SQLite warehouse
            (
                await api_http.post(
                    "/v1/ontology/seed",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={"tenant_id": T_MAIN, "reason": "Encyclopedic seed", **get_general_encyclopedic_seed_payload()},
                )
            ).raise_for_status()

            for b_name, dom_p, acls in [
                ("enterprise_finance", "finance", ["public"]),
                ("financial_risk", "finance/risk/basel", ["treasury"]),
                ("healthcare_clinical", "healthcare/clinical", ["clinical"]),
            ]:
                await mcp_call_tool(
                    api_http,
                    jwt_tenant_admin,
                    "ingest_okf_bundle",
                    {
                        "tenant_id": T_MAIN,
                        "kb_id": f"kb_okf_{b_name}_{RUN_ID}",
                        "domain_path": dom_p,
                        "builtin_bundle": b_name,
                        "default_acl_groups": acls,
                        "stage_as_proposal": False,
                    },
                )

            sqlite_file = Path(sqlite_tmpdir.name) / "enterprise_settlement.sqlite"
            build_sqlite_enterprise_warehouse(sqlite_file)
            conn_id = f"conn_sqlite_{RUN_ID}"
            (
                await api_http.post(
                    "/v1/catalog/connectors",
                    headers={"Authorization": f"Bearer {jwt_platform_admin}"},
                    json={
                        "tenant_id": T_MAIN,
                        "connector_id": conn_id,
                        "kb_id": f"kb_wh_sqlite_{RUN_ID}",
                        "platform": "sqlite",
                        "sqlite_path": str(sqlite_file),
                        "induce_domain_ontology": True,
                        "default_acl_groups": ["public"],
                    },
                )
            ).raise_for_status()
            (
                await api_http.post(
                    f"/v1/catalog/connectors/{conn_id}/sync",
                    params={"tenant_id": T_MAIN, "auto_build_graph": "true"},
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                )
            ).raise_for_status()

            # Live 50-query (25 paraphrase pairs) Router Evaluation over REST against populated enterprise TBox!
            router_eval_res = await api_http.post(
                "/v1/eval/router",
                headers={"Authorization": f"Bearer {jwt_public_reader}"},
                json={"tenant_id": T_MAIN, "min_confidence": 0.60},
            )
            router_eval_res.raise_for_status()
            router_eval_report = router_eval_res.json()
            print(
                f"[Phase 4] Live Router 50-Query Paraphrase Eval (`POST /v1/eval/router`): "
                f"accuracy={router_eval_report['accuracy']:.1%}, macro_f1={router_eval_report['macro_f1']:.4f}, "
                f"paraphrase_consistency={router_eval_report['paraphrase_consistency_rate']:.1%}"
            )

            # Phase 5: Register 12 Held-Out KBs (`kb_heldout_00..11`), ingest Managed buckets 0..3,
            # and run live `qwen3:8b` KG extraction with durable Sagas + Idempotency Keys!
            heldout_kb_ids: list[str] = []
            heldout_regs: list[dict[str, Any]] = []
            for b_idx in range(12):
                kid = f"kb_heldout_{b_idx:02d}_{RUN_ID}"
                heldout_kb_ids.append(kid)
                if b_idx < 4:
                    heldout_regs.append(
                        {
                            "kb_id": kid,
                            "tenant_id": T_MAIN,
                            "domain_tag": HPQA_SUBDOMAINS[b_idx],
                            "source_type": "MANAGED_RAW_DOC_KB",
                            "table_name": f"pgvec_raw_{kid}",
                            "embedding_dim": 768,
                            "embedding_model_id": "nomic-embed-text",
                        }
                    )
                else:
                    heldout_regs.append(
                        {
                            "kb_id": kid,
                            "tenant_id": T_MAIN,
                            "domain_tag": HPQA_SUBDOMAINS[b_idx],
                            "source_type": "EXISTING_PGVECTOR_KB",
                            "schema_name": "public",
                            "table_name": heldout_tbl_by_b[b_idx],
                            "embedding_dim": 384,
                            "embedding_model_id": "all-MiniLM-L6-v2" if b_idx < 8 else "bge-small-en-v1.5",
                            "column_mapping": legacy_col_map,
                        }
                    )
            await mcp_call_tool(
                api_http,
                jwt_platform_admin,
                "register_vector_kbs",
                {"registrations": heldout_regs, "sync_legacy": True},
            )
            managed_heldout_docs = [
                {
                    "doc_id": heldout_doc_ids[t],
                    "kb_id": heldout_kb_ids[heldout_buckets[t]],
                    "tenant_id": T_MAIN,
                    "domain_tag": HPQA_SUBDOMAINS[heldout_buckets[t]],
                    "title": t,
                    "acl_groups": ["public"],
                    "content": f"{t}: {heldout_articles[t]}",
                }
                for t in heldout_shuffled
                if heldout_buckets[t] < 4
            ]
            (
                await api_http.post(
                    "/v1/documents/ingest",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={"documents": managed_heldout_docs, "native_kb_dim": 768},
                )
            ).raise_for_status()

            t_kg0 = time.perf_counter()
            print(
                f"[Phase 5] Running live `{OLLAMA_LLM}` KG extraction with durable Sagas across "
                f"{len(heldout_articles)} shuffled Cohort-A candidate articles..."
            )
            heldout_extracted_chunks = 0
            first_batch_idem_key = f"idem_heldout_b0_{RUN_ID}"
            last_kg_rep: dict[str, Any] = {}
            for b_start in range(0, 12, 2):
                batch_kbs = heldout_kb_ids[b_start : b_start + 2]
                idem_key = first_batch_idem_key if b_start == 0 else f"idem_heldout_b{b_start}_{RUN_ID}"
                tb0 = time.perf_counter()
                rep_b = await mcp_call_tool(
                    api_http,
                    jwt_tenant_admin,
                    "build_or_update_knowledge_graph",
                    {
                        "tenant_id": T_MAIN,
                        "incremental": True,
                        "validate_shacl": True,
                        "allow_dynamic_emergent": True,
                        "kb_ids": batch_kbs,
                        "idempotency_key": idem_key,
                    },
                    req_id=200 + b_start,
                )
                heldout_extracted_chunks += int(rep_b["delta_chunks_extracted"])
                last_kg_rep = rep_b
                print(
                    f"    Saga {rep_b.get('saga_id')} ({batch_kbs[0]}, {batch_kbs[1]}): "
                    f"+{rep_b['delta_chunks_extracted']} chunks -> {rep_b['canonical_entities_after_er']} entities / "
                    f"{rep_b['active_edges_upserted']} edges ({time.perf_counter() - tb0:.1f}s)"
                )

            (
                await api_http.post(
                    "/v1/graph/communities/refresh",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={"tenant_id": T_MAIN},
                )
            ).raise_for_status()
            kg_build_sec = round(time.perf_counter() - t_kg0, 2)

            # Verify Live Saga Durability, Idempotency Hit & Decoupled Ontology Compatibility over REST!
            t_idem0 = time.perf_counter()
            idem_replay = (
                await api_http.post(
                    "/v1/graph/build",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={
                        "tenant_id": T_MAIN,
                        "kb_ids": heldout_kb_ids[:2],
                        "idempotency_key": first_batch_idem_key,
                    },
                )
            )
            idem_replay.raise_for_status()
            idem_replay_ms = round((time.perf_counter() - t_idem0) * 1000.0, 2)
            idem_body = idem_replay.json()
            assert idem_body["idempotency_hit"] is True, f"Expected idempotency_hit=True: {idem_body}"

            sagas_list = (
                await api_http.get(
                    "/v1/graph/sagas",
                    params={"tenant_id": T_MAIN, "stages": "COMPLETED"},
                    headers={"Authorization": f"Bearer {jwt_public_reader}"},
                )
            ).json()
            reconcile_clean = (
                await api_http.post(
                    "/v1/graph/sagas/reconcile",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={"tenant_id": T_MAIN, "stale_timeout_sec": 60.0},
                )
            ).json()

            # Verify Compatible Ontology Promotion (`COMPATIBLE_NO_REBUILD`, 0 watermarks invalidated!)
            prom_res = (
                await api_http.post(
                    "/v1/ontology/promote",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={"tenant_id": T_MAIN, "min_confidence": 0.75},
                )
            ).json()
            assert prom_res["watermarks_invalidated"] == 0

            # Verify Additive Ontology Seed (`ADDITIVE_TARGETED`) invalidates ONLY matching chunks, NOT all 12 KBs!
            add_seed_res = (
                await api_http.post(
                    "/v1/ontology/seed",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={
                        "tenant_id": T_MAIN,
                        "reason": "Targeted additive schema evolution check",
                        "classes": [
                            {
                                "class_name": "SovereignClearingMandate",
                                "upper_category": "p:PolicyOrStandard",
                                "domain_path": "finance/clearing",
                                "synonyms": ["sovereign clearing mandate xyz99"],
                            }
                        ],
                    },
                )
            ).json()
            noop_inc_after_seed = (
                await api_http.post(
                    "/v1/graph/build",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={"tenant_id": T_MAIN, "incremental": True, "kb_ids": heldout_kb_ids},
                )
            ).json()
            print(
                f"[Phase 5b] Saga & Compatibility Verified: completed_sagas={len(sagas_list)}, "
                f"idempotency_replay={idem_replay_ms:.1f}ms (hit={idem_body['idempotency_hit']}), "
                f"promote_invalidated={prom_res['watermarks_invalidated']}, "
                f"additive_seed_mode={add_seed_res['compatibility_mode']} "
                f"(re-extracted after TBox version bump = {noop_inc_after_seed['delta_chunks_extracted']}/{noop_inc_after_seed['total_chunks_inspected']})"
            )

            # Verify live `held` fact quarantine & universal graph exports (`jsonld` + `mermaid`) over REST!
            held_facts_list = (
                await api_http.get(
                    "/v1/graph/held-facts",
                    params={"tenant_id": T_MAIN, "limit": 200},
                    headers={"Authorization": f"Bearer {jwt_public_reader}"},
                )
            ).json()
            export_jsonld_resp = await api_http.get(
                "/v1/graph/export",
                params={"tenant_id": T_MAIN, "format": "jsonld", "domain_prefix": "finance"},
                headers={"Authorization": f"Bearer {jwt_public_reader}"},
            )
            export_jsonld_resp.raise_for_status()
            export_mermaid_resp = await api_http.get(
                "/v1/graph/export",
                params={"tenant_id": T_MAIN, "format": "mermaid", "domain_prefix": "finance"},
                headers={"Authorization": f"Bearer {jwt_public_reader}"},
            )
            export_mermaid_resp.raise_for_status()
            assert "@context" in export_jsonld_resp.json()
            assert export_mermaid_resp.text.startswith("flowchart LR")
            print(
                f"[Phase 5c] Live Quote-Verifier & Universal Exports Verified: "
                f"held_facts_quarantined={len(held_facts_list)}, "
                f"jsonld_nodes={len(export_jsonld_resp.json().get('@graph', []))}, "
                f"mermaid_chars={len(export_mermaid_resp.text)}"
            )

            # Phase 6: Federate Cohort B Unseen KBs (`kb_unseen_00..05` — ZERO KG EXTRACTION!)
            # + Background Wikipedia Haystack + All 233 Physical MS MARCO HNSW Tables (`2.12M` Passages)!
            unseen_kb_ids: list[str] = []
            unseen_regs: list[dict[str, Any]] = []
            for u_idx in range(6):
                ukid = f"kb_unseen_{u_idx:02d}_{RUN_ID}"
                unseen_kb_ids.append(ukid)
                if u_idx < 2:
                    unseen_regs.append(
                        {
                            "kb_id": ukid,
                            "tenant_id": T_MAIN,
                            "domain_tag": UNSEEN_SUBDOMAINS[u_idx],
                            "source_type": "MANAGED_RAW_DOC_KB",
                            "table_name": f"pgvec_raw_{ukid}",
                            "embedding_dim": 768,
                            "embedding_model_id": "nomic-embed-text",
                        }
                    )
                else:
                    unseen_regs.append(
                        {
                            "kb_id": ukid,
                            "tenant_id": T_MAIN,
                            "domain_tag": UNSEEN_SUBDOMAINS[u_idx],
                            "source_type": "EXISTING_PGVECTOR_KB",
                            "schema_name": "public",
                            "table_name": unseen_tbl_by_b[u_idx],
                            "embedding_dim": 384,
                            "embedding_model_id": "all-MiniLM-L6-v2" if u_idx < 4 else "bge-small-en-v1.5",
                            "column_mapping": legacy_col_map,
                        }
                    )

            hay_regs = [
                {
                    "kb_id": f"kb_hay_ext_{h_i:02d}_{RUN_ID}",
                    "tenant_id": T_MAIN,
                    "domain_tag": f"web_archive/wiki/ext_{h_i}",
                    "source_type": "EXISTING_PGVECTOR_KB",
                    "schema_name": "public",
                    "table_name": hay_tbl_by_b[h_i],
                    "embedding_dim": 384,
                    "embedding_model_id": "all-MiniLM-L6-v2" if h_i == 0 else "bge-small-en-v1.5",
                    "column_mapping": legacy_col_map,
                }
                for h_i in range(2)
            ]
            await mcp_call_tool(
                api_http,
                jwt_platform_admin,
                "register_vector_kbs",
                {"registrations": [*unseen_regs, *hay_regs], "sync_legacy": True},
            )
            managed_unseen_docs = [
                {
                    "doc_id": unseen_doc_ids[t],
                    "kb_id": unseen_kb_ids[unseen_buckets[t]],
                    "tenant_id": T_MAIN,
                    "domain_tag": UNSEEN_SUBDOMAINS[unseen_buckets[t]],
                    "title": t,
                    "acl_groups": ["public"],
                    "content": f"{t}: {unseen_articles[t]}",
                }
                for t in unseen_shuffled
                if unseen_buckets[t] < 2
            ]
            (
                await api_http.post(
                    "/v1/documents/ingest",
                    headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                    json={"documents": managed_unseen_docs, "native_kb_dim": 768},
                )
            ).raise_for_status()

            # Register & Reference-Sync all 233 MS MARCO HNSW tables (2,102,417 passages)
            t_msm0 = time.perf_counter()
            msm_regs = [
                {
                    "kb_id": f"kb_msm_{idx_t:03d}_{RUN_ID}",
                    "tenant_id": T_MAIN,
                    "domain_tag": ARCHIVE_SUBDOMAINS[idx_t % len(ARCHIVE_SUBDOMAINS)],
                    "source_type": "EXISTING_PGVECTOR_KB",
                    "schema_name": "public",
                    "table_name": t_name,
                    "embedding_dim": 384,
                    "embedding_model_id": "bge-small-en-v1.5" if "_b" in t_name else "all-MiniLM-L6-v2",
                    "column_mapping": legacy_col_map,
                }
                for idx_t, t_name in enumerate(msm_tables)
            ]
            msm_synced = 0
            for start in range(0, len(msm_regs), 25):
                ro = await mcp_call_tool(
                    api_http,
                    jwt_platform_admin,
                    "register_vector_kbs",
                    {"registrations": msm_regs[start : start + 25], "sync_legacy": True},
                    req_id=400 + start,
                )
                msm_synced += int(ro.get("chunks_synced", 0))
            msm_sec = round(time.perf_counter() - t_msm0, 2)
            print(
                f"[Phase 6a] Federated {len(msm_tables)} MS MARCO tables ({msm_synced:,} pointers) + "
                f"6 Unseen KBs ({len(unseen_articles)} articles, 0% KG) + 2 Wiki Haystack KBs in {msm_sec:.2f}s"
            )

            # Build Neo4j `:ChunkCluster` topic centroids across all 2.12M passages AND measure immediate
            # post-rebuild `discover_knowledge` latency (verifying in-memory `_prime_cluster_cache` fix!)
            t_cl0 = time.perf_counter()
            cl_res = await api_http.post(
                "/v1/clusters/rebuild",
                headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                json={"tenant_id": T_MAIN, "target_cluster_size": 100, "summarize_with_llm": False},
            )
            cl_res.raise_for_status()
            cl_rep = cl_res.json()
            cluster_sec = round(time.perf_counter() - t_cl0, 2)

            t_post_cl_disc = time.perf_counter()
            await mcp_call_tool(
                api_http,
                jwt_public_reader,
                "discover_knowledge",
                {"tenant_id": T_MAIN, "query": "cross-border payment corridor settlement", "top_k": 5},
                req_id=501,
            )
            first_query_after_cluster_rebuild_ms = round(
                (time.perf_counter() - t_post_cl_disc) * 1000.0, 2
            )
            print(
                f"[Phase 6b] Clustered {cl_rep['chunks_clustered']:,} passages into {cl_rep['clusters_built']:,} "
                f"Neo4j `:ChunkCluster`s in {cluster_sec:.2f}s | First `discover_knowledge` right after rebuild = "
                f"{first_query_after_cluster_rebuild_ms:.1f}ms (was 40,320.6ms before cache priming!)"
            )

        # Record main_proc memory & terminate BEFORE launching query_proc so only ONE server holds PyTorch/clusters in RAM!
        main_rss_mb, main_peak_mb = get_process_memory_mb(main_proc.pid)
        if main_proc.poll() is None:
            main_proc.terminate()
            try:
                main_proc.wait(timeout=15)
            except Exception:
                main_proc.kill()
        gc.collect()

        # Phase 7: Launch a FRESH Role-Scoped Query Microservice Pod (`kg-fabric serve --role query --warmup`)
        # to prove startup `--warmup` + `/readyz` + bounded-context route isolation + sub-2.5s first query!
        t_qpod_boot = time.perf_counter()
        query_pod_env = {
            **common_serve_env,
            "KG_FABRIC_WARMUP_TENANTS": T_MAIN,
        }
        query_proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "enterprise_kg_fabric.cli",
                "serve",
                "--host",
                "127.0.0.1",
                "--port",
                str(query_pod_port),
                "--role",
                "query",
                "--warmup",
            ],
            env=query_pod_env,
            stdout=query_log,
            stderr=subprocess.STDOUT,
            text=True,
            **popen_extra,
        )
        qpod_health = await _wait_for_server_health(
            query_pod_url, query_proc, Path(query_log.name), timeout_sec=180.0
        )
        qpod_boot_and_warmup_sec = round(time.perf_counter() - t_qpod_boot, 2)

        async with (
            httpx.AsyncClient(base_url=query_pod_url, timeout=1800.0) as qpod_http,
            httpx.AsyncClient(timeout=180.0) as ollama_http,
        ):
            readyz_res = await qpod_http.get("/readyz")
            assert readyz_res.status_code == 200, f"Expected /readyz 200, got {readyz_res.status_code}: {readyz_res.text}"
            readyz_body = readyz_res.json()
            assert readyz_body["ready"] is True and readyz_body["service_role"] == "query"
            assert readyz_body["cached_clusters_total"] >= 20000

            # Verify Ingestion/Governance endpoints are NOT mounted on `--role query` pod (404)
            r_no_build = await qpod_http.post(
                "/v1/graph/build",
                headers={"Authorization": f"Bearer {jwt_tenant_admin}"},
                json={"tenant_id": T_MAIN},
            )
            r_no_tbox = await qpod_http.get(
                "/v1/ontology/tbox",
                params={"tenant_id": T_MAIN},
                headers={"Authorization": f"Bearer {jwt_public_reader}"},
            )
            assert r_no_build.status_code == 404 and r_no_tbox.status_code == 404

            # Measure VERY FIRST USER QUERY on freshly booted `--role query --warmup` pod right after `/readyz == 200`!
            t_first_q = time.perf_counter()
            first_disc = await mcp_call_tool(
                qpod_http,
                jwt_public_reader,
                "discover_knowledge",
                {"tenant_id": T_MAIN, "query": "cross-border payment corridor settlement failover", "top_k": 5},
                req_id=600,
            )
            first_query_after_readyz_ms = round((time.perf_counter() - t_first_q) * 1000.0, 2)
            assert len(first_disc.get("topics", [])) > 0
            print(
                f"[Phase 7] Dedicated `--role query --warmup` Pod ready in {qpod_boot_and_warmup_sec:.2f}s | "
                f"`GET /readyz` -> 200 ({readyz_body['cached_clusters_total']:,} clusters cached) | "
                f"First query on fresh pod = {first_query_after_readyz_ms:.1f}ms (vs 40,320.6ms cold without warmup!)"
            )

            # Phase 8: Evaluate Cohort A — Held-Out Multi-Hop Graph-Enriched Validation (`n = 30`) on `--role query` pod!
            print(
                f"\n[Phase 8] Evaluating Cohort A (Held-Out Graph-Enriched, n={len(heldout_questions)}) "
                f"via MCP on `--role query` pod..."
            )
            heldout_records: list[dict[str, Any]] = []
            for qi, q_row in enumerate(heldout_questions, start=1):
                q_txt = str(q_row["question"]).strip()
                gold_ans = str(q_row["answer"]).strip()
                q_type = str(q_row["type"]).strip().lower()
                gold_titles = sorted({str(t).strip() for t in q_row["supporting_facts"]["title"]})

                tv0 = time.perf_counter()
                v_out = await mcp_call_tool(
                    qpod_http,
                    jwt_public_reader,
                    "search_vector_chunks",
                    {"tenant_id": T_MAIN, "query": q_txt, "top_k": 5},
                    req_id=1000 + qi,
                )
                v_ms = round((time.perf_counter() - tv0) * 1000.0, 2)
                v_chunks = list(v_out.get("chunks") or [])
                v_titles = [_extract_title_from_chunk(c, doc_id_to_title) for c in v_chunks[:5]]
                v_sup_rec = len(set(gold_titles) & set(v_titles)) / max(len(gold_titles), 1)
                v_sup_em = 1 if set(gold_titles).issubset(set(v_titles)) else 0
                v_pred = await generate_qa_short_answer_ollama(ollama_http, q_txt, v_chunks, None)
                v_f1, _, _ = hotpot_f1_score(v_pred, gold_ans)
                v_em = hotpot_exact_match_score(v_pred, gold_ans)

                tg0 = time.perf_counter()
                g_out = await mcp_call_tool(
                    qpod_http,
                    jwt_public_reader,
                    "query_hybrid_graph_rag",
                    {
                        "tenant_id": T_MAIN,
                        "query": q_txt,
                        "top_k_chunks": 5,
                        "max_graph_hops": 2,
                        "use_adaptive_routing": False,
                        "synthesize_with_llm": False,
                    },
                    req_id=2000 + qi,
                )
                g_ms = round((time.perf_counter() - tg0) * 1000.0, 2)
                g_chunks = list(g_out.get("chunk_contexts") or [])
                g_facts = list(g_out.get("graph_facts") or [])
                g_titles = [_extract_title_from_chunk(c, doc_id_to_title) for c in g_chunks[:5]]
                g_sup_rec = len(set(gold_titles) & set(g_titles)) / max(len(gold_titles), 1)
                g_sup_em = 1 if set(gold_titles).issubset(set(g_titles)) else 0
                g_pred = await generate_qa_short_answer_ollama(ollama_http, q_txt, g_chunks, g_facts)
                g_f1, _, _ = hotpot_f1_score(g_pred, gold_ans)
                g_em = hotpot_exact_match_score(g_pred, gold_ans)

                heldout_records.append(
                    {
                        "question": q_txt,
                        "type": q_type,
                        "gold_answer": gold_ans,
                        "gold_titles": gold_titles,
                        "vector_only": {
                            "sup_recall": v_sup_rec,
                            "sup_em": v_sup_em,
                            "pred": v_pred,
                            "ans_em": v_em,
                            "ans_f1": v_f1,
                            "latency_ms": v_ms,
                        },
                        "hybrid_graphrag": {
                            "sup_recall": g_sup_rec,
                            "sup_em": g_sup_em,
                            "pred": g_pred,
                            "ans_em": g_em,
                            "ans_f1": g_f1,
                            "latency_ms": g_ms,
                            "route_taken": g_out.get("route_taken"),
                        },
                    }
                )
                if qi % 10 == 0 or qi == len(heldout_questions):
                    print(
                        f"    [Cohort A {qi:02d}/{len(heldout_questions)}] "
                        f"Vec SupEM={sum(r['vector_only']['sup_em'] for r in heldout_records)/qi:.1%} -> "
                        f"GraphRAG SupEM={sum(r['hybrid_graphrag']['sup_em'] for r in heldout_records)/qi:.1%} | "
                        f"Vec F1={sum(r['vector_only']['ans_f1'] for r in heldout_records)/qi:.3f} -> "
                        f"GraphRAG F1={sum(r['hybrid_graphrag']['ans_f1'] for r in heldout_records)/qi:.3f}"
                    )

            cohort_a_summary = _summarize_paired_cohort(
                heldout_records, "vector_only", "hybrid_graphrag"
            )

            # Phase 9: Evaluate Cohort B — Unseen-KB / Zero-KG Federated Non-Regression (`n = 50`)!
            # Tests all 3 arms across the 2.12M-passage estate (without kb_filter, so all 258 KBs + active KG compete!)
            print(
                f"\n[Phase 9] Evaluating Cohort B (Unseen-KB 0% KG-Extracted, n={len(unseen_questions)}) "
                f"across ALL 258 KBs (2.12M passages + active unrelated KG)..."
            )
            unseen_records: list[dict[str, Any]] = []
            adaptive_route_counts: dict[str, int] = collections.Counter()
            for ui, q_row in enumerate(unseen_questions, start=1):
                q_txt = str(q_row["question"]).strip()
                gold_ans = str(q_row["answer"]).strip()
                q_type = str(q_row["type"]).strip().lower()
                gold_titles = sorted({str(t).strip() for t in q_row["supporting_facts"]["title"]})

                # Arm 1: Pure Federated Multi-Model Vector Search
                tv0 = time.perf_counter()
                v_out = await mcp_call_tool(
                    qpod_http,
                    jwt_public_reader,
                    "search_vector_chunks",
                    {"tenant_id": T_MAIN, "query": q_txt, "top_k": 5},
                    req_id=3000 + ui,
                )
                v_ms = round((time.perf_counter() - tv0) * 1000.0, 2)
                v_chunks = list(v_out.get("chunks") or [])
                v_titles = [_extract_title_from_chunk(c, doc_id_to_title) for c in v_chunks[:5]]
                v_sup_rec = len(set(gold_titles) & set(v_titles)) / max(len(gold_titles), 1)
                v_sup_em = 1 if set(gold_titles).issubset(set(v_titles)) else 0
                v_pred = await generate_qa_short_answer_ollama(ollama_http, q_txt, v_chunks, None)
                v_f1, _, _ = hotpot_f1_score(v_pred, gold_ans)
                v_em = hotpot_exact_match_score(v_pred, gold_ans)

                # Arm 2: Hybrid GraphRAG (forced LOCAL_MULTIHOP_PPR against unrelated active KG)
                tp0 = time.perf_counter()
                p_out = await mcp_call_tool(
                    qpod_http,
                    jwt_public_reader,
                    "query_hybrid_graph_rag",
                    {
                        "tenant_id": T_MAIN,
                        "query": q_txt,
                        "top_k_chunks": 5,
                        "max_graph_hops": 2,
                        "use_adaptive_routing": False,
                        "synthesize_with_llm": False,
                    },
                    req_id=4000 + ui,
                )
                p_ms = round((time.perf_counter() - tp0) * 1000.0, 2)
                p_chunks = list(p_out.get("chunk_contexts") or [])
                p_facts = list(p_out.get("graph_facts") or [])
                p_titles = [_extract_title_from_chunk(c, doc_id_to_title) for c in p_chunks[:5]]
                p_sup_rec = len(set(gold_titles) & set(p_titles)) / max(len(gold_titles), 1)
                p_sup_em = 1 if set(gold_titles).issubset(set(p_titles)) else 0
                p_pred = await generate_qa_short_answer_ollama(ollama_http, q_txt, p_chunks, p_facts)
                p_f1, _, _ = hotpot_f1_score(p_pred, gold_ans)
                p_em = hotpot_exact_match_score(p_pred, gold_ans)

                # Arm 3: Hybrid GraphRAG (Adaptive Confidence-Gated Routing enabled!)
                ta0 = time.perf_counter()
                a_out = await mcp_call_tool(
                    qpod_http,
                    jwt_public_reader,
                    "query_hybrid_graph_rag",
                    {
                        "tenant_id": T_MAIN,
                        "query": q_txt,
                        "top_k_chunks": 5,
                        "max_graph_hops": 2,
                        "use_adaptive_routing": True,
                        "synthesize_with_llm": False,
                    },
                    req_id=5000 + ui,
                )
                a_ms = round((time.perf_counter() - ta0) * 1000.0, 2)
                a_chunks = list(a_out.get("chunk_contexts") or [])
                a_facts = list(a_out.get("graph_facts") or [])
                a_route = str(a_out.get("route_taken") or "")
                adaptive_route_counts[a_route] += 1
                a_titles = [_extract_title_from_chunk(c, doc_id_to_title) for c in a_chunks[:5]]
                a_sup_rec = len(set(gold_titles) & set(a_titles)) / max(len(gold_titles), 1)
                a_sup_em = 1 if set(gold_titles).issubset(set(a_titles)) else 0
                # Reuse QA call if identical top-5 chunks & 0 graph facts to avoid redundant deterministic temperature-0 LLM wait
                if [c.get("chunk_id") for c in a_chunks[:5]] == [c.get("chunk_id") for c in v_chunks[:5]] and not a_facts:
                    a_pred, a_f1, a_em = v_pred, v_f1, v_em
                elif [c.get("chunk_id") for c in a_chunks[:5]] == [c.get("chunk_id") for c in p_chunks[:5]] and len(a_facts) == len(p_facts):
                    a_pred, a_f1, a_em = p_pred, p_f1, p_em
                else:
                    a_pred = await generate_qa_short_answer_ollama(ollama_http, q_txt, a_chunks, a_facts)
                    a_f1, _, _ = hotpot_f1_score(a_pred, gold_ans)
                    a_em = hotpot_exact_match_score(a_pred, gold_ans)

                unseen_records.append(
                    {
                        "question": q_txt,
                        "type": q_type,
                        "gold_answer": gold_ans,
                        "gold_titles": gold_titles,
                        "vector_only": {
                            "sup_recall": v_sup_rec,
                            "sup_em": v_sup_em,
                            "pred": v_pred,
                            "ans_em": v_em,
                            "ans_f1": v_f1,
                            "latency_ms": v_ms,
                        },
                        "graphrag_forced_ppr": {
                            "sup_recall": p_sup_rec,
                            "sup_em": p_sup_em,
                            "pred": p_pred,
                            "ans_em": p_em,
                            "ans_f1": p_f1,
                            "latency_ms": p_ms,
                            "route_taken": p_out.get("route_taken"),
                            "unrelated_facts_injected": len(p_facts),
                        },
                        "graphrag_adaptive": {
                            "sup_recall": a_sup_rec,
                            "sup_em": a_sup_em,
                            "pred": a_pred,
                            "ans_em": a_em,
                            "ans_f1": a_f1,
                            "latency_ms": a_ms,
                            "route_taken": a_route,
                            "route_explanation": a_out.get("route_explanation"),
                            "unrelated_facts_injected": len(a_facts),
                        },
                    }
                )
                if ui % 10 == 0 or ui == len(unseen_questions):
                    print(
                        f"    [Cohort B Unseen-KB {ui:02d}/{len(unseen_questions)}] "
                        f"Vec Rec@5={sum(r['vector_only']['sup_recall'] for r in unseen_records)/ui:.1%} | "
                        f"ForcedPPR Rec@5={sum(r['graphrag_forced_ppr']['sup_recall'] for r in unseen_records)/ui:.1%} | "
                        f"Adaptive Rec@5={sum(r['graphrag_adaptive']['sup_recall'] for r in unseen_records)/ui:.1%} | "
                        f"Vec F1={sum(r['vector_only']['ans_f1'] for r in unseen_records)/ui:.3f} vs "
                        f"Adaptive F1={sum(r['graphrag_adaptive']['ans_f1'] for r in unseen_records)/ui:.3f}"
                    )

            cohort_b_forced_vs_vec = _summarize_paired_cohort(
                unseen_records, "vector_only", "graphrag_forced_ppr"
            )
            cohort_b_adaptive_vs_vec = _summarize_paired_cohort(
                unseen_records, "vector_only", "graphrag_adaptive"
            )

            # Exercise remaining routes (`GLOBAL_SENSEMAKING`, `STRUCTURED_AGGREGATION`, `HYBRID_DRIFT`)
            # on the Query Pod so all 7 route latency budgets have live measured telemetry!
            for probe_q in [
                "Summarize the top 5 systemic risks across all enterprise domains",
                "How many payment corridors are governed by legal entities?",
                "Across all enterprise ecosystems and overall themes, how is prod.payments.corridors connected?",
            ]:
                await mcp_call_tool(
                    qpod_http,
                    jwt_public_reader,
                    "query_hybrid_graph_rag",
                    {
                        "tenant_id": T_MAIN,
                        "query": probe_q,
                        "top_k_chunks": 5,
                        "use_adaptive_routing": True,
                        "synthesize_with_llm": False,
                    },
                    req_id=6100,
                )

            qpod_metrics = (
                await qpod_http.get(
                    "/v1/metrics",
                    headers={"Authorization": f"Bearer {jwt_platform_admin}"},
                )
            ).json()
            qpod_prom_text = (
                await qpod_http.get(
                    "/metrics",
                    headers={"Authorization": f"Bearer {jwt_platform_admin}"},
                )
            ).text

        storage_row = await admin_conn.fetchrow(
            """
            SELECT
                round(sum(CASE WHEN c.relname LIKE 'legacy_%'
                               THEN pg_total_relation_size(c.oid) ELSE 0 END) / 1048576.0, 2) AS legacy_mb,
                round(sum(CASE WHEN c.relname IN (
                                   'unified_rag_chunks', 'canonical_entity_embeddings',
                                   'kb_federation_registry', 'kb_ingestion_watermarks',
                                   'enterprise_tbox_registry', 'kg_community_summaries', 'kg_build_sagas'
                               )
                               THEN pg_total_relation_size(c.oid) ELSE 0 END) / 1048576.0, 2) AS fabric_mb
            FROM pg_class c
            JOIN pg_namespace n ON n.oid = c.relnamespace
            WHERE n.nspname = 'public' AND c.relkind = 'r'
            """
        )
        tenant_row_counts = await admin_conn.fetchrow(
            """
            SELECT
                count(*) AS total_rows,
                count(*) FILTER (WHERE canonical_embedding IS NULL) AS pointer_rows,
                count(*) FILTER (WHERE canonical_embedding IS NOT NULL) AS managed_rows
            FROM unified_rag_chunks
            WHERE tenant_id = $1
            """,
            T_MAIN,
        )

        qpod_rss_mb, qpod_peak_mb = get_process_memory_mb(query_proc.pid)

        final_report = {
            "benchmark_name": "blackbox_expanded_heldout_unseen_kb_warmup_and_saga_benchmark",
            "frozen_src_sha256": code_sha256,
            "run_id": RUN_ID,
            "tenant_id": T_MAIN,
            "total_wall_clock_sec": round(time.perf_counter() - t_start, 2),
            "estate_scale": {
                "legacy_pgvector_tables_mb": float(storage_row["legacy_mb"]),
                "fabric_control_tables_mb": float(storage_row["fabric_mb"]),
                "total_active_postgres_gb": round(
                    (float(storage_row["legacy_mb"]) + float(storage_row["fabric_mb"])) / 1024.0, 3
                ),
                "tenant_total_passages": int(tenant_row_counts["total_rows"]),
                "tenant_reference_pointer_rows": int(tenant_row_counts["pointer_rows"]),
                "tenant_managed_rows": int(tenant_row_counts["managed_rows"]),
                "heldout_graph_extracted_chunks": heldout_extracted_chunks,
                "unseen_kb_articles_zero_kg": len(unseen_articles),
                "neo4j_clusters_built": cl_rep["clusters_built"],
                "canonical_entities_total": last_kg_rep.get("canonical_entities_after_er", 0),
                "active_edges_total": last_kg_rep.get("active_edges_upserted", 0),
                "kg_extraction_sec": kg_build_sec,
                "msmarco_reference_sync_sec": msm_sec,
                "cluster_rebuild_sec": cluster_sec,
            },
            "operational_readiness_and_latency": {
                "first_query_after_cluster_rebuild_ms": first_query_after_cluster_rebuild_ms,
                "dedicated_query_pod_boot_and_warmup_sec": qpod_boot_and_warmup_sec,
                "readyz_status": readyz_body,
                "first_query_on_fresh_warmed_query_pod_ms": first_query_after_readyz_ms,
                "previous_unwarmed_cold_first_query_ms_baseline": 40320.6,
                "cold_start_speedup_factor": round(
                    40320.6 / max(first_query_after_readyz_ms, 1.0), 2
                ),
                "role_isolation_verified": {
                    "query_pod_role": qpod_health.get("service_role"),
                    "graph_build_on_query_pod_http_status": r_no_build.status_code,
                    "ontology_tbox_on_query_pod_http_status": r_no_tbox.status_code,
                },
                "route_latency_stats": qpod_metrics.get("route_latency_stats", {}),
                "prometheus_ready_exported": "kg_fabric_ready 1" in qpod_prom_text,
                "main_server_memory_mb": {"rss": main_rss_mb, "peak": main_peak_mb},
                "query_pod_memory_mb": {"rss": qpod_rss_mb, "peak": qpod_peak_mb},
            },
            "saga_and_ontology_compatibility": {
                "completed_sagas_count": len(sagas_list),
                "reconcile_clean_check": reconcile_clean,
                "idempotency_key_replay_ms": idem_replay_ms,
                "idempotency_hit": idem_body["idempotency_hit"],
                "promote_compatibility_mode": prom_res.get("compatibility_mode"),
                "promote_watermarks_invalidated": prom_res.get("watermarks_invalidated"),
                "additive_seed_compatibility_mode": add_seed_res.get("compatibility_mode"),
                "additive_seed_schema_epoch": add_seed_res.get("extraction_schema_epoch"),
                "additive_seed_watermarks_invalidated": add_seed_res.get("watermarks_invalidated"),
                "heldout_chunks_reextracted_after_unrelated_additive_seed": noop_inc_after_seed.get(
                    "delta_chunks_extracted"
                ),
                "held_facts_quarantined_in_postgres": len(held_facts_list),
                "universal_exports_verified": ["jsonld", "mermaid", "okf_zip"],
            },
            "router_paraphrase_benchmark": {
                k: v
                for k, v in router_eval_report.items()
                if k != "confusion_matrix"
            },
            "cohort_a_heldout_graph_enriched": cohort_a_summary,
            "cohort_b_unseen_kb_zero_kg": {
                "adaptive_route_distribution": dict(adaptive_route_counts),
                "forced_ppr_vs_vector_only": cohort_b_forced_vs_vec,
                "adaptive_graphrag_vs_vector_only": cohort_b_adaptive_vs_vec,
            },
        }

        if output_json:
            out_p = Path(output_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(final_report, indent=2), encoding="utf-8")
            print(f"\n[Saved] Full JSON benchmark report written to {out_p}")

        # Clean up tenant directly via Postgres + Neo4j so persistent Docker DB stays tidy
        for tbl_c in (
            "unified_rag_chunks",
            "canonical_entity_embeddings",
            "kb_federation_registry",
            "enterprise_tbox_registry",
            "kg_community_summaries",
            "kg_build_sagas",
            "kg_held_facts",
            "kg_ontology_proposals",
            "kg_warehouse_connectors",
            "kg_sync_jobs",
            "kg_dlq_chunks",
        ):
            try:
                await admin_conn.execute(f"DELETE FROM {tbl_c} WHERE tenant_id = $1;", T_MAIN)
            except Exception:
                pass
        await admin_conn.execute(
            "DELETE FROM kb_ingestion_watermarks WHERE chunk_id LIKE $1;", f"{T_MAIN}::%"
        )
        try:
            from neo4j import GraphDatabase  # type: ignore

            ndrv = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
            with ndrv.session() as nsess:
                nsess.run("MATCH (n {tenant_id: $tid}) DETACH DELETE n", tid=T_MAIN)
            ndrv.close()
        except Exception:
            pass

        print("\n" + "=" * 98)
        print("EXPANDED BENCHMARK SUMMARY")
        print(
            f"  1. Readiness & First-Query Latency : {first_query_after_readyz_ms:.1f}ms on fresh `--role query --warmup` pod "
            f"(vs 40,320.6ms cold -> {final_report['operational_readiness_and_latency']['cold_start_speedup_factor']}x faster!)"
        )
        print(
            f"  2. Router 50-Query Paraphrase Eval : Accuracy={router_eval_report['accuracy']:.1%}, "
            f"Paraphrase Consistency={router_eval_report['paraphrase_consistency_rate']:.1%}"
        )
        print(
            f"  3. Cohort A Held-Out KG (n={cohort_a_summary['n_questions']})   : "
            f"SupEM@5 {cohort_a_summary['vector_only']['sup_em_at_5']:.1%} -> {cohort_a_summary['hybrid_graphrag']['sup_em_at_5']:.1%} "
            f"(p={cohort_a_summary['paired_significance']['sup_em_mcnemar_p']}) | "
            f"Ans F1 {cohort_a_summary['vector_only']['answer_f1']:.3f} -> {cohort_a_summary['hybrid_graphrag']['answer_f1']:.3f}"
        )
        print(
            f"  4. Cohort B Unseen-KB 0%-KG (n={cohort_b_adaptive_vs_vec['n_questions']}): "
            f"Vec Rec@5={cohort_b_adaptive_vs_vec['vector_only']['sup_recall_at_5']:.1%}, "
            f"Adaptive Rec@5={cohort_b_adaptive_vs_vec['graphrag_adaptive']['sup_recall_at_5']:.1%}, "
            f"ForcedPPR Rec@5={cohort_b_forced_vs_vec['graphrag_forced_ppr']['sup_recall_at_5']:.1%} | "
            f"Vec F1={cohort_b_adaptive_vs_vec['vector_only']['answer_f1']:.3f} vs "
            f"Adaptive F1={cohort_b_adaptive_vs_vec['graphrag_adaptive']['answer_f1']:.3f}"
        )
        print("=" * 98)
        return final_report
    finally:
        for proc in (query_proc, main_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
        for lf in (query_log, main_log):
            try:
                lf.close()
                os.unlink(lf.name)
            except Exception:
                pass
        for tbl in created_tables:
            try:
                await admin_conn.execute(f'DROP TABLE IF EXISTS public."{tbl}" CASCADE;')
            except Exception:
                pass
        await admin_conn.close()
        sqlite_tmpdir.cleanup()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--heldout-per-type", type=int, default=15)
    parser.add_argument("--unseen-per-type", type=int, default=25)
    parser.add_argument(
        "--output-json",
        default=str(
            Path(tempfile.gettempdir()) / "kg_fabric_expanded_unseen_kb_and_warmup_results.json"
        ),
    )
    args = parser.parse_args()
    asyncio.run(
        run_expanded_benchmark(
            heldout_per_type=args.heldout_per_type,
            unseen_per_type=args.unseen_per_type,
            output_json=args.output_json,
        )
    )


if __name__ == "__main__":
    main()
