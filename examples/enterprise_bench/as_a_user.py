"""
EnterpriseRAG-Bench the way a team uses the service: everything over its REST and MCP endpoints, with API
keys, against `kg-fabric serve` and `kg-fabric worker`. No internal code is called.

    as_a_user.py load                      registers one folder source per kind of document and syncs them
    as_a_user.py build --llm-budget 3000   asks for the ontology, graph and OKF concepts, and waits
    as_a_user.py ask --out a.json          asks every question over MCP (get_context), and scores the documents

The folder KG_FABRIC_CONN_DOCS on the server holds one directory per kind.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx

KINDS = ("confluence", "fireflies", "github", "gmail", "google_drive", "hubspot", "jira", "linear", "slack")
WAITING = {"QUEUED", "RUNNING", "PENDING"}


async def wait(api: httpx.AsyncClient, job: dict[str, Any], every: float) -> dict[str, Any]:
    said = ""
    while str(job["status"]).upper() in WAITING:
        await asyncio.sleep(every)
        r = await api.get(f"/v1/jobs/{job['job_id']}")
        r.raise_for_status()
        job = r.json()
        now = f"{job['status']} llm calls {job.get('llm_calls_used', 0)}, passages {job.get('chunks_done', 0)}"
        if now != said:
            print(time.strftime("%H:%M:%S"), now, flush=True)
            said = now
    return job


async def load(api: httpx.AsyncClient, a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    jobs = []
    for kind in KINDS:
        # A source reads from the server's own disk or network, so a platform admin registers it
        r = await api.post("/v1/sources", headers={"X-API-Key": a.admin_key or a.key}, json={
            "source_id": kind, "tenant_id": a.tenant, "kind": "folder", "kb_id": f"kb_{kind}", "base_url_env": "KG_FABRIC_CONN_DOCS",
            "spaces": [kind], "default_readers": ["public"], "options": {"json_id": "dataset_doc_uuid"},
        })  # fmt: skip
        r.raise_for_status()
        r = await api.post(f"/v1/sources/{kind}/sync", params={"tenant_id": a.tenant, "build": "false"})
        r.raise_for_status()
        jobs.append((kind, r.json()))
    for kind, job in jobs:
        done = await wait(api, job, 2)
        print(kind, done["status"], done.get("error") or "", json.dumps(done.get("result") or done.get("report") or {})[:300], flush=True)
    print("loaded in", round(time.perf_counter() - t0), "s")


async def build(api: httpx.AsyncClient, a: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    body: dict[str, Any] = {"tenant_id": a.tenant, "scope": a.scope, "if_busy": "queue"}
    if a.llm_budget:
        body["llm_budget"] = a.llm_budget
    r = await api.post("/v1/jobs/build", json=body)
    r.raise_for_status()
    done = await wait(api, r.json(), 15)
    print(json.dumps({k: v for k, v in done.items() if v not in (None, "", [], {})}, default=str)[:6000])
    print("built in", round(time.perf_counter() - t0), "s")


async def ask(api: httpx.AsyncClient, a: argparse.Namespace) -> None:
    from mcp import ClientSession
    from mcp.client import streamable_http

    qs = [q for q in map(json.loads, a.questions.open(encoding="utf-8")) if q["expected_doc_ids"]][a.part :: a.every]
    rows = []
    http = streamable_http.create_mcp_http_client(headers={"X-API-Key": a.key})
    context = streamable_http.streamable_http_client(f"{a.url}/mcp/context", http_client=http)
    async with context as streams, ClientSession(streams[0], streams[1]) as session:
        await session.initialize()
        for q in qs:
            t = time.perf_counter()
            res = await session.call_tool("get_context", {"query": q["question"], "max_tokens": a.max_tokens})
            ms = (time.perf_counter() - t) * 1000
            pack = json.loads(res.content[0].text) if not getattr(res, "structuredContent", None) else res.structuredContent
            pack = pack.get("result", pack)
            pages = [s["page_id"] for i in pack["items"] if i["kind"] in ("passage", "definition") for s in i["sources"] if s.get("page_id")]
            passages = [s["page_id"] for i in pack["items"] if i["kind"] == "passage" for s in i["sources"]]
            gold = set(q["expected_doc_ids"])
            text = " ".join(i["text"] for i in pack["items"])
            rows.append({
                "id": q["question_id"], "type": q["question_type"], "ms": ms, "answerable": pack["answerable"],
                "first5": len(set(passages[:5]) & gold) / len(gold), "pack": len(set(pages) & gold) / len(gold),
                "kinds": {k: sum(i["kind"] == k for i in pack["items"]) for k in ("definition", "fact", "theme", "passage")},
                "facts_held": held(q.get("answer_facts") or [], q["question"], text),
            })  # fmt: skip
    n = len(rows)
    ms = sorted(r["ms"] for r in rows)
    facts = [f for r in rows for f in r["facts_held"]]
    print({
        "questions": n, "right documents in first 5 passages": pct(rows, "first5"), "in the pack": pct(rows, "pack"),
        "facts of the answers in the pack": round(100 * sum(x >= 0.9 for x in facts) / max(1, len(facts)), 1),
        "refused": sum(not r["answerable"] for r in rows), "with a definition": sum(r["kinds"]["definition"] > 0 for r in rows),
        "with a graph fact": sum(r["kinds"]["fact"] > 0 for r in rows), "p50 ms": round(ms[n // 2]), "p95 ms": round(ms[int(n * 0.95)]),
    })  # fmt: skip
    a.out.write_text(json.dumps(rows, indent=1), encoding="utf-8")


def pct(rows: list[dict[str, Any]], key: str) -> float:
    return round(100 * sum(r[key] for r in rows) / len(rows), 1)


_STOP = set("the a an and or of to in for with is are was were be on by at from that this it as its their than into will should must can may not no has have".split())


def held(facts: list[str], question: str, text: str) -> list[float]:
    """For each fact of the expected answer, the share of its telling words that are in the pack."""
    import re

    def words(s: str) -> set[str]:
        return {w.strip(".,;:()`'\"") for w in re.findall(r"[a-z0-9_\-\.%$<>/]+", s.lower())} - _STOP - {""}

    have, asked = words(text), words(question)
    return [len(need & have) / len(need) for need in (words(f) - asked for f in facts) if need]


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["load", "build", "ask"])
    ap.add_argument("--url", default="http://127.0.0.1:8099")
    ap.add_argument("--key", required=True, help="API key; the loader needs the writer role, asking only reader")
    ap.add_argument("--admin-key", default="", help="for `load`: a key of a platform admin")
    ap.add_argument("--tenant", default="bench")
    ap.add_argument("--questions", type=Path, default=Path("questions.jsonl"))
    ap.add_argument("--scope", default="all", choices=["all", "graph", "okf"])
    ap.add_argument("--llm-budget", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=6000)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("as_a_user.json"))
    a = ap.parse_args()
    async with httpx.AsyncClient(base_url=a.url, headers={"X-API-Key": a.key}, timeout=300) as api:
        await {"load": load, "build": build, "ask": ask}[a.step](api, a)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
