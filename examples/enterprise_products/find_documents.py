"""
Finding documents: this project against Onyx, an open-source enterprise search. Same documents, same questions, each
over its public HTTP API with its default settings. No LLM is used, unless `--with-model` is given: Onyx then rewrites
the question and picks the results with its default model, as in its chat.

    python find_documents.py load-onyx --docs DOCS --onyx http://localhost:3000 --token TOKEN --pair ID
    python find_documents.py ask-onyx  --questions questions.jsonl --onyx http://localhost:3000 --token TOKEN --out onyx.jsonl
    python find_documents.py ask-onyx  --questions questions.jsonl --onyx http://localhost:3000 --token TOKEN --out onyx_model.jsonl --with-model
    python find_documents.py ask-ours  --questions questions.jsonl --app http://localhost:8080 --token API_KEY --out ours.jsonl
    python find_documents.py score ours.jsonl onyx.jsonl

DOCS is a folder of EnterpriseRAG-Bench documents (JSON). This project loads the same folder with
examples/enterprise_bench/load.py. Onyx gets the text that this project's folder source makes of each file, and the title.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx


def documents(root: Path) -> list[tuple[str, str, str]]:
    """(id, title, text) of every document."""
    from enterprise_kg_fabric.connectors.base import ContentSourceConfig
    from enterprise_kg_fabric.connectors.folder import Folder

    os.environ["KG_FABRIC_CONN_BENCH"] = str(root)
    folder = Folder(ContentSourceConfig(source_id="x", tenant_id="x", kind="folder", kb_id="x", base_url_env="KG_FABRIC_CONN_BENCH", options={"json_id": "dataset_doc_uuid"}))
    out = []
    for item in folder._walk():
        doc = folder._load(item)
        if doc.text:
            out.append((doc.metadata["page_id"], doc.metadata["title"], doc.text))
    return out


async def load_onyx(a: argparse.Namespace) -> None:
    done_file = Path(a.out or "onyx_loaded.txt")
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    docs = [d for d in documents(a.docs) if d[0] not in done]
    print(len(docs), "documents to load,", len(done), "are there", flush=True)
    t0, n, sem = time.perf_counter(), 0, asyncio.Semaphore(a.parallel)
    async with httpx.AsyncClient(base_url=a.onyx, headers={"Authorization": f"Bearer {a.token}"}, timeout=600) as http:

        async def one(doc_id: str, title: str, text: str) -> None:
            nonlocal n
            async with sem:
                body = {"document": {"id": doc_id, "semantic_identifier": title, "title": title, "sections": [{"text": text}], "source": "ingestion_api", "metadata": {}}, "cc_pair_id": a.pair}
                for attempt in range(4):
                    r = await http.post("/api/onyx-api/ingestion", json=body)
                    if r.status_code < 500:
                        break
                    await asyncio.sleep(5 * (attempt + 1))
                if r.status_code >= 300:
                    raise SystemExit(f"{doc_id}: HTTP {r.status_code} {r.text[:300]}")
                n += 1
                with done_file.open("a") as f:
                    f.write(doc_id + "\n")
                if n % 100 == 0:
                    print(n, round(time.perf_counter() - t0), "s", flush=True)

        await asyncio.gather(*(one(*d) for d in docs))
    print("loaded", n, "in", round(time.perf_counter() - t0), "s")


def questions(path: Path) -> list[dict[str, Any]]:
    """The questions that name their documents."""
    return [q for q in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if q["expected_doc_ids"]]


async def ask(a: argparse.Namespace, search: Any) -> None:
    with Path(a.out).open("w", encoding="utf-8") as f:
        for q in questions(a.questions):
            t = time.perf_counter()
            found = await search(q["question"])
            ms = 1000 * (time.perf_counter() - t)
            f.write(json.dumps({"id": q["question_id"], "gold": q["expected_doc_ids"], "found": list(dict.fromkeys(found)), "ms": round(ms, 1)}) + "\n")


async def ask_onyx(a: argparse.Namespace) -> None:
    async with httpx.AsyncClient(base_url=a.onyx, headers={"Authorization": f"Bearer {a.token}"}, timeout=900) as http:

        async def search(question: str) -> list[str]:
            if a.with_model:
                r = await http.post("/api/search", json={"query": question[:2048]})
            else:
                r = await http.post("/api/search/raw", json={"query": question[:2048], "context_chunks": 0})
            r.raise_for_status()
            return [x["document_id"] for x in r.json()["results"]]

        await ask(a, search)


async def ask_ours(a: argparse.Namespace) -> None:
    headers = {"X-API-Key": a.token} if a.token else {}
    async with httpx.AsyncClient(base_url=a.app, headers=headers, timeout=120) as http:

        async def search(question: str) -> list[str]:
            r = await http.post("/v1/search/chunks", json={"tenant_id": a.tenant, "query": question, "top_k": 40})
            r.raise_for_status()
            hits = r.json()
            hits = hits if isinstance(hits, list) else next(v for v in hits.values() if isinstance(v, list))
            return list(dict.fromkeys(h["metadata"]["page_id"] for h in hits))[:10]  # as many documents as Onyx gives at most

        await ask(a, search)


def score(a: argparse.Namespace) -> None:
    runs = [{r["id"]: r for r in map(json.loads, Path(p).read_text(encoding="utf-8").splitlines())} for p in a.files]
    ids = sorted(set.intersection(*(set(r) for r in runs)))
    print(len(ids), "questions")
    share = {k: [[len(set(r[i]["found"][:k]) & set(r[i]["gold"])) / len(set(r[i]["gold"])) for i in ids] for r in runs] for k in (1, 5, 10)}
    for n, p in enumerate(a.files):
        ms = sorted(runs[n][i]["ms"] for i in ids)
        print(Path(p).stem, {f"right documents in the first {k}": f"{100 * statistics.mean(share[k][n]):.1f}%" for k in share}, "median ms", round(ms[len(ms) // 2]), "documents given", round(statistics.mean(len(runs[n][i]["found"]) for i in ids), 1))
    if len(runs) == 2:
        rnd = random.Random(1)
        for k in share:
            d = [x - y for x, y in zip(*share[k])]
            means = sorted(statistics.mean(rnd.choices(d, k=len(d))) for _ in range(5000))
            print(f"first minus second, first {k}: {100 * statistics.mean(d):+.1f} points, 95%: {100 * means[125]:+.1f} to {100 * means[4875]:+.1f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["load-onyx", "ask-onyx", "ask-ours", "score"])
    p.add_argument("files", nargs="*")
    p.add_argument("--docs", type=Path)
    p.add_argument("--questions", type=Path)
    p.add_argument("--onyx", default="http://localhost:3000")
    p.add_argument("--app", default="http://localhost:8080")
    p.add_argument("--tenant", default="bench")
    p.add_argument("--token", default=os.environ.get("BENCH_TOKEN", ""))
    p.add_argument("--pair", type=int, default=1)
    p.add_argument("--with-model", action="store_true")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--out", default="")
    args = p.parse_args()
    if args.what == "score":
        score(args)
        sys.exit()
    asyncio.run({"load-onyx": load_onyx, "ask-onyx": ask_onyx, "ask-ours": ask_ours}[args.what](args))
