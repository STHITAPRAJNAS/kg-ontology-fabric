"""
Scores 50 questions that were written by reading 36 random documents of EnterpriseRAG-Bench, none of
which its own questions use, and before any of them was searched. 36 have an answer in a document, 6
need tables, 8 have no answer. No LLM is used.

    python examples/enterprise_bench/by_reading.py --out by_reading.json          (tables: load with mixed.py first)
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

T = "bench"


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=Path(__file__).with_name("questions_by_reading.jsonl"))
    ap.add_argument("--controls", action="store_true", help="also bm25s and LlamaIndex, over the same passages")
    ap.add_argument("--no-tables", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("by_reading.json"))
    a = ap.parse_args()
    from enterprise_kg_fabric.eval_context import _norm
    from enterprise_kg_fabric.models import ChunkSearchRequest
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService
    from enterprise_kg_fabric.services.context_service import ContextRequest

    svc = EnterpriseKGOntologyService.from_env()
    controls: dict[str, Any] = {}
    if a.controls:
        import bm25s
        import Stemmer
        from score import llamaindex

        async with svc.vector_store._scoped_conn(T) as c:  # type: ignore[attr-defined]
            rows_ = await c.fetch("SELECT metadata->>'page_id' AS p, text FROM unified_rag_chunks WHERE tenant_id = $1 AND metadata->>'page_id' IS NOT NULL", T, timeout=None)
        stem = Stemmer.Stemmer("english")
        index = bm25s.BM25()
        index.index(bm25s.tokenize([r["text"] for r in rows_], stopwords="en", stemmer=stem, show_progress=False), show_progress=False)

        async def bm25(q: str) -> list[str]:
            hits, _ = index.retrieve(bm25s.tokenize(q, stopwords="en", stemmer=stem, show_progress=False), k=40, show_progress=False)
            return [rows_[i]["p"] for i in hits[0]]

        controls = {"bm25": bm25, "llamaindex": await llamaindex(svc)}
    out = []
    for q in map(json.loads, a.questions.open(encoding="utf-8")):
        if "tables" in q and a.no_tables:
            continue
        r: dict[str, Any] = {"q": q["q"], "kind": "tables" if "tables" in q else "none" if q["answer"] is None else "document"}
        for tokens in (2000, 6000):
            p = await svc.get_context(ContextRequest(tenant_id=T, query=q["q"], max_tokens=tokens))
            if r["kind"] == "none":
                r[f"refused_{tokens}"] = not p.answerable
            elif r["kind"] == "tables":
                low = p.text.lower()
                r[f"found_{tokens}"] = sum(f"lake.{t}" in low for t in q["tables"]) / len(q["tables"])
            else:
                mine = [i for i in p.items if any(s.page_id == q["page"] for s in i.sources)]
                r[f"page_{tokens}"] = bool(mine)
                r[f"answer_{tokens}"] = any(_norm(x) in _norm(i.text) for i in mine for x in q["answer"])
        if r["kind"] == "document":
            hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id=T, query=q["q"], top_k=40))
            ours = [h.metadata.get("page_id") or h.doc_id for h in hits]
            for name, pages in {"search": ours, **{n: await f(q["q"]) for n, f in controls.items()}}.items():
                pages = list(pages)
                r[f"{name}_first5"] = q["page"] in pages[:5]
                r[f"{name}_place"] = pages.index(q["page"]) + 1 if q["page"] in pages else None
        out.append(r)
    for kind in ("document", "tables", "none"):
        rows = [r for r in out if r["kind"] == kind]
        if rows:
            keys = [k for k in rows[0] if k not in {"q", "kind"} and not k.endswith("_place")]
            print(kind, len(rows), {k: round(sum(float(r[k]) for r in rows), 1) for k in keys})
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    await svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
