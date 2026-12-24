"""
Scores `get_context` on questions from real users. It calls no LLM and changes nothing.

One JSON object per line:
  {"q": "When is the wire cutoff?", "answer": "17:00", "page": "12345"}
  {"q": "What is the CEO's salary?", "answer": null}

`answer`: words that must be in the context, or a list of spellings of which one is enough. `null` means the
pages do not hold the answer, so the right reply is "not enough here". `page` is optional: the page that
should be cited, as id, title or address. `groups` is optional: the groups of the person who asks.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .services.context_service import ContextRequest


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w:.%$€£]+", " ", str(text).casefold()).split())


def read_questions(path: Path) -> list[dict[str, Any]]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or not str(row.get("q") or "").strip() or "answer" not in row:
                raise ValueError('needs "q" and "answer"')
            if row["answer"] is not None:
                row["answer"] = [a for a in (row["answer"] if isinstance(row["answer"], list) else [row["answer"]]) if _norm(a)]
                if not row["answer"]:
                    raise ValueError('an empty "answer". Use null when the pages do not hold it')
        except ValueError as exc:
            raise ValueError(f"{path.name}, line {n}: {exc}") from exc
        out.append(row)
    if not out:
        raise ValueError(f"{path.name} holds no questions.")
    return out


async def score_context(svc: Any, tenant_id: str, questions: list[dict[str, Any]], max_tokens: int = 2000) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for q in questions:
        t0 = time.perf_counter()
        pack = await svc.get_context(
            ContextRequest(tenant_id=tenant_id, query=q["q"], max_tokens=max_tokens, caller_acl_groups=q.get("groups"))
        )
        ms = (time.perf_counter() - t0) * 1000
        row: dict[str, Any] = {"q": q["q"], "answerable": pack.answerable, "tokens": pack.approx_tokens, "ms": round(ms)}
        if q["answer"] is None:
            row["ok"] = not pack.answerable
        else:
            text = f" {_norm(' '.join(i.text for i in pack.items))} "
            wanted = [q["answer"]] if isinstance(q["answer"], str) else q["answer"]
            row["answer_in_context"] = any(f" {_norm(a)} " in text or f" {_norm(a)}." in text for a in wanted)
            row["ok"] = pack.answerable and row["answer_in_context"]
        if q.get("page"):
            cited = {_norm(v) for i in pack.items for s in i.sources for v in s.model_dump().values() if isinstance(v, str) and v}
            want = _norm(q["page"])
            row["page_cited"] = any(want == c or c.endswith(f"-{want}") or c.endswith(f" {want}") for c in cited)
        if not row["ok"]:
            row["got"] = pack.text[:600]
        rows.append(row)
    known = [r for r in rows if "answer_in_context" in r]
    unknown = [r for r in rows if "answer_in_context" not in r]
    paged = [r for r in rows if "page_cited" in r]
    ms_sorted = sorted(r["ms"] for r in rows)
    return {
        "questions": len(rows),
        "answer_found": f"{sum(r['ok'] for r in known)} of {len(known)}",
        "right_page_cited": f"{sum(r['page_cited'] for r in paged)} of {len(paged)}",
        "said_not_enough_when_right": f"{sum(r['ok'] for r in unknown)} of {len(unknown)}",
        "median_tokens": sorted(r["tokens"] for r in rows)[len(rows) // 2],
        "p95_ms": ms_sorted[min(len(ms_sorted) - 1, int(len(ms_sorted) * 0.95))],
        "rows": rows,
    }


def compare_runs(before: dict[str, Any], now: dict[str, Any]) -> dict[str, Any]:
    """Which questions got worse or better. Only questions that are in both runs count."""
    old = {r["q"]: bool(r["ok"]) for r in before["rows"]}
    new = {r["q"]: bool(r["ok"]) for r in now["rows"]}
    both = [q for q in new if q in old]
    if not both:
        raise ValueError("the two runs have no question in common")
    return {
        "questions": len(both),
        "before": round(100 * sum(old[q] for q in both) / len(both), 1),
        "now": round(100 * sum(new[q] for q in both) / len(both), 1),
        "broken": [q for q in both if old[q] and not new[q]],
        "fixed": [q for q in both if new[q] and not old[q]],
    }
