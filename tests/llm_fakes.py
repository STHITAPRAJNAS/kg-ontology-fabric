"""Shared pieces of fake models."""
from __future__ import annotations

import json


def direction_answers(prompt: str) -> str | None:
    """
    Answers the claim checker's question "which way round does the quote say it?" for quotes in the
    active voice, where the subject comes first. None when the prompt asks something else.
    """
    if prompt.startswith("<page>"):  # the check of a larger model: one yes for every fact
        return json.dumps({"answers": [{"n": i + 1, "verdict": "true"} for i in range(prompt.count('"n"'))]})
    if '"statement_1"' not in prompt:
        return None
    items = json.loads(prompt.split("<untrusted_claims_json>")[1].split("</untrusted_claims_json>")[0])
    out = []
    for it in items:
        # The two statements hold the same two names in opposite order
        a, b = it["statement_1"], it["statement_2"]
        first = next(i for i in range(len(a), 0, -1) if b.endswith(a[:i]))
        second = next(i for i in range(len(b), 0, -1) if a.endswith(b[:i]))
        quote = it["quote"].lower()
        stated = "1" if quote.find(a[:first].strip().lower()) <= quote.find(b[:second].strip().lower()) else "2"
        out.append({"index": it["index"], "stated": stated})
    return json.dumps({"answers": out})
