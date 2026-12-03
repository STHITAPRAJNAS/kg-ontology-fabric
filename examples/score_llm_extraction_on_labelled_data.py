"""
Score the fabric's LLM fact extraction against human labels, to choose an extraction model.

Data: the CoNLL04 test split (288 news sentences, 406 labelled facts, 5 relations). Fetch it once:

    python examples/score_llm_extraction_on_labelled_data.py --download conll04_test.json

Then score a model through the product's own extractor (same prompt, same guards as a graph build):

    ANTHROPIC_API_KEY=...  python examples/score_llm_extraction_on_labelled_data.py conll04_test.json anthropic
    OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama \\
        python examples/score_llm_extraction_on_labelled_data.py conll04_test.json openai qwen2.5:14b

The ontology (4 classes, 5 relations, with descriptions) is seeded the way an expert would seed it.
A predicted fact counts when its relation matches and both names match the labelled spans:
  strict : same text after lower-casing and dropping punctuation and a leading article
  relaxed: one name contains the other (labels use short spans; models often add a title)
"""
from __future__ import annotations

import asyncio
import collections
import json
import re
import sys
import time

from enterprise_kg_fabric import EnterpriseKGOntologyService
from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import OntologyClassDef, OntologyRelationDef, VectorChunkRecord
from enterprise_kg_fabric.models import UpperOntologyCategory as U

TENANT = "t_conll04"
CLASSES = [
    ("Person", U.ACTOR_OR_ORG, "A named human being."),
    ("Organization", U.ACTOR_OR_ORG, "A company, agency, institution, team or other organised body."),
    ("Location", U.LOCATION_OR_REGION, "A country, state, city, region or other named place."),
    ("Other", U.DATA_OR_ARTIFACT, "Any other named thing: dates, events, products, nationalities."),
]
# label -> (predicate, subject class, object class, description)
RELATIONS = {
    "Work_For": ("WORKS_FOR", "Person", "Organization", "The person is employed by, or is a member or official of, the organization."),
    "Kill": ("KILLED", "Person", "Person", "The first person killed the second person."),
    "OrgBased_In": ("ORG_BASED_IN", "Organization", "Location", "The organization is based, headquartered or located in the location."),
    "Live_In": ("LIVES_IN", "Person", "Location", "The person lives in, comes from, or is a citizen or official of the location."),
    "Located_In": ("LOCATED_IN", "Location", "Location", "The first location lies inside the second, larger location."),
}
LABEL_OF = {v[0]: k for k, v in RELATIONS.items()}


def download(path: str) -> None:
    import httpx

    rows: list[dict] = []
    for offset in range(0, 300, 100):
        resp = httpx.get(
            "https://datasets-server.huggingface.co/rows",
            params={"dataset": "DFKI-SLT/conll04", "config": "default", "split": "test", "offset": offset, "length": 100},
            timeout=60,
        )
        resp.raise_for_status()
        rows += [x["row"] for x in resp.json()["rows"]]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh)
    print(f"wrote {len(rows)} sentences to {path}")


def norm(name: str) -> str:
    name = " ".join(re.sub(r"[^a-z0-9 ]+", " ", name.lower()).split())
    return re.sub(r"^(the|a|an) ", "", name)


def close(a: str, b: str) -> bool:
    return a == b or bool(a and b and (a in b or b in a))


def prf(tp_pred: int, tp_gold: int, n_pred: int, n_gold: int) -> dict[str, float]:
    p = tp_pred / n_pred if n_pred else 0.0
    r = tp_gold / n_gold if n_gold else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


async def score(path: str, provider: str, model: str | None, limit: int) -> dict:
    with open(path, encoding="utf-8") as fh:
        rows = json.load(fh)[:limit]
    svc = EnterpriseKGOntologyService()
    await svc.seed_ontology(
        TENANT,
        classes=[OntologyClassDef(class_name=c, upper_category=u, description=d) for c, u, d in CLASSES],
        relations=[
            OntologyRelationDef(predicate=p, domain_classes=[dom], range_classes=[rng], description=d)
            for p, dom, rng, d in RELATIONS.values()
        ],
        reason="labelled extraction evaluation",
    )
    tbox = await svc.load_or_get_tbox(TENANT)
    llm = StructuredLLMExtractorAdapter(provider=provider, model_name=model, use_live_llm=True)
    chunks = [
        VectorChunkRecord(chunk_id=f"c{i}", kb_id="kb_conll04", tenant_id=TENANT, doc_id=f"d{i}", text=" ".join(r["tokens"]))
        for i, r in enumerate(rows)
    ]
    started = time.perf_counter()
    results = await llm.extract_batch_async(chunks, tbox, max_concurrency=4, allow_dynamic_emergent=False)
    seconds = time.perf_counter() - started

    total: collections.Counter[str] = collections.Counter()
    per_relation: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for row, (_, res) in zip(rows, results):
        spans = [norm(" ".join(row["tokens"][e["start"] : e["end"]])) for e in row["entities"]]
        gold = {(spans[x["head"]], x["type"], spans[x["tail"]]) for x in row["relations"]}
        pred = set()
        for triple in [] if isinstance(res, Exception) else res.triples:
            if triple.predicate not in LABEL_OF:
                total["outside_ontology"] += 1
                continue
            pred.add((norm(triple.subject_name), LABEL_OF[triple.predicate], norm(triple.object_name)))

        def same(p: tuple[str, str, str], g: tuple[str, str, str]) -> bool:
            return p[1] == g[1] and close(p[0], g[0]) and close(p[2], g[2])

        pred_ok = {p for p in pred if any(same(p, g) for g in gold)}
        gold_ok = {g for g in gold if any(same(p, g) for p in pred)}
        total.update(pred=len(pred), gold=len(gold), strict=len(pred & gold), pred_ok=len(pred_ok), gold_ok=len(gold_ok))
        total["failed_calls"] += isinstance(res, Exception)
        for g in gold:
            per_relation[g[1]].update(gold=1, gold_ok=int(g in gold_ok))
        for p in pred:
            per_relation[p[1]].update(pred=1, pred_ok=int(p in pred_ok))

    return {
        "model": llm.model_name,
        "sentences": len(rows),
        "sentences_per_s": round(len(rows) / seconds, 2),
        "failed_calls": total["failed_calls"],
        "labelled_facts": total["gold"],
        "predicted_facts": total["pred"],
        "predicted_outside_ontology": total["outside_ontology"],
        "strict": prf(total["strict"], total["strict"], total["pred"], total["gold"]),
        "relaxed": prf(total["pred_ok"], total["gold_ok"], total["pred"], total["gold"]),
        "relaxed_by_relation": {
            label: prf(c["pred_ok"], c["gold_ok"], c["pred"], c["gold"]) | {"labelled": c["gold"], "predicted": c["pred"]}
            for label, c in sorted(per_relation.items())
        },
    }


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--download":
        download(sys.argv[2])
    elif len(sys.argv) >= 3:
        report = asyncio.run(
            score(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None, int(sys.argv[4]) if len(sys.argv) > 4 else 10_000)
        )
        print(json.dumps(report, indent=2))
    else:
        print(__doc__)
