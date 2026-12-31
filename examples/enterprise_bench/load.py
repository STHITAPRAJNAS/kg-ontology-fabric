"""
Loads EnterpriseRAG-Bench (github.com/onyx-dot-app/EnterpriseRAG-Bench) through the folder source, one
knowledge base per kind of source. `--docs N` takes all 722 gold documents and N others, picked at
random with a fixed seed and nested: a larger set contains the smaller ones. 0 takes all 512,000.

`--split` makes about 70 knowledge bases along the folders of the benchmark instead (wiki spaces, chat channels, mailboxes,
drives, repositories), with up to `--per-kb` documents each, and all gold documents. The rehearsal uses them.

    set PGVECTOR_DSN to an EMPTY throwaway database, then
    python examples/enterprise_bench/load.py --bench erb --docs 5000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path
from typing import Any

T = "bench"


CHANNELS = """incidents eng-platform eng-runtime support product eng-releases sales eng-security docs eng-oncall partnerships eng-sre
eng-infra eng-ml customer-success devex marketing architecture finance people-ops""".split()
MAILBOXES = "marissa_cole jonas_weber olga_petrov neha_kapoor aditya_rao stephanie_nguyen".split()
DRIVES = "engineering product go-to-market customer-success company security-and-compliance".split()
CODE = {
    "redwood": "redwood", "redwood-private-installer": "private_installer", "redwood-helm-charts": "deploy_tools", "redwood-terraform": "deploy_tools",
    "redwood-model-registry": "ml_tools", "eval-harness": "ml_tools", "benchmark-lab": "ml_tools",
    **dict.fromkeys(("perf-canary", "slo-toolkit", "observability-pack", "incident-bot", "audit-log-exporter", "rbac-policy-bundle"), "reliability_tools"),
}  # fmt: skip


def folder_kb(path: str) -> str:
    """The knowledge base of a document with `--split`."""
    a = path.split("/")
    kind, sub = a[0], a[1]
    if kind == "confluence":
        name = "wiki_" + (sub if not sub.endswith(".json") and sub not in ("misc", "scratchpad") else "company-handbook")
    elif kind == "slack":
        name = "slack_" + (sub if sub in CHANNELS else "other")
    elif kind == "github":
        name = "code_" + CODE.get(sub, "sdks_and_docs")
    elif kind == "gmail":
        name = "mail_" + (sub if sub in MAILBOXES else "other")
    elif kind == "google_drive":
        name = "drive_" + (a[2] if sub == "shared_drives" and len(a) > 3 and a[2] in DRIVES else "loose")
    elif kind == "fireflies":
        name = "calls_" + (sub if sub in ("sales-calls", "customer-success", "partners") else "other")
    elif kind == "jira":
        name = "jira_" + (sub if sub in ("customer-support", "internal-support") else "ops-requests")
    elif kind == "linear":
        name = "linear_" + (sub if sub != "misc-chores" else "business-ops")
    else:
        name = "crm_accounts"
    return name.replace("-", "_")


def split(index: dict[str, str], gold: set[str], per_kb: int) -> dict[str, str]:
    """Path of a document -> its knowledge base."""
    by_kb: dict[str, list[str]] = {}
    for doc, path in index.items():
        by_kb.setdefault(folder_kb(path), []).append(doc)
    out = {}
    for kb, docs in sorted(by_kb.items()):
        docs.sort()
        random.Random(f"kb{kb}").shuffle(docs)
        docs.sort(key=lambda d: d not in gold)
        out.update({index[d]: kb for d in docs[: max(per_kb, sum(d in gold for d in docs))]})
    return out


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--docs", type=int, default=5000)
    ap.add_argument("--split", action="store_true", help="about 70 knowledge bases along the folders")
    ap.add_argument("--per-kb", type=int, default=500, help="with --split: so many documents at most, gold ones always")
    ap.add_argument("--index-last", action="store_true", help="build the vector index once, after the load")
    ap.add_argument("--out", type=Path, default=Path("bench_load.json"))
    a = ap.parse_args()
    root = (a.bench / "generated_data" / "sources").resolve()
    os.environ["KG_FABRIC_CONN_BENCH"] = str(root)

    from enterprise_kg_fabric.connectors import ContentSourceConfig, SourceItem
    from enterprise_kg_fabric.connectors.folder import Folder
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService

    index = json.loads((a.bench / "generated_data" / "uuid_index.json").read_text(encoding="utf-8"))
    gold = {d for line in (a.bench / "questions.jsonl").open(encoding="utf-8") for d in json.loads(line)["expected_doc_ids"]}
    rest = sorted(set(index) - gold)
    random.Random(7).shuffle(rest)
    if a.split:
        take = split(index, gold, a.per_kb)
    else:
        take = {index[d]: index[d].split("/")[0] for d in [*gold, *(rest if not a.docs else rest[: a.docs])] if d in index}
    kinds = {kb: path.split("/")[0] for path, kb in take.items()}
    now = ""

    walk = Folder._walk

    def some(self: Folder) -> list[SourceItem]:
        return [i for i in walk(self) if take.get(i.item_id) == now]

    Folder._walk = some  # type: ignore[method-assign]
    svc = EnterpriseKGOntologyService.from_env()
    if hasattr(svc.vector_store, "migrate_schema_and_rls"):
        await svc.vector_store.migrate_schema_and_rls()
    if a.index_last:
        await svc.vector_store.suspend_vector_index()  # type: ignore[attr-defined]
    report: dict[str, Any] = {"documents": len(take), "sources": {}}
    t0 = time.perf_counter()
    for name, folder in sorted(kinds.items()):
        now = name
        await svc.sources.register(
            ContentSourceConfig(
                source_id=name, tenant_id=T, kind="folder", kb_id=f"kb_{name}", base_url_env="KG_FABRIC_CONN_BENCH", spaces=[folder],
                default_readers=["public"], options={"json_id": "dataset_doc_uuid"},
            )
        )
        t = time.perf_counter()
        r = await svc.sources.sync(T, name)
        report["sources"][name] = {"added": r["added"], "failed": r["failed_count"], "skipped": r["skipped"], "seconds": round(time.perf_counter() - t)}
        print(name, report["sources"][name], flush=True)
    report["load_seconds"] = round(time.perf_counter() - t0)
    if a.index_last:
        await svc.vector_store.build_vector_index()  # type: ignore[attr-defined]
    report["seconds"] = round(time.perf_counter() - t0)
    print({k: v for k, v in report.items() if k != "sources"})
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    await svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
