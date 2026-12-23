"""
The whole path with real parts: a (simulated) Confluence site -> sync job -> build job in a separate
worker process -> get_context, on real PostgreSQL, Neo4j and Ollama. Then a page is locked, one is
removed and one is edited, and the answers must follow.

Set PGVECTOR_DSN to an EMPTY throwaway database, NEO4J_URI to a throwaway Neo4j, and the LLM settings, then:

    python examples/live_source_to_context.py
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
os.environ |= {
    "KG_FABRIC_CONN_URL": "https://acme.atlassian.net", "KG_FABRIC_CONN_USER": "bot@acme.com",
    "KG_FABRIC_CONN_TOKEN": "x", "KG_FABRIC_JOB_WORKER": "external",
}

import httpx  # noqa: E402
from test_content_sources import Cloud, _cfg  # noqa: E402

from enterprise_kg_fabric.eval_context import score_context  # noqa: E402
from enterprise_kg_fabric.service import EnterpriseKGOntologyService  # noqa: E402
from enterprise_kg_fabric.services.context_service import ContextRequest  # noqa: E402

T = "live"
STAFF, RISK = ["group:staff"], ["group:risk", "user:ann"]
PAGES = {
    "1": ("Wire cutoff times", "<h2>Domestic wires</h2><p>A <strong>wire cutoff</strong> is the latest time at which a wire can be sent on the same day. The wire cutoff for domestic wires is 17:00 Eastern. Payments Platform owns wire-gateway, the system that sends the wires. wire-gateway depends on sanction-list, which screens each payment before release.</p><table><tr><th>Rail</th><th>Cutoff</th></tr><tr><td>Fedwire</td><td>17:00</td></tr><tr><td>CHIPS</td><td>16:30</td></tr></table>"),
    "2": ("Sanctions hits runbook", "<h2>Steps</h2><ol><li>Open the case in case-desk within ten minutes of the sanctions hit.</li><li>Compare the name, the address and the date of birth with the entry on the list.</li><li>If the match is real, freeze the payment and call the Compliance Duty Officer.</li><li>If the match is false, write the reason in the case and release the payment.</li></ol><p>A sanctions hit must be decided within four hours. The Compliance Duty Officer owns the process.</p>"),
    "3": ("Fraud thresholds", "<p>The fraud threshold for new customers is 2,500 dollars in the first thirty days. After ninety days without a chargeback the fraud threshold rises to 10,000 dollars. fraud-watch applies the fraud threshold to each payment, and the Fraud Lab owns fraud-watch. Do not share these numbers with branches or customers.</p>"),
    "4": ("Old fax process", "<p>Until 2021 branches sent wire orders by fax to the fax desk in Tampa. The fax desk typed each order into the mainframe and called the branch back to confirm the amount. The fax desk was open from eight to four, and orders after four waited until the next day.</p>"),
}


async def wait(svc: EnterpriseKGOntologyService, what: str) -> None:
    t0 = time.perf_counter()
    while True:
        jobs = await svc.list_sync_jobs_async(T)
        if jobs and not any(j.status.value in {"QUEUED", "RUNNING"} for j in jobs):
            break
        if time.perf_counter() - t0 > 1500:
            raise SystemExit("The jobs did not finish.")
        await asyncio.sleep(2)
    bad = [(j.kind, j.error) for j in jobs if j.status.value != "COMPLETED"]
    print(f"{what}: {len(jobs)} jobs so far, {round(time.perf_counter() - t0)} s", bad or "", flush=True)
    assert not bad


async def main() -> int:
    svc = EnterpriseKGOntologyService.from_env()
    await svc.vector_store.migrate_schema_and_rls()  # type: ignore[attr-defined]
    site = Cloud()
    for pid, (title, text) in PAGES.items():
        site.page(pid, text, title)
    site.limits["3"] = ("VIEW_RESTRICTED", [("read", "group", "risk")])
    svc.sources.transport = httpx.MockTransport(site)
    await svc.sources.register(_cfg(tenant_id=T, kb_id="wiki", domain_tag="payments", max_delete_fraction=1))
    worker = subprocess.Popen([sys.executable, "-m", "enterprise_kg_fabric.cli", "worker"])
    ok = True

    def check(name: str, good: bool, more: object = "") -> None:
        nonlocal ok
        ok &= good
        print("PASS" if good else "FAIL", name, more, flush=True)

    async def ask(q: str, groups: list[str]):
        return await svc.get_context(ContextRequest(tenant_id=T, query=q, caller_acl_groups=groups))

    async def sync() -> dict:
        # The simulated site lives in this process, so the sync runs here. The build runs in the worker.
        rep = await svc.sources.sync(T, "wiki")
        await svc.submit_async_build_job(tenant_id=T, if_busy="queue")
        return rep

    try:
        rep = await sync()
        check("four pages read", rep["added"] == 4, rep["warnings"])
        await wait(svc, "first build in the worker")
        check("graph has facts", await svc.graph_store.count_entities(T) > 0, await svc.graph_store.count_entities(T))
        print("concepts:", [(c.title, c.status, c.acl_groups) for c in await svc.list_concepts(tenant_id=T)], flush=True)
        qs = [
            {"q": "What is the wire cutoff for domestic wires?", "answer": "17:00", "page": "Wire cutoff times", "groups": STAFF},
            {"q": "How fast must a sanctions hit be decided?", "answer": ["four hours", "4 hours"], "page": "Sanctions hits runbook", "groups": STAFF},
            {"q": "Which system does wire-gateway depend on?", "answer": "sanction-list", "groups": STAFF},
            {"q": "What is the fraud threshold for new customers?", "answer": "2,500", "page": "Fraud thresholds", "groups": RISK},
            {"q": "What is the fraud threshold for new customers?", "answer": None, "groups": STAFF},
            {"q": "How many vacation days do interns get?", "answer": None, "groups": STAFF},
        ]
        score = await score_context(svc, T, qs)
        print(json.dumps({k: v for k, v in score.items() if k != "rows"}))
        for r in score["rows"]:
            print("  ", "ok  " if r["ok"] else "MISS", r["q"], {k: v for k, v in r.items() if k in {"answerable", "answer_in_context", "page_cited", "tokens", "ms"}})
        leak = await ask("fraud threshold for new customers in dollars", STAFF)
        check("the restricted number never reaches staff", "2,500" not in leak.text and "Fraud Lab" not in leak.text, leak.text[:300] if "2,500" in leak.text else "")
        concepts = await svc.list_concepts(tenant_id=T)
        check("concepts were written", len(concepts) > 0)
        check("a concept keeps the readers of its page", all(c.acl_groups == ["user:ann", "user:ann@acme.com"] for c in concepts if any(s.page_id == "3" for s in c.sources)))

        site.page("1", PAGES["1"][1].replace("17:00", "18:15"), PAGES["1"][0])
        site.limits["2"] = ("VIEW_RESTRICTED", [("read", "group", "risk")])
        del site.pages["4"]
        rep = await sync()
        check("edit, lock and removal seen", (rep["updated"], rep["permissions_changed"], rep["removed"]) == (1, 1, 1), rep)
        await wait(svc, "second build in the worker")
        p = await ask("What is the wire cutoff for domestic wires?", STAFF)
        check("the new cutoff is served and the old one is gone", "18:15" in p.text and "17:00" not in p.text, p.text[:300] if "18:15" not in p.text or "17:00" in p.text else "")
        p = await ask("How fast must a sanctions hit be decided?", STAFF)
        check("the locked page is gone for staff", "four hours" not in p.text and "Compliance Duty Officer" not in p.text)
        check("and still there for risk", "four hours" in (await ask("How fast must a sanctions hit be decided?", RISK)).text)
        check("the removed page is gone", "fax" not in (await ask("What did the fax desk in Tampa do?", STAFF)).text.lower().replace("what did the fax desk", ""))
    finally:
        worker.terminate()
        worker.wait(20)
        await svc.close()
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
