"""
Who may see what, over REST and MCP, against a server of its own. No model is needed and no internal code is called.

    PGVECTOR_DSN=postgresql://.../throwaway python examples/enterprise_bench/over_http.py

Checks permissions, tenants, edited and removed pages, masking, a team's OKF bundle and its export. Use an
EMPTY throwaway database, prepared with `kg-fabric migrate-db`. With GRAPH_BACKEND and the Neo4j settings it runs
on Neo4j, otherwise the graph is in memory.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx

TENANT, RIVAL = "over-http", "over-http-rival"


def key(subject: str, tenant: str, groups: list[str], *roles: str) -> dict[str, Any]:
    return {"subject": subject, "tenant_id": tenant, "acl_groups": groups, "roles": list(roles), "is_admin": tenant == "*"}


STAFF, HR = ["public", "group:staff"], ["public", "group:staff", "group:hr"]
KEYS = {
    "k-platform": key("root", "*", ["public"], "admin", "writer", "reader"),
    "k-writer": key("loader", TENANT, HR, "reader", "writer", "steward", "admin"),
    "k-staff": key("ann", TENANT, STAFF, "reader"),
    "k-hr": key("hana", TENANT, HR, "reader"),
    "k-rival": key("eve", RIVAL, HR, "reader", "writer"),
}
CUTOFF = "# Ferry cutoff\n\nThe ferry cutoff for parcels is {}. Harbour Desk owns the ferry-planner.\n"
PAGES = {
    **{f"wiki/note{i}.md": f"# Note {i}\n\nThe crane number {i} in hall {i} is checked every {i + 2} weeks by the yard crew.\n" for i in range(12)},
    "wiki/cutoff.md": CUTOFF.format("17:05"),
    # A test number of the card schemes, and a social security number from the examples of the authority
    "wiki/refund.md": "# Refund test\n\nUse the test card 4111 1111 1111 1111 for refund tests. The contact is kim@example.com. The owner has SSN 123-45-6789.\n",
    "hr/pay.md": "# Pay bands\n\nThe pay band zircon starts at 91,500 dollars.\n",
    "hr/.access.json": '{"readers": ["group:hr"]}',
}
OKF = {
    "index.md": '---\nokf_version: "0.2"\nid: harbour\ntitle: Harbour\n---\n# Index\n',
    "terms/slack-water.md": "---\ntype: Term\ntitle: Slack water\ndescription: The half hour between tides when a barge may dock.\nverified:\n  by: harbour-desk\n---\n# Slack water\n\nThe half hour between tides when a barge may dock.\n",
}


class Caller:
    def __init__(self, url: str) -> None:
        self.http = httpx.Client(base_url=url, timeout=120)
        self.failed = 0

    def call(self, who: str, method: str, path: str, **kw: Any) -> httpx.Response:
        return self.http.request(method, path, headers={"X-API-Key": who}, **kw)

    def ask(self, who: str, question: str, tenant: str = TENANT) -> list[str]:
        """What this caller gets from `get_context` over REST, from search, and from `get_context` over MCP."""
        tool = {"name": "get_context", "arguments": {"query": question, "tenant_id": tenant}}
        return [
            self.call(who, "POST", "/v1/context", json={"tenant_id": tenant, "query": question}).text,
            self.call(who, "POST", "/v1/search/chunks", json={"tenant_id": tenant, "query": question, "top_k": 10}).text,
            self.call(who, "POST", "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": tool}).text,
        ]

    def sync(self) -> str:
        job = self.call("k-writer", "POST", "/v1/sources/wiki/sync", params={"tenant_id": TENANT, "build": "false"}).raise_for_status().json()
        while str(job["status"]).upper() in {"QUEUED", "RUNNING", "PENDING"}:
            time.sleep(1)
            job = self.call("k-writer", "GET", f"/v1/jobs/{job['job_id']}").raise_for_status().json()
        return str(job["status"]).upper()

    def check(self, name: str, good: bool, seen: Any = "") -> None:
        self.failed += not good
        print("PASS" if good else "FAIL", name, "" if good else str(seen)[:800], flush=True)


def run(c: Caller, folder: Path) -> None:
    source = {
        "source_id": "wiki", "tenant_id": TENANT, "kind": "folder", "kb_id": "kb_over_http", "domain_tag": "ops",
        "base_url_env": "KG_FABRIC_CONN_DOCS", "default_readers": ["group:staff"],
    }  # fmt: skip
    r = c.call("k-staff", "POST", "/v1/sources", json=source)
    c.check("a reader cannot add a source", r.status_code == 403, r.text)
    r = c.call("k-platform", "POST", "/v1/sources", json=source)
    c.check("a platform admin can", r.status_code == 200, r.text)
    c.check("the pages load", (status := c.sync()) == "COMPLETED", status)

    got = c.ask("k-staff", "What is the ferry cutoff for parcels?")
    c.check("staff find their page", all("17:05" in t for t in got), got)
    got = c.ask("k-staff", "pay band zircon dollars")
    c.check("the page of HR never reaches staff", not any("91,500" in t for t in got), got)
    got = c.ask("k-hr", "pay band zircon dollars")
    c.check("HR reads it", all("91,500" in t for t in got), got)
    for tenant in (TENANT, RIVAL):
        got = c.ask("k-rival", "What is the ferry cutoff for parcels?", tenant)
        c.check(f"another tenant sees nothing (asking for {tenant})", not any("17:05" in t for t in got), got)
    r = c.http.post("/v1/context", json={"tenant_id": TENANT, "query": "ferry"})
    c.check("without a key there is no answer", r.status_code == 401, r.text)
    got = c.ask("k-staff", "test card for refund tests")
    masked = all("<CREDIT_CARD>" in t and "4111" not in t and "123-45-6789" not in t for t in got)
    c.check("card and social security numbers are masked, the contact is not", masked and all("kim@example.com" in t for t in got), got)

    (folder / "wiki/cutoff.md").write_text(CUTOFF.format("19:40"), encoding="utf-8")
    (folder / "wiki/note3.md").unlink()
    c.check("the changes load", (status := c.sync()) == "COMPLETED", status)
    got = c.ask("k-staff", "What is the ferry cutoff for parcels?")
    c.check("an edited page has only its new text", all("19:40" in t and "17:05" not in t for t in got), got)
    got = c.ask("k-staff", "crane number 3 in hall 3")
    c.check("a removed page is gone", not any("hall 3 is" in t for t in got), got)

    bundle = {"tenant_id": TENANT, "kb_id": "kb_harbour", "files": OKF, "stage_as_proposal": False, "default_acl_groups": ["group:staff"]}
    r = c.call("k-writer", "POST", "/v1/okf/ingest", json=bundle)
    c.check("a team loads its OKF bundle", r.status_code == 200, r.text)
    got = c.ask("k-staff", "What is slack water?")
    c.check("agents get its definition", "between tides" in got[0] and "between tides" in got[2], got)
    r = c.call("k-staff", "GET", "/v1/ontology/export.okf.zip", params={"tenant_id": TENANT})
    c.check("the OKF export is a zip file", r.status_code == 200 and r.content[:2] == b"PK", r.text[:300])
    r = c.call("k-staff", "POST", "/v1/search/cypher", json={"tenant_id": TENANT, "cypher_query": "MATCH (n) DETACH DELETE n"})
    c.check("a graph query cannot write", r.status_code in {400, 403}, r.text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8098)
    args = ap.parse_args()
    if not os.environ.get("PGVECTOR_DSN"):
        ap.error("set PGVECTOR_DSN to an empty throwaway database")
    with tempfile.TemporaryDirectory(prefix="over_http_") as root:
        folder = Path(root)
        for name, text in PAGES.items():
            (folder / name).parent.mkdir(parents=True, exist_ok=True)
            (folder / name).write_text(text, encoding="utf-8")
        env = {
            **os.environ, "KG_FABRIC_AUTH_MODE": "api_key", "KG_FABRIC_API_KEYS": json.dumps(KEYS), "KG_FABRIC_USE_LIVE_LLM": "false",
            "KG_FABRIC_CONN_DOCS": root, "KG_FABRIC_JOB_WORKER": "",
        }  # fmt: skip
        server = subprocess.Popen([sys.executable, "-m", "enterprise_kg_fabric.cli", "serve", "--port", str(args.port)], env=env, stdout=subprocess.DEVNULL)
        c = Caller(f"http://127.0.0.1:{args.port}")
        try:
            for _ in range(120):
                try:
                    if server.poll() is not None or c.http.get("/readyz").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(1)
            run(c, folder)
        finally:
            server.terminate()
            server.wait(30)
    print("ALL PASS" if not c.failed else f"{c.failed} FAILED")
    return 1 if c.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
