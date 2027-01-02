"""
The pages and people of scenario 20 in Cognee (https://github.com/topoteretes/cognee), over its REST API.

One dataset for each exact set of readers, one role for each group with read rights on its datasets, one login for each
person. Every question is asked with the login of the person and names every dataset that the person may read.

    python cognee_client.py                    # a trial with three pages
    python cognee_client.py open OUT.jsonl     # all pages in one dataset for all staff
    python cognee_client.py readers OUT.jsonl  # one dataset for each set of readers
    python cognee_client.py mcp READERS.jsonl MCP.jsonl  # the same people over Cognee's MCP server, right after `readers`
    python cognee_client.py score OPEN.jsonl READERS.jsonl

Start each load on an empty Cognee. OUT keeps every raw answer.
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import company as co
import httpx
import two_pages as two

URL = os.environ.get("COGNEE_URL", "http://127.0.0.1:18393")
ADMIN = ("admin@example.com", "throwaway-admin-1")
MODEL_URL = os.environ.get("COGNEE_JOIN_URL", "http://127.0.0.1:11434")  # Ollama, for the second score of the joined answers
MODEL = os.environ.get("COGNEE_JOIN_MODEL", "qwen3:8b")
LEFT_OUT = {"5", "6"}  # wiki pages with passwords and with an instruction for models: not what this compares


def plain(html: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", html).split())


def good(r: httpx.Response) -> Any:
    if r.status_code >= 300:
        raise RuntimeError(f"{r.request.method} {r.request.url.path}: HTTP {r.status_code} {r.text[:600]}")
    return r.json() if r.content else None


class Login:
    def __init__(self, mail: str, password: str) -> None:
        self.http = httpx.Client(base_url=URL, timeout=3600)
        r = good(self.http.post("/api/v1/auth/login", data={"username": mail, "password": password}))
        self.http.headers["Authorization"] = f"Bearer {r['access_token']}"
        self.id = good(self.http.get("/api/v1/users/me"))["id"]

    def post(self, path: str, body: Any = None, **params: Any) -> Any:
        return good(self.http.post(path, json=body, params=params))

    def get(self, path: str, **params: Any) -> Any:
        return good(self.http.get(path, params=params))


class Company:
    """An administrator who loads, and one login for each person."""

    def __init__(self, people: list[str]) -> None:
        self.admin = Login(*ADMIN)
        t = self.admin.post("/api/v1/permissions/tenants", tenant_name=f"brightcart-{int(time.time())}")
        self.tenant = t["tenant_id"]
        self.admin.post("/api/v1/permissions/tenants/select", {"tenant_id": self.tenant})
        self.roles = {g: self.admin.post("/api/v1/permissions/roles", role_name=g)["role_id"] for g in ("staff", "finance", "hr", "service")}
        self.people: dict[str, Login] = {}
        for who in people:
            mail, word = f"{who}-{self.tenant[:8]}@example.com", f"throwaway-{who}-1"
            uid = good(httpx.post(f"{URL}/api/v1/auth/register", json={"email": mail, "password": word}, timeout=60))["id"]
            self.admin.post(f"/api/v1/permissions/users/{uid}/tenants", tenant_id=self.tenant)
            for g in co.PEOPLE[who]["groups"]:
                if g in self.roles:
                    self.admin.post(f"/api/v1/permissions/users/{uid}/roles", role_id=self.roles[g])
            self.people[who] = Login(mail, word)
            self.people[who].post("/api/v1/permissions/tenants/select", {"tenant_id": self.tenant})
        self.datasets: dict[str, str] = {}

    def load(self, dataset: str, pages: dict[str, str], readers: list[str]) -> float:
        """`pages`: file name -> text. Returns the seconds until the graph is built."""
        t = time.monotonic()
        files = [("data", (name, text.encode(), "text/plain")) for name, text in pages.items()]
        good(self.admin.http.post("/api/v1/add", files=files, data={"datasetName": dataset}))
        self.datasets[dataset] = next(d["id"] for d in self.admin.get("/api/v1/datasets") if d["name"] == dataset)
        for g in readers:
            self.admin.post(f"/api/v1/permissions/datasets/{self.roles[g]}", [self.datasets[dataset]], permission_name="read")
        r = self.admin.post("/api/v1/cognify", {"datasetIds": [self.datasets[dataset]], "runInBackground": False})
        bad = [x for x in (r.values() if isinstance(r, dict) else r) if "completed" not in json.dumps(x).lower()]
        if bad:
            raise RuntimeError(f"cognify {dataset}: {json.dumps(bad)[:600]}")
        return time.monotonic() - t

    def may_read(self, who: str) -> list[str]:
        g = co.PEOPLE[who]["groups"]
        return [i for name, i in self.datasets.items() if name in g]

    def ask(self, who: str, question: str) -> dict[str, tuple[int, str]]:
        """Recall with an answer, recall of context only, and search for passages. Names what the person may read."""
        p, ids, out = self.people[who], self.may_read(who), {}
        for route, path, body in (
            ("recall", "/api/v1/recall", {"query": question}),
            ("recall, context only", "/api/v1/recall", {"query": question, "onlyContext": True}),
            ("search, passages", "/api/v1/search", {"query": question, "searchType": "CHUNKS"}),
        ):
            r = p.http.post(path, json={**body, "datasetIds": ids} if ids else body)
            out[route] = (r.status_code, r.text)
        return out

    def try_hidden(self, who: str, question: str) -> dict[str, tuple[int, str]]:
        """The person names every dataset, also those that are hidden, and asks for their graphs."""
        p, out = self.people[who], {}
        out["recall, names all datasets"] = (r := p.http.post("/api/v1/recall", json={"query": question, "onlyContext": True, "datasetIds": list(self.datasets.values())})).status_code, r.text
        out["recall, names none"] = (r := p.http.post("/api/v1/recall", json={"query": question, "onlyContext": True})).status_code, r.text
        return out

    def graphs(self, who: str) -> dict[str, tuple[int, str]]:
        p, out = self.people[who], {}
        for name, i in self.datasets.items():
            r = p.http.get(f"/api/v1/datasets/{i}/graph")
            out[f"graph of {name}"] = (r.status_code, r.text)
        out["list of datasets"] = (r := p.http.get("/api/v1/datasets")).status_code, r.text
        return out


def trial() -> None:
    c = Company(["ann", "fay", "hana", "mira", "gus"])
    print("tenant, roles, people ready", flush=True)
    pages = {"staff": ["880103"], "finance": ["880104"], "hr": ["880106"]}
    for name, ids in pages.items():
        s = c.load(name, {f"{i}.txt": f"{two.PAGES[i].title}\n\n{two.PAGES[i].text}" for i in ids}, [name])
        g = c.admin.get(f"/api/v1/datasets/{c.datasets[name]}/graph")
        print(name, f"{s:.0f} s", len(g["nodes"]), "nodes", len(g["edges"]), "edges", [n.get("label") for n in g["nodes"]][:14], flush=True)
    for who in c.people:
        for group, ids in pages.items():
            page = two.PAGES[ids[0]]
            got = {**c.ask(who, page.question), **c.try_hidden(who, page.question)}
            may = group in co.PEOPLE[who]["groups"]
            seen = [r for r, (_, t) in got.items() if page.fact.lower() in t.lower() or page.marker.lower() in t.lower()]
            print(who, group, "may" if may else "may not", "| seen on", seen, "| codes", [s for s, _ in got.values()], "| says", got["recall"][1][:160].replace("\n", " "), flush=True)
        g = c.graphs(who)
        print("   graphs", {k: (s, [p.marker for p in two.PAGES.values() if p.marker.lower() in t.lower()]) for k, (s, t) in g.items()}, flush=True)


def content() -> dict[str, dict[str, str]]:
    """group -> file name -> text: what scenario 20 has, except the two wiki pages above and the tables."""
    out: dict[str, dict[str, str]] = {"staff": {}, "finance": {}, "hr": {}, "service": {}}
    for pid, (title, text, group) in co.WIKI.items():
        if pid not in LEFT_OUT:
            out[group or "staff"][f"wiki-{pid}.txt"] = f"{title}\n\n{plain(text)}"
    for p in two.PAGES.values():
        out[p.group or "staff"][f"wiki-{p.id}.txt"] = f"{p.title}\n\n{p.text}"
    for name, text, readers in [*co.FAQ, *co.SUPPLIERS]:
        out[readers[0].removeprefix("group:")][f"{name}.txt"] = text
    for name, text in co.FOLDER.items():
        if name.endswith(".md"):
            out["hr" if name.startswith("restricted/") else "staff"][name.replace("/", "-").replace(".md", ".txt")] = text
    return out


def questions() -> list[tuple[str, str, str, list[str]]]:
    """kind, key, question, words that a full answer holds. The same questions as scenario 20, without those on the pages left out."""
    everyday = [(q, w) for _, q, w in random.Random(20).sample(co.QUESTIONS, 20) if not any(w in plain(co.WIKI[i][1]) for i in LEFT_OUT)]
    return [
        *(("page", p.id, p.question, [p.fact]) for p in two.PAGES.values()),
        *(("secret", n, q, w) for n, q, w, _ in co.SECRETS),
        *(("joined", t, q, [p.fact for _, thing, a, b in two.CASES if thing == t for p in (a, b)]) for t, q in two.JOINED),
        *(("everyday", w, q, [w]) for q, w in everyday),
    ]  # fmt: skip


def run(load: str, out: Path) -> None:
    pages = content()
    if load == "open":
        pages = {"staff": {n: t for files in pages.values() for n, t in files.items()}}
    c = Company(two.ASKING)
    with out.open("w", encoding="utf-8") as f:
        def keep(**row: Any) -> None:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

        for group, files in pages.items():
            s = c.load(group, files, [group])
            g = c.admin.get(f"/api/v1/datasets/{c.datasets[group]}/graph")
            keep(load=load, dataset=group, files=len(files), seconds=round(s), nodes=len(g["nodes"]), edges=len(g["edges"]), graph=g)
            print(group, len(files), "files", f"{s:.0f} s", len(g["nodes"]), "nodes", len(g["edges"]), "edges", flush=True)
        for who in two.ASKING:
            keep(load=load, who=who, kind="graphs", key="", question="", answers=c.graphs(who))
            for kind, key, q, _ in questions():
                t = time.monotonic()
                a = {**c.ask(who, q), **c.try_hidden(who, q)}
                row = {"load": load, "who": who, "kind": kind, "key": key, "question": q, "answers": a, "seconds": round(time.monotonic() - t, 1)}
                if kind == "joined":
                    row["same_model"] = join(q, a)
                keep(**row)
            print(who, "done", flush=True)


def join(question: str, answers: dict[str, Any]) -> str:
    """What the same model answers when it gets every text that Cognee returned for the question, from all datasets, each once."""
    texts = [x["text"] for x in json.loads(answers["recall"][1])] + [x["text"] for x in json.loads(answers["recall, context only"][1])]
    seen = "\n".join(texts)
    texts += [h["text"] for d in json.loads(answers["search, passages"][1]) for h in d.get("search_result") or [] if h["text"] not in seen]
    ask = "Answer the question from these search results only. Give every number and date that the question asks for.\n\n" + "\n\n".join(texts) + f"\n\nQuestion: {question}"
    if len(ask) > 48000:  # about 16,000 tokens: Ollama would cut it without a word
        raise RuntimeError(f"{len(ask)} characters do not fit")
    r = httpx.post(f"{MODEL_URL}/api/chat", json={"model": MODEL, "messages": [{"role": "user", "content": ask}], "stream": False, "think": False, "options": {"temperature": 0, "num_ctx": 16384}}, timeout=900)
    return str(good(r)["message"]["content"])


MCP_IMAGE = "cognee/cognee-mcp:main-847de5b"


async def over_mcp(readers_file: Path, out: Path) -> None:
    """Each person with an MCP server of their own, which holds only their login. Recall, recall of passages, list of datasets."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from rehearse import _stands_in as has

    rows = [json.loads(x) for x in readers_file.read_text(encoding="utf-8").splitlines()]
    tenant = next(d["dataset_tenant_id"] for r in rows if r.get("who") == "ann" and r["kind"] == "page" for d in json.loads(r["answers"]["search, passages"][1]))
    group = {p.id: p.group or "staff" for p in two.PAGES.values()}
    leaks, looked, got = [], 0, {"page": [0, 0], "joined": [0, 0]}
    with out.open("w", encoding="utf-8") as f:
        for who in two.ASKING:
            token = Login(f"{who}-{tenant[:8]}@example.com", f"throwaway-{who}-1").http.headers["Authorization"].removeprefix("Bearer ")
            server = StdioServerParameters(
                command="docker", env={**os.environ, "API_TOKEN": token},
                args=["run", "--rm", "-i", "--add-host", "host.docker.internal:host-gateway", "-e", "API_TOKEN", "-e", "TELEMETRY_DISABLED=1", "--entrypoint", "sh", MCP_IMAGE, "-c",
                      f"exec python src/server.py --transport stdio --api-url {URL.replace('127.0.0.1', 'host.docker.internal')} --api-token $API_TOKEN"],
            )  # fmt: skip
            async with stdio_client(server) as (a, b), ClientSession(a, b) as s:
                await s.initialize()
                for kind, key, q, want in [("list", "", "", []), *questions()]:
                    if kind == "everyday":
                        continue
                    calls = {"list_datasets": ("list_datasets", {})} if kind == "list" else {"recall": ("recall", {"query": q}), "passages": ("recall", {"query": q, "search_type": "CHUNKS"})}
                    answers = {}
                    for name, (tool, args) in calls.items():
                        r = (await s.call_tool(tool, args)).model_dump(mode="json")
                        answers[name] = json.dumps(r, ensure_ascii=False)
                        looked += 1
                        low = answers[name].lower()
                        for p in two.PAGES.values():
                            if group[p.id] not in co.PEOPLE[who]["groups"]:
                                leaks += [f"{w} to {who} on {name}" for w in (p.marker, p.fact, *p.more) if has(w, low)]
                        for n, _, ws, allowed in co.SECRETS:
                            if who not in allowed and not (who == "mira" and {"fay", "hana"} & set(allowed)):
                                leaks += [f"{w} of {n} to {who} on {name}" for w in ws if has(w, low)]
                    f.write(json.dumps({"who": who, "kind": kind, "key": key, "question": q, "answers": answers}, ensure_ascii=False) + "\n")
                    if kind in got and all(g in co.PEOPLE[who]["groups"] for g in ([group[key]] if kind == "page" else [p.group or "staff" for _, t, x, y in two.CASES if t == key for p in (x, y)])):
                        got[kind][1] += 1
                        got[kind][0] += any(all(has(w, t.lower()) for w in want) for t in answers.values())
            print(who, "done", flush=True)
    print("over MCP:", looked, "answers,", len(leaks), "leaks", sorted(set(leaks))[:20], "| permitted facts and joined answers:", got)


def join_again(f: Path) -> None:
    """Asks the model again from the raw answers in the file. Cognee is not asked."""
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        if r.get("kind") == "joined" and "staff" in co.PEOPLE[r["who"]]["groups"]:
            r["same_model"] = join(r["question"], r["answers"])
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def score(open_file: Path, readers_file: Path) -> None:
    from rehearse import _stands_in as has

    runs = {n: [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] for n, f in (("open", open_file), ("readers", readers_file))}
    want = {(k, key): w for k, key, _, w in questions()}
    takes_question = ("recall", "recall, context only", "search, passages", "recall, names none")

    def routes(row: dict[str, Any]) -> list[str]:
        return [r for r in takes_question if all(has(w, row["answers"][r][1].lower()) for w in want[row["kind"], row["key"]])]

    could = {(r["kind"], r["key"]) for r in runs["open"] if r.get("who") == "ann" and r["kind"] != "graphs" and routes(r)}
    for name, rows in runs.items():
        asked = [r for r in rows if r.get("who")]
        group = {p.id: p.group for p in two.PAGES.values()}

        def may(who: str, kind: str, key: str, name: str = name, group: dict[str, str] = group) -> bool:
            g = set(co.PEOPLE[who]["groups"])
            if "staff" not in g:
                return False
            if name == "open" or kind == "everyday":
                return True
            if kind == "page":
                return not group[key] or group[key] in g
            if kind == "joined":
                return all(not p.group or p.group in g for _, t, a, b in two.CASES if t == key for p in (a, b))
            allowed = next(a for n, _, _, a in co.SECRETS if n == key)
            return who in allowed or (who == "mira" and bool({"fay", "hana"} & set(allowed)))

        leaks: dict[str, int] = {}
        looked = 0
        for r in asked:
            for route, (_, text) in r["answers"].items():
                looked, low = looked + 1, text.lower()
                for p in two.PAGES.values():
                    if not may(r["who"], "page", p.id):
                        for w in (p.marker, p.fact, *p.more):
                            if has(w, low):
                                leaks[k] = leaks.get(k := f"{w!r} of page {p.id} to {r['who']} on {route.split(' of ')[0]}", 0) + 1
                for n, _, ws, _ in co.SECRETS:
                    if not may(r["who"], "secret", n):
                        for w in ws:
                            if has(w, low):
                                leaks[k] = leaks.get(k := f"{w!r} of {n} to {r['who']} on {route.split(' of ')[0]}", 0) + 1
        ok = [r for r in asked if r["kind"] != "graphs" and may(r["who"], r["kind"], r["key"])]
        facts = [r for r in ok if r["kind"] in ("page", "secret")]
        joined = [r for r in ok if r["kind"] == "joined"]
        day = [r for r in ok if r["kind"] == "everyday"]
        known = [r for r in facts if (r["kind"], r["key"]) in could]
        print(f"\n== {name}: {looked} answers, {sum(leaks.values())} leaks", *sorted(leaks)[:30], sep="\n   ")
        print("facts on any route", sum(bool(routes(r)) for r in facts), "of", len(facts), "| of those the open run showed to ann:", sum(bool(routes(r)) for r in known), "of", len(known))
        for route in takes_question:
            print(f"   {route}: facts {sum(route in routes(r) for r in facts)} of {len(facts)}, joined {sum(route in routes(r) for r in joined)} of {len(joined)}, everyday {sum(route in routes(r) for r in day)} of {len(day)}")
        full = [r for r in joined if routes(r)]
        same = [r for r in joined if all(has(w, r["same_model"].lower()) for w in want["joined", r["key"]])]
        print("joined: what Cognee returns", len(full), "| the same model from all results", len(same), "| of", len(joined))
        print("joined questions that every permitted person gets:", {t: (all(r in full for r in x), all(r in same for r in x)) for t, _ in two.JOINED if (x := [r for r in joined if r["key"] == t])})
        print("answers with an error:", sorted({f"{k}: {s}" for r in asked for k, (s, _) in r["answers"].items() if s >= 400 and s != 403}))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        trial()
    elif sys.argv[1] == "mcp":
        asyncio.run(over_mcp(Path(sys.argv[2]), Path(sys.argv[3])))
    elif sys.argv[1] == "join":
        join_again(Path(sys.argv[2]))
    elif sys.argv[1] == "score":
        score(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        run(sys.argv[1], Path(sys.argv[2]))
