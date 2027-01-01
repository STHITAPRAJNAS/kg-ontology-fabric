"""
One agent for all: it answers questions on tables with SQL. Only its tools for context differ.

    python examples/ontology_products/ask.py --questions questions.json --databases <folder> --context schema --out run1.jsonl
    python ... --context ours --url http://127.0.0.1:8099 --key KEY --out run2.jsonl
    python ... --context auto-ontology --url http://127.0.0.1:3001 --out run3.jsonl

`schema`: no product. All CREATE TABLE statements and column descriptions are in the prompt, made by NVIDIA's code.
`ours`: the context tools of this project, over MCP (`/mcp/context`).
`auto-ontology`: the tools of its MCP server with their names and descriptions, called where that server calls them.
Its `ask_question` is left out: it hands the question to NVIDIA's own agent, and that one is measured by
`ask_auto_ontology.py`.

Every run also has `run_sql`. A stopped run goes on where it was. `AUTO_ONTOLOGY_EVAL` is the folder of NVIDIA's
evaluation, `AUTO_ONTOLOGY_MCP` the folder `mcp` of Auto Ontology, `AUTH_SECRET` the one of its installation.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any

import httpx

MAX_CALLS = 12
MAX_CHARS = 24000  # of one tool result
SYSTEM = (
    "You answer a question about a SQLite database by writing one SQL query. You do not know the database. "
    "Find out with your tools which tables and columns you need, how they are joined and how the values are written. "
    "If you have tools for context, look there first. run_sql is for trying your query and for looking at values.\n"
    "Run your query with run_sql before you answer, and correct it if it fails or if the result cannot be right.\n"
    f"You have at most {MAX_CALLS} tool calls. The evidence, if there is one, is right: follow it.\n"
    "Return exactly the requested output fields and NO others: no counts, ids or other columns that help you to check. "
    'End with the final query between "```sql" and "```". It is run as it is, so it must be complete.'
)
RUN_SQL = {
    "type": "function",
    "function": {
        "name": "run_sql", "description": "Runs one read-only SQL query on the database of the question and returns the first 20 rows.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
    },
}


def run_sql(db: Path, sql: str) -> str:
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode(errors="ignore")
    end = time.time() + 30
    conn.set_progress_handler(lambda: time.time() > end, 10000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(21)
        head = [d[0] for d in cur.description or []]
        cells = [[c[:200] if isinstance(c, str) else c for c in r] for r in rows[:20]]
        return json.dumps({"columns": head, "rows": cells, "more_rows": len(rows) > 20}, ensure_ascii=False, default=str)
    except Exception as e:
        return json.dumps({"error": f"{type(e).__name__}: {e}"})
    finally:
        conn.close()


class Schema:
    """No product: everything about the database is in the prompt."""

    tools: list[dict[str, Any]] = []

    def __init__(self, databases: Path) -> None:
        sys.path.insert(0, os.environ["AUTO_ONTOLOGY_EVAL"])
        from auto_ontology_eval.gym.ddl import column_description_block, sqlite_schema_dump

        self.text = {
            p.name: f"{sqlite_schema_dump(p / f'{p.name}.sqlite')}\n\n{column_description_block(p / 'database_description')}".strip()
            for p in databases.iterdir() if p.is_dir()
        }

    def prompt(self, db: str) -> str:
        return f"The following is a SQL dump that describes the database and the tables in it.\n{self.text[db]}"

    def call(self, name: str, args: dict[str, Any]) -> str:
        raise KeyError(name)


class Ours:
    def __init__(self, url: str, key: str) -> None:
        self.http = httpx.Client(base_url=url, headers={"X-API-Key": key}, timeout=120)
        self.tools = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}}
            for t in self.rpc("tools/list")["tools"]
        ]

    def rpc(self, method: str, **params: Any) -> dict[str, Any]:
        a = self.http.post("/mcp/context", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).raise_for_status().json()
        return a["result"] if "result" in a else {"content": [{"text": json.dumps(a["error"])}]}

    def prompt(self, db: str) -> str:
        return ""

    def call(self, name: str, args: dict[str, Any]) -> str:
        return "\n".join(c.get("text", "") for c in self.rpc("tools/call", name=name, arguments=args)["content"])


class AutoOntology:
    def __init__(self, url: str) -> None:
        sys.path.insert(0, os.environ["AUTO_ONTOLOGY_MCP"])
        from auto_ontology_mcp.tools import CURATED

        # The way its gateway shows the backend that it belongs to the installation (gateway_auth.py)
        token = hmac.new(os.environ["AUTH_SECRET"].strip().encode(), b"auto-ontology-gateway-v1", hashlib.sha256).hexdigest()
        self.http = httpx.Client(base_url=url, headers={"x-auto-ontology-gateway-token": token}, timeout=120)
        paths = self.http.get("/openapi.json").raise_for_status().json()["paths"]
        self.paths, self.tools = {}, []
        for t in CURATED:
            params = paths[t.path][t.method.lower()].get("parameters", [])
            self.paths[t.name] = t.path
            self.tools.append({
                "type": "function",
                "function": {
                    "name": t.name, "description": t.description,
                    "parameters": {
                        "type": "object", "required": [p["name"] for p in params if p.get("required")],
                        "properties": {p["name"]: {k: v for k, v in p["schema"].items() if k != "title"} for p in params if p["in"] != "header"},
                    },
                },
            })  # fmt: skip

    def prompt(self, db: str) -> str:
        return ""

    def call(self, name: str, args: dict[str, Any]) -> str:
        path = self.paths[name]
        for k in re.findall(r"\{(\w+)\}", path):
            path = path.replace("{" + k + "}", str(args.pop(k, "")))
        return self.http.get(path, params={k: v for k, v in args.items() if v is not None}).text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, required=True)
    ap.add_argument("--databases", type=Path, required=True)
    ap.add_argument("--context", choices=["schema", "ours", "auto-ontology"], required=True)
    ap.add_argument("--url", default="")
    ap.add_argument("--key", default="")
    ap.add_argument("--llm", default="http://127.0.0.1:11434/v1", help="an address that speaks the OpenAI protocol")
    ap.add_argument("--model", default="qwen3.8:27b")
    ap.add_argument("--at-once", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    context: Any = Schema(a.databases) if a.context == "schema" else Ours(a.url, a.key) if a.context == "ours" else AutoOntology(a.url)
    llm, lock = httpx.Client(timeout=1800), Lock()
    done = {json.loads(line)["question_id"] for line in a.out.read_text(encoding="utf-8").splitlines()} if a.out.exists() else set()

    def ask(q: dict[str, Any]) -> None:
        t0, db = time.perf_counter(), q["db_id"]
        # What is the same for many questions comes first, so that a server can keep it
        parts = [f"### Database\n{db} (SQLite). In your tools for context it has the same name."]
        parts += [context.prompt(db)] if context.prompt(db) else []
        parts += [f"### Question\n{q['question']}"]
        parts += [f"### Evidence\n{q['evidence']}"] if q.get("evidence") else []
        talk: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]
        r: dict[str, Any] = {"question_id": q["question_id"], "db_id": db, "answer": "", "calls": [], "tokens_in": 0, "tokens_out": 0, "model_calls": 0, "error": ""}
        try:
            while True:
                body = {"model": a.model, "messages": talk, "temperature": 0, "seed": 1, "reasoning_effort": "none", "max_tokens": 4096}
                if len(r["calls"]) < MAX_CALLS:
                    body["tools"] = [*context.tools, RUN_SQL]
                m = llm.post(f"{a.llm}/chat/completions", json=body).raise_for_status().json()
                r["model_calls"] += 1
                r["tokens_in"] += m["usage"]["prompt_tokens"]
                r["tokens_out"] += m["usage"]["completion_tokens"]
                msg = m["choices"][0]["message"]
                asked = (msg.get("tool_calls") or []) if "tools" in body else []
                talk.append({"role": "assistant", "content": msg.get("content") or "", **({"tool_calls": asked} if asked else {})})
                if not asked:
                    r["answer"] = msg.get("content") or ""
                    if "```" in r["answer"] or "reminded" in r:
                        break
                    r["reminded"] = True
                    talk.append({"role": "user", "content": "Give the final query between ```sql and ```."})
                for c in asked:
                    name, raw = c["function"]["name"], c["function"]["arguments"]
                    if len(r["calls"]) >= MAX_CALLS:
                        text = "No tool calls are left. Give the final query."
                    else:
                        try:
                            args = json.loads(raw) if isinstance(raw, str) else raw
                            text = run_sql(a.databases / db / f"{db}.sqlite", args["sql"]) if name == "run_sql" else context.call(name, args)
                        except Exception as e:
                            text = f"{type(e).__name__}: {e}"
                        r["calls"].append({"tool": name, "arguments": raw, "chars": len(text), "start": text[:300]})
                    talk.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": text[:MAX_CHARS]})
                if len(r["calls"]) >= MAX_CALLS and asked:
                    talk.append({"role": "user", "content": "No tool calls are left. Give the final query between ```sql and ```."})
        except Exception as e:
            r["error"] = f"{type(e).__name__}: {e}"[:500]
        r["seconds"] = round(time.perf_counter() - t0, 1)
        with lock, a.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    todo = [q for q in json.loads(a.questions.read_text(encoding="utf-8")) if q["question_id"] not in done]
    with ThreadPoolExecutor(a.at_once) as pool:
        list(pool.map(ask, todo))
    print(f"{len(todo)} asked")


if __name__ == "__main__":
    main()
