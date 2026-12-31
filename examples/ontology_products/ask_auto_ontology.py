"""
Auto Ontology's own agent, called the way NVIDIA's evaluation calls it (resources_servers/auto_ontology_sql/app.py), with
its settings, and without the extra example queries and value lists that NVIDIA's team made for this benchmark.

Runs in an environment where `uv sync` of the evaluation was done, with the .env of the installation:

    python ask_auto_ontology.py questions.json run4.jsonl [questions at once]
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any

from auto_ontology_eval.env import load_env

load_env()

from auto_ontology.connectors import get_connectors  # noqa: E402
from auto_ontology.retrieval.text_to_sql.main import stream_agent_response  # noqa: E402
from auto_ontology.retrieval.text_to_sql.state import AgentRequest  # noqa: E402
from auto_ontology_eval.gym.agent_request import build_request  # noqa: E402
from auto_ontology_eval.gym.connectors import connector_for  # noqa: E402


def main() -> None:
    questions, out, at_once = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 2
    connectors, lock = {c.database_name: c for c in get_connectors()}, Lock()
    done = {json.loads(line)["question_id"] for line in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()

    def ask(q: dict[str, Any]) -> None:
        t0, answer, error, steps = time.perf_counter(), {}, "", 0
        try:
            request = build_request(question=q["question"], evidence=q.get("evidence") or "", connector=connector_for(connectors, q["db_id"]))
            for event in stream_agent_response(AgentRequest(**request)):
                kind = event.get("type")
                if kind == "step" and event.get("phase") == "end":
                    steps += 1
                elif kind == "sql" and event.get("sql"):
                    answer.setdefault("sql_code", event["sql"])
                elif kind == "result":
                    answer = event.get("answer") or answer
                elif kind == "error":
                    error = str(event.get("message") or "agent error")
                    answer = event.get("partial_answer") or answer
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        row = {
            "question_id": q["question_id"], "db_id": q["db_id"], "sql": str(answer.get("sql_code") or "").strip(), "steps": steps,
            "error": error[:500], "seconds": round(time.perf_counter() - t0, 1),
        }  # fmt: skip
        with lock, out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    todo = [q for q in json.loads(questions.read_text(encoding="utf-8")) if q["question_id"] not in done]
    with ThreadPoolExecutor(at_once) as pool:
        list(pool.map(ask, todo))
    print(len(todo), "asked", flush=True)


if __name__ == "__main__":
    main()
