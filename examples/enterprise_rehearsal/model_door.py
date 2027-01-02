"""
A door to Ollama for both tools. It speaks the OpenAI protocol and Ollama's own, sets what both get (context length, no
thinking, temperature 0, one request at a time), keeps every answer, and counts by caller:  http://127.0.0.1:18394/NAME/...
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request, Response

UP, KEEP = os.environ.get("DOOR_LLM", "http://127.0.0.1:11434"), Path(os.environ.get("DOOR_KEEP", "door_keep"))
MODEL, CTX = os.environ.get("DOOR_MODEL", "qwen3:8b"), int(os.environ.get("DOOR_CTX", "16384"))
KEEP.mkdir(exist_ok=True, parents=True)
app, http, one = FastAPI(), httpx.AsyncClient(timeout=1800), asyncio.Semaphore(1)
n: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))


async def ask(who: str, body: dict[str, Any], path: str = "chat") -> tuple[int, dict[str, Any]]:
    body |= {"model": MODEL, "stream": False, "think": False}
    body["options"] = (body.get("options") or {}) | {"temperature": 0, "seed": 1, "num_ctx": CTX}
    f = KEEP / (hashlib.sha256((path if path != "chat" else "").encode() + json.dumps(body, sort_keys=True).encode()).hexdigest() + ".json")
    if f.exists():
        n[who]["kept"] += 1
        return 200, json.loads(f.read_text(encoding="utf-8"))
    async with one:
        t = time.time()
        r = await http.post(f"{UP}/api/{path}", json=body)
    n[who]["asked"] += 1
    n[who]["seconds"] += round(time.time() - t, 1)
    if r.status_code != 200:
        n[who]["errors"] += 1
        with open(KEEP.parent / "door_errors.log", "a", encoding="utf-8") as e:
            e.write(json.dumps({"who": who, "status": r.status_code, "text": r.text[:500]}) + "\n")
        return r.status_code, {"error": r.text[:500]}
    a = r.json()
    n[who]["tokens_in"] += a.get("prompt_eval_count", 0)
    n[who]["tokens_out"] += a.get("eval_count", 0)
    n[who]["most_tokens_in"] = max(n[who]["most_tokens_in"], a.get("prompt_eval_count", 0))
    n[who]["cut"] += a.get("done_reason") == "length"
    f.write_text(json.dumps(a | {"_asked": body.get("messages") or [body.get("system"), body.get("prompt")]}, ensure_ascii=False), encoding="utf-8")
    return 200, a


@app.get("/count")
async def count() -> dict[str, Any]:
    return n


@app.post("/{who}/api/chat")
async def native(who: str, r: Request) -> Response:
    s, a = await ask(who, await r.json())
    a.pop("_asked", None)
    return Response(json.dumps(a), s, media_type="application/json")


@app.post("/{who}/v1/chat/completions")
@app.post("/{who}/chat/completions")
async def openai(who: str, r: Request) -> Response:
    b = await r.json()
    msgs = []
    for m in b["messages"]:
        c = m.get("content")
        m = {"role": m["role"], "content": c if isinstance(c, str) else "".join(p.get("text", "") for p in c or []), **({"tool_calls": m["tool_calls"]} if m.get("tool_calls") else {})}
        for t in m.get("tool_calls") or []:
            if isinstance(t["function"]["arguments"], str):
                t["function"]["arguments"] = json.loads(t["function"]["arguments"])
        msgs.append(m)
    body: dict[str, Any] = {"messages": msgs}
    if b.get("tools"):
        body["tools"] = b["tools"]
    form = b.get("response_format") or {}
    if form.get("type") == "json_schema":
        body["format"] = form["json_schema"]["schema"]
    elif form.get("type") == "json_object":
        body["format"] = "json"
    most = b.get("max_completion_tokens") or b.get("max_tokens")
    if most:
        body["options"] = {"num_predict": min(int(most), CTX // 2)}
    n[who]["as " + (form.get("type") or ("tools" if b.get("tools") else "text"))] += 1
    s, a = await ask(who, body)
    if s != 200:
        return Response(json.dumps(a), s, media_type="application/json")
    m = a["message"]
    calls = [{"id": f"c{i}", "type": "function", "function": {"name": t["function"]["name"], "arguments": json.dumps(t["function"]["arguments"])}} for i, t in enumerate(m.get("tool_calls") or [])]
    u = {"prompt_tokens": a.get("prompt_eval_count", 0), "completion_tokens": a.get("eval_count", 0)}
    msg = {"role": "assistant", "content": m.get("content", ""), **({"tool_calls": calls} if calls else {})}
    end = "tool_calls" if calls else ("length" if a.get("done_reason") == "length" else "stop")
    out = {"id": "x", "object": "chat.completion", "created": int(time.time()), "model": MODEL, "choices": [{"index": 0, "message": msg, "finish_reason": end}], "usage": u | {"total_tokens": sum(u.values())}}
    return Response(json.dumps(out), 200, media_type="application/json")


@app.post("/{who}/api/generate")
async def generate(who: str, r: Request) -> Response:
    b = await r.json()
    n[who]["generate, " + ("with a form" if b.get("format") else "text") + (", asked to stream" if b.get("stream") else "")] += 1
    s, a = await ask(who, b, "generate")
    a.pop("_asked", None)
    return Response(json.dumps(a) + "\n", s, media_type="application/json")


@app.post("/{who}/api/show")
async def show(who: str, r: Request) -> Any:
    return (await http.post(f"{UP}/api/show", json={"model": MODEL})).json()


@app.middleware("http")
async def log_missing(r: Request, go: Any) -> Any:
    a = await go(r)
    if a.status_code >= 400:
        print(r.method, r.url.path, a.status_code, flush=True)
    return a


@app.get("/{who}/api/tags")
async def tags(who: str) -> Any:
    return (await http.get(f"{UP}/api/tags")).json()


@app.get("/{who}/v1/models")
async def models(who: str) -> Any:
    return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}


uvicorn.run(app, host="127.0.0.1", port=18394, log_level="warning")
