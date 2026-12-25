"""
Runs ontology-anything ITSELF over real passages, with its own prompts and its own checks. Nothing of
this project touches the facts. For a comparison on the same passages with the same local model.

    python examples/competitors/oa_real_pages.py passages.jsonl out.jsonl --image IMAGE
    python examples/competitors/oa_real_pages.py passages.jsonl out.jsonl --image IMAGE --schema schema.json

Input: one {"case", "text"} per line. Output: one line per passage with
{"case", "facts": [{"subject", "relation", "object", "quote"}], "held", "llm_calls", "seconds"}. A passage
without a full answer has an "error" and is tried again when the same command runs again. All settings
go to <out>.settings.json.

The setup is what its documentation (README "Run it locally", docs/api.md) asks for:
  - the default strategy `grounded_v17` and the default evidence check `exact`
  - Ollama's native API with a context window of 16,384 tokens. Thinking is off, as in this project's own
    calls to the same model; `--think` turns it on
  - no schema: mode `auto`, where it makes its own classes and relations
  - with a schema: mode `strict` with `check_direction`. That check needs a schema, so `auto` runs without it
The "[Domain: ... | Section: ...]" line that this project puts before a passage is taken off, and the
section is given as the title of the source. Its authors use hosted models. Say so next to any result.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx

HEADER = re.compile(r"^\[Domain:[^\]]+\]\s*")


def config(args: argparse.Namespace) -> str:
    native = args.kind == "ollama"
    lines = [
        '[provider]\ndefault_provider = "local"\n\n[[providers]]\nname = "local"',
        f'kind = "{args.kind}"',
        f'base_url = "{args.ollama_url.rstrip("/")}{"" if native else "/v1"}"',
        f'text_model = "{args.model}"',
        f"max_output_tokens = {args.max_output_tokens}",
        f"timeout_secs = {args.timeout}",
    ]
    if native:
        lines += [f"num_ctx = {args.num_ctx}", f"think = {str(args.think).lower()}"]
    return "\n".join(lines) + "\n"


def start(args: argparse.Namespace, folder: Path) -> None:
    (folder / "config.toml").write_text(config(args), encoding="utf-8")
    subprocess.run(
        ["docker", "run", "-d", "--rm", "--name", args.name, "-p", f"127.0.0.1:{args.port}:8080",
         "--add-host", "host.docker.internal:host-gateway", "-v", f"{folder.as_posix()}/config.toml:/etc/oa.toml:ro",
         "-e", "ONTOLOGY_CONFIG=/etc/oa.toml", args.image],
        check=True, stdout=subprocess.DEVNULL,
    )  # fmt: skip


def options(args: argparse.Namespace, schema: dict | None) -> dict:
    out = {"output_format": "property_graph", "extraction_strategy": "grounded_v17", "verifier": "exact"}
    if schema is None:
        return {**out, "schema_mode": "auto"}
    return {**out, "schema_mode": "strict", "check_direction": True, "ontology_schema": schema}


def read(http: httpx.Client, row: dict, asked: dict) -> dict:
    title = re.search(r"\| Section: ([^\]]+)\]", row["text"][:400])
    opts = {**asked, "source_title": title.group(1) if title else "Passage", "source_tags": {"request": uuid.uuid4().hex}}
    started = time.perf_counter()
    out: dict = {"case": row["case"], "facts": [], "held": 0, "llm_calls": 0}
    try:
        answer = http.post(
            "/v1/ontology/extract",
            files={"file": ("passage.txt", HEADER.sub("", row["text"]).encode("utf-8"), "text/plain; charset=utf-8")},
            data={"options": json.dumps(opts)},
        )
        graph = answer.json()
        if answer.status_code != 200:
            out["error"] = f"HTTP {answer.status_code} {graph['error']['code']}: {graph['error']['message'][:300]}"
        else:
            names = {e["id"]: str(e["properties"].get("name") or e["id"]) for e in graph["entities"]}
            for r in graph["relations"]:
                quote = next((p["evidence"] for p in r["provenance"] if p.get("evidence")), "")
                fact = {"subject": names[r["source_id"]], "relation": r["type"], "object": names[r["target_id"]], "quote": quote}
                # A fact the text takes back is marked. It does not hold now.
                out["facts"].append({**fact, **({"status": r["status"]} if r.get("status") else {})})
            meta = graph["meta"]
            out |= {"held": len(graph.get("held", [])), "llm_calls": meta.get("ai_calls") or 0, "tokens_out": meta.get("tokens_out")}
            if meta.get("partial"):
                out["error"] = "partial: " + "; ".join(meta.get("warnings", []))[:300]
    except (httpx.HTTPError, ValueError) as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["seconds"] = round(time.perf_counter() - started, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("passages", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--image", required=True, help="Docker image built from ontology-anything")
    ap.add_argument("--schema", type=Path, help="schema file in its JSON format; left out: it makes its own")
    ap.add_argument("--model", default="qwen3:8b")
    ap.add_argument("--ollama-url", default="http://host.docker.internal:11434", help="as seen from the container")
    ap.add_argument("--kind", choices=("ollama", "openai_compatible"), default="ollama")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--think", action="store_true", help="let the model think first: several times slower")
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--timeout", type=int, default=300, help="seconds for one LLM call")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0, help="start no new passage after this time; run again to go on")
    ap.add_argument("--name", default="oa-real-pages")
    ap.add_argument("--port", type=int, default=18091)
    args = ap.parse_args()

    rows = [json.loads(x) for x in args.passages.read_text(encoding="utf-8").splitlines() if x.strip()][: args.limit or None]
    schema = json.loads(args.schema.read_text(encoding="utf-8")) if args.schema else None
    asked = options(args, schema)
    done = {}
    if args.out.exists():
        done = {r["case"]: r for r in map(json.loads, args.out.read_text(encoding="utf-8").splitlines()) if "error" not in r}
    image_id = subprocess.run(["docker", "image", "inspect", "-f", "{{.Id}}", args.image], capture_output=True, text=True, check=True).stdout.strip()
    settings = {"image": args.image, "image_id": image_id, "config": config(args), "options": asked, "passages": args.passages.name}
    settings_file = args.out.with_suffix(".settings.json")
    if done and settings_file.exists() and json.loads(settings_file.read_text(encoding="utf-8")) != settings:
        print(f"{args.out} was made with other settings. Choose another output file.", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    settings_file.write_text(json.dumps(settings, indent=1, ensure_ascii=False), encoding="utf-8")

    begun = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="oa_real_") as folder:
        start(args, Path(folder))
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{args.port}", timeout=args.timeout * 6, trust_env=False) as http:
                for _ in range(60):
                    try:
                        http.get("/readyz").raise_for_status()
                        break
                    except httpx.HTTPError:
                        time.sleep(0.5)
                for row in rows:
                    if row["case"] in done:
                        continue
                    if args.max_minutes and time.monotonic() - begun > args.max_minutes * 60:
                        print("time is up; run the same command again to go on")
                        break
                    done[row["case"]] = got = read(http, row, asked)
                    print(got["case"], len(got["facts"]), "facts", got["held"], "held", got["llm_calls"], "calls", got["seconds"], "s", got.get("error", ""), flush=True)
                    lines = [json.dumps(done[r["case"]], ensure_ascii=False) for r in rows if r["case"] in done]
                    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        finally:
            subprocess.run(["docker", "rm", "-f", args.name], stdout=subprocess.DEVNULL)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
