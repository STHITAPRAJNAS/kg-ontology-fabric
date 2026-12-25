"""
A small local relay in front of a hosted model, used by `public_bench.py --provider gateway`.

Both systems send their OpenAI-style requests to it, and it passes them on to one gateway, for example
LiteLLM in front of Amazon Bedrock. So calls and tokens of both are counted in the same way, the key
stays in this process, and both get the same treatment where newer Claude models are strict:

  * `temperature` and the like are removed, because Claude Sonnet 5 and later refuse them
  * a low answer limit is raised, because these models think first and that counts as answer
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

NOT_SENT = ("temperature", "top_p", "top_k", "chat_template_kwargs")


class Meter:
    def __init__(self) -> None:
        self.calls = self.tokens_in = self.tokens_out = self.cut = 0
        self._lock = threading.Lock()

    def add(self, answer: dict[str, Any]) -> None:
        usage = answer.get("usage") or {}
        with self._lock:
            self.calls += 1
            self.tokens_in += int(usage.get("prompt_tokens") or 0)
            self.tokens_out += int(usage.get("completion_tokens") or 0)
            self.cut += any(c.get("finish_reason") == "length" for c in answer.get("choices") or [])

    def read(self) -> dict[str, int]:
        with self._lock:
            return {"calls": self.calls, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out, "cut_answers": self.cut}


def adapt(body: dict[str, Any], model: str, least_output: int) -> dict[str, Any]:
    body = {k: v for k, v in body.items() if k not in NOT_SENT}
    asked = body.pop("max_completion_tokens", None) or body.get("max_tokens") or 0
    return body | {"model": model, "max_tokens": max(int(asked), least_output)}


def start(url: str, key: str, model: str, least_output: int, timeout: float) -> tuple[str, Meter, ThreadingHTTPServer]:
    """Returns the local address (`.../v1`), the counter, and the server to shut down."""
    meter = Meter()

    class Relay(BaseHTTPRequestHandler):
        def _answer(self, status: int, content: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path != "/v1/chat/completions":
                return self._answer(404, b'{"error": "only chat completions"}')
            try:
                r = httpx.post(
                    f"{url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {key}"},
                    json=adapt(json.loads(body), model, least_output),
                    timeout=timeout,
                )
            except httpx.HTTPError as exc:
                return self._answer(502, json.dumps({"error": type(exc).__name__}).encode())
            if r.is_success:
                meter.add(r.json())
            self._answer(r.status_code, r.content)

        def log_message(self, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Relay)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/v1", meter, server
