from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlencode




async def _asgi_request(
    app: Any,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    raw_response: bool = False,
) -> tuple[int, Any]:
    """
    Executes a full ASGI request through Starlette/FastAPI (middleware, auth, Depends,
    routing, serialization) without requiring an OS event loop or TCP sockets.
    """
    body_bytes = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    raw_headers: list[tuple[bytes, bytes]] = []
    if json_body is not None:
        raw_headers.append((b"content-type", b"application/json"))
        raw_headers.append((b"content-length", str(len(body_bytes)).encode("ascii")))
    for k, v in (headers or {}).items():
        raw_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))

    clean_path = path
    inline_qs = ""
    if "?" in path:
        clean_path, inline_qs = path.split("?", 1)
    qs_str = urlencode(params) if params else inline_qs

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": clean_path,
        "raw_path": clean_path.encode("ascii"),
        "query_string": qs_str.encode("ascii"),
        "headers": raw_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    sent_body = False

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = 500
    resp_chunks: list[bytes] = []

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            resp_chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    raw_bytes = b"".join(resp_chunks)
    if raw_response:
        return status_code, raw_bytes
    raw_resp = raw_bytes.decode("utf-8")
    if not raw_resp:
        return status_code, {}
    try:
        parsed = json.loads(raw_resp)
    except json.JSONDecodeError:
        parsed = raw_resp
    return status_code, parsed


