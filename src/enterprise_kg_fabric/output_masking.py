"""The last step of every REST answer: personal data and secrets are masked, see `pii_redaction.py`."""
from __future__ import annotations

import asyncio
import json
from typing import Any

from .pii_redaction import PresidioPIIRedactor

_LARGE = 32_000  # bytes. That takes about 8 ms; a larger answer goes to a thread, so that others need not wait
_PAGES = ("/docs", "/redoc", "/openapi.json", "/ui")  # hold no data


class MaskOutputMiddleware:
    """
    Sits outside of all routes, so that a new route cannot forget it. An answer in a form that cannot be
    read here is refused instead of sent as it is.
    """

    def __init__(self, app: Any, masker: PresidioPIIRedactor) -> None:
        self.app = app
        self.masker = masker

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http" or scope["path"] in _PAGES:
            await self.app(scope, receive, send)
            return
        start: dict[str, Any] = {}
        parts: list[bytes] = []

        async def hold(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                start.update(message)
                return
            parts.append(message.get("body", b""))
            if message.get("more_body", False):
                return
            body = b"".join(parts)
            headers = {k.lower(): v for k, v in start["headers"]}
            if body:
                kind = headers.get(b"content-type", b"").decode("latin-1")
                try:
                    body = await asyncio.to_thread(self._masked, body, kind) if len(body) > _LARGE else self._masked(body, kind)
                except Exception:
                    start["status"], body = 500, b'{"detail":"The answer could not be checked for personal data"}'
                    headers = {b"content-type": b"application/json"}
                headers[b"content-length"] = str(len(body)).encode()
            await send({**start, "headers": list(headers.items())})
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, hold)

    def _masked(self, body: bytes, kind: str) -> bytes:
        if "json" in kind:
            answer = json.loads(body)
            masked = self.masker.mask(answer)
            return body if masked == answer else json.dumps(masked, ensure_ascii=False, separators=(",", ":")).encode()
        if "zip" in kind:
            return self.masker.mask_file(body)  # type: ignore[return-value]
        return self.masker.scrub(body.decode("utf-8")).encode()
