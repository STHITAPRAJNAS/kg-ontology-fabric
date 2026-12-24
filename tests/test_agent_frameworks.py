"""
Agents reach the service over MCP. The first tests check the protocol; the last one lets Google's ADK
run an agent against a live server (skipped when google-adk is not installed). No model is called.
"""
from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from enterprise_kg_fabric.api import create_kg_fabric_app
from enterprise_kg_fabric.auth import AuthConfig, AuthMode
from enterprise_kg_fabric.models import RawDocumentInput
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

KEYS = {
    "key-disputes": {"tenant_id": "acme", "role": "reader", "acl_groups": ["group:disputes"]},
    "key-other": {"tenant_id": "acme", "role": "reader", "acl_groups": ["group:other"]},
}
QUESTION = "chargeback evidence deadline"


async def _app() -> Any:
    svc = EnterpriseKGOntologyService()
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id="d1", kb_id="kb", tenant_id="acme", title="Chargeback evidence deadline",
                          content="The chargeback evidence deadline is 45 days.", acl_groups=["group:disputes"])]
    )  # fmt: skip
    return create_kg_fabric_app(svc, auth_config=AuthConfig(mode=AuthMode.API_KEY, api_keys=KEYS))


def _rpc(method: str, **params: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}


async def test_the_context_endpoint_offers_few_tools_and_takes_identity_from_the_token() -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=await _app()), base_url="http://t") as c:
        async def call(key: str, method: str, **params: Any) -> dict[str, Any]:
            r = await c.post("/mcp/context", json=_rpc(method, **params), headers={"Authorization": f"Bearer {key}"})
            assert r.status_code == 200
            return r.json()

        assert (await c.post("/mcp/context", json=_rpc("tools/list"))).status_code == 401
        tools = (await call("key-disputes", "tools/list"))["result"]["tools"]
        assert tools[0]["name"] == "get_context" and len(tools) <= 9
        assert [t["name"] for t in tools if not t["annotations"]["readOnlyHint"]] == ["report_context_feedback"]
        assert not [t["name"] for t in tools if {"tenant_id", "caller_acl_groups"} & set(t["inputSchema"]["properties"])]
        # A model that makes up an identity gets the token's identity
        made_up = {"query": QUESTION, "tenant_id": "enterprise_default", "caller_acl_groups": ["group:disputes"]}
        for key, seen in (("key-disputes", True), ("key-other", False)):
            r = (await call(key, "tools/call", name="search_vector_chunks", arguments=made_up))["result"]
            assert r["isError"] is False and ("45 days" in r["content"][0]["text"]) is seen
        assert "error" in await call("key-disputes", "tools/call", name="ingest_raw_documents", arguments={"documents": []})


async def test_a_failed_tool_call_is_readable_and_a_notification_gets_no_body() -> None:
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=await _app()), base_url="http://t", headers={"Authorization": "Bearer key-disputes"}) as c:
        r = (await c.post("/mcp", json=_rpc("tools/call", name="get_context", arguments={"query": ""}))).json()
        assert r["result"]["isError"] is True and "query" in r["result"]["content"][0]["text"]
        r = (await c.post("/mcp", json=_rpc("tools/call", name="ingest_raw_documents", arguments={"documents": []}))).json()
        assert "writer" in r["error"]["message"]
        assert (await c.post("/mcp", json=_rpc("tools/call", name="nope", arguments={}))).json()["error"]
        note = await c.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert note.status_code == 202 and not note.content


@asynccontextmanager
async def _live(app: Any) -> AsyncIterator[str]:
    import uvicorn

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.05)
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await task


async def test_an_adk_agent_fetches_knowledge_at_run_time(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("google.adk")
    from google.adk.agents import LlmAgent
    from google.adk.models import BaseLlm, LlmResponse
    from google.adk.runners import InMemoryRunner
    from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams
    from google.genai import types

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    seen: dict[str, Any] = {}

    class Scripted(BaseLlm):
        """Asks for the context, then repeats what came back. Stands in for a real model."""

        async def generate_content_async(self, llm_request: Any, stream: bool = False) -> Any:
            seen["tools"] = sorted(llm_request.tools_dict)
            last = llm_request.contents[-1].parts[-1]
            part = (
                types.Part(text=str(last.function_response.response))
                if last.function_response
                else types.Part(function_call=types.FunctionCall(name="search_vector_chunks", args={"query": QUESTION}))
            )
            yield LlmResponse(content=types.Content(role="model", parts=[part]))

    async def ask(url: str, key: str) -> str:
        tools = McpToolset(
            connection_params=StreamableHTTPConnectionParams(url=f"{url}/mcp/context"),
            header_provider=lambda ctx: {"Authorization": f"Bearer {ctx.state['key']}"},
        )
        runner = InMemoryRunner(agent=LlmAgent(name="helper", model=Scripted(model="scripted"), tools=[tools]), app_name="app")
        session = await runner.session_service.create_session(app_name="app", user_id="u", state={"key": key})
        text = ""
        async for ev in runner.run_async(user_id="u", session_id=session.id, new_message=types.Content(role="user", parts=[types.Part(text=QUESTION)])):
            text = "".join(p.text or "" for p in ev.content.parts) if ev.content and ev.content.parts else text
        await runner.close()
        return text

    async with _live(await _app()) as url:
        assert "45 days" in await ask(url, "key-disputes")
        assert "45 days" not in await ask(url, "key-other")
    assert "get_context" in seen["tools"] and "ingest_raw_documents" not in seen["tools"]
