"""Data is stored as the source holds it. Card numbers and the like are masked in everything that leaves the service."""
from __future__ import annotations

import io
import json
import zipfile
from types import SimpleNamespace

import httpx
import pytest

from enterprise_kg_fabric import EnterpriseKGOntologyService, RawDocumentInput, pii_redaction
from enterprise_kg_fabric.api import create_kg_fabric_app
from enterprise_kg_fabric.mcp_server import KGFabricMcpServer
from enterprise_kg_fabric.output_masking import MaskOutputMiddleware
from enterprise_kg_fabric.pii_redaction import PIIRedactionMode, PresidioPIIRedactor

SSN, CARD, IBAN = "536-90-4399", "4111 1111 1111 1111", "DE89 3704 0044 0532 0130 00"
AWS, SECRET = "AKIA" + "0" * 16, "hunter2-hunter2"
HIDDEN = (SSN, CARD, IBAN, AWS, SECRET)
TEXT = (
    f"Refund case of Ana Ruiz (ana.ruiz@corp.example, 415-555-0199): SSN {SSN}, card {CARD}, IBAN {IBAN}. "
    f"The refund-api uses key {AWS} and password: '{SECRET}'. Refunds are paid within 30 days. See CVE-2026-9981."
)


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        (f"SSN {SSN}.", "SSN <US_SSN>."),
        ("536 90 4399", "<US_SSN>"),
        ("SSN: 536904399", "SSN: <US_SSN>"),
        (f"{CARD} 12/27", "<CREDIT_CARD> 12/27"),
        (f"4 {CARD}", "4 <CREDIT_CARD>"),
        ("378282246310005 and 5555-5555-5555-4444", "<CREDIT_CARD> and <CREDIT_CARD>"),
        (f"{IBAN} BIC COBADEFF", "<IBAN_CODE> BIC COBADEFF"),
        ("bank account number: 12345678", "bank account number: <US_BANK_NUMBER>"),
        ('{"password": "%s"}' % SECRET, '{"password": "<GENERIC_API_SECRET>"}'),
        ("-----BEGIN RSA PRIVATE" + " KEY-----\nabc\ndef\n-----END RSA PRIVATE KEY----- ok", "<PRIVATE_KEY> ok"),
    ],
)
def test_values_with_a_fixed_form_are_masked(text: str, masked: str) -> None:
    assert PresidioPIIRedactor().scrub(text) == masked


@pytest.mark.parametrize(
    "text",
    [
        "4111 1111 1111 1112", "order 1745551234567", "0.4111111111111111", "AWS account 123456789012", "v1.2.3-45-6789",
        "123-45-67890", "Ana Ruiz, ana@corp.example, 415-555-0199", "GB12ABCD0000000000001", "3f1c4111111111111111ab", "token budget: 30000",
    ],
)
def test_other_numbers_and_names_stay(text: str) -> None:
    assert PresidioPIIRedactor().scrub(text) == text


async def _app() -> tuple[EnterpriseKGOntologyService, httpx.AsyncClient]:
    svc = EnterpriseKGOntologyService(min_kb_support_for_approval=1, min_chunk_support_for_approval=1)
    await svc.ingest_raw_documents([RawDocumentInput(doc_id="d1", kb_id="kb", tenant_id="t", title=f"Case {SSN}", content=TEXT, acl_groups=["public"])])
    await svc.build_or_update_knowledge_graph(tenant_id="t", incremental=False)
    app = create_kg_fabric_app(service=svc)
    return svc, httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.asyncio
async def test_the_source_text_is_stored_and_every_way_out_masks_it() -> None:
    svc, api = await _app()
    stored = [c for kb in svc.vector_store._kb_tables.values() for c in kb.values()]
    assert all(v in " ".join(c.text for c in stored) for v in HIDDEN), "nothing is changed on the way in"

    q = {"tenant_id": "t", "query": "refund case Ana Ruiz", "caller_acl_groups": ["public"]}
    answers = {
        "context": await api.post("/v1/context", json=q),
        "chunks": await api.post("/v1/search/chunks", json=q),
        "rag": await api.post("/v1/rag/query", json=q),
        "echo": await api.post("/v1/context", json={**q, "query": f"who has {SSN}?"}),
        "tool": await api.post("/v1/mcp/call", json={"tool_name": "get_context", "arguments": q}),
        "mcp": await api.post("/mcp/context", json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "get_context", "arguments": q}}),
        "okf": await api.get("/v1/ontology/export.okf.json?tenant_id=t&include_evidence_passages=true"),
        "graph": await api.get("/v1/graph/export?tenant_id=t"),
        "turtle": await api.get("/v1/ontology/export.ttl?tenant_id=t"),
    }
    for name, r in answers.items():
        assert r.status_code == 200, (name, r.text)
        assert not [v for v in HIDDEN if v in r.text], name
        assert int(r.headers["content-length"]) == len(r.content)
    assert "<CREDIT_CARD>" in answers["context"].text and "Ana Ruiz" in answers["context"].text and "30 days" in answers["context"].text
    reply = answers["mcp"].json()["result"]
    assert json.loads(reply["content"][0]["text"]) == reply["structuredContent"]

    archive = await api.get("/v1/ontology/export.okf.zip?tenant_id=t")
    assert zipfile.ZipFile(io.BytesIO(archive.content)).testzip() is None
    direct = json.dumps(await KGFabricMcpServer(svc).call_tool("get_context", q))  # as over stdio
    assert "<US_SSN>" in direct and SSN not in direct
    assert (await api.get("/v1/metrics")).json()["pii_redaction_audit_counts"]["US_SSN"] > 0


@pytest.mark.asyncio
async def test_an_answer_that_cannot_be_read_is_not_sent() -> None:
    async def app(scope: dict, receive: object, send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/octet-stream")]})
        await send({"type": "http.response.body", "body": b"\xff\xfe" + SSN.encode(), "more_body": True})
        await send({"type": "http.response.body", "body": b"x"})

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=MaskOutputMiddleware(app, PresidioPIIRedactor())), base_url="http://test") as c:
        r = await c.get("/x")
    assert r.status_code == 500 and SSN.encode() not in r.content


def test_files_inside_an_archive_are_masked() -> None:
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("concepts/refund.md", TEXT)
        z.writestr("nodes.csv", f"id,name\n1,{CARD}\n")
    out = PresidioPIIRedactor().mask_file(raw.getvalue())
    with zipfile.ZipFile(io.BytesIO(out)) as z:  # type: ignore[arg-type]
        inside = " ".join(z.read(n).decode() for n in z.namelist())
        assert z.namelist() == ["concepts/refund.md", "nodes.csv"]
    assert "Ana Ruiz" in inside and "<CREDIT_CARD>" in inside and not [v for v in HIDDEN if v in inside]


def test_names_are_masked_only_when_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    def analyze(text: str, entities: list[str], **_: object) -> list[SimpleNamespace]:
        assert entities == ["PERSON"], "values with a fixed form never depend on Presidio"
        return [SimpleNamespace(entity_type="PERSON", start=0, end=12, score=0.85)]

    monkeypatch.setattr(pii_redaction, "_presidio_analyzer", lambda: SimpleNamespace(analyze=analyze))
    masker = PresidioPIIRedactor(entities=["PERSON", "EMAIL_ADDRESS", "US_SSN"])
    assert masker.scrub(f"Ana Ruiz ana@corp.example has {SSN}") == "<EMAIL_ADDRESS> has <US_SSN>", "overlapping findings leave no rest"
    assert PresidioPIIRedactor().engine_name == "patterns"


def test_settings_that_cannot_work_stop_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="PII_HMAC_SECRET_KEY"):
        PresidioPIIRedactor(mode=PIIRedactionMode.HMAC_PSEUDONYMIZE)
    pii_redaction._presidio_analyzer.cache_clear()
    monkeypatch.setitem(__import__("sys").modules, "presidio_analyzer", None)
    with pytest.raises(ValueError, match="pii"):
        PresidioPIIRedactor(entities=["PERSON"])
