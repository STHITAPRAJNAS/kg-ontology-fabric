"""No request to a model holds personal data or secrets. Facts are read as before, and answers bring no secret back."""
from __future__ import annotations

import io
import json
import sys
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import (
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    UpperOntologyCategory,
    VectorChunkRecord,
)
from enterprise_kg_fabric.ontology_anything import OntologyAnythingClient
from enterprise_kg_fabric.pii_redaction import PIIRedactionMode, PresidioPIIRedactor
from enterprise_kg_fabric.vector_clustering import BedrockEmbeddingProvider

SSN, CARD, OTHER_CARD = "123-45-6789", "4111 1111 1111 1111", "5500 0000 0000 0004"
PASSAGE = f"The refund job uses the test card {CARD}. The account owner has the number {SSN}."


def test_each_value_has_its_own_tag_and_comes_back() -> None:
    (a, b), restore = PresidioPIIRedactor().hide(f"{CARD} and {OTHER_CARD}", f"again {CARD}, {SSN}")
    assert a == "<CREDIT_CARD_1> and <CREDIT_CARD_2>" and b == "again <CREDIT_CARD_1>, <US_SSN_1>"
    assert restore(f"{b}; {a}") == f"again {CARD}, {SSN}; {CARD} and {OTHER_CARD}"


def test_a_tag_in_the_document_is_not_mistaken_for_ours() -> None:
    (text,), restore = PresidioPIIRedactor().hide(f"See <US_SSN_1>. Number {SSN}.")
    assert text == "See <US_SSN_1>. Number <US_SSN_2>."
    assert restore(text) == f"See <US_SSN_1>. Number {SSN}."


def test_a_key_of_many_lines_does_not_break_a_reply() -> None:
    key = "-----BEGIN PRIVATE" + " KEY-----\nMIIabc\n-----END PRIVATE" + " KEY-----"
    (text,), restore = PresidioPIIRedactor().hide(f"The key: {key}")
    assert text == "The key: <PRIVATE_KEY_1>"
    assert json.loads(restore('{"quote": "<PRIVATE_KEY_1>"}')) == {"quote": key}
    assert restore("app | USES | <PRIVATE_KEY_1> | 1") == "app | USES | <PRIVATE_KEY_1> | 1"


def test_the_last_four_characters_stay_here_too() -> None:
    (text,), _ = PresidioPIIRedactor(mode=PIIRedactionMode.MASK).hide(CARD)
    assert text == "<CREDIT_CARD_1>"


def _tbox() -> EnterpriseCompiledTBox:
    tbox = EnterpriseCompiledTBox()
    for name in ("Job", "Card"):
        tbox.classes[name] = OntologyClassDef(class_name=name, description=name, upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET)
    tbox.relations["USES"] = OntologyRelationDef(predicate="USES", description="X uses Y", domain_classes=["Job"], range_classes=["Card"])
    return tbox


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_a_fact_with_a_card_number_is_read_without_showing_the_number(provider: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    def post(url: str, *, json: dict[str, Any], **_: Any) -> httpx.Response:
        sent.append(str(json["messages"]))
        answer = "refund job | USES | <CREDIT_CARD_1> | 1"
        body = {"message": {"content": answer}, "choices": [{"message": {"content": answer}, "finish_reason": "stop"}]}
        return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    llm = StructuredLLMExtractorAdapter(provider=provider, model_name="m", use_live_llm=True)
    read = llm._call_local_model(VectorChunkRecord(chunk_id="c", kb_id="k", doc_id="d", text=PASSAGE), _tbox())
    assert [(t.subject, t.object) for t in read.triples] == [("refund job", CARD)]
    assert llm.generate_text_sync(f"Who has {SSN}?", f"Sources: {PASSAGE}") is not None
    assert len(sent) == 2 and not any(v in s for s in sent for v in (SSN, CARD))


def test_claude_gets_tags_and_the_app_the_values(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[Any, ...]] = []
    llm = StructuredLLMExtractorAdapter(provider="bedrock", model_name="us.anthropic.claude-sonnet-5-6", use_live_llm=False)
    llm.use_live_llm = True
    caller = SimpleNamespace(ask=lambda *a: asked.append(a) or "refund job | USES | <CREDIT_CARD_1> | 1")
    monkeypatch.setattr(llm, "_claude_caller", lambda: caller)
    read = llm._call_claude_structured(VectorChunkRecord(chunk_id="c", kb_id="k", doc_id="d", text=PASSAGE), _tbox())
    assert read.triples[0].object == CARD
    assert llm.generate_text_sync(PASSAGE, "Answer.") == "refund job | USES | <CREDIT_CARD> | 1"
    assert len(asked) == 2 and not any(v in str(a) for a in asked for v in (SSN, CARD))


def test_ontology_anything_gets_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    client = OntologyAnythingClient("http://127.0.0.1:9")
    sent: list[str] = []

    def post(_: str, *, files: dict[str, Any], data: dict[str, str]) -> httpx.Response:
        text = files["file"][1].decode()
        sent.extend([text, data["options"]])
        meta = {
            "contract": "ontology-anything-property-graph", "contract_version": "1.0", "provider": "local",
            "source_tags": json.loads(data["options"])["source_tags"],
        }  # fmt: skip
        entities = [{"id": "a", "type": "Job", "properties": {"name": "refund job"}}, {"id": "b", "type": "Card", "properties": {"name": "<CREDIT_CARD_1>"}}]
        relation = {"type": "USES", "source_id": "a", "target_id": "b", "provenance": [{"evidence": text.split(". ")[0]}]}
        return httpx.Response(200, json={"meta": meta, "entities": entities, "relations": [relation]})

    monkeypatch.setattr(client._http, "post", post)
    tbox = _tbox()
    tbox.relations["USES"].description = f"for example {OTHER_CARD}"
    for d in (*tbox.classes.values(), *tbox.relations.values()):
        d.status = OntologyStatus.APPROVED
    read = client.extract(VectorChunkRecord(chunk_id="c", kb_id="k", doc_id="d", text=PASSAGE), tbox)
    assert read.triples[0].object == CARD and CARD in read.triples[0].evidence_quote
    assert not any(v in s for s in sent for v in (SSN, CARD, OTHER_CARD))


def test_a_hosted_embedding_model_gets_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    def invoke_model(*, body: str, **_: Any) -> dict[str, Any]:
        sent.append(body)
        return {"body": io.BytesIO(b'{"embedding": [1.0, 0.0]}')}

    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda *_, **__: SimpleNamespace(invoke_model=invoke_model)))
    BedrockEmbeddingProvider(default_dim=2, fallback_on_error=False).embed_text(PASSAGE)
    assert "<CREDIT_CARD>" in sent[0] and CARD not in sent[0] and SSN not in sent[0]


def test_the_kinds_an_operator_adds_are_hidden_from_the_model_too(monkeypatch: pytest.MonkeyPatch) -> None:
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService

    monkeypatch.setenv("PII_ENTITIES", "US_SSN,EMAIL_ADDRESS")
    monkeypatch.setenv("KG_FABRIC_EMBEDDING_PROVIDER", "bedrock")
    svc = EnterpriseKGOntologyService.from_env()
    for masker in (svc.kg_extractor.masker, svc.embedding_provider.masker):  # type: ignore[union-attr]
        assert "kim@example.com" not in masker.hide("Ask kim@example.com")[0][0]
