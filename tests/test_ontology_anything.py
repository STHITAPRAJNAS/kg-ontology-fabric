"""The optional extractor ontology-anything, against a small HTTP service with its real answer format."""
from __future__ import annotations

import email
import email.policy
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from llm_fakes import direction_answers

from enterprise_kg_fabric import ontology_anything as oa
from enterprise_kg_fabric.llm_budget import LLMBudget
from enterprise_kg_fabric.llm_extractor import ExtractionUnavailableError, StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import (
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    RawDocumentInput,
    UpperOntologyCategory,
    VectorChunkRecord,
)
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

SYS, ORG = UpperOntologyCategory.SYSTEM_OR_ASSET, UpperOntologyCategory.ACTOR_OR_ORG
TEXT = "inventory-api depends on aurora-retail. The Payments Team owns inventory-api."
QUOTE = "inventory-api depends on aurora-retail."
FACT = ("inventory-api", "CloudService", "DEPENDS_ON", "aurora-retail", "DatabaseCluster", QUOTE)


class FakeService:
    """Answers `POST /v1/ontology/extract` in the `property_graph` 1.5 format."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.facts: Any = [FACT]  # or a function of the passage
        self.held: list[dict[str, Any]] = []
        self.meta: dict[str, Any] = {}
        self.status = 200
        self.broken_for = ""  # a passage with this word gets HTTP 502
        self.raw: bytes | None = None
        self.delay = 0.0
        self.on_relation: dict[str, Any] = {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
                parts = email.message_from_bytes(head + body, policy=email.policy.HTTP).iter_parts()
                form = {p.get_param("name", header="content-disposition"): p.get_payload(decode=True) for p in parts}
                request = {"path": self.path, "text": form["file"].decode(), "options": json.loads(form["options"])}
                outer.requests.append(request)
                time.sleep(outer.delay)
                out = outer.raw if outer.raw is not None else json.dumps(outer.answer(request)).encode()
                self.send_response(502 if outer.broken_for and outer.broken_for in request["text"] else outer.status)
                if outer.status == 307:
                    self.send_header("Location", "http://127.0.0.1:9/elsewhere")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                try:
                    self.wfile.write(out)
                except OSError:
                    pass  # the client gave up waiting

            def log_message(self, *args: object) -> None: ...

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        ids: dict[tuple[str, str], str] = {}
        relations = []
        for s, s_type, rel, o, o_type, quote in self.facts(request["text"]) if callable(self.facts) else self.facts:
            ends = [ids.setdefault(end, f"ent_{len(ids) + 1}") for end in ((s, s_type), (o, o_type))]
            where = {"modality": "text", "chunk_id": 0, "char_start": 0, "char_end": len(quote), "evidence": quote, "verified": True}
            relations.append({"id": f"rel_{len(relations) + 1}", "type": rel, "source_id": ends[0], "target_id": ends[1], "properties": {}, "provenance": [where], "confidence": 0.8, **self.on_relation})
        meta = {
            "contract": "ontology-anything-property-graph", "contract_version": "1.5", "input_modality": "text",
            "schema_mode": "strict", "extraction_strategy": "grounded_v17", "cache_hit": False, "provider": "local",
            "model_used": "qwen3:8b", "elapsed_ms": 380, "cost_usd": 0.0, "tokens_in": 1200, "tokens_out": 90, "ai_calls": 2,
            "route": "small", "source_tags": request["options"].get("source_tags", {}), **self.meta,
        }  # fmt: skip
        entities = [{"id": i, "type": t, "properties": {"name": n}, "provenance": [], "by": "ai:qwen3:8b"} for (n, t), i in ids.items()]
        out = {"entities": entities, "meta": meta, "relations": relations, "schema": request["options"]["ontology_schema"]}
        return {**out, "held": self.held} if self.held else out


@pytest.fixture
def service() -> Iterator[FakeService]:
    fake = FakeService()
    yield fake
    fake.server.shutdown()
    fake.server.server_close()


class _Checks(StructuredLLMExtractorAdapter):
    """Our own LLM. It answers the checks and must never be asked to read a passage."""

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        super().__init__(provider="ollama", use_live_llm=True, extraction_service=oa.OntologyAnythingClient(url, timeout))

    def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox) -> Any:
        raise AssertionError("the built-in extractor must not run")

    def generate_text_sync(self, prompt: str, system_prompt: str = "", **_: object) -> str | None:
        if said := direction_answers(prompt):
            return said
        n = prompt.count('"predicate_meaning"')
        return json.dumps({"verdicts": [{"index": i, "verdict": "supports"} for i in range(n)]})


def _tbox() -> EnterpriseCompiledTBox:
    def cls(name: str, kind: UpperOntologyCategory = SYS, **more: Any) -> OntologyClassDef:
        return OntologyClassDef(class_name=name, upper_category=kind, **more)

    classes = [
        cls("CloudService", description="A running service", synonyms=["microservice"]),
        cls("DatabaseCluster", parent_class="CloudService"),
        cls("Team", ORG, parent_class="Department"),
        cls("Rumour", status=OntologyStatus.QUARANTINED_CANDIDATE),
    ]
    relations = [
        OntologyRelationDef(predicate="DEPENDS_ON", description="Needs it to work.", domain_classes=["CloudService"], range_classes=["CloudService", "DatabaseCluster"]),
        OntologyRelationDef(predicate="OWNED_BY", domain_classes=["CloudService"], range_classes=["Team"]),
        OntologyRelationDef(predicate="GOSSIPS_ABOUT", status=OntologyStatus.QUARANTINED_CANDIDATE),
    ]
    return EnterpriseCompiledTBox(classes={c.class_name: c for c in classes}, relations={r.predicate: r for r in relations})


def _chunk(text: str = TEXT, **more: Any) -> VectorChunkRecord:
    return VectorChunkRecord(**{"chunk_id": "c1", "kb_id": "kb", "doc_id": "d1", "tenant_id": "acme", "acl_groups": ["finance"], "text": text, **more})


def _read(service: FakeService, chunk: VectorChunkRecord | None = None, **more: Any) -> Any:
    return _Checks(service.url).extract_from_chunk(chunk or _chunk(), _tbox(), allow_dynamic_emergent=False, **more)


def test_the_request_holds_the_passage_and_the_approved_ontology_only(service: FakeService) -> None:
    _read(service, _chunk(f"[Domain: ops | KB: kb | Section: Runbook] {TEXT}", section_path="Runbook"))
    (request,) = service.requests
    options = request["options"]
    assert request["path"] == "/v1/ontology/extract"
    assert request["text"] == TEXT, "our own header is not part of the document"
    assert (options["schema_mode"], options["output_format"], options["verifier"]) == ("strict", "property_graph", "exact")
    assert options["source_title"] == "Runbook"
    types = {t["name"]: t for t in options["ontology_schema"]["entity_types"]}
    assert set(types) == {"CloudService", "DatabaseCluster", "Team"}
    assert types["CloudService"]["synonyms"] == ["microservice"]
    assert types["DatabaseCluster"]["subclass_of"] == "CloudService"
    assert "subclass_of" not in types["Team"], "its parent is not an approved class, and the service would refuse that"
    relations = {r["name"]: r for r in options["ontology_schema"]["relation_types"]}
    assert set(relations) == {"DEPENDS_ON", "OWNED_BY"}
    assert (relations["OWNED_BY"]["source"], relations["OWNED_BY"]["target"]) == ("CloudService", "Team")
    assert relations["DEPENDS_ON"]["target"] == "*"
    assert "CloudService, DatabaseCluster" in relations["DEPENDS_ON"]["description"]


def test_a_large_ontology_is_cut_to_what_the_passage_is_about() -> None:
    tbox = _tbox()
    for i in range(300):
        tbox.classes[f"Thing{i}"] = OntologyClassDef(class_name=f"Thing{i}", upper_category=SYS)
        tbox.relations[f"REL_{i}"] = OntologyRelationDef(predicate=f"REL_{i}", domain_classes=[f"Thing{i}"])
    schema = oa.ontology_schema(tbox, "The team depends on a service.")
    names = {t["name"] for t in schema["entity_types"]}
    assert len(schema["relation_types"]) == oa.MAX_TYPES and len(names) <= 2 * oa.MAX_TYPES
    assert "DEPENDS_ON" in {r["name"] for r in schema["relation_types"]} and "Team" in names
    assert {r["source"] for r in schema["relation_types"]} - {"*"} <= names


def test_facts_come_back_with_quote_place_and_permissions(service: FakeService) -> None:
    got = _read(service)
    (fact,) = got.triples
    assert (fact.subject_name, fact.predicate, fact.object_name) == ("inventory-api", "DEPENDS_ON", "aurora-retail")
    assert (fact.subject_class, fact.object_class) == ("CloudService", "DatabaseCluster")
    assert fact.evidence_snippet == QUOTE and fact.confidence == 0.8
    assert (fact.source_locator.char_start, fact.source_locator.char_end) == (0, len(QUOTE))
    assert got.acl_groups == ["finance"]
    assert len(got.entities) == 2 and not got.held_triples


def test_our_own_checks_still_decide(service: FakeService) -> None:
    owns = "The Payments Team owns inventory-api."
    service.facts = [
        ("inventory-api", "CloudService", "DEPENDS_ON", "aurora-retail", "DatabaseCluster", "inventory-api needs aurora-retail."),
        ("inventory-api", "CloudService", "GOSSIPS_ABOUT", "aurora-retail", "DatabaseCluster", QUOTE),
        ("inventory-api", "CloudService", "OWNED_BY", "ledger-db", "Team", owns),
        ("aurora-retail", "DatabaseCluster", "DEPENDS_ON", "inventory-api", "CloudService", QUOTE),
    ]
    got = _read(service)
    assert [h.hold_reason for h in got.held_triples] == [
        "QUOTE_NOT_IN_SOURCE", "UNAPPROVED_PREDICATE:GOSSIPS_ABOUT", "OBJECT_NOT_IN_SOURCE",
    ]  # fmt: skip
    # The direction check turned the last one round
    assert [(t.subject_name, t.object_name) for t in got.triples] == [("inventory-api", "aurora-retail")]


def test_facts_the_service_held_go_to_our_held_list_with_the_permissions_of_the_passage(service: FakeService) -> None:
    service.facts = []
    where = {"modality": "text", "chunk_id": 0, "evidence": QUOTE, "verified": True}
    ends = {"source_name": "inventory-api", "source_type": "CloudService", "target_name": "aurora-retail", "target_type": "DatabaseCluster"}
    service.held = [
        {"kind": "relation", "type": "OWNED_BY", "name": "inventory-api -> aurora-retail", "reason": "schema_violation", "provenance": where, **ends},
        {"kind": "entity", "type": "Team", "name": "they", "reason": "unresolved_reference"},
    ]
    got = _read(service)
    assert not got.triples
    (held,) = got.held_triples
    assert held.hold_reason == "ONTOLOGY_ANYTHING:SCHEMA_VIOLATION"
    assert (held.subject_name, held.predicate, held.object_name) == ("inventory-api", "OWNED_BY", "aurora-retail")
    assert (held.evidence_quote, held.acl_groups, held.tenant_id) == (QUOTE, ["finance"], "acme")


def test_a_fact_the_text_takes_back_is_held(service: FakeService) -> None:
    service.on_relation = {"status": "retracted", "retracted_reason": "withdrawn"}
    got = _read(service)
    assert not got.triples and got.held_triples[0].hold_reason == "ONTOLOGY_ANYTHING:RETRACTED"


@pytest.mark.parametrize(
    ("setup", "message"),
    [
        ({"status": 502, "raw": b'{"error":{"code":"PROVIDER_ERROR","message":"SECRET passage"}}'}, r"HTTP 502 \(PROVIDER_ERROR\)"),
        ({"status": 429, "raw": b"busy"}, "HTTP 429"),
        ({"status": 307, "raw": b""}, "HTTP 307"),
        ({"raw": b'{"entities":[],"meta":{"contract":"ontology-any'}, "cut off"),
        ({"raw": b'{"entities":[],"relations":[]}'}, "unknown format"),
        ({"raw": b"SECRET <html>"}, "unknown format"),
        ({"meta": {"partial": True}}, "could not read all"),
        ({"meta": {"contract_version": "2.0"}}, "unknown format"),
        ({"meta": {"provider": "offline", "ai_calls": 0}}, "without a model"),
        ({"meta": {"source_tags": {"request": "of someone else"}}}, "different request"),
        ({"on_relation": {"target_id": "ent_99"}}, "does not list"),
        ({"delay": 1.0}, "in time"),
    ],
)
def test_no_full_answer_is_a_failure_and_never_an_empty_success(service: FakeService, setup: dict[str, Any], message: str) -> None:
    for name, value in setup.items():
        setattr(service, name, value)
    with pytest.raises(ExtractionUnavailableError, match=message) as err:
        _Checks(service.url, timeout=0.3 if "delay" in setup else 5.0).extract_from_chunk(_chunk(), _tbox())
    assert "SECRET" not in str(err.value), "the error is stored, and its reader may not be allowed to read the passage"


def test_a_service_that_is_down_does_not_stop_our_own_llm() -> None:
    llm = _Checks("http://127.0.0.1:9")
    for _ in range(5):
        with pytest.raises(ExtractionUnavailableError, match="ontology_anything"):
            llm.extract_from_chunk(_chunk(), _tbox())
    assert llm.extraction_service.circuit_breaker.state == "OPEN" and llm.circuit_breaker.state == "CLOSED"


def test_without_approved_relations_nothing_is_sent(service: FakeService) -> None:
    with pytest.raises(ExtractionUnavailableError, match="no approved classes and relations"):
        _Checks(service.url).extract_from_chunk(_chunk(), EnterpriseCompiledTBox())
    assert not service.requests


def test_the_calls_the_service_reports_count_against_the_budget(service: FakeService) -> None:
    service.meta = {"ai_calls": 3}
    budget = LLMBudget(max_calls=100)
    llm = _Checks(service.url)
    llm.extract_from_chunk(_chunk(), _tbox(), budget=budget)
    assert budget.snapshot()["used_by_stage"]["EXTRACTION"] == 3, "and none of our own: it has named what the text holds"
    assert llm.llm_usage == {"calls": 3, "input_tokens": 1200, "output_tokens": 90}


def test_a_public_address_gets_no_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(oa.socket, "getaddrinfo", lambda *a, **k: [(2, 1, 6, "", ("8.8.8.8", 80))])
    monkeypatch.setattr(oa.httpx.Client, "post", lambda *a, **k: pytest.fail("text was sent"))
    with pytest.raises(ExtractionUnavailableError, match="public address"):
        _Checks("http://extractor.example.com").extract_from_chunk(_chunk(), _tbox())


def _env(monkeypatch: pytest.MonkeyPatch, **values: str) -> EnterpriseKGOntologyService:
    for name in ("PGVECTOR_DSN", "PGHOST", "NEO4J_URI", "KG_FABRIC_EXTRACTOR", oa.URL_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KG_FABRIC_EMBEDDING_PROVIDER", "hash")
    monkeypatch.setenv("KG_FABRIC_USE_LIVE_LLM", "true")
    monkeypatch.setenv("KG_FABRIC_LLM_PROVIDER", "ollama")
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return EnterpriseKGOntologyService.from_env()


def test_it_is_off_by_default_and_on_by_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    url = {oa.URL_VARIABLE: "http://127.0.0.1:18080"}
    off = _env(monkeypatch, **url).kg_extractor
    assert off.extraction_service is None and off.extraction_backend.startswith("ollama:")
    assert _env(monkeypatch, KG_FABRIC_EXTRACTOR="ontology_anything", **url).kg_extractor.extraction_backend == "ontology_anything"


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"KG_FABRIC_EXTRACTOR": "ontology_anything"}, "needs KG_FABRIC_ONTOLOGY_ANYTHING_URL"),
        ({"KG_FABRIC_EXTRACTOR": "ontologyanything"}, "must be 'builtin' or 'ontology_anything'"),
        ({"KG_FABRIC_EXTRACTOR": "ontology_anything", oa.URL_VARIABLE: "extractor:8080"}, "must look like"),
        ({"KG_FABRIC_EXTRACTOR": "ontology_anything", oa.URL_VARIABLE: "http://me:pw@extractor"}, "must not hold"),
        ({"KG_FABRIC_EXTRACTOR": "ontology_anything", oa.URL_VARIABLE: "http://extractor", "KG_FABRIC_USE_LIVE_LLM": "false"}, "needs KG_FABRIC_USE_LIVE_LLM=true"),
    ],
)
def test_a_wrong_setting_stops_the_start_with_a_clear_message(monkeypatch: pytest.MonkeyPatch, values: dict[str, str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _env(monkeypatch, **values)


@pytest.mark.asyncio
async def test_a_failed_passage_is_read_again_by_the_next_build_and_keeps_its_permissions(service: FakeService) -> None:
    def facts(text: str) -> list[tuple[str, ...]]:
        name = "orders-api" if "orders-api" in text else "inventory-api"
        return [(name, "CloudService", "DEPENDS_ON", "aurora-retail", "DatabaseCluster", f"{name} depends on aurora-retail.")]

    service.facts = facts
    service.broken_for = "orders-api"
    svc = EnterpriseKGOntologyService(llm_extractor=_Checks(service.url), use_live_llm=True, canonical_embedding_dim=32)
    tbox = _tbox().model_copy(update={"tenant_id": "acme"})
    await svc.governance.save_and_publish_tbox(tbox)
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(doc_id=f"d_{name}", kb_id="kb", tenant_id="acme", title=name, content=f"{name} depends on aurora-retail.", acl_groups=[group])
            for name, group in (("inventory-api", "warehouse"), ("orders-api", "finance"))
        ],
        native_kb_dim=32,
    )
    build = {"tenant_id": "acme", "incremental": True, "page_selection": "all"}
    first = await svc.build_or_update_knowledge_graph(**build)
    assert (first.delta_chunks_attempted, first.delta_chunks_extracted) == (2, 1)
    (failed,) = await svc.list_dlq_records_async("acme")
    assert "HTTP 502" in failed.error_message

    service.broken_for = ""
    second = await svc.build_or_update_knowledge_graph(**build)
    assert (second.delta_chunks_attempted, second.delta_chunks_extracted) == (1, 1)
    assert not await svc.list_dlq_records_async("acme")
    readers = {e.canonical_name: e.acl_groups for e in (await svc.graph_store.get_all_entities("acme")).values()}
    assert readers["inventory-api"] == ["warehouse"] and readers["orders-api"] == ["finance"]
