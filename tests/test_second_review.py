"""Findings of the second outside review: secrets torn from the words around them, hidden classes, paid work lost."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

import enterprise_kg_fabric.services.job_service as js
from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal
from enterprise_kg_fabric.concept_models import ConceptGroup
from enterprise_kg_fabric.concept_writer import ConceptWriter
from enterprise_kg_fabric.llm_budget import LLMBudget
from enterprise_kg_fabric.llm_extractor import ExtractionBudgetExhaustedError, StructuredLLMExtractorAdapter
from enterprise_kg_fabric.mcp_server import KGFabricMcpServer
from enterprise_kg_fabric.models import (
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    RawDocumentInput,
    SyncJobStatus,
    UpperOntologyCategory,
    VectorChunkRecord,
)
from enterprise_kg_fabric.page_assembler import PageRecord
from enterprise_kg_fabric.page_scorer import PageKind
from enterprise_kg_fabric.pii_redaction import PIIRedactionMode, PresidioPIIRedactor
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

SECRET, SSN, ACCOUNT, JWT = "hunter2-hunter2", "536904399", "987654321", "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abcDEF"
TEXT = (
    f"The refund-api uses password: {SECRET}. The refund-api calls the ledger-db. SSN: {SSN} belongs to Ana Ruiz. "
    f"Send Bearer {JWT} with each call. The bank account number: {ACCOUNT} is closed. Never mail {SSN} to anyone."
)
ALL = (SECRET, SSN, ACCOUNT, JWT)


def _tbox() -> EnterpriseCompiledTBox:
    tbox = EnterpriseCompiledTBox()
    for name in ("System", "Person"):
        tbox.classes[name] = OntologyClassDef(
            class_name=name, description=name, upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET, status=OntologyStatus.APPROVED
        )
    tbox.relations["USES"] = OntologyRelationDef(predicate="USES", description="X uses Y", status=OntologyStatus.APPROVED)
    return tbox


class _Model(StructuredLLMExtractorAdapter):
    """A model that answers with the tags it was shown, and without the words that stood before them."""

    def __init__(self, names: Any = "refund-api | System", facts: str = "", **kw: Any) -> None:
        super().__init__(provider="ollama", model_name="m", use_live_llm=True, **kw)
        self.names, self.facts, self.seen = names, facts, []

    def _ollama_chat(self, messages: list[dict[str, str]], json_format: Any, limit: int, num_ctx: int) -> tuple[str, int, int, bool]:
        asked = "\n".join(m["content"] for m in messages)
        self.seen.append(asked)
        if "untrusted_source" in asked:
            answer = self.facts
        elif "\nNames:\n" in asked:
            answer = "1 | System\n2 | System"
        elif self.facts and len(self.seen) == 1:
            answer = self.facts
        else:
            answer = self.names
        if isinstance(answer, Exception):
            raise answer
        return answer, 10, 10, False


def _chunk(text: str = TEXT) -> VectorChunkRecord:
    return VectorChunkRecord(chunk_id="c", kb_id="k", doc_id="d", text=text)


class _Yes:
    def __init__(self) -> None:
        self.claims: list[Any] = []

    def check_batch(self, claims: Any) -> list[Any]:
        from enterprise_kg_fabric.claim_checker import ClaimVerdict

        self.claims.extend(claims)
        return [ClaimVerdict.SUPPORTS] * len(claims)


# ---- 1. secrets whose form alone does not give them away --------------------------------------


def test_the_same_number_is_hidden_wherever_it_stands_in_the_text() -> None:
    m = PresidioPIIRedactor()
    assert not any(v in m.mask(TEXT) for v in ALL)
    (hidden,), restore = m.hide(TEXT)
    assert not any(v in hidden for v in ALL) and hidden.count("<US_SSN_1>") == 2
    assert restore(hidden) == TEXT


def test_an_answer_of_a_model_brings_no_secret_back() -> None:
    llm = _Model(names="The key is <GENERIC_API_SECRET_1>, token <BEARER_JWT_TOKEN_1>, owner <US_SSN_1>, account <US_BANK_NUMBER_1>.")
    answer = llm.generate_text_sync(TEXT, "Answer.")
    assert answer == "The key is <GENERIC_API_SECRET>, token <BEARER_JWT_TOKEN>, owner <US_SSN>, account <US_BANK_NUMBER>."


def test_the_graph_gets_no_secret_as_a_name_or_in_a_quote() -> None:
    facts = "refund-api | USES | <GENERIC_API_SECRET_1> | 1\nrefund-api | USES | ledger-db | 2\nAna Ruiz | USES | <US_SSN_1> | 3"
    checker = _Yes()
    llm = _Model(names="refund-api | System\n<US_SSN_1> | Person\nAna Ruiz | Person", facts=facts, claim_checker=checker)
    out = llm.extract_from_chunk(_chunk(), _tbox())
    assert [(t.subject_name, t.object_name) for t in out.triples] == [("refund-api", "ledger-db")]
    assert "Ana Ruiz" in {e.surface_name for e in out.entities}
    assert not any(v in out.model_dump_json() for v in ALL)
    assert not any(v in str(checker.claims) for v in ALL) and not any(v in s for v in ALL for s in llm.seen)


def test_the_rules_without_a_model_put_no_secret_in_the_graph_either() -> None:
    text = f"SSN: {SSN}. The payment-router depends on {SSN}. The payment-router depends on ledger-db."
    out = StructuredLLMExtractorAdapter(use_live_llm=False).extract_from_chunk(_chunk(text), _tbox())
    assert out.triples and SSN not in out.model_dump_json()


def test_a_pseudonym_may_stand_in_the_graph_because_it_says_which_one_is_meant() -> None:
    m = PresidioPIIRedactor(mode=PIIRedactionMode.HMAC_PSEUDONYMIZE, hmac_secret_key="k")
    cover = m.cover(TEXT)
    assert not cover.hides(SSN) and cover(SSN) == cover(f"x {SSN}")[2:] and SSN not in cover(SSN)


def test_a_line_of_a_private_key_is_covered_too() -> None:
    key = "-----BEGIN PRIVATE" + " KEY-----\nMIIabcdefghijklmnop\n-----END PRIVATE" + " KEY-----"
    assert "MIIabc" not in PresidioPIIRedactor().cover(f"Key:\n{key}")("the line MIIabcdefghijklmnop")


@pytest.mark.parametrize("live", [True, False])
def test_a_concept_holds_no_secret(live: bool) -> None:
    page = PageRecord(tenant_id="t", kb_id="k", page_id="p", doc_id="d", domain_path="pay", title="Refund access", content_sha256="x", order_reliable=True, chunk_ids=["c"], acl_groups=["all"])
    quote = "SSN: <US_SSN_1> belongs to Ana Ruiz."
    claims = [
        {"text": "Ana Ruiz has the number <US_SSN_1>.", "source_id": "SID", "quote": quote},
        {"text": "<US_SSN_1> belongs to Ana Ruiz.", "source_id": "SID", "quote": quote[5:]},
    ]
    checker = _Yes()
    llm = _Model(facts=json.dumps({"description": "", "sections": [{"heading": "Owner", "ordered": False, "claims": claims}]}))
    writer = ConceptWriter(llm_extractor=llm if live else None, claim_checker=checker)  # type: ignore[arg-type]
    from enterprise_kg_fabric.concept_writer import _make_source_id

    llm.facts = llm.facts.replace("SID", _make_source_id(1, "k", "p"))
    group = ConceptGroup(concept_id="c", title="Refund access", domain_path="pay", kind=PageKind.POLICY, page_ids=["k::p"])
    rec = writer.write(group, [page], {"k::p": TEXT}, None)
    assert rec is not None and rec.sections and not any(v in rec.model_dump_json() for v in ALL)
    if live:
        assert [c.quote for c in rec.sections[0].claims] == ["SSN: <US_SSN> belongs to Ana Ruiz.", "<US_SSN> belongs to Ana Ruiz."]
        assert rec.sections[0].claims[1].locator.char_start == TEXT.index(SSN), "the place in the page stays exact"
        assert not any(v in str(checker.claims) for v in ALL)


# ---- 2. what a reader may not see ---------------------------------------------------------------


@pytest.fixture
async def two_kbs() -> Any:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    card = "4111 1111 1111 1111"
    docs = [("open", "all", "The payment-router depends on ledger-db."), ("mna", "mna", "The deal-room depends on ledger-db.")]
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id=f"d-{kb}", kb_id=kb, tenant_id="t", title=kb, content=text, acl_groups=[grp]) for kb, grp, text in docs]
    )
    tbox = (await svc.load_or_get_tbox("t")).model_copy(deep=True)
    for name, kb in (("TakeoverTarget", "mna"), ("PaymentRail", "open")):
        tbox.classes[name] = OntologyClassDef(
            class_name=name, description=f"{name} text {card}", upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
            source_kb_ids=[kb], status=OntologyStatus.APPROVED,
        )  # fmt: skip
    await svc.governance.save_and_publish_tbox(tbox)
    tok = set_current_principal(AuthPrincipal(subject="bob", tenant_id="t", acl_groups=["all"], roles={"reader"}))
    yield svc
    reset_current_principal(tok)


@pytest.mark.asyncio
async def test_no_way_out_shows_a_class_of_a_hidden_knowledge_base(two_kbs: Any) -> None:
    mcp = KGFabricMcpServer(two_kbs)
    ways = {
        "tbox": await mcp.read_resource("kg://ontology/t/tbox"),
        "shapes": await mcp.read_resource("kg://ontology/t/shapes.ttl"),
        "prompt": await mcp.get_prompt("ontology_cypher_analyst", {"tenant_id": "t", "question": "q"}),
        "bundle": (await two_kbs.governance.export_ontology_okf_bundle("t")).model_dump(),
        "bundle with shared": (await two_kbs.governance.export_ontology_okf_bundle("t", include_shared=True)).model_dump(),
        "osi": await two_kbs.governance.export_ontology_osi_yaml("t"),
    }
    for way, got in ways.items():
        assert "TakeoverTarget" not in str(got), way
        assert "PaymentRail" in str(got) or way == "osi", way


@pytest.mark.asyncio
async def test_resources_and_prompts_are_masked_like_tools(two_kbs: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    mcp = KGFabricMcpServer(two_kbs)
    tbox = await mcp.read_resource("kg://ontology/t/tbox")
    assert "4111" not in str(tbox) and "<CREDIT_CARD>" in str(tbox) and json.loads(tbox["text"])["classes"]

    async def answer(_: Any) -> Any:
        return SimpleNamespace(cross_kb_bridge_entities=[], provenance_kbs_contributing=[], synthesized_answer="card 4111 1111 1111 1111")

    monkeypatch.setattr(two_kbs, "query_graph_rag", answer)
    prompt = await mcp.get_prompt("cross_kb_graphrag_investigator", {"tenant_id": "t", "query": "q"})
    assert "<CREDIT_CARD>" in str(prompt) and "4111" not in str(prompt)


# ---- 3. work that was paid for ------------------------------------------------------------------


def test_facts_stay_when_the_names_do_not_come() -> None:
    llm = _Model(names=RuntimeError("model down"), facts="refund-api | USES | ledger-db | 2", claim_checker=_Yes())
    assert len(llm.extract_from_chunk(_chunk(), _tbox()).triples) == 1


def test_an_answer_that_repeats_itself_is_stopped_early_and_its_names_are_kept() -> None:
    limits: list[int] = []

    class Loops(_Model):
        def _ollama_chat(self, messages: Any, json_format: Any, limit: int, num_ctx: int) -> tuple[str, int, int, bool]:
            text, used_in, _, _ = super()._ollama_chat(messages, json_format, limit, num_ctx)
            if "name | kind" in messages[0]["content"]:
                limits.append(limit)
                return text + "\nrefund-api | System" * 200 + "\nrefund-", used_in, limit, True
            return text, used_in, 10, False

    out = Loops(names="refund-api | System\nAna Ruiz | Person", facts="refund-api | USES | ledger-db | 2", claim_checker=_Yes()).extract_from_chunk(_chunk(), _tbox())
    assert limits == [600]
    assert [e.surface_name for e in out.entities].count("refund-api") == 1 and "Ana Ruiz" in {e.surface_name for e in out.entities}


def test_a_passage_is_not_begun_when_the_budget_cannot_pay_for_its_names() -> None:
    llm = _Model(facts="refund-api | USES | ledger-db | 2", claim_checker=_Yes())
    with pytest.raises(ExtractionBudgetExhaustedError):
        llm.extract_from_chunk(_chunk(), _tbox(), budget=LLMBudget(1, {"EXTRACTION": 1.0}))
    assert not llm.seen
    assert len(llm.extract_from_chunk(_chunk(), _tbox(), budget=LLMBudget(4, {"EXTRACTION": 0.5, "CLAIM_CHECK": 0.5})).triples) == 1


def test_names_that_the_service_found_are_used_without_asking_again() -> None:
    from enterprise_kg_fabric.ontology_anything import ServicePayload

    found = {"refund-api": "System", "ledger-db": "System", "not in the text": "System", "Ana Ruiz": "Unknown"}
    service = SimpleNamespace(
        name="s", circuit_breaker=SimpleNamespace(state="CLOSED", record_success=lambda: None, record_failure=lambda: None),
        extract=lambda *_, **__: ServicePayload(names=found),
    )  # fmt: skip
    llm = _Model(extraction_service=service)
    out = llm.extract_from_chunk(_chunk(), _tbox())
    assert {e.surface_name for e in out.entities} == {"refund-api", "ledger-db"} and not llm.seen


# ---- 4. every hosted model gets the operator's settings -----------------------------------------


def test_extra_embedding_models_hide_what_the_operator_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PII_ENTITIES", "US_SSN,EMAIL_ADDRESS")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("KG_FABRIC_EXTRA_EMBEDDING_MODELS", "mine=openai:text-embedding-3-small:256")
    svc = EnterpriseKGOntologyService.from_env()
    listed = svc.model_router._providers_by_model["mine"][0]
    found = svc.model_router._try_auto_resolve_provider("text-embedding-3-large", 256)
    assert found is not None
    for provider in (listed, found[0]):
        assert "kim@example.com" not in provider._hidden("Ask kim@example.com")  # type: ignore[attr-defined]


# ---- 5. a build that is stopped while it writes concepts ------------------------------------------


@pytest.mark.asyncio
async def test_new_concepts_count_as_getting_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_JOB_WORKER", "external")
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64, job_heartbeat_interval_sec=0.2)
    concepts, jobs, store = svc.ingestion._concepts_service, svc.ingestion.jobs, svc.vector_store

    async def hangs_after_a_concept(**_: Any) -> Any:
        concepts.new_saved["a"] += 1
        await asyncio.sleep(60)

    svc.ingestion._invoke_build = hangs_after_a_concept  # type: ignore[method-assign]
    job = await svc.submit_async_build_job("a")
    for n in range(1, js.MAX_ATTEMPTS + 3):
        running = asyncio.create_task(jobs.run_next())
        await asyncio.sleep(0.5)
        lost = await store.get_sync_job(job.job_id)
        assert (lost.status, lost.attempts, lost.tries) == (SyncJobStatus.RUNNING, n, 1)
        lost.status = SyncJobStatus.QUEUED  # the process is gone, and another one takes the job
        await store.save_sync_job(lost)
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
