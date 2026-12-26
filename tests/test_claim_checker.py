from __future__ import annotations

import json
from pathlib import Path

from llm_fakes import direction_answers

from enterprise_kg_fabric import (
    ChainedClaimChecker,
    Claim,
    ClaimVerdict,
    EnterpriseCompiledTBox,
    LLMClaimChecker,
    OntologyClassDef,
    OntologyRelationDef,
    QuoteProvenanceVerifier,
    RuleClaimChecker,
    StructuredLLMExtractorAdapter,
    UpperOntologyCategory,
    VectorChunkRecord,
)
from enterprise_kg_fabric.llm_extractor import (
    _LLMStructuredExtractionPayload,
    _LLMStructuredTriple,
)

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "claim_cases.jsonl"


def test_default_verifier_requires_explicit_quote() -> None:
    verifier = QuoteProvenanceVerifier()
    assert verifier.require_explicit_quote is True
    chk = VectorChunkRecord(
        chunk_id="c1",
        kb_id="kb1",
        doc_id="d1",
        text="catalog-service depends on inventory-db in retail prod.",
    )
    out = verifier.verify_triple(
        chunk=chk,
        subject_name="catalog-service",
        subject_class="CloudService",
        predicate="DEPENDS_ON",
        object_name="inventory-db",
        object_class="DatabaseCluster",
        evidence_quote="",
    )
    assert out.verified is False
    assert out.hold_reason == "MISSING_EVIDENCE_QUOTE"


def test_claim_cases_fixture_has_150_balanced_adversarial_examples() -> None:
    assert FIXTURE_PATH.is_file()
    rows = [
        json.loads(ln)
        for ln in FIXTURE_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rows) >= 210
    by_cat: dict[str, int] = {}
    for r in rows:
        cat = r["category"]
        by_cat[cat] = by_cat.get(cat, 0) + 1
        assert r["label"] in {"supports", "contradicts", "unclear"}
    for required_cat in ("supported", "negated", "reversed", "wrong_predicate", "hedged"):
        assert by_cat.get(required_cat, 0) >= 42


def test_rule_claim_checker_catches_negation_and_never_returns_supports() -> None:
    rc = RuleClaimChecker()
    neg = Claim(
        subject="inventory-service",
        predicate="DEPENDS_ON",
        predicate_description="Downstream runtime dependency",
        object="legacy-oracle-db",
        quote="inventory-service does not depend on legacy-oracle-db.",
    )
    pos = Claim(
        subject="inventory-service",
        predicate="DEPENDS_ON",
        predicate_description="Downstream runtime dependency",
        object="aurora-retail-db",
        quote="inventory-service depends on aurora-retail-db.",
    )
    assert rc.check_optional(neg) == ClaimVerdict.CONTRADICTS
    assert rc.check_optional(pos) is None
    # RuleClaimChecker.check_batch NEVER emits SUPPORTS on its own
    assert rc.check_batch([neg, pos]) == [ClaimVerdict.CONTRADICTS, ClaimVerdict.UNCLEAR]

    # Review 2 N4: "cannot start without" and "not only ... but also" must DEFER to LLM (None), not reject!
    prereq = Claim(
        subject="a-svc",
        predicate="DEPENDS_ON",
        predicate_description="Downstream runtime dependency",
        object="b-db",
        quote="a-svc cannot start without b-db.",
    )
    not_only = Claim(
        subject="a-svc",
        predicate="DEPENDS_ON",
        predicate_description="Downstream runtime dependency",
        object="b-db",
        quote="a-svc not only depends on b-db but also on c-db.",
    )
    assert rc.check_optional(prereq) is None
    assert rc.check_optional(not_only) is None


def test_chained_claim_checker_order_and_malformed_llm_handling() -> None:
    seen_prompts: list[str] = []

    def _fake_gen(prompt: str, system_prompt: str = "", **kwargs: object) -> str | None:
        seen_prompts.append(prompt)
        # Only the 2 non-negated claims (indices 0 and 1 in the deferred batch) reach the LLM
        return direction_answers(prompt) or '{"verdicts": [{"index": 0, "verdict": "supports"}, {"index": 1, "verdict": "contradicts"}]}'

    chained = ChainedClaimChecker(RuleClaimChecker(), LLMClaimChecker(_fake_gen))
    claims = [
        Claim("pricing-engine", "DEPENDS_ON", "Dependency", "redis-cache", "pricing-engine depends on redis-cache."),
        Claim("pricing-engine", "DEPENDS_ON", "Dependency", "mongo-old", "pricing-engine no longer depends on mongo-old."),
        Claim("ledger-db", "DEPENDS_ON", "Dependency", "gl-writer", "gl-writer depends on ledger-db."),
    ]
    verdicts = chained.check_batch(claims)
    assert verdicts == [
        ClaimVerdict.SUPPORTS,
        ClaimVerdict.CONTRADICTS,
        ClaimVerdict.CONTRADICTS,
    ]
    assert len(seen_prompts) == 2, "one question about support, one about direction"
    assert not any("mongo-old" in p for p in seen_prompts)  # Negated claim was filtered out before LLM!

    # Missing verdict -> UNCLEAR; Extra verdicts -> UNCLEAR; Malformed JSON / None -> UNCLEAR
    missing_checker = LLMClaimChecker(
        lambda p, s="", **k: direction_answers(p) or '{"verdicts": [{"index": 0, "verdict": "supports"}]}'
    )
    assert missing_checker.check_batch(claims[:2]) == [
        ClaimVerdict.SUPPORTS,
        ClaimVerdict.UNCLEAR,
    ]

    extra_checker = LLMClaimChecker(
        lambda p, s="", **k: (
            '{"verdicts": [{"index": 0, "verdict": "supports"}, '
            '{"index": 1, "verdict": "supports"}, {"index": 2, "verdict": "supports"}]}'
        )
    )
    assert extra_checker.check_batch(claims[:2]) == [
        ClaimVerdict.UNCLEAR,
        ClaimVerdict.UNCLEAR,
    ]

    unavailable_checker = LLMClaimChecker(lambda p, s="", **k: None)
    assert unavailable_checker.check_batch(claims[:2]) == [
        ClaimVerdict.UNCLEAR,
        ClaimVerdict.UNCLEAR,
    ]


def test_extractor_holds_contradicted_and_unclear_claims_while_skipping_deterministic() -> None:
    text = (
        "order-service depends on catalog-db. "
        "order-service does not depend on legacy-erp. "
        "Alice reported Bob to compliance."
    )

    class _FakeExtractor(StructuredLLMExtractorAdapter):
        def _call_ollama_structured(
            self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox
        ) -> _LLMStructuredExtractionPayload:
            return _LLMStructuredExtractionPayload(
                triples=[
                    _LLMStructuredTriple(
                        subject="order-service",
                        subject_class="CloudService",
                        predicate="DEPENDS_ON",
                        object="catalog-db",
                        object_class="DatabaseCluster",
                        evidence_quote="order-service depends on catalog-db.",
                    ),
                    _LLMStructuredTriple(
                        subject="order-service",
                        subject_class="CloudService",
                        predicate="DEPENDS_ON",
                        object="legacy-erp",
                        object_class="DatabaseCluster",
                        evidence_quote="order-service does not depend on legacy-erp.",
                    ),
                    _LLMStructuredTriple(
                        subject="Alice",
                        subject_class="Person",
                        predicate="MANAGES",
                        object="Bob",
                        object_class="Person",
                        evidence_quote="Alice reported Bob to compliance.",
                    ),
                ]
            )

        def generate_text_sync(
            self, prompt: str, system_prompt: str = "", **kwargs: object
        ) -> str | None:
            # Deferred items: index 0 -> supports, index 1 (Alice/Bob) -> unclear
            return direction_answers(prompt) or '{"verdicts": [{"index": 0, "verdict": "supports"}, {"index": 1, "verdict": "unclear"}]}'

    tbox = EnterpriseCompiledTBox(
        tenant_id="t_cc",
        classes={
            "CloudService": OntologyClassDef(
                class_name="CloudService", upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET
            ),
            "DatabaseCluster": OntologyClassDef(
                class_name="DatabaseCluster", upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET
            ),
            "Person": OntologyClassDef(
                class_name="Person", upper_category=UpperOntologyCategory.ACTOR_OR_ORG
            ),
        },
        relations={
            "DEPENDS_ON": OntologyRelationDef(
                predicate="DEPENDS_ON",
                description="Downstream runtime dependency",
            ),
            "MANAGES": OntologyRelationDef(
                predicate="MANAGES",
                description="Direct managerial reporting authority",
            ),
        },
    )
    ext = _FakeExtractor(provider="ollama", model_name="qwen3:8b", use_live_llm=True)
    res = ext.extract_from_chunk(
        VectorChunkRecord(chunk_id="c1", kb_id="kb1", doc_id="d1", text=text),
        tbox,
    )
    assert [(t.subject_name, t.predicate, t.object_name) for t in res.triples] == [
        ("order-service", "DEPENDS_ON", "catalog-db")
    ]
    reasons = {h.object_name: h.hold_reason for h in res.held_triples}
    assert reasons == {
        "legacy-erp": "CLAIM_CONTRADICTED",
        "Bob": "CLAIM_UNCLEAR",
    }

    # Deterministic chunks (`zero_model_parsed=True`) skip the LLM claim checker completely
    det_chunk = VectorChunkRecord(
        chunk_id="c_det",
        kb_id="kb1",
        doc_id="d_det",
        text="# SQL Table orders",
        metadata={
            "zero_model_parsed": True,
            "structured_triples": [
                {
                    "subject": "retail.gold.orders",
                    "subject_class": "DataTable",
                    "predicate": "JOINS_WITH",
                    "object": "retail.gold.customers",
                    "object_class": "DataTable",
                    "confidence": 1.0,
                }
            ],
        },
    )
    det_res = ext.extract_from_chunk(det_chunk, tbox)
    assert len(det_res.triples) == 1
    assert det_res.held_triples == []


def test_supported_claims_face_a_blind_question_about_direction() -> None:
    """Small models agree with a reversed claim when they are shown it. So they are also asked which way it goes."""
    import json

    asked: list[list[dict]] = []

    def gen(prompt: str, system_prompt: str = "", **_: object) -> str:
        items = json.loads(prompt.split("<untrusted_claims_json>")[1].split("</untrusted_claims_json>")[0])
        if "statement_1" not in items[0]:
            return json.dumps({"verdicts": [{"index": i["index"], "verdict": "supports"} for i in items]})
        asked.append(items)
        return json.dumps({"answers": [{"index": i["index"], "stated": "2" if "gl-writer" in i["quote"] and "peer" not in i["quote"] else "both"} for i in items]})

    q = "Every write in ledger-db comes from gl-writer, which needs ledger-db."
    right = Claim("ledger-db", "DEPENDS_ON", "Dependency", "gl-writer", q)
    turned = Claim("gl-writer", "DEPENDS_ON", "Dependency", "ledger-db", q)
    peer = Claim("b-svc", "PEERS_WITH", "Peers", "a-svc", "gl-writer aside, a-svc is a peer of b-svc.")
    text = Claim("Refunds", "SUPPORTED_BY_QUOTE", "", "Refunds take 5 days.", "Refunds take 5 days.", has_direction=False)
    got = LLMClaimChecker(gen).check_batch([right, turned, peer, text])
    assert got == [ClaimVerdict.SUPPORTS, ClaimVerdict.CONTRADICTS, ClaimVerdict.SUPPORTS, ClaimVerdict.SUPPORTS]
    assert sum(map(len, asked)) == 3, "a plain text claim has no direction to ask about"
    assert asked[0][0]["statement_1"] == asked[0][1]["statement_1"], "the question must not show what was claimed"


def test_no_answer_about_direction_means_unclear() -> None:
    def gen(prompt: str, system_prompt: str = "", **_: object) -> str | None:
        return None if "statement_1" in prompt else '{"verdicts": [{"index": 0, "verdict": "supports"}]}'

    assert LLMClaimChecker(gen).check_batch([Claim("a", "FEEDS", "", "b", "a feeds b")]) == [ClaimVerdict.UNCLEAR]


def test_a_fact_written_the_wrong_way_round_is_turned_and_checked_again() -> None:
    """Models often swap the two ends of a fact. The quote decides, and a turned fact needs the same proof."""
    quote = "If chargeback-queue stops, dispute-portal cannot open new cases."
    denied = "ledger-db is unrelated to audit-api."

    class _Swaps(StructuredLLMExtractorAdapter):
        def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox) -> _LLMStructuredExtractionPayload:
            def t(s: str, o: str, q: str) -> _LLMStructuredTriple:
                return _LLMStructuredTriple(subject=s, subject_class="CloudService", predicate="DEPENDS_ON", object=o, object_class="MessageQueue", evidence_quote=q)

            return _LLMStructuredExtractionPayload(triples=[t("chargeback-queue", "dispute-portal", quote), t("audit-api", "ledger-db", denied)])

        def generate_text_sync(self, prompt: str, system_prompt: str = "", **_: object) -> str | None:
            if "name | kind" in system_prompt:
                return "NONE"
            items = json.loads(prompt.split("<untrusted_claims_json>")[1].split("</untrusted_claims_json>")[0])
            if "statement_1" in items[0]:
                return json.dumps({"answers": [{"index": i["index"], "stated": "1" if i["statement_1"].startswith("dispute-portal") else "2"} for i in items]})
            return json.dumps({"verdicts": [{"index": i["index"], "verdict": "supports" if i["quote"] == quote else "contradicts"} for i in items]})

    actor, asset = UpperOntologyCategory.ACTOR_OR_ORG, UpperOntologyCategory.SYSTEM_OR_ASSET
    tbox = EnterpriseCompiledTBox(
        tenant_id="t",
        classes={n: OntologyClassDef(class_name=n, upper_category=u) for n, u in (("CloudService", asset), ("MessageQueue", asset), ("Person", actor))},
        relations={"DEPENDS_ON": OntologyRelationDef(predicate="DEPENDS_ON", domain_classes=["CloudService"], range_classes=["MessageQueue"])},
    )
    llm = _Swaps(provider="ollama", model_name="m", use_live_llm=True)
    r = llm.extract_from_chunk(VectorChunkRecord(chunk_id="c", kb_id="k", doc_id="d", text=f"{quote} {denied}"), tbox)
    assert [(t.subject_name, t.subject_class, t.object_name, t.object_class) for t in r.triples] == [
        ("dispute-portal", "CloudService", "chargeback-queue", "MessageQueue")
    ]
    assert [(h.subject_name, h.object_name) for h in r.held_triples] == [("audit-api", "ledger-db")]


def test_a_not_about_something_else_does_not_refuse_the_fact() -> None:
    from enterprise_kg_fabric.claim_checker import Claim, ClaimVerdict, RuleClaimChecker

    def rule(s: str, o: str, quote: str) -> ClaimVerdict | None:
        return RuleClaimChecker().check_optional(Claim(s, "REL", "rel", o, quote))

    for s, o, quote in (
        ("printer", "font-server", "printer cannot start until font-server answers."),
        ("ledger", "fx-rates", "Until fx-rates is up, ledger will not open."),
        ("Vendor Care", "Contract Law", "Problems that Vendor Care cannot solve land with Contract Law."),
        ("Intake", "Review", "If Intake does not agree, it asks Review."),
    ):
        assert rule(s, o, quote) is None, quote  # left to the model
    for s, o, quote in (
        ("Night Desk", "Leads", "The Night Desk does not call the Leads."),
        ("printer", "font-server", "printer never uses font-server."),
    ):
        assert rule(s, o, quote) == ClaimVerdict.CONTRADICTS, quote
