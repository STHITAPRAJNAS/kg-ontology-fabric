from __future__ import annotations

import json
from pathlib import Path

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
        return '{"verdicts": [{"index": 0, "verdict": "supports"}, {"index": 1, "verdict": "contradicts"}]}'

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
    assert len(seen_prompts) == 1
    assert "mongo-old" not in seen_prompts[0]  # Negated claim was filtered out before LLM!

    # Missing verdict -> UNCLEAR; Extra verdicts -> UNCLEAR; Malformed JSON / None -> UNCLEAR
    missing_checker = LLMClaimChecker(
        lambda p, s="", **k: '{"verdicts": [{"index": 0, "verdict": "supports"}]}'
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
            return '{"verdicts": [{"index": 0, "verdict": "supports"}, {"index": 1, "verdict": "unclear"}]}'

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
