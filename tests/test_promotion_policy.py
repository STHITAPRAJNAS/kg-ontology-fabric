from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_fakes import direction_answers

from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import (
    EnterpriseCompiledTBox,
    ExtractedRelationTriple,
    KBSourceType,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    RawDocumentInput,
    UpperOntologyCategory,
    VectorChunkRecord,
    VectorKBRegistration,
)
from enterprise_kg_fabric.multimodal_ingestor import MultimodalDocumentIngestor
from enterprise_kg_fabric.page_scorer import PageKind
from enterprise_kg_fabric.promotion_policy import PromotionPolicy
from enterprise_kg_fabric.service import EnterpriseKGOntologyService


def test_default_policy_graph_and_okf_rules() -> None:
    policy = PromotionPolicy.load()
    tbox = EnterpriseCompiledTBox(
        tenant_id="t_pol",
        classes={
            "Service": OntologyClassDef(
                class_name="Service",
                upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET,
                status=OntologyStatus.APPROVED,
            )
        },
        relations={
            "DEPENDS_ON": OntologyRelationDef(
                predicate="DEPENDS_ON",
                domain_classes=["Service"],
                range_classes=["Service"],
                status=OntologyStatus.APPROVED,
            ),
            "CANDIDATE_REL": OntologyRelationDef(
                predicate="CANDIDATE_REL",
                domain_classes=["Service"],
                range_classes=["Service"],
                status=OntologyStatus.QUARANTINED_CANDIDATE,
            ),
        },
    )

    # 1. Approved predicate + real named endpoints -> allowed
    ok = policy.decide_graph(
        ExtractedRelationTriple(
            subject_name="order-router-svc",
            subject_class="Service",
            predicate="DEPENDS_ON",
            object_name="inventory-ledger-db",
            object_class="Service",
        ),
        tbox,
        domain="retail",
    )
    assert ok.allow is True

    # 2. Generic endpoints & bare pronouns -> rejected with generic_endpoint
    for bad_ep in ("the team", "this system", "users", "the process", "it", "they"):
        dec = policy.decide_graph(
            ExtractedRelationTriple(
                subject_name=bad_ep,
                subject_class="Service",
                predicate="DEPENDS_ON",
                object_name="inventory-ledger-db",
                object_class="Service",
            ),
            tbox,
            domain="retail",
        )
        assert dec.allow is False
        assert "generic_endpoint" in dec.reasons

    # 3. Unapproved or quarantined predicate -> rejected with unapproved_predicate
    for pred in ("CANDIDATE_REL", "INVENTED_PREDICATE"):
        dec_u = policy.decide_graph(
            ExtractedRelationTriple(
                subject_name="order-router-svc",
                subject_class="Service",
                predicate=pred,
                object_name="inventory-ledger-db",
                object_class="Service",
            ),
            tbox,
            domain="retail",
        )
        assert dec_u.allow is False
        assert "unapproved_predicate" in dec_u.reasons

    # 4. Deterministic triples skip graph policy
    det = policy.decide_graph(
        ExtractedRelationTriple(
            subject_name="users",
            subject_class="DataTable",
            predicate="JOINS_WITH",
            object_name="orders",
            object_class="DataTable",
            qualifiers={"zero_model_parsed": True},
        ),
        tbox,
        domain="retail",
    )
    assert det.allow is True

    # 5. OKF promotion rules
    assert (
        policy.decide_okf(
            {
                "kind": PageKind.OTHER,
                "page_ids": ["p1", "p2"],
                "has_order_reliable_page": True,
                "demand": 0.9,
            },
            "retail",
        ).allow
        is False
    )
    assert (
        policy.decide_okf(
            {
                "kind": PageKind.POLICY,
                "page_ids": ["p1", "p2"],
                "has_order_reliable_page": False,
                "demand": 0.9,
            },
            "retail",
        ).allow
        is False
    )
    assert (
        policy.decide_okf(
            {
                "kind": PageKind.DEFINITION,
                "page_ids": ["p1"],
                "has_order_reliable_page": True,
                "demand": 0.2,
                "has_named_owner": False,
                "conflicts": [],
            },
            "retail",
        ).allow
        is False
    )
    # Any ONE of: 2+ source pages, demand >= 0.5, named owner, or detected conflict allows!
    for signal_case in (
        {"page_ids": ["p1", "p2"], "demand": 0.1},
        {"page_ids": ["p1"], "demand": 0.55},
        {"page_ids": ["p1"], "demand": 0.1, "owner": "retail-merchandising-steward"},
        {"page_ids": ["p1"], "demand": 0.1, "conflicts": ["conf_1"]},
    ):
        assert (
            policy.decide_okf(
                {"kind": PageKind.METRIC, "has_order_reliable_page": True, **signal_case},
                "retail/merchandising",
            ).allow
            is True
        )


def test_per_domain_overrides_and_invalid_policy_stops_startup_with_line_and_key(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override_file = tmp_path / "custom_policy.yaml"
    override_file.write_text(
        "version: 1\n"
        "domains:\n"
        "  finance:\n"
        "    okf:\n"
        "      min_source_pages: 3\n"
        "      min_demand: 0.75\n",
        encoding="utf-8",
    )
    pol = PromotionPolicy.load(override_file)
    # 2 pages allowed in retail (default min_source_pages=2), denied in finance/accounting (inherited min_source_pages=3)!
    grp = {"kind": "METRIC", "page_ids": ["p1", "p2"], "has_order_reliable_page": True, "demand": 0.4}
    assert pol.decide_okf(grp, "retail").allow is True
    assert pol.decide_okf(grp, "finance/accounting").allow is False

    # Invalid key on line 5 MUST stop service startup naming line 5 and the bad key!
    bad_file = tmp_path / "bad_policy.yaml"
    bad_file.write_text(
        "version: 1\n"
        "defaults:\n"
        "  okf:\n"
        "    min_demand: 0.5\n"
        "    invented_policy_knob: true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("KG_FABRIC_PROMOTION_POLICY", str(bad_file))
    with pytest.raises(ValueError) as exc_info:
        EnterpriseKGOntologyService()
    err_msg = str(exc_info.value)
    assert "line 5" in err_msg
    assert "invented_policy_knob" in err_msg


@pytest.mark.asyncio
async def test_build_loop_holds_unapproved_predicates_counts_generic_endpoints_and_skips_deterministic(
    tmp_path,
) -> None:
    class _PolicyBuildFakeLLM(StructuredLLMExtractorAdapter):
        def __init__(self) -> None:
            super().__init__(provider="ollama", model_name="fake-qwen", use_live_llm=True)

        def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: object) -> SimpleNamespace:
            return SimpleNamespace(
                entities=[],
                triples=[
                    # 1. Valid approved predicate + real named endpoints -> GRAPH
                    SimpleNamespace(
                        subject="pos-checkout-svc",
                        subject_class="PointOfSaleSystem",
                        predicate="DEPENDS_ON",
                        object="oms-allocation-svc",
                        object_class="WarehouseManagementSystem",
                        evidence_quote="pos-checkout-svc depends on oms-allocation-svc for stock reservation.",
                        confidence=0.95,
                        qualifiers={},
                    ),
                    # 2. Generic endpoint ("the team") -> REJECTED & COUNTED (not in graph, not in held_facts)
                    SimpleNamespace(
                        subject="the team",
                        subject_class="PointOfSaleSystem",  # allowed by the pack, so only the name is at fault
                        predicate="DEPENDS_ON",
                        object="oms-allocation-svc",
                        object_class="WarehouseManagementSystem",
                        evidence_quote="the team depends on oms-allocation-svc during peak events.",
                        confidence=0.88,
                        qualifiers={},
                    ),
                    # 3. Unapproved predicate ("SHADOW_CALLS") -> HELD FOR REVIEW
                    SimpleNamespace(
                        subject="pos-checkout-svc",
                        subject_class="PointOfSaleSystem",
                        predicate="SHADOW_CALLS",
                        object="oms-allocation-svc",
                        object_class="WarehouseManagementSystem",
                        evidence_quote="pos-checkout-svc shadow-calls oms-allocation-svc in canary mode.",
                        confidence=0.82,
                        qualifiers={},
                    ),
                ],
            )

        def generate_text_sync(
            self, prompt: str, system_prompt: str = "", *, json_format: object = None
        ) -> str | None:
            if "<untrusted_claims_json>" in prompt:
                return direction_answers(prompt) or '{"verdicts": [{"index": 0, "verdict": "supports"}, {"index": 1, "verdict": "supports"}, {"index": 2, "verdict": "supports"}]}'
            return '{"classes": [], "relations": []}'

    svc = EnterpriseKGOntologyService(
        llm_extractor=_PolicyBuildFakeLLM(),
        canonical_embedding_dim=32,
        use_live_llm=True,
        domain_pack="retail",
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_pol_build",
            tenant_id="t_pb",
            domain_tag="retail/systems",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_pb",
            embedding_dim=32,
        )
    )
    sql_path = tmp_path / "users_orders.sql"
    sql_path.write_text(
        "CREATE TABLE users (user_id INT PRIMARY KEY);\n"
        "CREATE TABLE orders (order_id INT PRIMARY KEY, user_id INT REFERENCES users(user_id));\n",
        encoding="utf-8",
    )
    sql_doc = MultimodalDocumentIngestor.parse_file_to_raw_document(
        sql_path, doc_id="sql_users", kb_id="kb_pol_build", tenant_id="t_pb", domain_tag="retail/systems"
    )
    prose_doc = RawDocumentInput(
        doc_id="prose_pos",
        kb_id="kb_pol_build",
        tenant_id="t_pb",
        domain_tag="retail/systems",
        title="Approved POS Architecture Standard",
        content=(
            "# Architecture\n"
            "pos-checkout-svc depends on oms-allocation-svc for stock reservation. "
            "the team depends on oms-allocation-svc during peak events. "
            "pos-checkout-svc shadow-calls oms-allocation-svc in canary mode."
            + (" Additional retail checkout reliability context across stores." * 6)
        ),
        acl_groups=["public"],
        metadata={"page_id": "prose_pos", "chunk_index": 0, "labels": ["approved"]},
    )
    await svc.ingest_raw_documents([prose_doc, sql_doc], native_kb_dim=32)

    rep = await svc.build_or_update_knowledge_graph(tenant_id="t_pb", incremental=True)
    assert rep.graph_rejected == {"generic_endpoint": 1}

    held = await svc.list_held_facts(tenant_id="t_pb")
    assert len(held) == 1
    assert held[0].predicate == "SHADOW_CALLS"
    assert held[0].hold_reason == "UNAPPROVED_PREDICATE"

    edges = await svc.graph_store.get_all_edges("t_pb", active_only=True)
    preds = {e.predicate for e in edges}
    assert "DEPENDS_ON" in preds
    assert "SHADOW_CALLS" not in preds

    ents = await svc.graph_store.get_all_entities("t_pb")
    ent_names_lower = {e.canonical_name.lower() for e in ents.values()}
    assert "the team" not in ent_names_lower
    # Deterministic SQL table named `users` WAS allowed because deterministic triples skip generic-endpoint rejection!
    assert any("users" in n for n in ent_names_lower)
