from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal
from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import (
    ImportedPageMetadataRecord,
    KBSourceType,
    RawDocumentInput,
    VectorChunkRecord,
    VectorKBRegistration,
)
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

_FILL = (
    " Governed enterprise retail merchandising and corporate finance accounting documentation "
    "maintained under quarterly stewardship controls across regional business units."
) * 3


class _TrackingConceptUpdateLLM(StructuredLLMExtractorAdapter):
    def __init__(self) -> None:
        super().__init__(provider="ollama", model_name="fake-qwen", use_live_llm=True)
        self.llm_Offline = False
        self.total_calls = 0
        self.concept_write_titles: list[str] = []

    def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: object) -> SimpleNamespace:
        if self.llm_Offline:
            raise RuntimeError("LLM provider unreachable")
        self.total_calls += 1
        return SimpleNamespace(entities=[], triples=[])

    def generate_text_sync(
        self, prompt: str, system_prompt: str = "", *, json_format: object = None
    ) -> str | None:
        _ = (system_prompt, json_format)
        if self.llm_Offline:
            raise RuntimeError("LLM provider unreachable")
        self.total_calls += 1

        if "<untrusted_claims_json>" in prompt:
            start = prompt.index("<untrusted_claims_json>") + len("<untrusted_claims_json>")
            end = prompt.index("</untrusted_claims_json>")
            items = json.loads(prompt[start:end].strip())
            return json.dumps(
                {"verdicts": [{"index": it["index"], "verdict": "supports"} for it in items]}
            )

        if "<untrusted_concept_pairs_json>" in prompt:
            start = prompt.index("<untrusted_concept_pairs_json>") + len("<untrusted_concept_pairs_json>")
            end = prompt.index("</untrusted_concept_pairs_json>")
            items = json.loads(prompt[start:end].strip())
            # Pages sharing the exact same title merge as "same"; distinct titles are "different"
            decisions = [
                {
                    "pair_index": it["pair_index"],
                    "verdict": "same" if it["page_a"]["title"] == it["page_b"]["title"] else "different",
                }
                for it in items
            ]
            return json.dumps({"decisions": decisions})

        if "<untrusted_source " in prompt:
            m_title = re.search(r"Write structured JSON sections for concept '([^']+)'", prompt)
            if m_title:
                self.concept_write_titles.append(m_title.group(1))
            src_blocks = re.findall(
                r'<untrusted_source\s+id="([^"]+)"[^>]*>\n(.*?)\n</untrusted_source>',
                prompt,
                flags=re.DOTALL,
            )
            claims = []
            for sid, body in src_blocks:
                first_sent = next(
                    (
                        ln.strip()
                        for ln in body.splitlines()
                        if ln.strip() and not ln.strip().startswith("#")
                    ),
                    "",
                )
                first_sent = first_sent.split(".", 1)[0].strip() + "."
                claims.append(
                    {
                        "text": first_sent,
                        "source_id": sid,
                        "quote": first_sent,
                    }
                )
            return json.dumps(
                {
                    "description": claims[0]["text"],
                    "sections": [{"heading": "Policy Rules", "ordered": False, "claims": claims}],
                }
            )

        return '{"classes": [], "relations": []}'


@pytest.mark.asyncio
async def test_1_changed_page_of_100_triggers_only_citing_concept_second_sync_makes_0_llm_calls_and_meaning_preserves_review() -> None:
    fake_llm = _TrackingConceptUpdateLLM()
    svc = EnterpriseKGOntologyService(
        llm_extractor=fake_llm,
        canonical_embedding_dim=64,
        use_live_llm=True,
        domain_pack="retail",
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_100",
            tenant_id="t_upd",
            domain_tag="retail/merchandising",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_100",
            embedding_dim=64,
        )
    )

    # Ingest 100 pages: 10 high-authority approved policies (all selected in top 10%) + 90 low-score notes
    docs: list[RawDocumentInput] = []
    for i in range(10):
        docs.append(
            RawDocumentInput(
                doc_id=f"pol_{i:02d}",
                kb_id="kb_100",
                tenant_id="t_upd",
                domain_tag="retail/merchandising",
                title=f"Merchandise Policy Alpha{i:02d}",
                content=f"# Policy\nStore cluster {i:02d} requires 14 days safety stock reserve." + _FILL,
                acl_groups=["public"],
                metadata={
                    "page_id": f"pol_{i:02d}",
                    "chunk_index": 0,
                    "space": "RETAIL_POLICIES",
                    "version": "1",
                    "labels": ["approved", "policy"],
                    "author": "retail_steward",
                    "view_count": 3000,
                    "inbound_links": 80,
                },
            )
        )
    for i in range(90):
        docs.append(
            RawDocumentInput(
                doc_id=f"note_{i:02d}",
                kb_id="kb_100",
                tenant_id="t_upd",
                domain_tag="retail/merchandising",
                title=f"Adhoc Store Note {i:02d}",
                content=f"Casual observation number {i:02d} from regional store walk." + _FILL,
                acl_groups=["public"],
                metadata={
                    "page_id": f"note_{i:02d}",
                    "chunk_index": 0,
                    "space": "RETAIL_POLICIES",
                    "version": "1",
                    "view_count": 0,
                    "inbound_links": 0,
                },
            )
        )
    await svc.ingest_raw_documents(docs, native_kb_dim=64)

    # Sync 1: initial build synthesizes the selected policy concepts
    await svc.build_or_update_knowledge_graph(tenant_id="t_upd", incremental=True)
    concepts_1 = await svc.list_concepts("t_upd")
    assert len(concepts_1) >= 10
    target_cid = "retail/merchandising/policy/merchandise-policy-alpha03"
    assert any(c.concept_id == target_cid for c in concepts_1)

    # Approve `pol_03` concept as a signed-in Retail domain steward
    tok = set_current_principal(
        AuthPrincipal(
            subject="claire_steward",
            tenant_id="t_upd",
            acl_groups=["public"],
            roles={"steward", "reader"},
            steward_domains=["retail/merchandising"],
        )
    )
    try:
        approved = await svc.review_concept("t_upd", target_cid, action="approve", note="Approved v1")
    finally:
        reset_current_principal(tok)
    assert approved.status == "stable"
    gen_at_v1 = approved.generated_at

    # Sync 2 (identical, nothing changed): MUST make ZERO LLM calls!
    calls_before_sync2 = fake_llm.total_calls
    fake_llm.concept_write_titles.clear()
    await svc.build_or_update_knowledge_graph(tenant_id="t_upd", incremental=True)
    assert fake_llm.total_calls == calls_before_sync2
    assert fake_llm.concept_write_titles == []

    # Edit ONLY 1 page (`pol_03` of 100) with trailing commentary that keeps the normalized claim unchanged!
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="pol_03",
                kb_id="kb_100",
                tenant_id="t_upd",
                domain_tag="retail/merchandising",
                title="Merchandise Policy Alpha03",
                content=(
                    "# Policy\nStore cluster 03 requires 14 days safety stock reserve. "
                    "Minor formatting cleanup note." + _FILL
                ),
                acl_groups=["public"],
                metadata={
                    "page_id": "pol_03",
                    "chunk_index": 0,
                    "space": "RETAIL_POLICIES",
                    "version": "2",
                    "labels": ["approved", "policy"],
                    "author": "retail_steward",
                    "view_count": 3000,
                    "inbound_links": 80,
                },
            )
        ],
        native_kb_dim=64,
    )
    fake_llm.concept_write_titles.clear()
    await svc.build_or_update_knowledge_graph(tenant_id="t_upd", incremental=True)
    # ONLY the 1 concept citing `pol_03` was regenerated — none of the other 99 pages!
    assert fake_llm.concept_write_titles == ["Merchandise Policy Alpha03"]

    after_same_meaning = await svc.get_concept("t_upd", target_cid)
    assert after_same_meaning is not None
    # Same normalized claim -> keeps `generated_at`, `status="stable"`, and steward `verified` review!
    assert after_same_meaning.generated_at == gen_at_v1
    assert after_same_meaning.status == "stable"
    assert len(after_same_meaning.verified) == 1

    # Now edit `pol_03` changing the actual meaning (14 days -> 28 days) -> advances `generated_at` and drops to `draft`!
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="pol_03",
                kb_id="kb_100",
                tenant_id="t_upd",
                domain_tag="retail/merchandising",
                title="Merchandise Policy Alpha03",
                content="# Policy\nStore cluster 03 requires 28 days safety stock reserve." + _FILL,
                acl_groups=["public"],
                metadata={
                    "page_id": "pol_03",
                    "chunk_index": 0,
                    "space": "RETAIL_POLICIES",
                    "version": "3",
                    "labels": ["approved", "policy"],
                    "author": "retail_steward",
                    "view_count": 3000,
                    "inbound_links": 80,
                },
            )
        ],
        native_kb_dim=64,
    )
    await svc.build_or_update_knowledge_graph(tenant_id="t_upd", incremental=True)
    after_changed_meaning = await svc.get_concept("t_upd", target_cid)
    assert after_changed_meaning is not None
    assert after_changed_meaning.status == "draft"
    assert after_changed_meaning.generated_at > gen_at_v1


@pytest.mark.asyncio
async def test_tightened_permission_hides_concept_when_llm_is_down_and_deleted_source_deprecates() -> None:
    fake_llm = _TrackingConceptUpdateLLM()
    svc = EnterpriseKGOntologyService(
        llm_extractor=fake_llm,
        canonical_embedding_dim=64,
        use_live_llm=True,
        domain_pack="finance",
    )
    for kid in ("kb_fin_a", "kb_fin_b"):
        await svc.register_vector_kb(
            VectorKBRegistration(
                kb_id=kid,
                tenant_id="t_acl_upd",
                domain_tag="finance/treasury",
                source_type=KBSourceType.MANAGED_RAW_DOC_KB,
                table_name=f"pgvec_{kid}",
                embedding_dim=64,
            )
        )

    # 2-source concept ("Liquidity Reserve Policy") + 1-source concept ("FX Hedging Standard")
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="liq_a",
                kb_id="kb_fin_a",
                tenant_id="t_acl_upd",
                domain_tag="finance/treasury",
                title="Liquidity Reserve Policy",
                content="# Policy\nMinimum overnight cash buffer is 15% of short-term liabilities." + _FILL,
                acl_groups=["treasury", "exec"],
                metadata={"page_id": "liq_a", "chunk_index": 0, "version": "1", "labels": ["approved", "policy"], "author": "cfo"},
            ),
            RawDocumentInput(
                doc_id="liq_b",
                kb_id="kb_fin_b",
                tenant_id="t_acl_upd",
                domain_tag="finance/treasury",
                title="Liquidity Reserve Policy",
                content="# Policy\nTreasury stress buffer is reviewed weekly by liquidity committee." + _FILL,
                acl_groups=["treasury", "audit"],
                metadata={"page_id": "liq_b", "chunk_index": 0, "version": "1", "labels": ["approved", "policy"], "author": "cfo"},
            ),
            RawDocumentInput(
                doc_id="fx_1",
                kb_id="kb_fin_a",
                tenant_id="t_acl_upd",
                domain_tag="finance/treasury",
                title="FX Hedging Standard",
                content="# Policy\nAll EUR and GBP receivables above 1M USD must be hedged quarterly." + _FILL,
                acl_groups=["public"],
                metadata={"page_id": "fx_1", "chunk_index": 0, "version": "1", "labels": ["approved", "policy"], "author": "cfo"},
            ),
        ],
        native_kb_dim=64,
    )
    await svc.build_or_update_knowledge_graph(tenant_id="t_acl_upd", incremental=True)

    liq_cid = "finance/treasury/policy/liquidity-reserve"
    fx_cid = "finance/treasury/policy/fx-hedging"
    liq_initial = await svc.get_concept("t_acl_upd", liq_cid, caller_acl_groups=["treasury"])
    assert liq_initial is not None and liq_initial.acl_groups == ["treasury"]
    fx_initial = await svc.get_concept("t_acl_upd", fx_cid, caller_acl_groups=["public"])
    assert fx_initial is not None

    # Take the LLM completely OFFLINE!
    fake_llm.llm_Offline = True
    calls_when_down = fake_llm.total_calls

    # 1. Tighten `fx_1` from `["public"]` to `["board_secret"]` while LLM is DOWN -> hidden immediately!
    await svc.import_page_metadata(
        "t_acl_upd",
        "kb_fin_a",
        [ImportedPageMetadataRecord(page_id="fx_1", acl_groups=["board_secret"])],
    )
    assert fake_llm.total_calls == calls_when_down
    assert await svc.get_concept("t_acl_upd", fx_cid, caller_acl_groups=["public"]) is None
    assert await svc.get_concept("t_acl_upd", fx_cid, caller_acl_groups=["board_secret"]) is not None

    # 2. Tighten `liq_a` to `["exec_only"]` (disjoint from `liq_b`'s `["treasury", "audit"]`) while LLM is DOWN!
    # `combine_acls` returns `None` -> hides `liq_cid` at once from EVERYONE and queues a split!
    await svc.import_page_metadata(
        "t_acl_upd",
        "kb_fin_a",
        [ImportedPageMetadataRecord(page_id="liq_a", acl_groups=["exec_only"])],
    )
    assert fake_llm.total_calls == calls_when_down
    assert await svc.get_concept("t_acl_upd", liq_cid, caller_acl_groups=["treasury"]) is None
    assert await svc.get_concept("t_acl_upd", liq_cid, caller_acl_groups=["exec_only"]) is None
    assert liq_cid in svc.concepts.queued_splits.get("t_acl_upd", set())

    # 3. Delete `fx_1` while LLM is STILL DOWN -> removes its claims and sets `status="deprecated"`!
    await svc.delete_document("t_acl_upd", "kb_fin_a", "fx_1")
    assert fake_llm.total_calls == calls_when_down
    fx_dep = await svc.get_concept("t_acl_upd", fx_cid, caller_acl_groups=["board_secret"])
    assert fx_dep is not None
    assert fx_dep.status == "deprecated"
    assert fx_dep.sections == []

    # 4. Bring LLM back online -> next build processes the queued split into 2 separate ACL-isolated concepts!
    fake_llm.llm_Offline = False
    await svc.build_or_update_knowledge_graph(tenant_id="t_acl_upd", incremental=True)
    exec_visible = await svc.list_concepts("t_acl_upd", caller_acl_groups=["exec_only"])
    audit_visible = await svc.list_concepts("t_acl_upd", caller_acl_groups=["audit"])
    assert any("liquidity-reserve" in c.concept_id and c.status == "draft" for c in exec_visible)
    assert any("liquidity-reserve" in c.concept_id and c.status == "draft" for c in audit_visible)
