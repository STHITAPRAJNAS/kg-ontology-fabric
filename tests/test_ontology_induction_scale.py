from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from enterprise_kg_fabric.llm_budget import LLMBudget
from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import (
    KBSourceType,
    OntologyConceptReviewRequest,
    OntologyStatus,
    RawDocumentInput,
    VectorChunkRecord,
    VectorKBRegistration,
)
from enterprise_kg_fabric.ontology_inducer import AutomatedOntologyInducer
from enterprise_kg_fabric.page_assembler import PageRecord
from enterprise_kg_fabric.page_clusterer import cluster_pages
from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.vector_clustering import SemanticFeatureHashEmbeddingProvider


class _ClusterInductionFakeLLM(StructuredLLMExtractorAdapter):
    """
    Fake live LLM recording every prompt sent to ontology induction & merge adjudication.
    """

    def __init__(self, *, merge_verdict: str = "different", emit_hallucinated_ids: bool = True) -> None:
        super().__init__(provider="ollama", model_name="fake-qwen", use_live_llm=True)
        self.cluster_prompts: list[str] = []
        self.merge_prompts: list[str] = []
        self.merge_verdict = merge_verdict
        self.emit_hallucinated_ids = emit_hallucinated_ids

    def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: object) -> SimpleNamespace:
        return SimpleNamespace(entities=[], triples=[])

    def generate_text_sync(
        self, prompt: str, system_prompt: str = "", *, json_format: object = None
    ) -> str | None:
        _ = (system_prompt, json_format)
        if "<untrusted_class_pairs_json>" in prompt:
            self.merge_prompts.append(prompt)
            start = prompt.index("<untrusted_class_pairs_json>") + len("<untrusted_class_pairs_json>")
            end = prompt.index("</untrusted_class_pairs_json>")
            pairs = json.loads(prompt[start:end].strip())
            decisions = [
                {"pair_index": p["pair_index"], "verdict": self.merge_verdict}
                for p in pairs
            ]
            return json.dumps({"decisions": decisions})

        if "<untrusted_page " in prompt:
            self.cluster_prompts.append(prompt)
            page_tags = re.findall(
                r'<untrusted_page\s+id="([^"]+)"\s+kb="([^"]+)"\s+space="([^"]*)"\s+title="([^"]*)"',
                prompt,
            )
            classes: list[dict[str, object]] = []
            relations: list[dict[str, object]] = []

            # 1. Any page from kb_000, kb_001, kb_002 backs `VendorRebateContract` -> 3 KBs total!
            rebate_pids = [
                pid for pid, kb, _, _ in page_tags if kb in {"kb_000", "kb_001", "kb_002"}
            ]
            if rebate_pids:
                ev_ids = list(rebate_pids)
                if self.emit_hallucinated_ids:
                    ev_ids.append("hallucinated_page_9999")
                classes.append(
                    {
                        "name": "VendorRebateContract",
                        "upper_category": "p:PolicyOrStandard",
                        "description": "Multi-KB retail supplier volume rebate agreement.",
                        "synonyms": ["SupplierRebate"],
                        "evidence_page_ids": ev_ids,
                    }
                )
                relations.append(
                    {
                        "predicate": "GOVERNS_REBATE",
                        "domain_class": "VendorRebateContract",
                        "range_class": "VendorRebateContract",
                        "description": "Links rebate contract to governed schedule.",
                        "is_functional": False,
                        "evidence_page_ids": ev_ids,
                    }
                )

            # 2. Single-KB concept (`kb_003` only) -> support 1 -> QUARANTINED_CANDIDATE
            single_pids = [pid for pid, kb, _, _ in page_tags if kb == "kb_003"]
            if single_pids:
                classes.append(
                    {
                        "name": "LocalStoreEndcapNote",
                        "upper_category": "p:DataOrArtifact",
                        "description": "Single-KB local store endcap display checklist.",
                        "synonyms": [],
                        "evidence_page_ids": single_pids,
                    }
                )

            # 3. Purely hallucinated page IDs -> MUST be dropped completely!
            if self.emit_hallucinated_ids:
                classes.append(
                    {
                        "name": "GhostWarpDriveConcept",
                        "upper_category": "p:SystemOrAsset",
                        "description": "Hallucinated class backed only by non-prompt page IDs.",
                        "synonyms": [],
                        "evidence_page_ids": ["nonexistent_page_alpha", "kb_999::fake"],
                    }
                )

            # 4. Near-neighbor pair (`Chargeback` vs `Refund` / `PromotionalMarkdown` vs `VendorChargeback`)
            near_a = [pid for pid, _, _, title in page_tags if "DisputeAdjustmentsA" in title]
            if near_a:
                classes.append(
                    {
                        "name": "Chargeback",
                        "upper_category": "p:ProcessOrEvent",
                        "description": (
                            "Financial transaction reversal adjustment event recorded in the enterprise "
                            "dispute settlement reconciliation ledger across customer accounts and statements."
                        ),
                        "synonyms": [],
                        "evidence_page_ids": near_a,
                    }
                )
            near_b = [pid for pid, _, _, title in page_tags if "DisputeAdjustmentsB" in title]
            if near_b:
                classes.append(
                    {
                        "name": "Refund",
                        "upper_category": "p:ProcessOrEvent",
                        "description": (
                            "Financial transaction reversal adjustment event recorded in the enterprise "
                            "dispute settlement reconciliation ledger across customer accounts and statements."
                        ),
                        "synonyms": [],
                        "evidence_page_ids": near_b,
                    }
                )

            # 5. Uncovered-KB incremental test (`kb_new_retail`)
            new_kb_pids = [pid for pid, kb, _, _ in page_tags if kb == "kb_new_retail"]
            if new_kb_pids:
                classes.append(
                    {
                        "name": "PlanogramComplianceAudit",
                        "upper_category": "p:ProcessOrEvent",
                        "description": "Store shelf planogram audit introduced in newly added retail KB.",
                        "synonyms": [],
                        "evidence_page_ids": new_kb_pids,
                    }
                )

            return json.dumps({"classes": classes, "relations": relations})

        return '{"verdicts": []}'


def test_100_kbs_all_appear_in_cluster_prompts_real_3_kb_support_approves_and_hallucinated_ids_dropped() -> None:
    embedder = SemanticFeatureHashEmbeddingProvider(default_dim=32)
    fake_llm = _ClusterInductionFakeLLM(merge_verdict="different", emit_hallucinated_ids=True)
    inducer = AutomatedOntologyInducer(
        embedding_provider=embedder,
        min_kb_support_for_approval=2,
        min_chunk_support_for_approval=2,
        domain_pack="generic",
        llm_extractor=fake_llm,
    )

    pages: list[PageRecord] = []
    texts: dict[str, str] = {}
    for i in range(100):
        kb_id = f"kb_{i:03d}"
        dom = "retail/merchandising" if i < 60 else "finance/accounting"
        pid = f"page_{i:03d}"
        rec = PageRecord(
            tenant_id="t_scale100",
            kb_id=kb_id,
            page_id=pid,
            doc_id=pid,
            domain_path=dom,
            title=f"Governance Spec {i:03d}",
            url=f"https://wiki.example/{kb_id}/{pid}",
            space=f"SPACE_{i:03d}",
            version="1",
            labels=["approved"],
            ancestors=[],
            status="current",
            author="alice",
            chunk_ids=[f"{kb_id}_c0"],
            content_sha256=f"sha_{i:03d}",
            acl_groups=["public"],
            order_reliable=True,
        )
        pages.append(rec)
        texts[f"{kb_id}::{pid}"] = (
            f"Specification for {dom} space {i:03d} covering vendor rebates, "
            f"inventory valuation, and general ledger reconciliation rules."
            + (" Includes local store endcap display checklist." if kb_id == "kb_003" else "")
        )

    vecs = [embedder.embed_text(f"{p.title}\n{texts[f'{p.kb_id}::{p.page_id}']}") for p in pages]
    clusters = cluster_pages(pages, vecs, target_size=8)
    assert all(1 <= len(c.representative_page_ids) <= 5 for c in clusters)

    budget = LLMBudget(max_calls=200, stage_shares={"ONTOLOGY": 1.0})
    tbox, report = inducer.induce_from_clusters(
        clusters,
        pages,
        budget,
        texts=texts,
        tenant_id="t_scale100",
    )

    # 1. Every single one of the 100 KBs appeared in at least one cluster prompt!
    seen_kbs_in_prompts: set[str] = set()
    for p_txt in fake_llm.cluster_prompts:
        seen_kbs_in_prompts.update(re.findall(r'kb="(kb_\d{3})"', p_txt))
    assert len(seen_kbs_in_prompts) == 100
    assert len(tbox.covered_kb_ids) == 100

    # 2. Class backed by pages from 3 KBs (`kb_000`, `kb_001`, `kb_002`) has real support 3 and is APPROVED!
    assert "VendorRebateContract" in tbox.classes
    rebate_cls = tbox.classes["VendorRebateContract"]
    assert sorted(rebate_cls.source_kb_ids) == ["kb_000", "kb_001", "kb_002"]
    assert rebate_cls.support_chunk_count == 3
    assert rebate_cls.status == OntologyStatus.APPROVED

    # 3. Single-KB candidate (`kb_003` only) stays QUARANTINED_CANDIDATE
    assert "LocalStoreEndcapNote" in tbox.classes
    assert tbox.classes["LocalStoreEndcapNote"].source_kb_ids == ["kb_003"]
    assert tbox.classes["LocalStoreEndcapNote"].support_chunk_count == 1
    assert tbox.classes["LocalStoreEndcapNote"].status == OntologyStatus.QUARANTINED_CANDIDATE

    # 4. Candidate with ONLY hallucinated page IDs is dropped completely!
    assert "GhostWarpDriveConcept" not in tbox.classes
    assert report.kbs_scanned == 100


def test_chargeback_and_refund_stay_separate_when_checker_says_different_and_without_llm() -> None:
    embedder = SemanticFeatureHashEmbeddingProvider(default_dim=256)
    pages = [
        PageRecord(
            tenant_id="t_pair",
            kb_id=f"kb_fin_{idx}",
            page_id=f"p_adj_{idx}",
            doc_id=f"p_adj_{idx}",
            domain_path="finance/reconciliation",
            title="DisputeAdjustmentsA" if idx < 2 else "DisputeAdjustmentsB",
            url="",
            space=f"FIN_{idx}",
            version="1",
            labels=["policy"],
            ancestors=[],
            status="current",
            author="steward",
            chunk_ids=[f"c_{idx}"],
            content_sha256=f"h_{idx}",
            acl_groups=["public"],
            order_reliable=True,
        )
        for idx in range(4)
    ]
    texts = {
        p.page_id: (
            "Customer chargeback financial transaction reversal adjustment event in dispute ledger."
            if idx < 2
            else "Customer refund financial transaction reversal adjustment event in dispute ledger."
        )
        for idx, p in enumerate(pages)
    }
    vecs = [embedder.embed_text(texts[p.page_id]) for p in pages]
    clusters = cluster_pages(pages, vecs, target_size=2)

    # When batched merge checker says "different", Chargeback and Refund MUST stay separate
    fake_diff = _ClusterInductionFakeLLM(merge_verdict="different", emit_hallucinated_ids=False)
    inducer_diff = AutomatedOntologyInducer(
        embedding_provider=embedder,
        min_kb_support_for_approval=2,
        min_chunk_support_for_approval=2,
        domain_pack="generic",
        llm_extractor=fake_diff,
    )
    tbox_diff, _ = inducer_diff.induce_from_clusters(
        clusters, pages, LLMBudget(max_calls=20, stage_shares={"ONTOLOGY": 1.0}), texts=texts
    )
    assert len(fake_diff.merge_prompts) == 1  # exactly 1 batched LLM call for the domain
    assert "Chargeback" in tbox_diff.classes
    assert "Refund" in tbox_diff.classes
    assert tbox_diff.classes["Chargeback"].status == OntologyStatus.APPROVED
    assert tbox_diff.classes["Refund"].status == OntologyStatus.APPROVED

    # When batched merge checker says "same", they merge cleanly and combine support (4 KBs)
    fake_same = _ClusterInductionFakeLLM(merge_verdict="same", emit_hallucinated_ids=False)
    inducer_same = AutomatedOntologyInducer(
        embedding_provider=embedder,
        min_kb_support_for_approval=2,
        min_chunk_support_for_approval=2,
        domain_pack="generic",
        llm_extractor=fake_same,
    )
    tbox_same, _ = inducer_same.induce_from_clusters(
        clusters, pages, LLMBudget(max_calls=20, stage_shares={"ONTOLOGY": 1.0}), texts=texts
    )
    surviving = [c for c in ("Chargeback", "Refund") if c in tbox_same.classes]
    assert len(surviving) == 1
    assert len(tbox_same.classes[surviving[0]].source_kb_ids) == 4

    # Without an LLM (`use_live_llm=False`), cosine >= 0.86 pairs MUST also remain unmerged!
    no_llm_pages = [
        p.model_copy()
        for p in pages
    ]
    no_llm_texts = {
        "p_adj_0": "[OntologyClass: Chargeback | Upper: p:ProcessOrEvent] Financial transaction reversal adjustment event in dispute ledger.",
        "p_adj_1": "[OntologyClass: Chargeback | Upper: p:ProcessOrEvent] Financial transaction reversal adjustment event in dispute ledger.",
        "p_adj_2": "[OntologyClass: Refund | Upper: p:ProcessOrEvent] Financial transaction reversal adjustment event in dispute ledger.",
        "p_adj_3": "[OntologyClass: Refund | Upper: p:ProcessOrEvent] Financial transaction reversal adjustment event in dispute ledger.",
    }
    inducer_offline = AutomatedOntologyInducer(
        embedding_provider=embedder,
        min_kb_support_for_approval=2,
        min_chunk_support_for_approval=2,
        domain_pack="generic",
        llm_extractor=None,
    )
    tbox_offline, _ = inducer_offline.induce_from_clusters(
        clusters, no_llm_pages, None, texts=no_llm_texts
    )
    assert "Chargeback" in tbox_offline.classes
    assert "Refund" in tbox_offline.classes


@pytest.mark.asyncio
async def test_rerun_never_demotes_steward_approved_class_and_uncovered_kb_induces_incrementally() -> None:
    fake_llm = _ClusterInductionFakeLLM(merge_verdict="different", emit_hallucinated_ids=False)
    svc = EnterpriseKGOntologyService(
        llm_extractor=fake_llm,
        canonical_embedding_dim=32,
        use_live_llm=True,
        domain_pack="generic",
    )

    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_003",
            tenant_id="t_inc_ont",
            domain_tag="retail/stores",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_kb003",
            embedding_dim=32,
        )
    )
    filler = (
        " Retail store merchandising standards and display compliance guidance across all regional stores."
    ) * 4
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="endcap_doc",
                kb_id="kb_003",
                tenant_id="t_inc_ont",
                domain_tag="retail/stores",
                title="Approved Store Endcap Standard",
                content="# Definition\nLocal store endcap display checklist rules." + filler,
                acl_groups=["public"],
                metadata={"page_id": "endcap_doc", "chunk_index": 0, "labels": ["approved"]},
            )
        ],
        native_kb_dim=32,
    )

    # Build 1: `kb_003` induces `LocalStoreEndcapNote` with support 1 -> QUARANTINED_CANDIDATE
    await svc.build_or_update_knowledge_graph(tenant_id="t_inc_ont", incremental=True)
    tbox_1 = await svc.load_or_get_tbox("t_inc_ont")
    assert tbox_1.covered_kb_ids == ["kb_003"]
    assert tbox_1.classes["LocalStoreEndcapNote"].status == OntologyStatus.QUARANTINED_CANDIDATE

    # Steward explicitly approves `LocalStoreEndcapNote`
    await svc.review_ontology_concept(
        OntologyConceptReviewRequest(
            tenant_id="t_inc_ont",
            concept_kind="CLASS",
            concept_name="LocalStoreEndcapNote",
            action="approve",
            reason="Approved by Retail Merchandising Steward",
        )
    )
    prompts_after_b1 = len(fake_llm.cluster_prompts)

    # Build 2 with NO uncovered KBs -> 0 new ontology cluster calls!
    await svc.build_or_update_knowledge_graph(tenant_id="t_inc_ont", incremental=True)
    assert len(fake_llm.cluster_prompts) == prompts_after_b1

    # Register & ingest a NEW uncovered KB (`kb_new_retail`): build MUST induce for `kb_new_retail`
    # AND must NEVER demote steward-approved `LocalStoreEndcapNote`!
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_new_retail",
            tenant_id="t_inc_ont",
            domain_tag="retail/stores",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_kb_new_retail",
            embedding_dim=32,
        )
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="planogram_doc",
                kb_id="kb_new_retail",
                tenant_id="t_inc_ont",
                domain_tag="retail/stores",
                title="Approved Planogram Audit Policy",
                content="# Policy\nQuarterly store shelf planogram audit standards." + filler,
                acl_groups=["public"],
                metadata={"page_id": "planogram_doc", "chunk_index": 0, "labels": ["approved"]},
            )
        ],
        native_kb_dim=32,
    )

    await svc.build_or_update_knowledge_graph(tenant_id="t_inc_ont", incremental=True)
    assert len(fake_llm.cluster_prompts) > prompts_after_b1
    tbox_3 = await svc.load_or_get_tbox("t_inc_ont")
    assert sorted(tbox_3.covered_kb_ids) == ["kb_003", "kb_new_retail"]
    assert "PlanogramComplianceAudit" in tbox_3.classes
    assert tbox_3.classes["LocalStoreEndcapNote"].status == OntologyStatus.APPROVED


def test_invented_compound_class_citing_real_pages_that_only_mention_generic_words_is_dropped() -> None:
    """
    Review 2 R2 regression test: even if the LLM cites 3 REAL pages from 3 distinct KBs in the prompt
    whose text contains 'payment' and 'service', an invented compound class like
    `PaymentServiceWarpDrive` whose distinguishing tokens ('warp', 'drive') appear nowhere in the
    cited pages MUST NOT count those pages as support or be APPROVED.
    """
    embedder = SemanticFeatureHashEmbeddingProvider(default_dim=64)

    class _WarpDriveFakeLLM(StructuredLLMExtractorAdapter):
        def __init__(self) -> None:
            super().__init__(provider="ollama", model_name="fake-qwen", use_live_llm=True)

        def generate_text_sync(
            self, prompt: str, system_prompt: str = "", *, json_format: object = None
        ) -> str | None:
            _ = (system_prompt, json_format)
            pids = re.findall(r'<untrusted_page\s+id="([^"]+)"', prompt)
            return json.dumps(
                {
                    "classes": [
                        {
                            "name": "PaymentServiceWarpDrive",
                            "upper_category": "p:SystemOrAsset",
                            "description": "Invented sci-fi payment engine.",
                            "synonyms": [],
                            "evidence_page_ids": pids,
                        },
                        {
                            "name": "LedgerReconciliationJob",
                            "upper_category": "p:ProcessOrEvent",
                            "description": "Nightly ledger reconciliation batch job.",
                            "synonyms": [],
                            "evidence_page_ids": pids,
                        },
                    ],
                    "relations": [],
                }
            )

    pages = [
        PageRecord(
            tenant_id="t_r2",
            kb_id=f"kb_real_{i}",
            page_id=f"p_real_{i}",
            doc_id=f"p_real_{i}",
            domain_path="finance/accounting",
            title=f"Payment Service Architecture {i}",
            space=f"FIN_{i}",
            version="1",
            labels=["approved"],
            chunk_ids=[f"c_{i}"],
            content_sha256=f"sha_{i}",
            acl_groups=["public"],
            order_reliable=True,
        )
        for i in range(3)
    ]
    texts = {
        f"{p.kb_id}::{p.page_id}": (
            "The enterprise payment service posts settled entries to the nightly ledger reconciliation job."
        )
        for p in pages
    }
    vecs = [embedder.embed_text(texts[f"{p.kb_id}::{p.page_id}"]) for p in pages]
    clusters = cluster_pages(pages, vecs, target_size=5)
    inducer = AutomatedOntologyInducer(
        embedding_provider=embedder,
        min_kb_support_for_approval=2,
        min_chunk_support_for_approval=2,
        domain_pack="generic",
        llm_extractor=_WarpDriveFakeLLM(),
    )
    tbox, _ = inducer.induce_from_clusters(
        clusters,
        pages,
        LLMBudget(max_calls=10, stage_shares={"ONTOLOGY": 1.0}),
        texts=texts,
        tenant_id="t_r2",
    )
    assert "PaymentServiceWarpDrive" not in tbox.classes
    assert "LedgerReconciliationJob" in tbox.classes
    assert tbox.classes["LedgerReconciliationJob"].status == OntologyStatus.APPROVED


def test_kb_level_induction_does_not_approve_a_class_no_cited_text_mentions() -> None:
    """Review 3, rest of R2: the older per-KB path must hold invented classes for a steward."""
    embedder = SemanticFeatureHashEmbeddingProvider(default_dim=64)

    class _LLM(StructuredLLMExtractorAdapter):
        def __init__(self) -> None:
            super().__init__(provider="ollama", model_name="fake-qwen", use_live_llm=True)

        def generate_text_sync(
            self, prompt: str, system_prompt: str = "", *, json_format: object = None
        ) -> str | None:
            kbs = sorted(set(re.findall(r"\[kb=(\S+)", prompt)))
            names = ("PaymentServiceWarpDrive", "SettlementWindow")
            return json.dumps(
                {"classes": [{"name": n, "description": n, "supporting_kb_ids": kbs} for n in names]}
            )

    inducer = AutomatedOntologyInducer(
        embedding_provider=embedder,
        min_kb_support_for_approval=2,
        min_chunk_support_for_approval=2,
        domain_pack="generic",
        llm_extractor=_LLM(),
    )
    chunks = {
        f"kb{i}": [
            VectorChunkRecord(
                chunk_id=f"c{i}",
                kb_id=f"kb{i}",
                tenant_id="t",
                doc_id=f"d{i}",
                text=f"The payment service honours the settlement window of region {i}.",
                domain_tag="finance",
            )
        ]
        for i in range(4)
    }
    tbox, _ = inducer.induce_enterprise_tbox(chunks, "t")
    assert tbox.classes["SettlementWindow"].status == OntologyStatus.APPROVED
    invented = tbox.classes["PaymentServiceWarpDrive"]
    assert invented.status == OntologyStatus.QUARANTINED_CANDIDATE
    assert invented.source_kb_ids == [] and invented.support_chunk_count == 0


def test_exactly_parsed_chunks_never_reach_the_llm_during_induction() -> None:
    """Went unnoticed because without a running Ollama the call failed before it was counted."""

    class _Counting(StructuredLLMExtractorAdapter):
        calls = 0

        def generate_text_sync(self, prompt: str, system_prompt: str = "", **_: object) -> str | None:
            type(self).calls += 1
            return "{}"

    inducer = AutomatedOntologyInducer(
        embedding_provider=SemanticFeatureHashEmbeddingProvider(default_dim=64),
        llm_extractor=_Counting(provider="ollama", model_name="fake", use_live_llm=True),
    )
    chunk = VectorChunkRecord(
        chunk_id="c", kb_id="k", tenant_id="t", doc_id="d", text="def pay(): ...", domain_tag="engineering",
        metadata={"zero_model_parsed": True},
    )  # fmt: skip
    inducer.induce_enterprise_tbox({"k": [chunk]}, "t")
    assert _Counting.calls == 0
    inducer.induce_enterprise_tbox({"k": [chunk.model_copy(update={"metadata": {}})]}, "t")
    assert _Counting.calls == 1
