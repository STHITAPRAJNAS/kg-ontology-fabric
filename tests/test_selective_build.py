from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_fakes import direction_answers

from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import (
    KBSourceType,
    RawDocumentInput,
    VectorChunkRecord,
    VectorKBRegistration,
)
from enterprise_kg_fabric.multimodal_ingestor import MultimodalDocumentIngestor
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

_PROSE_FILL = (
    " This standard governs enterprise retail merchandising, store inventory valuation, "
    "vendor rebate accounting, and quarterly financial reporting controls across regions."
) * 3


class _RecordingFakeLiveLLM(StructuredLLMExtractorAdapter):
    """Fake live LLM recording every chunk ID sent for extraction and every claim-check call."""

    def __init__(self) -> None:
        super().__init__(provider="ollama", model_name="fake-qwen", use_live_llm=True)
        self.seen_chunk_ids: list[str] = []
        self.claim_check_calls: int = 0

    def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: object) -> SimpleNamespace:
        self.seen_chunk_ids.append(chunk.chunk_id)
        # Emit a verbatim-quoted triple whenever `<svc> depends on <db>` appears in chunk.text
        import re

        triples = []
        m = re.search(r"\b([a-z0-9]+-[a-z0-9-]+)\s+depends on\s+([a-z0-9]+-[a-z0-9-]+)\b", chunk.text, re.I)
        if m:
            triples.append(
                SimpleNamespace(
                    subject=m.group(1),
                    subject_class="Service",
                    predicate="DEPENDS_ON",
                    object=m.group(2),
                    object_class="Database",
                    evidence_quote=m.group(0),
                    confidence=0.95,
                    qualifiers={},
                )
            )
        return SimpleNamespace(entities=[], triples=triples)

    def generate_text_sync(
        self, prompt: str, system_prompt: str = "", *, json_format: object = None
    ) -> str | None:
        if "<untrusted_claims_json>" in prompt:
            self.claim_check_calls += 1
            return direction_answers(prompt) or '{"verdicts": [{"index": 0, "verdict": "supports"}]}'
        import re as _re

        pids = _re.findall(r'<untrusted_page\s+id="([^"]+)"', prompt)
        if pids:
            return (
                '{"classes": [{"name": "Service", "upper_category": "p:SystemOrAsset", '
                '"description": "Retail service", "evidence_page_ids": '
                + str(pids).replace("'", '"')
                + "}], "
                '"relations": [{"predicate": "DEPENDS_ON", "domain_class": "Service", '
                '"range_class": "Service", "description": "Runtime dependency", '
                '"evidence_page_ids": '
                + str(pids).replace("'", '"')
                + "}]}"
            )
        return '{"classes": [], "relations": []}'


@pytest.mark.asyncio
async def test_live_llm_sees_selected_pages_only_zero_model_always_runs_and_unselected_stay_unwatermarked(
    tmp_path,
) -> None:
    fake_llm = _RecordingFakeLiveLLM()
    svc = EnterpriseKGOntologyService(
        llm_extractor=fake_llm,
        canonical_embedding_dim=32,
        use_live_llm=True,
        domain_pack="retail",
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_sel_build",
            tenant_id="t_sb",
            domain_tag="retail/systems",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_sb",
            embedding_dim=32,
        )
    )

    # Create 20 pages in space "RETAIL_WIKI": 2 high-authority runbooks/architectures + 18 low-score meeting/misc notes
    docs: list[RawDocumentInput] = []
    for i in range(2):
        docs.append(
            RawDocumentInput(
                doc_id=f"top_arch_{i}",
                kb_id="kb_sel_build",
                tenant_id="t_sb",
                domain_tag="retail/systems",
                title=f"Approved Retail Architecture Standard {i}",
                content=f"# Architecture\ninventory-svc-{i} depends on stock-ledger-db-{i}." + _PROSE_FILL,
                acl_groups=["public"],
                metadata={
                    "page_id": f"top_arch_{i}",
                    "chunk_index": 0,
                    "space": "RETAIL_WIKI",
                    "labels": ["approved", "architecture"],
                    "view_count": 1500,
                    "inbound_links": 40,
                },
            )
        )
    for i in range(18):
        docs.append(
            RawDocumentInput(
                doc_id=f"low_misc_{i:02d}",
                kb_id="kb_sel_build",
                tenant_id="t_sb",
                domain_tag="retail/systems",
                title=f"Casual Chatter Thread {i:02d}",
                content=f"misc-worker-{i:02d} depends on scratch-cache-{i:02d} during local testing." + _PROSE_FILL,
                acl_groups=["public"],
                metadata={
                    "page_id": f"low_misc_{i:02d}",
                    "chunk_index": 0,
                    "space": "~personal_notes",
                    "view_count": 0,
                    "inbound_links": 0,
                },
            )
        )

    # Also add a zero-model SQL DDL document: MUST always be processed with 0 LLM calls!
    sql_path = tmp_path / "retail_orders.sql"
    sql_path.write_text(
        "CREATE TABLE retail_customers (customer_id INT PRIMARY KEY);\n"
        "CREATE TABLE retail_orders (\n"
        "  order_id INT PRIMARY KEY,\n"
        "  customer_id INT REFERENCES retail_customers(customer_id)\n"
        ");\n",
        encoding="utf-8",
    )
    sql_doc = MultimodalDocumentIngestor.parse_file_to_raw_document(
        sql_path, doc_id="zm_sql_orders", kb_id="kb_sel_build", tenant_id="t_sb", domain_tag="retail/systems"
    )
    assert sql_doc.metadata.get("zero_model_parsed") is True
    docs.append(sql_doc)

    await svc.ingest_raw_documents(docs, native_kb_dim=32)

    # Default `page_selection=None` with `use_live_llm=True` selects top slice (`scored`), not all 20 prose pages!
    rep = await svc.build_or_update_knowledge_graph(tenant_id="t_sb", incremental=True)
    assert rep.pages_total == 20
    assert 2 <= rep.pages_selected <= 5
    assert rep.pages_deferred >= 15
    assert rep.llm_calls_by_stage.get("EXTRACTION", 0) == 2 * len(fake_llm.seen_chunk_ids), "facts and names"

    # Fake LLM never saw the zero-model SQL chunk, and only saw selected prose pages
    assert not any("zm_sql_orders" in cid for cid in fake_llm.seen_chunk_ids)
    assert any("top_arch_0" in cid for cid in fake_llm.seen_chunk_ids)
    assert any("top_arch_1" in cid for cid in fake_llm.seen_chunk_ids)
    assert len(fake_llm.seen_chunk_ids) <= rep.pages_selected

    # Zero-model SQL tables ARE materialized in the graph despite 0 LLM calls on them
    ents = await svc.graph_store.get_all_entities("t_sb")
    ent_names = {e.canonical_name for e in ents.values()}
    assert any("retail_orders" in n for n in ent_names)
    assert "inventory-svc-0" in ent_names

    # Unselected chunks MUST NOT be watermarked so a later `page_selection="all"` build picks them up!
    unindexed_remaining = await svc.vector_store.fetch_kb_chunks(
        "kb_sel_build",
        only_unindexed_or_changed=True,
        tenant_id="t_sb",
    )
    assert len(unindexed_remaining) >= 15

    # Now run with `page_selection="all"` -> remaining unwatermarked prose pages get extracted!
    rep_all = await svc.build_or_update_knowledge_graph(
        tenant_id="t_sb", incremental=True, page_selection="all"
    )
    assert rep_all.delta_chunks_extracted >= 15


@pytest.mark.asyncio
async def test_page_dropping_out_of_selection_keeps_facts_until_changed_or_deleted() -> None:
    fake_llm = _RecordingFakeLiveLLM()
    svc = EnterpriseKGOntologyService(
        llm_extractor=fake_llm,
        canonical_embedding_dim=32,
        use_live_llm=True,
        domain_pack="retail",
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_drop",
            tenant_id="t_drop",
            domain_tag="retail/systems",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_drop",
            embedding_dim=32,
        )
    )

    # Build 1: page `early_page` is selected and creates `early-pricing-svc -> early-pricing-db`
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="early_page",
                kb_id="kb_drop",
                tenant_id="t_drop",
                domain_tag="retail/systems",
                title="Early Pricing Service Notes",
                content="early-pricing-svc depends on early-pricing-db." + _PROSE_FILL,
                acl_groups=["public"],
                metadata={"page_id": "early_page", "chunk_index": 0, "space": "RET", "author": "bob"},
            )
        ],
        native_kb_dim=32,
    )
    await svc.build_or_update_knowledge_graph(tenant_id="t_drop", incremental=True)
    ents_1 = {e.canonical_name for e in (await svc.graph_store.get_all_entities("t_drop")).values()}
    assert "early-pricing-svc" in ents_1

    # Ingest 40 higher-authority pages in the same space "RET" so `early_page` drops out of top 10% selection!
    higher_docs = [
        RawDocumentInput(
            doc_id=f"high_std_{i:02d}",
            kb_id="kb_drop",
            tenant_id="t_drop",
            domain_tag="retail/systems",
            title=f"Approved Standard Architecture {i:02d}",
            content=f"# Architecture\ncore-svc-{i:02d} depends on core-db-{i:02d}." + _PROSE_FILL,
            acl_groups=["public"],
            metadata={
                "page_id": f"high_std_{i:02d}",
                "chunk_index": 0,
                "space": "RET",
                "labels": ["approved", "policy"],
                "view_count": 2000,
                "inbound_links": 50,
            },
        )
        for i in range(40)
    ]
    await svc.ingest_raw_documents(higher_docs, native_kb_dim=32)

    # Build 2 (even with incremental=False): `early_page` dropped out of selection, is UNCHANGED, and MUST KEEP its facts!
    await svc.build_or_update_knowledge_graph(tenant_id="t_drop", incremental=False)
    ents_2 = {e.canonical_name for e in (await svc.graph_store.get_all_entities("t_drop")).values()}
    assert "early-pricing-svc" in ents_2

    # When `early_page` IS edited while still unselected, its stale old fact is retracted!
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="early_page",
                kb_id="kb_drop",
                tenant_id="t_drop",
                domain_tag="retail/systems",
                title="Early Pricing Service Notes",
                content="Updated prose with no dependency on old database." + _PROSE_FILL,
                acl_groups=["public"],
                metadata={"page_id": "early_page", "chunk_index": 0, "space": "RET", "author": "bob"},
            )
        ],
        native_kb_dim=32,
    )
    await svc.build_or_update_knowledge_graph(tenant_id="t_drop", incremental=True)
    ents_3 = {e.canonical_name for e in (await svc.graph_store.get_all_entities("t_drop")).values()}
    assert "early-pricing-svc" not in ents_3


@pytest.mark.asyncio
async def test_within_selected_page_headings_tables_and_entity_chunks_prioritized_up_to_12() -> None:
    fake_llm = _RecordingFakeLiveLLM()
    svc = EnterpriseKGOntologyService(
        llm_extractor=fake_llm,
        canonical_embedding_dim=32,
        use_live_llm=True,
        domain_pack="retail",
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_chunks12",
            tenant_id="t_c12",
            domain_tag="retail/systems",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_c12",
            embedding_dim=32,
        )
    )

    # Directly hydrate 18 chunks belonging to ONE selected page:
    # - 14 plain lowercase filler chunks (indices 0..13)
    # - 4 rich chunks at the end (indices 14..17): heading, markdown table, and named entities!
    chunks: list[VectorChunkRecord] = []
    for idx in range(14):
        chunks.append(
            VectorChunkRecord(
                chunk_id=f"t_c12::kb_chunks12::c_{idx:02d}",
                kb_id="kb_chunks12",
                tenant_id="t_c12",
                domain_tag="retail/systems",
                doc_id="big_page",
                text=f"general commentary paragraph number {idx} with ordinary lowercase words only and nothing structured here.",
                acl_groups=["public"],
                metadata={
                    "page_id": "big_page",
                    "chunk_index": idx,
                    "title": "Approved Merchandising System Specification",
                    "labels": ["approved", "architecture"],
                    "space": "RET_ARCH",
                },
            )
        )
    rich_texts = [
        "## Service Dependencies\nallocation-engine-01 depends on aurora-inventory-01.",
        "| Service | Upstream |\n| --- | --- |\n| markdown-calculator-01 | pricing-postgres-01 |",
        "### Regional Failover\nMerchandisingGateway routes traffic to EuCentralLedger in Frankfurt.",
        "## Compliance Controls\nOrderSettlementService enforces SOX-404 and ISO-27001 controls.",
    ]
    for offset, rtxt in enumerate(rich_texts):
        idx = 14 + offset
        chunks.append(
            VectorChunkRecord(
                chunk_id=f"t_c12::kb_chunks12::c_{idx:02d}",
                kb_id="kb_chunks12",
                tenant_id="t_c12",
                domain_tag="retail/systems",
                doc_id="big_page",
                text=rtxt,
                acl_groups=["public"],
                metadata={
                    "page_id": "big_page",
                    "chunk_index": idx,
                    "title": "Approved Merchandising System Specification",
                    "labels": ["approved", "architecture"],
                    "space": "RET_ARCH",
                },
            )
        )
    await svc.hydrate_existing_kb_chunks("kb_chunks12", chunks)

    rep = await svc.build_or_update_knowledge_graph(
        tenant_id="t_c12", incremental=True, max_chunks_per_page=12
    )
    assert rep.pages_selected == 1
    assert len(fake_llm.seen_chunk_ids) == 12
    # All 4 rich chunks at indices 14..17 MUST be prioritized ahead of plain filler chunks!
    for rich_idx in (14, 15, 16, 17):
        assert f"t_c12::kb_chunks12::c_{rich_idx:02d}" in fake_llm.seen_chunk_ids
