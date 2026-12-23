from __future__ import annotations

import json

import pytest

from enterprise_kg_fabric.models import (
    KBSourceType,
    PageMetadataMapping,
    VectorChunkRecord,
    VectorKBRegistration,
)
from enterprise_kg_fabric.page_assembler import assemble_pages, page_text


def _chunk(
    chunk_id: str,
    *,
    kb_id: str = "kb_retail",
    doc_id: str = "doc_1",
    text: str,
    acl_groups: list[str] | None = None,
    metadata: dict | None = None,
) -> VectorChunkRecord:
    return VectorChunkRecord(
        chunk_id=chunk_id,
        kb_id=kb_id,
        tenant_id="t_pages",
        domain_tag="retail/merchandising",
        doc_id=doc_id,
        text=text,
        acl_groups=acl_groups or ["retail"],
        metadata=metadata or {},
    )


def _reg(kb_id: str = "kb_retail", mapping: PageMetadataMapping | None = None) -> VectorKBRegistration:
    return VectorKBRegistration(
        kb_id=kb_id,
        tenant_id="t_pages",
        domain_tag="retail/merchandising",
        source_type=KBSourceType.EXISTING_PGVECTOR_KB,
        table_name=f"tbl_{kb_id}",
        embedding_dim=32,
        page_mapping=mapping or PageMetadataMapping(),
    )


def test_chunks_supplied_out_of_order_are_sorted_and_80_char_overlap_trimmed_once() -> None:
    overlap_80 = "OVERLAP-BOUNDARY-SEGMENT-FOR-RETAIL-GROSS-MARGIN-CALCULATION-STANDARD-RULE-2026!"
    assert len(overlap_80) == 80
    c0_text = "Section 1: Gross Margin measures net merchandise sales minus COGS. " + overlap_80
    c1_text = overlap_80 + " Section 2: Vendor co-op allowances are accrued monthly.\nstatus: active"
    c2_text = "status: active\nSection 3: Audited at fiscal quarter close."

    # Supplied out of order: 2, 0, 1
    chunks = [
        _chunk("c2", text=c2_text, metadata={"page_id": "p_gm", "chunk_index": 2, "title": "Gross Margin"}),
        _chunk("c0", text=c0_text, metadata={"page_id": "p_gm", "chunk_index": 0, "title": "Gross Margin"}),
        _chunk("c1", text=c1_text, metadata={"page_id": "p_gm", "chunk_index": 1, "title": "Gross Margin"}),
    ]
    pages, rep = assemble_pages(chunks, _reg())
    assert len(pages) == 1
    assert rep.pages_assembled == 1
    page = pages[0]
    assert page.chunk_ids == ["c0", "c1", "c2"]
    assert page.order_reliable is True
    # Ensure source text is never persisted as a field on PageRecord (safe for reference-mode KBs)
    assert "text" not in page.model_dump()

    rebuilt = page_text(page, chunks)
    # 80-char overlap appears once, while 14-char repeated short line `status: active` is kept twice!
    assert rebuilt.count(overlap_80) == 1
    assert rebuilt.count("status: active") == 2


def test_shuffled_llamaindex_chunks_restore_order_from_links_even_when_start_char_idx_is_none() -> None:
    def _li_meta(
        node_id: str,
        prev_id: str | None,
        next_id: str | None,
        start_idx: int | None,
    ) -> dict:
        rels: dict = {"1": {"node_id": "page-99"}}
        if prev_id:
            rels["2"] = {"node_id": prev_id}
        if next_id:
            rels["3"] = {"node_id": next_id}
        return {
            "page_id": "page-99",
            "title": "Markdown Approval Runbook",
            "_node_content": json.dumps(
                {
                    "id_": node_id,
                    "relationships": rels,
                    "start_char_idx": start_idx,
                    "end_char_idx": None,
                }
            ),
        }

    c_mid = _chunk("t_pages::kb_retail::n-mid", text="2. Validate inventory aging bucket.\n", metadata=_li_meta("n-mid", "n-head", "n-tail", None))
    c_tail = _chunk("t_pages::kb_retail::n-tail", text="3. Publish approved price book.\n", metadata=_li_meta("n-tail", "n-mid", None, None))
    c_head = _chunk("t_pages::kb_retail::n-head", text="1. Freeze promotional overrides.\n", metadata=_li_meta("n-head", None, "n-mid", 0))

    pages, _ = assemble_pages([c_mid, c_tail, c_head], _reg())
    assert len(pages) == 1
    assert pages[0].order_reliable is True
    assert pages[0].chunk_ids == [
        "t_pages::kb_retail::n-head",
        "t_pages::kb_retail::n-mid",
        "t_pages::kb_retail::n-tail",
    ]
    assert page_text(pages[0], [c_mid, c_tail, c_head]) == (
        "1. Freeze promotional overrides.\n"
        "2. Validate inventory aging bucket.\n"
        "3. Publish approved price book.\n"
    )


def test_page_of_repeated_sentences_with_bogus_llamaindex_offsets_keeps_all_text() -> None:
    sentence = "All clearance markdowns over thirty percent require regional merchandising approval.\n"
    # 83 repetitions * 85 chars = 7,055 characters (> 7,003 chars)
    full_original = sentence * 83
    assert len(full_original) > 7000

    # Split into 5 contiguous chunks with 0 overlap, but simulate LlamaIndex's `text.find(chunk)`
    # bug where every repeated chunk gets `start_char_idx=0, end_char_idx=len(chunk)` (e.g. ~843)!
    counts = [17, 17, 17, 16, 16]
    node_ids = [f"rep-n-{i}" for i in range(len(counts))]
    chunks = []
    for i, cnt in enumerate(counts):
        part = sentence * cnt
        rels: dict = {"1": {"node_id": "page-rep"}}
        if i > 0:
            rels["2"] = {"node_id": node_ids[i - 1]}
        if i + 1 < len(counts):
            rels["3"] = {"node_id": node_ids[i + 1]}
        chunks.append(
            _chunk(
                f"t_pages::kb_retail::{node_ids[i]}",
                text=part,
                metadata={
                    "page_id": "page-rep",
                    "_node_content": json.dumps(
                        {
                            "id_": node_ids[i],
                            "relationships": rels,
                            "start_char_idx": 0,
                            "end_char_idx": len(part),
                        }
                    ),
                },
            )
        )

    shuffled = [chunks[3], chunks[0], chunks[4], chunks[1], chunks[2]]
    pages, _ = assemble_pages(shuffled, _reg())
    assert len(pages) == 1
    assert pages[0].order_reliable is True
    reconstructed = page_text(pages[0], shuffled)
    assert len(reconstructed) == len(full_original)
    assert reconstructed == full_original


def test_missing_middle_chunk_broken_link_gives_order_reliable_false() -> None:
    def _m(nid: str, prev_id: str | None, next_id: str | None) -> dict:
        rels: dict = {"1": {"node_id": "p-broken"}}
        if prev_id:
            rels["2"] = {"node_id": prev_id}
        if next_id:
            rels["3"] = {"node_id": next_id}
        return {"page_id": "p-broken", "_node_content": json.dumps({"id_": nid, "relationships": rels})}

    # Middle chunk `n-1` is missing!
    c0 = _chunk("t_pages::kb_retail::n-0", text="First part.", metadata=_m("n-0", None, "n-1"))
    c2 = _chunk("t_pages::kb_retail::n-2", text="Third part.", metadata=_m("n-2", "n-1", None))
    pages, rep = assemble_pages([c2, c0], _reg())
    assert len(pages) == 1
    assert pages[0].order_reliable is False
    assert rep.unreliable_order_pages == 1


def test_no_order_metadata_gives_order_reliable_false() -> None:
    c0 = _chunk("c_no_0", text="Single chunk without index or links.", metadata={"page_id": "p_no_ord"})
    pages, rep = assemble_pages([c0], _reg())
    assert len(pages) == 1
    assert pages[0].order_reliable is False
    assert rep.unreliable_order_pages == 1


def test_mixed_chunk_permissions_intersect_and_disjoint_page_is_excluded() -> None:
    # Page A: ["public"] + ["retail", "finance"] -> ["finance", "retail"]
    pa_0 = _chunk("pa0", text="Public intro.", acl_groups=["public"], metadata={"page_id": "page_a", "chunk_index": 0})
    pa_1 = _chunk("pa1", text="Restricted appendix.", acl_groups=["retail", "finance"], metadata={"page_id": "page_a", "chunk_index": 1})

    # Page B: ["retail"] + ["finance"] -> disjoint (`combine_acls` returns None -> excluded!)
    pb_0 = _chunk("pb0", text="Retail section.", acl_groups=["retail"], metadata={"page_id": "page_b", "chunk_index": 0})
    pb_1 = _chunk("pb1", text="Finance section.", acl_groups=["finance"], metadata={"page_id": "page_b", "chunk_index": 1})

    pages, rep = assemble_pages([pa_0, pa_1, pb_0, pb_1], _reg())
    assert len(pages) == 1
    assert pages[0].page_id == "page_a"
    assert pages[0].acl_groups == ["finance", "retail"]
    assert rep.excluded_incompatible_acl == 1
    assert rep.excluded_pages == [("kb_retail", "page_b")]


def test_missing_page_id_falls_back_to_doc_id_and_same_page_id_in_two_kbs_stays_separate() -> None:
    c_fallback = _chunk("cf1", kb_id="kb_a", doc_id="doc_fallback_42", text="Fallback body.", metadata={"chunk_index": 0})
    c_kb1 = _chunk("ck1", kb_id="kb_a", doc_id="d1", text="KB A page 7.", metadata={"page_id": "7", "chunk_index": 0})
    c_kb2 = _chunk("ck2", kb_id="kb_b", doc_id="d1", text="KB B page 7.", metadata={"page_id": "7", "chunk_index": 0})

    pages, rep = assemble_pages(
        [c_fallback, c_kb1, c_kb2],
        {"kb_a": _reg("kb_a"), "kb_b": _reg("kb_b")},
    )
    assert rep.pages_assembled == 3
    by_key = {(p.kb_id, p.page_id): p for p in pages}
    assert ("kb_a", "doc_fallback_42") in by_key
    assert ("kb_a", "7") in by_key
    assert ("kb_b", "7") in by_key
    assert by_key[("kb_a", "7")].content_sha256 != by_key[("kb_b", "7")].content_sha256


def test_page_without_source_date_leaves_updated_at_none() -> None:
    """Review 2 N2: chunks without source date metadata must NOT inherit chunk ingestion timestamp."""
    c0 = _chunk("c_nodate", text="Standard LlamaIndex chunk with no source modified date.", metadata={"page_id": "p_nodate", "chunk_index": 0})
    pages, _ = assemble_pages([c0], _reg())
    assert len(pages) == 1
    assert pages[0].updated_at is None


@pytest.mark.asyncio
async def test_a_document_loaded_through_the_service_keeps_its_order() -> None:
    from enterprise_kg_fabric.models import RawDocumentInput
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService

    svc = EnterpriseKGOntologyService(canonical_embedding_dim=64)
    text = "\n\n".join(f"## Part {n}\n\n" + f"Sentence {n} of the guide. " * 60 for n in range(5))
    docs = [RawDocumentInput(doc_id=d, kb_id="kb", tenant_id="a", title=d, content=text, metadata={"chunk_index": 0}) for d in ("one", "two")]
    await svc.ingest_raw_documents(docs)
    chunks = await svc.vector_store.fetch_kb_chunks("kb", tenant_id="a")
    pages, _ = assemble_pages(list(reversed(chunks)))
    assert len(pages) == 2 and len(chunks) > 10 and all(p.order_reliable for p in pages)
    for p in pages:
        joined = page_text(p, chunks) if callable(page_text) else ""
        assert [joined.index(f"Sentence {n} ") for n in range(5)] == sorted(joined.index(f"Sentence {n} ") for n in range(5))
