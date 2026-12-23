from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from enterprise_kg_fabric.cli import main as cli_main
from enterprise_kg_fabric.models import (
    ImportedPageMetadataRecord,
    KBSourceType,
    VectorKBColumnMapping,
    VectorKBRegistration,
)
from enterprise_kg_fabric.service import EnterpriseKGOntologyService


def _make_llamaindex_row(
    *,
    row_pk: int,
    node_id: str,
    ref_doc_id: str,
    text: str,
    extra_meta: dict[str, Any],
    prev_node_id: str | None = None,
    next_node_id: str | None = None,
    start_char_idx: int | None = 0,
    end_char_idx: int | None = None,
    embedding: list[float] | None = None,
) -> dict[str, Any]:
    """Builds a stock LlamaIndex `data_<index>` row (using real `llama_index.core` if installed)."""
    end_idx = len(text) if end_char_idx is None else end_char_idx
    try:
        from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode  # type: ignore[import-not-found]
        from llama_index.core.vector_stores.utils import node_to_metadata_dict  # type: ignore[import-not-found]

        rels: dict[Any, Any] = {NodeRelationship.SOURCE: RelatedNodeInfo(node_id=ref_doc_id)}
        if prev_node_id:
            rels[NodeRelationship.PREVIOUS] = RelatedNodeInfo(node_id=prev_node_id)
        if next_node_id:
            rels[NodeRelationship.NEXT] = RelatedNodeInfo(node_id=next_node_id)
        node = TextNode(
            id_=node_id,
            text=text,
            metadata=dict(extra_meta),
            relationships=rels,
            start_char_idx=start_char_idx,
            end_char_idx=end_idx,
        )
        metadata_ = node_to_metadata_dict(node, remove_text=True, flat_metadata=False)
    except ImportError:
        relationships: dict[str, Any] = {"1": {"node_id": ref_doc_id, "node_type": "4", "metadata": {}}}
        if prev_node_id:
            relationships["2"] = {"node_id": prev_node_id, "node_type": "1", "metadata": {}}
        if next_node_id:
            relationships["3"] = {"node_id": next_node_id, "node_type": "1", "metadata": {}}
        node_content = {
            "id_": node_id,
            "embedding": None,
            "metadata": dict(extra_meta),
            "excluded_embed_metadata_keys": [],
            "excluded_llm_metadata_keys": [],
            "relationships": relationships,
            "text": "",
            "mimetype": "text/plain",
            "start_char_idx": start_char_idx,
            "end_char_idx": end_idx,
            "class_name": "TextNode",
        }
        metadata_ = {
            **extra_meta,
            "_node_content": json.dumps(node_content),
            "_node_type": "TextNode",
            "document_id": ref_doc_id,
            "doc_id": ref_doc_id,
            "ref_doc_id": ref_doc_id,
        }

    return {
        "id": row_pk,
        "text": text,
        "metadata_": metadata_,
        "node_id": node_id,
        "embedding": embedding or [0.25] * 32,
    }


@pytest.mark.asyncio
async def test_custom_layout_on_llamaindex_table_suggests_llamaindex_without_silent_switch() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    svc.vector_store.seed_legacy_source_rows(  # type: ignore[attr-defined]
        "data_confluence_wiki",
        [
            _make_llamaindex_row(
                row_pk=1,
                node_id="node-101",
                ref_doc_id="page-100",
                text="Retail markdown policy requires VP sign-off.",
                extra_meta={"page_id": "100", "title": "Markdown Policy", "acl_groups": ["retail"]},
            )
        ],
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_li_wrong_layout",
            tenant_id="t_li",
            domain_tag="retail/merchandising",
            source_type=KBSourceType.EXISTING_PGVECTOR_KB,
            table_name="data_confluence_wiki",
            embedding_dim=32,
            # Default layout="custom"
        )
    )
    rep = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t_li")
    assert rep.hydrated == 0
    assert "kb_li_wrong_layout" in rep.failed_kbs
    assert "llamaindex" in rep.failed_kbs["kb_li_wrong_layout"].lower()


def test_sharepoint_display_name_acl_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match="display"):
        VectorKBRegistration(
            kb_id="kb_sp_bad",
            tenant_id="t_sp",
            domain_tag="finance",
            source_type=KBSourceType.EXISTING_PGVECTOR_KB,
            table_name="data_sharepoint",
            embedding_dim=32,
            column_mapping=VectorKBColumnMapping(layout="llamaindex"),
            acl_metadata_keys=["allowed_group_display_names"],
        )


@pytest.mark.asyncio
async def test_sharepoint_llamaindex_hydration_uses_id_tokens_only() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    svc.vector_store.seed_legacy_source_rows(  # type: ignore[attr-defined]
        "data_sharepoint_fin",
        [
            _make_llamaindex_row(
                row_pk=1,
                node_id="sp-node-1",
                ref_doc_id="sp-file-77",
                text="Quarterly close accrual checklist for retail leases.",
                extra_meta={
                    "file_id": "sp-file-77",
                    "file_name": "lease_accruals.docx",
                    "url": "https://contoso.sharepoint.com/sites/fin/lease_accruals.docx",
                    "file_path": "/sites/fin/Shared Documents/lease_accruals.docx",
                    "allowed_group_ids": ["9911-aa"],
                    "allowed_siteGroup_ids": ["42"],
                    "allowed_user_ids": ["u-8800"],
                    "allowed_group_display_names": ["Finance Team"],
                    "allowed_user_display_names": ["Jane Doe"],
                },
            ),
            _make_llamaindex_row(
                row_pk=2,
                node_id="sp-node-no-acl",
                ref_doc_id="sp-file-78",
                text="Row with only display names and empty IDs must be refused.",
                extra_meta={
                    "file_id": "sp-file-78",
                    "allowed_group_ids": [],
                    "allowed_group_display_names": ["Everyone"],
                },
            ),
        ],
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_sp_fin",
            tenant_id="t_sp",
            domain_tag="finance/accounting",
            source_type=KBSourceType.EXISTING_PGVECTOR_KB,
            table_name="data_sharepoint_fin",
            embedding_dim=32,
            column_mapping=VectorKBColumnMapping(layout="llamaindex"),
            acl_metadata_keys=[
                "allowed_group_ids",
                "allowed_siteGroup_ids",
                "allowed_user_ids",
            ],
        )
    )
    rep = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t_sp")
    assert rep.hydrated == 1
    assert rep.skipped_missing_acl == {"kb_sp_fin": 1}

    chunks = await svc.vector_store.fetch_kb_chunks("kb_sp_fin", tenant_id="t_sp")
    assert len(chunks) == 1
    assert chunks[0].doc_id == "sp-file-77"
    assert chunks[0].acl_groups == ["group:9911-aa", "sitegroup:42", "user:u-8800"]


@pytest.mark.asyncio
async def test_confluence_requires_page_permissions_or_audited_acknowledgement() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    svc.vector_store.seed_legacy_source_rows(  # type: ignore[attr-defined]
        "data_confluence_space",
        [
            _make_llamaindex_row(
                row_pk=1,
                node_id="cf-node-1",
                ref_doc_id="cf-page-10",
                text="Gross Margin includes vendor co-op rebates in Merchandising.",
                extra_meta={
                    "page_id": "cf-page-10",
                    "title": "Merchandising Gross Margin",
                    "status": "current",
                    "url": "https://wiki.example.com/pages/cf-page-10",
                },
            )
        ],
    )

    # Space-wide default_acl_groups without acknowledge_no_page_restrictions=True must be refused!
    with pytest.raises(ValueError, match="acknowledge_no_page_restrictions"):
        await svc.register_vector_kb(
            VectorKBRegistration(
                kb_id="kb_cf_unsafe_default",
                tenant_id="t_cf",
                domain_tag="retail/merchandising",
                source_type=KBSourceType.EXISTING_PGVECTOR_KB,
                table_name="data_confluence_space",
                embedding_dim=32,
                column_mapping=VectorKBColumnMapping(layout="llamaindex"),
                default_acl_groups=["retail_all"],
                acknowledge_no_page_restrictions=False,
            )
        )

    # With acknowledge_no_page_restrictions=True, registration succeeds and logs an audit record
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_cf_ack",
            tenant_id="t_cf",
            domain_tag="retail/merchandising",
            source_type=KBSourceType.EXISTING_PGVECTOR_KB,
            table_name="data_confluence_space",
            embedding_dim=32,
            column_mapping=VectorKBColumnMapping(layout="llamaindex"),
            default_acl_groups=["retail_all"],
            acknowledge_no_page_restrictions=True,
        )
    )
    tbox = await svc.load_or_get_tbox("t_cf")
    assert any(
        entry.action == "ACKNOWLEDGE_NO_PAGE_RESTRICTIONS"
        and entry.concept_name == "kb_cf_ack"
        for entry in tbox.audit_trail
    )
    rep = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t_cf")
    assert rep.hydrated == 1


@pytest.mark.asyncio
async def test_import_page_metadata_fills_acls_and_fields_and_cli_roundtrip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    svc.vector_store.seed_legacy_source_rows(  # type: ignore[attr-defined]
        "data_cf_retail",
        [
            _make_llamaindex_row(
                row_pk=1,
                node_id="n-p1-0",
                ref_doc_id="page-1",
                text="Inventory Shrinkage is measured quarterly across all stores.",
                extra_meta={
                    "page_id": "page-1",
                    "title": "Inventory Shrinkage Definition",
                    "status": "current",
                    "url": "https://wiki.example.com/pages/page-1",
                },
            ),
            _make_llamaindex_row(
                row_pk=2,
                node_id="n-p2-0",
                ref_doc_id="page-2",
                text="Page 2 is missing from pages.jsonl and must keep the refusal rule.",
                extra_meta={
                    "page_id": "page-2",
                    "title": "Unmapped Restricted Draft",
                    "status": "current",
                    "url": "https://wiki.example.com/pages/page-2",
                },
            ),
        ],
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_cf_retail",
            tenant_id="t_meta",
            domain_tag="retail/operations",
            source_type=KBSourceType.EXISTING_PGVECTOR_KB,
            table_name="data_cf_retail",
            embedding_dim=32,
            column_mapping=VectorKBColumnMapping(layout="llamaindex"),
        )
    )

    # Before importing page metadata, both Confluence rows lack restrictions and are refused
    rep_before = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t_meta")
    assert rep_before.hydrated == 0
    assert rep_before.skipped_missing_acl == {"kb_cf_retail": 2}

    # Import metadata for page-1 only; page-2 remains missing and must STILL be refused
    imported = await svc.import_page_metadata(
        tenant_id="t_meta",
        kb_id="kb_cf_retail",
        records=[
            ImportedPageMetadataRecord(
                tenant_id="t_meta",
                kb_id="kb_cf_retail",
                page_id="page-1",
                acl_groups=["retail_ops"],
                version="14",
                updated_at="2026-12-20T08:00:00Z",
                space="RETAILOPS",
                labels=["approved", "metric"],
                author="alice@corp.example",
                owner="retail-ops-stewards",
                view_count=420,
                inbound_links=19,
            )
        ],
    )
    assert imported["imported"] == 1

    rep_after = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t_meta")
    assert rep_after.hydrated == 1
    assert rep_after.skipped_missing_acl == {"kb_cf_retail": 1}

    chunks = await svc.vector_store.fetch_kb_chunks("kb_cf_retail", tenant_id="t_meta")
    assert len(chunks) == 1
    assert chunks[0].acl_groups == ["retail_ops"]
    assert chunks[0].metadata["version"] == "14"
    assert chunks[0].metadata["space"] == "RETAILOPS"
    assert chunks[0].metadata["view_count"] == 420
    assert chunks[0].metadata["inbound_links"] == 19

    # Tightening imported permissions updates already-synced chunks without re-embedding
    await svc.import_page_metadata(
        tenant_id="t_meta",
        kb_id="kb_cf_retail",
        records=[
            ImportedPageMetadataRecord(
                tenant_id="t_meta",
                kb_id="kb_cf_retail",
                page_id="page-1",
                acl_groups=["retail_leadership"],
                version="15",
            )
        ],
    )
    chunks_updated = await svc.vector_store.fetch_kb_chunks("kb_cf_retail", tenant_id="t_meta")
    assert chunks_updated[0].acl_groups == ["retail_leadership"]
    assert chunks_updated[0].metadata["version"] == "15"

    # Verify CLI `kg-fabric import-page-metadata --tenant T --kb K --file pages.jsonl`
    jsonl_file = tmp_path / "pages.jsonl"
    jsonl_file.write_text(
        json.dumps(
            {
                "page_id": "page-2",
                "acl_groups": ["retail_audit"],
                "version": "3",
                "space": "RETAILOPS",
                "labels": ["audit"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(EnterpriseKGOntologyService, "from_env", classmethod(lambda cls: svc))
    rc = cli_main(
        [
            "import-page-metadata",
            "--tenant",
            "t_meta",
            "--kb",
            "kb_cf_retail",
            "--file",
            str(jsonl_file),
        ]
    )
    assert rc == 0
    rep_cli = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t_meta")
    assert rep_cli.hydrated == 1
    assert rep_cli.skipped_missing_acl == {}


@pytest.mark.asyncio
async def test_llamaindex_reindex_new_node_ids_matches_by_ref_doc_id_and_hash_without_reextraction() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    svc.vector_store.seed_legacy_source_rows(  # type: ignore[attr-defined]
        "data_li_reindex",
        [
            _make_llamaindex_row(
                row_pk=1,
                node_id="uuid-v1-a",
                ref_doc_id="doc-keep",
                text="order-ledger-svc depends on postgres-retail-01.",
                extra_meta={"page_id": "doc-keep", "acl_groups": ["retail"]},
            ),
            _make_llamaindex_row(
                row_pk=2,
                node_id="uuid-v1-b",
                ref_doc_id="doc-delete",
                text="legacy-promo-svc depends on legacy-promo-db.",
                extra_meta={"page_id": "doc-delete", "acl_groups": ["retail"]},
            ),
        ],
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_reindex",
            tenant_id="t_ri",
            domain_tag="retail/systems",
            source_type=KBSourceType.EXISTING_PGVECTOR_KB,
            table_name="data_li_reindex",
            embedding_dim=32,
            column_mapping=VectorKBColumnMapping(layout="llamaindex"),
        )
    )
    rep1 = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t_ri")
    assert rep1.hydrated == 2
    build1 = await svc.build_or_update_knowledge_graph(tenant_id="t_ri", incremental=True)
    assert build1.delta_chunks_extracted == 2

    # Simulate LlamaIndex full re-index:
    # - `doc-keep` has identical text/hash, but brand-new `node_id = "uuid-v2-a"`!
    # - `doc-delete` was genuinely deleted at source!
    svc.vector_store.seed_legacy_source_rows(  # type: ignore[attr-defined]
        "data_li_reindex",
        [
            _make_llamaindex_row(
                row_pk=10,
                node_id="uuid-v2-a",
                ref_doc_id="doc-keep",
                text="order-ledger-svc depends on postgres-retail-01.",
                extra_meta={"page_id": "doc-keep", "acl_groups": ["retail"]},
            ),
        ],
    )
    rep2 = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t_ri")
    assert rep2.hydrated == 0  # Re-keyed in place, not treated as a new unindexed chunk!

    chunks_now = await svc.vector_store.fetch_kb_chunks("kb_reindex", tenant_id="t_ri")
    assert [c.chunk_id for c in chunks_now] == ["t_ri::kb_reindex::uuid-v2-a"]

    # Incremental build processes 0 chunks because watermark & graph provenance moved to uuid-v2-a!
    build2 = await svc.build_or_update_knowledge_graph(tenant_id="t_ri", incremental=True)
    assert build2.delta_chunks_extracted == 0
    assert build2.skipped_unchanged_chunks_via_watermark == 1

    ents = await svc.graph_store.get_all_entities("t_ri")
    names = {e.canonical_name for e in ents.values()}
    assert "order-ledger-svc" in names
    assert "legacy-promo-svc" not in names
