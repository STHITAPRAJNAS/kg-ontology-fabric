from __future__ import annotations

import pytest

from enterprise_kg_fabric import (
    EnterpriseKGOntologyService,
    HeldFactRecord,
    KBSourceType,
    VectorChunkRecord,
    VectorKBColumnMapping,
    VectorKBRegistration,
    combine_acls,
    resolve_row_acl,
)
from enterprise_kg_fabric.adapters.pgvector_store import InMemoryPgVectorStoreEmulator


@pytest.mark.parametrize(
    "meta,default,expected",
    [
        ({"acl_groups": ["risk"]}, None, ["risk"]),
        ({}, None, None),
        (None, None, None),
        ({"acl_groups": []}, None, None),  # empty is missing, not public
        ({"acl_groups": "risk"}, None, None),  # malformed
        ({}, ["finance"], ["finance"]),
        ({"acl_groups": ["public"]}, None, ["public"]),
        ({"acl_groups": ["Retail", " FINANCE "]}, None, ["finance", "retail"]),
        ({"acl_groups": "malformed"}, ["finance"], None),  # malformed row never falls back
    ],
)
def test_resolve_row_acl(meta, default, expected) -> None:
    assert resolve_row_acl(meta, default) == expected


def test_combine_acls() -> None:
    assert combine_acls([["public"], ["public"]]) == ["public"]
    assert combine_acls([["public"], ["risk"]]) == ["risk"]
    assert combine_acls([["Risk", "Finance"], ["finance"]]) == ["finance"]
    assert combine_acls([["risk"], ["retail"]]) is None
    assert combine_acls([]) is None
    assert combine_acls([["risk"], []]) is None


@pytest.mark.asyncio
async def test_legacy_hydration_refuses_missing_acls_and_holds_cursor() -> None:
    svc = EnterpriseKGOntologyService(
        min_kb_support_for_approval=1,
        min_chunk_support_for_approval=1,
    )
    assert isinstance(svc.vector_store, InMemoryPgVectorStoreEmulator)

    svc.vector_store.seed_legacy_source_rows(
        "legacy_confluence_retail",
        [
            {
                "chunk_id": "r1",
                "doc_id": "page_1",
                "content": "Inventory shrinkage policy applies to all retail warehouses.",
                "metadata": {"acl_groups": ["retail_ops"]},
                "embedding": [0.1] * 16,
                "updated_at": "2026-12-20T10:00:00Z",
            },
            {
                "chunk_id": "r2",
                "doc_id": "page_2",
                "content": "Unlabeled draft row missing permissions.",
                "metadata": {},
                "embedding": [0.2] * 16,
                "updated_at": "2026-12-21T10:00:00Z",
            },
        ],
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_leg_ret",
            tenant_id="t_acl",
            domain_tag="retail",
            source_type=KBSourceType.EXISTING_PGVECTOR_KB,
            table_name="legacy_confluence_retail",
            embedding_dim=16,
            column_mapping=VectorKBColumnMapping(updated_at_column="updated_at"),
        )
    )

    rep = await svc.hydrate_from_registered_legacy_kbs("t_acl")
    assert rep.hydrated == 1
    assert rep.skipped_missing_acl == {"kb_leg_ret": 1}
    # Cursor must NOT advance past the refused row!
    assert await svc.vector_store.get_legacy_sync_cursor("kb_leg_ret") is None
    assert await svc.vector_store.count_kb_chunks("kb_leg_ret", tenant_id="t_acl") == 1


@pytest.mark.asyncio
async def test_repair_acls_retracts_previously_public_rows() -> None:
    svc = EnterpriseKGOntologyService(
        min_kb_support_for_approval=1,
        min_chunk_support_for_approval=1,
    )
    assert isinstance(svc.vector_store, InMemoryPgVectorStoreEmulator)

    # Source table has r1 with no acl_groups (previously ingested as 'public' before the fix)
    # and r2 whose permissions tightened from 'public' to 'finance_audit'.
    svc.vector_store.seed_legacy_source_rows(
        "legacy_fin_wiki",
        [
            {
                "chunk_id": "row_no_acl",
                "doc_id": "doc_bad",
                "content": "Microservice ledger-api-01 depends on postgres-fin-01.",
                "metadata": {"title": "Missing ACL Page"},
                "embedding": [0.1] * 32,
            },
            {
                "chunk_id": "row_tightened",
                "doc_id": "doc_tight",
                "content": "Microservice treasury-sync-02 depends on aurora-gl-02.",
                "metadata": {"acl_groups": ["finance_audit"]},
                "embedding": [0.2] * 32,
            },
        ],
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_fin_wiki",
            tenant_id="t_rep",
            domain_tag="finance",
            source_type=KBSourceType.EXISTING_PGVECTOR_KB,
            table_name="legacy_fin_wiki",
            embedding_dim=32,
        )
    )

    bad_cid = "t_rep::kb_fin_wiki::row_no_acl"
    tight_cid = "t_rep::kb_fin_wiki::row_tightened"

    # Simulate legacy pre-fix rows stored in the fabric as `["public"]`
    await svc.vector_store.upsert_kb_chunks(
        "kb_fin_wiki",
        [
            VectorChunkRecord(
                chunk_id=bad_cid,
                kb_id="kb_fin_wiki",
                tenant_id="t_rep",
                domain_tag="finance",
                doc_id="doc_bad",
                text="Microservice ledger-api-01 depends on postgres-fin-01.",
                canonical_embedding=svc.embedding_provider.embed_text(
                    "Microservice ledger-api-01 depends on postgres-fin-01.",
                    dim=svc.canonical_dim,
                ),
                acl_groups=["public"],
            ),
            VectorChunkRecord(
                chunk_id=tight_cid,
                kb_id="kb_fin_wiki",
                tenant_id="t_rep",
                domain_tag="finance",
                doc_id="doc_tight",
                text="Microservice treasury-sync-02 depends on aurora-gl-02.",
                canonical_embedding=svc.embedding_provider.embed_text(
                    "Microservice treasury-sync-02 depends on aurora-gl-02.",
                    dim=svc.canonical_dim,
                ),
                acl_groups=["public"],
            ),
        ],
    )
    await svc.vector_store.save_held_facts(
        [
            HeldFactRecord(
                held_id="held_bad_1",
                tenant_id="t_rep",
                kb_id="kb_fin_wiki",
                doc_id="doc_bad",
                chunk_id=bad_cid,
                subject_name="ledger-api-01",
                subject_class="CloudService",
                predicate="DEPENDS_ON",
                object_name="ghost-db",
                object_class="DatabaseCluster",
                hold_reason="QUOTE_NOT_IN_SOURCE",
                acl_groups=["public"],
            )
        ]
    )
    # Remove source rows temporarily during graph build so hydrate does not overwrite our pre-fix rows,
    # then restore source rows for `repair_legacy_acls`.
    saved_rows = list(svc.vector_store._legacy_source_tables.pop("legacy_fin_wiki"))
    await svc.build_or_update_knowledge_graph(tenant_id="t_rep", incremental=False)
    svc.vector_store.seed_legacy_source_rows("legacy_fin_wiki", saved_rows)

    ents_before = {
        e.canonical_name for e in (await svc.graph_store.get_all_entities("t_rep")).values()
    }
    assert "ledger-api-01" in ents_before
    assert "treasury-sync-02" in ents_before

    # 1. Dry run reports refused & changed chunks without removing anything
    dry = await svc.repair_legacy_acls("t_rep", apply=False)
    assert dry["applied"] is False
    assert dry["refused_chunks_by_kb"] == {"kb_fin_wiki": [bad_cid]}
    assert dry["changed_chunks_by_kb"] == {"kb_fin_wiki": 1}
    assert dry["retracted_chunks"] == 0
    assert await svc.vector_store.count_kb_chunks("kb_fin_wiki", tenant_id="t_rep") == 2

    # 2. Apply retracts the row missing source acl_groups (chunk + held facts + graph provenance)
    #    and tightens the remaining row's ACLs to `["finance_audit"]`.
    applied = await svc.repair_legacy_acls("t_rep", apply=True)
    assert applied["applied"] is True
    assert applied["retracted_chunks"] == 1
    assert applied["chunks_acl_updated"] == 1

    assert await svc.vector_store.count_kb_chunks("kb_fin_wiki", tenant_id="t_rep") == 1
    assert await svc.vector_store.list_held_facts("t_rep") == []

    ents_after = {
        e.canonical_name: e for e in (await svc.graph_store.get_all_entities("t_rep")).values()
    }
    assert "ledger-api-01" not in ents_after
    assert "postgres-fin-01" not in ents_after
    assert ents_after["treasury-sync-02"].acl_groups == ["finance_audit"]
