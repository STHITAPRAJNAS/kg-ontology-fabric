from __future__ import annotations

import pytest

from enterprise_kg_fabric.adapters.pgvector_store import InMemoryPgVectorStoreEmulator
from enterprise_kg_fabric.concept_models import (
    ConceptClaim,
    ConceptConflict,
    ConceptRecord,
    ConceptSection,
    ConceptSource,
    VerificationEvent,
)
from enterprise_kg_fabric.concept_retrieval import ConceptCard, search_concepts
from enterprise_kg_fabric.page_scorer import PageKind
from enterprise_kg_fabric.vector_clustering import SemanticFeatureHashEmbeddingProvider


def _make_concept(
    concept_id: str,
    *,
    tenant_id: str = "t_ret",
    domain_path: str = "retail/analytics",
    kind: PageKind = PageKind.METRIC,
    title: str,
    aliases: list[str] | None = None,
    description: str,
    claim_text: str,
    acl_groups: list[str] | None = None,
    status: str = "stable",
    verified: list[VerificationEvent] | None = None,
    generated_at: str = "2026-12-01T00:00:00Z",
    stale_after: str | None = None,
    conflict_ids: list[str] | None = None,
) -> ConceptRecord:
    return ConceptRecord(
        concept_id=concept_id,
        tenant_id=tenant_id,
        domain_path=domain_path,
        kind=kind,
        title=title,
        aliases=aliases or [],
        description=description,
        sections=[
            ConceptSection(
                heading="Definition",
                claims=[ConceptClaim(text=claim_text, source_id="src_1", quote=claim_text)],
            )
        ],
        sources=[
            ConceptSource(
                source_id="src_1",
                kb_id="kb_1",
                page_id="p_1",
                title=title,
                acl_groups=acl_groups or ["public"],
            )
        ],
        acl_groups=acl_groups or ["public"],
        status=status,  # type: ignore[arg-type]
        generated_by="enterprise-kg-ontology-fabric/0.3.0",
        generated_at=generated_at,
        verified=verified or [],
        stale_after=stale_after,
        conflict_ids=conflict_ids or [],
    )


@pytest.mark.asyncio
async def test_exact_title_alias_lookup_acl_conflict_isolation_and_draft_filtering() -> None:
    embedder = SemanticFeatureHashEmbeddingProvider(default_dim=128)
    store = InMemoryPgVectorStoreEmulator(embedding_provider=embedder, canonical_dim=128)

    c_settled_retail = _make_concept(
        "retail/analytics/metric/settled-volume",
        domain_path="retail/analytics",
        kind=PageKind.METRIC,
        title="Settled Volume",
        aliases=["Net Settled Amount", "Omnichannel Settled Sales"],
        description="Total captured store and e-commerce order value excluding post-cutoff reversals.",
        claim_text="Settled Volume excludes reversals processed after the daily treasury cutoff.",
        acl_groups=["retail_ops"],
        status="stable",
        verified=[VerificationEvent(by="human:alice_steward", at="2026-12-02T00:00:00Z")],
        conflict_ids=["conf_settled_1"],
    )
    c_settled_risk = _make_concept(
        "finance/risk/metric/settled-volume",
        domain_path="finance/risk",
        kind=PageKind.METRIC,
        title="Settled Volume",
        aliases=["Gross Risk Exposure Volume"],
        description="Total captured volume including reversals held for counterparty credit reserve.",
        claim_text="Settled Volume includes reversals within the 30-day chargeback reserve window.",
        acl_groups=["risk_secret"],
        status="stable",
        verified=[],
        conflict_ids=["conf_settled_1"],
    )
    c_neighbor_doc = _make_concept(
        "retail/analytics/policy/volume-discount-schedule",
        domain_path="retail/analytics",
        kind=PageKind.POLICY,
        title="Volume Discount Schedule",
        description="Tiered supplier rebate brackets tied to quarterly settled volume thresholds.",
        claim_text="Suppliers exceeding settled volume tier B earn a 3% rebate.",
        acl_groups=["retail_ops"],
        status="stable",
        verified=[VerificationEvent(by="human:alice_steward", at="2026-12-02T00:00:00Z")],
    )
    c_draft = _make_concept(
        "retail/analytics/metric/draft-shrinkage-index",
        domain_path="retail/analytics",
        kind=PageKind.METRIC,
        title="Draft Shrinkage Index",
        description="Experimental unreviewed inventory shrinkage ratio across flagship stores.",
        claim_text="Draft Shrinkage Index divides cycle-count loss by gross retail inventory.",
        acl_groups=["retail_ops"],
        status="draft",
    )
    c_secret_board = _make_concept(
        "finance/mna/policy/project-aurora-acquisition",
        domain_path="finance/mna",
        kind=PageKind.POLICY,
        title="Project Aurora Acquisition Cap",
        description="Confidential M&A valuation ceiling for retail chain acquisition.",
        claim_text="Maximum Enterprise Value multiple is 9.5x EBITDA.",
        acl_groups=["board_mna_only"],
        status="stable",
        verified=[VerificationEvent(by="human:cfo", at="2026-12-05T00:00:00Z")],
    )

    await store.save_concepts(
        [c_settled_retail, c_settled_risk, c_neighbor_doc, c_draft, c_secret_board]
    )
    await store.save_concept_conflicts(
        [
            ConceptConflict(
                conflict_id="conf_settled_1",
                tenant_id="t_ret",
                concept_ids=[
                    "retail/analytics/metric/settled-volume",
                    "finance/risk/metric/settled-volume",
                ],
                summary="Retail excludes post-cutoff reversals whereas Finance Risk includes them.",
                quotes={
                    "retail/analytics/metric/settled-volume": "excludes reversals",
                    "finance/risk/metric/settled-volume": "includes reversals",
                },
                status="open",
            )
        ]
    )

    # 1. "what is settled volume" for a `retail_ops`-only caller returns the metric FIRST,
    #    excludes `risk_secret` and `board_mna_only`, AND sets `has_visible_conflict=False`
    #    (zero leak that a restricted risk conflict exists!).
    hits_retail = await search_concepts(
        "t_ret",
        "what is settled volume",
        caller_acl_groups=["retail_ops"],
        vector_store=store,
        embedding_provider=embedder,
    )
    assert len(hits_retail) >= 1
    assert isinstance(hits_retail[0], ConceptCard)
    assert hits_retail[0].concept_id == "retail/analytics/metric/settled-volume"
    assert hits_retail[0].kind == PageKind.METRIC
    assert hits_retail[0].trust == "human-reviewed"
    assert hits_retail[0].has_visible_conflict is False
    assert all("risk" not in h.concept_id and "mna" not in h.concept_id for h in hits_retail)

    # 2. Alias lookup: "net settled amount" finds `retail/analytics/metric/settled-volume` first!
    alias_hits = await search_concepts(
        "t_ret",
        "net settled amount",
        caller_acl_groups=["retail_ops"],
        vector_store=store,
        embedding_provider=embedder,
    )
    assert len(alias_hits) >= 1
    assert alias_hits[0].concept_id == "retail/analytics/metric/settled-volume"

    # 3. Caller with BOTH `retail_ops` and `risk_secret` sees both concepts AND `has_visible_conflict=True`,
    #    with the `human-reviewed` retail concept breaking the exact-title tie ahead of `unverified` risk!
    both_hits = await search_concepts(
        "t_ret",
        "what is settled volume",
        caller_acl_groups=["retail_ops", "risk_secret"],
        vector_store=store,
        embedding_provider=embedder,
    )
    assert [h.concept_id for h in both_hits[:2]] == [
        "retail/analytics/metric/settled-volume",
        "finance/risk/metric/settled-volume",
    ]
    assert both_hits[0].has_visible_conflict is True
    assert both_hits[1].has_visible_conflict is True

    # 4. Restricted M&A concept never appears for `retail_ops` even when queried by exact title!
    secret_probe = await search_concepts(
        "t_ret",
        "Project Aurora Acquisition Cap",
        caller_acl_groups=["retail_ops"],
        vector_store=store,
        embedding_provider=embedder,
    )
    assert all(h.concept_id != "finance/mna/policy/project-aurora-acquisition" for h in secret_probe)

    # 5. Drafts appear ONLY when `include_drafts=True`!
    draft_off = await search_concepts(
        "t_ret",
        "Draft Shrinkage Index",
        caller_acl_groups=["retail_ops"],
        include_drafts=False,
        vector_store=store,
        embedding_provider=embedder,
    )
    assert all(h.concept_id != "retail/analytics/metric/draft-shrinkage-index" for h in draft_off)

    draft_on = await search_concepts(
        "t_ret",
        "Draft Shrinkage Index",
        caller_acl_groups=["retail_ops"],
        include_drafts=True,
        vector_store=store,
        embedding_provider=embedder,
    )
    assert len(draft_on) >= 1
    assert draft_on[0].concept_id == "retail/analytics/metric/draft-shrinkage-index"
    assert draft_on[0].status == "draft"


@pytest.mark.asyncio
async def test_trust_and_staleness_break_10_percent_ties_without_lifting_irrelevant_concepts() -> None:
    embedder = SemanticFeatureHashEmbeddingProvider(default_dim=128)
    store = InMemoryPgVectorStoreEmulator(embedding_provider=embedder, canonical_dim=128)

    # Two closely matching concepts (within 10% relevance): one unverified/stale, one human-reviewed/current,
    # plus a completely irrelevant human-reviewed concept.
    c_unverified = _make_concept(
        "finance/treasury/policy/cash-sweep-cutoff-a",
        domain_path="finance/treasury",
        kind=PageKind.POLICY,
        title="Overnight Cash Sweep Cutoff Rules",
        description="Daily treasury cash sweep cutoff procedure for regional operating accounts.",
        claim_text="Regional operating bank balances sweep into master treasury account at 17:00 UTC.",
        acl_groups=["public"],
        status="stable",
        verified=[],
    )
    c_reviewed = _make_concept(
        "finance/treasury/policy/cash-sweep-cutoff-b",
        domain_path="finance/treasury",
        kind=PageKind.POLICY,
        title="Overnight Cash Sweep Cutoff Standard",
        description="Daily treasury cash sweep cutoff procedure for regional operating accounts.",
        claim_text="Regional operating bank balances sweep into master treasury account at 17:00 UTC.",
        acl_groups=["public"],
        status="stable",
        verified=[VerificationEvent(by="human:treasury_steward", at="2026-12-10T00:00:00Z")],
    )
    c_stale_reviewed = _make_concept(
        "finance/treasury/policy/cash-sweep-cutoff-stale",
        domain_path="finance/treasury",
        kind=PageKind.POLICY,
        title="Overnight Cash Sweep Cutoff Guide",
        description="Daily treasury cash sweep cutoff procedure for regional operating accounts.",
        claim_text="Regional operating bank balances sweep into master treasury account at 17:00 UTC.",
        acl_groups=["public"],
        status="stable",
        verified=[VerificationEvent(by="human:treasury_steward", at="2026-12-10T00:00:00Z")],
        stale_after="2026-12-15T00:00:00Z",
    )
    c_irrelevant_reviewed = _make_concept(
        "retail/stores/runbook/forklift-battery-charging",
        domain_path="retail/stores",
        kind=PageKind.RUNBOOK,
        title="Warehouse Forklift Battery Charging SOP",
        description="Safety procedure for charging electric pallet jacks in distribution centers.",
        claim_text="Inspect ventilation hood before connecting 48V charger.",
        acl_groups=["public"],
        status="stable",
        verified=[VerificationEvent(by="human:safety_steward", at="2026-12-10T00:00:00Z")],
    )
    await store.save_concepts([c_unverified, c_stale_reviewed, c_reviewed, c_irrelevant_reviewed])

    cards = await search_concepts(
        "t_ret",
        "overnight treasury cash sweep cutoff regional accounts",
        caller_acl_groups=["public"],
        vector_store=store,
        embedding_provider=embedder,
        now="2026-12-23T00:00:00Z",
    )
    ids = [c.concept_id for c in cards]
    # Current human-reviewed beats stale human-reviewed, which beats unverified (within 10% band)
    assert ids[:3] == [
        "finance/treasury/policy/cash-sweep-cutoff-b",
        "finance/treasury/policy/cash-sweep-cutoff-stale",
        "finance/treasury/policy/cash-sweep-cutoff-a",
    ]
    # Irrelevant human-reviewed concept is NEVER lifted above relevant unverified concept!
    assert "retail/stores/runbook/forklift-battery-charging" not in ids[:3]
