from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path

import pytest

from enterprise_kg_fabric.cli import main as cli_main
from enterprise_kg_fabric.models import KBSourceType, RawDocumentInput, VectorKBRegistration
from enterprise_kg_fabric.page_assembler import PageRecord
from enterprise_kg_fabric.page_scorer import PageKind, ScoreWeights, score_pages
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

_PADDING_PROSE = (
    " This enterprise governance document applies across regional merchandising, store operations, "
    "inventory control, and financial accounting teams during every fiscal period and quarterly close."
) * 3


def _page(
    page_id: str,
    *,
    kb_id: str = "kb_retail",
    domain_path: str = "retail/merchandising",
    title: str = "General Document",
    space: str = "",
    labels: list[str] | None = None,
    status: str = "current",
    author: str = "",
    updated_at: str | None = "2026-11-15T00:00:00Z",
    view_count: int | None = None,
    inbound_links: int | None = None,
) -> PageRecord:
    return PageRecord(
        tenant_id="t_score",
        kb_id=kb_id,
        page_id=page_id,
        doc_id=page_id,
        domain_path=domain_path,
        title=title,
        space=space,
        labels=labels or [],
        status=status,
        author=author,
        updated_at=updated_at,
        view_count=view_count,
        inbound_links=inbound_links,
        chunk_ids=[f"{page_id}_c0"],
        content_sha256=f"sha_{page_id}",
        acl_groups=["retail"],
        order_reliable=True,
    )


def test_each_signal_skip_rules_missing_signal_rescaling_and_deterministic_order() -> None:
    now = datetime(2026, 12, 23, tzinfo=timezone.utc)

    p_high = _page(
        "p_high",
        title="Net Merchandise Revenue Metric Definition",
        space="STANDARDS",
        labels=["approved", "metric"],
        author="cfo_steward",
        updated_at="2026-10-01T00:00:00Z",
        view_count=1200,
        inbound_links=45,
    )
    t_high = (
        "# Definition\nNet Merchandise Revenue is defined as gross POS sales minus customer returns "
        "and promotional discounts." + _PADDING_PROSE
    )

    # Missing usage & links telemetry must rescale by present weights, NOT look like zero usage!
    p_missing_telemetry = _page(
        "p_no_telemetry",
        title="Net Merchandise Revenue Metric Definition",
        space="STANDARDS",
        labels=["approved", "metric"],
        author="cfo_steward",
        updated_at="2026-10-01T00:00:00Z",
        view_count=None,
        inbound_links=None,
    )
    p_zero_telemetry = _page(
        "p_zero_telemetry",
        title="Net Merchandise Revenue Metric Definition",
        space="STANDARDS",
        labels=["approved", "metric"],
        author="cfo_steward",
        updated_at="2026-10-01T00:00:00Z",
        view_count=0,
        inbound_links=0,
    )

    # Stale page (4+ years old -> staleness signal = 1.0, penalty = -0.20)
    p_stale = _page(
        "p_stale",
        title="Seasonal Clearance Policy",
        space="RETAIL",
        labels=["policy"],
        author="alice",
        updated_at="2021-01-01T00:00:00Z",
        view_count=200,
        inbound_links=10,
    )
    t_stale = "# Policy\nAll clearance markdowns must not exceed regional caps." + _PADDING_PROSE

    # Skipped pages: under 40 words, meeting notes, archived
    p_short = _page("p_short", title="Quick Note", space="RETAIL")
    t_short = "Too short to be a governed concept."
    p_meeting = _page("p_meeting", title="2026-12-01 Weekly Sync Notes", space="RETAIL")
    t_meeting = "Discussed holiday inventory allocations and staffing." + _PADDING_PROSE

    pages = [p_short, p_stale, p_zero_telemetry, p_missing_telemetry, p_high, p_meeting]
    texts = {
        "p_high": t_high,
        "p_no_telemetry": t_high,
        "p_zero_telemetry": t_high,
        "p_stale": t_stale,
        "p_short": t_short,
        "p_meeting": t_meeting,
    }
    demand = ["How is Net Merchandise Revenue defined and calculated?"]

    scores_1 = score_pages(pages, texts, demand_questions=demand, weights=ScoreWeights(), now=now)
    scores_2 = score_pages(list(reversed(pages)), texts, demand_questions=demand, weights=ScoreWeights(), now=now)

    # Deterministic order regardless of input page order
    assert [(s.page_id, s.score) for s in scores_1] == [(s.page_id, s.score) for s in scores_2]

    by_id = {s.page_id: s for s in scores_1}
    assert by_id["p_high"].kind == PageKind.METRIC
    assert by_id["p_high"].signals["concept"] == 1.0
    assert by_id["p_high"].signals["authority"] == 1.0
    assert by_id["p_high"].signals["staleness"] == 0.0

    # Missing usage/links rescaled > explicit zero usage/links!
    assert "usage" in by_id["p_no_telemetry"].missing
    assert "links" in by_id["p_no_telemetry"].missing
    assert by_id["p_no_telemetry"].score > by_id["p_zero_telemetry"].score

    # Staleness penalty applied at 4+ years
    assert by_id["p_stale"].kind == PageKind.POLICY
    assert by_id["p_stale"].signals["staleness"] == 1.0

    # Skipped pages classified as SKIP with score 0.0
    assert by_id["p_short"].kind == PageKind.SKIP
    assert by_id["p_short"].score == 0.0
    assert by_id["p_meeting"].kind == PageKind.SKIP


def test_near_duplicates_penalize_lower_authority_copy_while_excludes_vs_includes_pair_survives() -> None:
    now = datetime(2026, 12, 23, tzinfo=timezone.utc)

    # True near-duplicate pair: official policy vs personal sandbox copy
    canonical_body = (
        "Vendor Rebate Accrual Policy: Merchandising vendor volume rebates are recognized ratably "
        "as inventory sells through retail stores during the fiscal quarter." + _PADDING_PROSE
    )
    p_official = _page(
        "p_official",
        title="Vendor Rebate Accrual Policy",
        space="FINANCE_GOV",
        labels=["approved", "policy"],
        updated_at="2026-11-01T00:00:00Z",
    )
    p_copy = _page(
        "p_sandbox_copy",
        title="Vendor Rebate Accrual Policy Copy",
        space="~bob_sandbox",
        labels=[],
        author="bob",
        updated_at="2026-12-01T00:00:00Z",
    )

    # Conflict pair: identical wording EXCEPT "excludes reversals" vs "includes reversals"!
    p_excl = _page(
        "p_settled_excl",
        kb_id="kb_fin",
        domain_path="finance/accounting",
        title="Net Settled Sales Definition",
        space="FINANCE",
        labels=["approved", "metric"],
    )
    t_excl = (
        "Net Settled Sales is defined as total captured store and e-commerce transactions and "
        "excludes reversals processed after settlement cutoff." + _PADDING_PROSE
    )

    p_incl = _page(
        "p_settled_incl",
        kb_id="kb_ret",
        domain_path="retail/analytics",
        title="Net Settled Sales Definition",
        space="RETAIL",
        labels=["metric"],
    )
    t_incl = (
        "Net Settled Sales is defined as total captured store and e-commerce transactions and "
        "includes reversals processed after settlement cutoff." + _PADDING_PROSE
    )

    scores = score_pages(
        [p_copy, p_official, p_excl, p_incl],
        {
            "kb_retail::p_official": canonical_body,
            "kb_retail::p_sandbox_copy": canonical_body,
            "kb_fin::p_settled_excl": t_excl,
            "kb_ret::p_settled_incl": t_incl,
        },
        now=now,
    )
    by_id = {s.page_id: s for s in scores}

    # Official higher-authority page wins even though sandbox copy is newer
    assert by_id["p_official"].duplicate_of is None
    assert by_id["p_sandbox_copy"].duplicate_of == "p_official"
    assert by_id["p_sandbox_copy"].signals["duplication"] == 1.0
    assert by_id["p_official"].score > by_id["p_sandbox_copy"].score + 0.4

    # "excludes reversals" vs "includes reversals" MUST BOTH survive deduplication!
    assert by_id["p_settled_excl"].duplicate_of is None
    assert by_id["p_settled_incl"].duplicate_of is None
    assert by_id["p_settled_excl"].signals["duplication"] == 0.0
    assert by_id["p_settled_incl"].signals["duplication"] == 0.0


@pytest.mark.asyncio
async def test_cli_score_pages_writes_csv_with_readable_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_score_cli",
            tenant_id="t_cli_sc",
            domain_tag="retail/merchandising",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_score_cli",
            embedding_dim=32,
        )
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="doc_gm_policy",
                kb_id="kb_score_cli",
                tenant_id="t_cli_sc",
                domain_tag="retail/merchandising",
                title="Gross Margin Recognition Policy",
                content="# Policy\nGross Margin is defined as net sales minus landed cost of goods sold." + _PADDING_PROSE,
                acl_groups=["public"],
                metadata={"page_id": "gm-101", "chunk_index": 0, "labels": ["approved", "policy"], "space": "GOV"},
            )
        ],
        native_kb_dim=32,
    )
    q_file = tmp_path / "questions.txt"
    q_file.write_text("How is Gross Margin defined?\n", encoding="utf-8")
    out_csv = tmp_path / "scores.csv"

    monkeypatch.setattr(EnterpriseKGOntologyService, "from_env", classmethod(lambda cls: svc))
    rc = cli_main(
        [
            "score-pages",
            "--tenant",
            "t_cli_sc",
            "--kb",
            "kb_score_cli",
            "--questions",
            str(q_file),
            "--out",
            str(out_csv),
        ]
    )
    assert rc == 0
    rows = list(csv.DictReader(out_csv.read_text(encoding="utf-8").splitlines()))
    assert len(rows) == 1
    assert rows[0]["page_id"] == "gm-101"
    assert rows[0]["kind"] in {"POLICY", "METRIC"}
    assert float(rows[0]["score"]) > 0.5
    assert rows[0]["reason"]


def test_whole_word_title_matching_and_acl_scoped_deduplication_and_missing_date_staleness() -> None:
    """
    Review 2 N1, N2, N3 regression tests:
      - N1: 'Corporate Travel', 'Laptop Configuration', 'Office Migration', 'Human Operations',
        and 'Capital City Tips' must classify as OTHER (not METRIC or SYSTEM via 'rate'/'ratio'/'api').
      - N2: Pages without `updated_at` must list `'staleness'` in `missing` (not score staleness=0.0).
      - N3: Identical pages with different `acl_groups` must NOT deduplicate each other.
    """
    ordinary_body = (
        "Employees travelling between regional hubs should book economy fares two weeks ahead "
        "and retain itemized hotel receipts for reimbursement submission." * 3
    )
    false_friend_titles = [
        "Corporate Travel",
        "Laptop Configuration",
        "Office Migration",
        "Human Operations",
        "Capital City Tips",
    ]
    pages = [
        _page(f"p_ff_{i}", title=t, updated_at=None)
        for i, t in enumerate(false_friend_titles)
    ]
    texts = {p.page_id: ordinary_body for p in pages}

    # Add restricted vs public identical policy copies (N3)
    shared_policy_body = (
        "Quarterly inventory cycle counts are conducted across all distribution warehouses "
        "during the final weekend of each fiscal period." + _PADDING_PROSE
    )
    p_restricted = _page(
        "p_exec_only",
        title="Inventory Cycle Count Policy",
        space="GOV",
        labels=["approved", "policy"],
        updated_at=None,
    ).model_copy(update={"acl_groups": ["exec_board"]})
    p_public = _page(
        "p_public_copy",
        title="Inventory Cycle Count Policy",
        space="RETAIL",
        labels=["policy"],
        updated_at=None,
    ).model_copy(update={"acl_groups": ["public"]})
    pages.extend([p_restricted, p_public])
    texts["p_exec_only"] = shared_policy_body
    texts["p_public_copy"] = shared_policy_body

    scores = score_pages(pages, texts)
    by_id = {s.page_id: s for s in scores}

    for i in range(len(false_friend_titles)):
        sc = by_id[f"p_ff_{i}"]
        assert sc.kind == PageKind.OTHER
        assert sc.signals["concept"] == 0.0
        assert "staleness" in sc.missing
        assert "staleness" not in sc.signals

    # Different ACLs -> neither copy is marked duplicate_of the other!
    assert by_id["p_exec_only"].duplicate_of is None
    assert by_id["p_public_copy"].duplicate_of is None
    assert by_id["p_public_copy"].signals["duplication"] == 0.0


def test_short_page_counts_when_its_label_or_title_says_what_it_is() -> None:
    """Glossary entries are often under 40 words. Found on the tier S corpus, calibration half."""
    from enterprise_kg_fabric.page_assembler import PageRecord
    from enterprise_kg_fabric.page_scorer import PageKind, score_pages

    body = "Settled volume is the total of cleared payments for one day. It excludes reversals and test traffic."

    def kind(title: str, labels: list[str], text: str = body) -> PageKind:
        page = PageRecord(
            tenant_id="t", kb_id="k", page_id="p", doc_id="p", domain_path="finance", title=title, labels=labels,
            chunk_ids=["c"], content_sha256="h", acl_groups=["public"], order_reliable=True,
        )  # fmt: skip
        return score_pages([page], {"k::p": text})[0].kind

    assert kind("Settled Volume", ["glossary"]) != PageKind.SKIP
    assert kind("Settled Volume Definition", []) != PageKind.SKIP
    assert kind("Lunch plans", []) == PageKind.SKIP
    assert kind("Settled Volume Definition", [], "To be written.") == PageKind.SKIP
