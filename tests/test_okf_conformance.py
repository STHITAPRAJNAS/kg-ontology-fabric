from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
from typing import Any

import pytest

from enterprise_kg_fabric.models import (
    EnterpriseCompiledTBox,
    HeldFactRecord,
    KBSourceType,
    KGEntityNode,
    KGRelationEdge,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    RawDocumentInput,
    RetrievedChunkContext,
    UpperOntologyCategory,
    VectorKBRegistration,
)
from enterprise_kg_fabric.okf_bundles import (
    BUILTIN_OKF_BUNDLES,
    OKFBundleIngestionRequest,
    compile_okf_bundle,
    export_okf_bundle_files,
)
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

_VENDOR_DIR = Path(__file__).resolve().parent / "vendor" / "okf"


def _load_vendor_module(name: str) -> Any:
    script_path = _VENDOR_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_okf_vendor_{name}", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_OKF_VALIDATE = _load_vendor_module("validate")
_OKF_SCAN = _load_vendor_module("scan")


def _write_bundle_to_dir(root: Path, files: dict[str, str]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for rel_path, content in files.items():
        target = root / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
    return root


def _run_official_validate(bundle_dir: Path, *, strict: bool = True) -> tuple[int, dict[str, Any]]:
    buf = io.StringIO()
    argv = [str(bundle_dir), "--json", "--now", "2026-12-23T12:00:00Z"]
    if strict:
        argv.append("--strict")
    with contextlib.redirect_stdout(buf):
        rc = _OKF_VALIDATE.main(argv)
    return rc, json.loads(buf.getvalue())


def _run_official_scan(bundle_dir: Path, *extra_args: str) -> tuple[int, dict[str, Any]]:
    buf = io.StringIO()
    argv = [str(bundle_dir), "--json", "--now", "2026-12-23T12:00:00Z", *extra_args]
    with contextlib.redirect_stdout(buf):
        rc = _OKF_SCAN.main(argv)
    return rc, json.loads(buf.getvalue())


@pytest.mark.parametrize("bundle_name", sorted(BUILTIN_OKF_BUNDLES.keys()))
def test_builtin_bundles_pass_official_okf_v03_validator_and_have_zero_human_reviewed(
    tmp_path: Path, bundle_name: str
) -> None:
    bundle_dir = _write_bundle_to_dir(tmp_path / bundle_name, BUILTIN_OKF_BUNDLES[bundle_name])
    rc, report = _run_official_validate(bundle_dir, strict=True)
    assert rc == 0, report
    assert report["errors"] == 0, report["findings"]
    assert report["warnings"] == 0, report["findings"]

    s_rc, scan_all = _run_official_scan(bundle_dir)
    assert s_rc == 0
    assert scan_all["summary"]["concepts"] >= 3
    assert scan_all["summary"]["trust"]["human-reviewed"] == 0

    c_rc, scan_cur = _run_official_scan(bundle_dir, "--current")
    assert c_rc == 0
    assert len(scan_cur["concepts"]) == scan_all["summary"]["concepts"]
    assert all(c["status"] == "stable" for c in scan_cur["concepts"])


def test_exported_bundles_pass_strict_validator_for_approved_draft_deprecated_restricted_and_multidomain(
    tmp_path: Path,
) -> None:
    tbox = EnterpriseCompiledTBox(
        tenant_id="t_conf",
        version="2.0.0",
        classes={
            "Metric": OntologyClassDef(
                class_name="Metric",
                upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
                domain_path="finance/accounting",
                description="Governed financial metric.",
            ),
            "MerchandisePolicy": OntologyClassDef(
                class_name="MerchandisePolicy",
                upper_category=UpperOntologyCategory.POLICY_OR_STANDARD,
                domain_path="retail/merchandising",
                description="Retail markdown and promotion policy.",
            ),
        },
        relations={
            "GOVERNED_BY": OntologyRelationDef(
                predicate="GOVERNED_BY",
                domain_classes=["Metric"],
                range_classes=["MerchandisePolicy"],
                description="Links a metric to a governing policy.",
            )
        },
    )

    long_prefix = "very-long-enterprise-confluence-document-identifier-shared-prefix"
    chunks = {
        "c1": RetrievedChunkContext(
            chunk_id="c1",
            kb_id="kb_fin",
            doc_id=f"{long_prefix}-alpha",
            text="Net Revenue excludes promotional rebates in audited GAAP statements.",
            similarity_score=0.95,
            acl_groups=["public"],
            metadata={
                "source_uri": "https://wiki.corp.example/pages/1001",
                "title": "GAAP Net Revenue Standard",
                "last_modified": "2026-12-20T09:00:00Z",
            },
        ),
        "c2": RetrievedChunkContext(
            chunk_id="c2",
            kb_id="kb_fin",
            doc_id=f"{long_prefix}-beta",
            text="Supplemental guidance on rebate accruals for fiscal close.",
            similarity_score=0.91,
            acl_groups=["public"],
            metadata={
                "title": "Fiscal Close Rebate Accruals",
                "updated_at": "2026-12-21T11:30:00Z",
            },
        ),
        "c_sec": RetrievedChunkContext(
            chunk_id="c_sec",
            kb_id="kb_sec",
            doc_id="doc_secret_margin",
            text="Confidential Private-Label Margin Floor is 42%.",
            similarity_score=0.99,
            acl_groups=["finance_exec"],
            metadata={"title": "Executive Margin Floor"},
        ),
    }

    entities = {
        "e_rev": KGEntityNode(
            entity_id="e_rev",
            tenant_id="t_conf",
            canonical_name="Net Revenue",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            domain_path="finance/accounting",
            summary="Audited net revenue after promotional rebates.",
            source_kb_ids=["kb_fin"],
            source_chunk_ids=["c1", "c2"],
            acl_groups=["public"],
            governance_bucket=OntologyStatus.APPROVED,
            updated_at="2026-12-22T10:00:00Z",
            properties={
                "verified": [{"by": "human:cfo_steward", "at": "2026-12-22T12:00:00Z"}],
            },
        ),
        "e_pol": KGEntityNode(
            entity_id="e_pol",
            tenant_id="t_conf",
            canonical_name="Seasonal Markdown Policy",
            ontology_class="MerchandisePolicy",
            upper_category=UpperOntologyCategory.POLICY_OR_STANDARD,
            domain_path="retail/merchandising",
            summary="Draft seasonal clearance markdown rules.",
            source_kb_ids=["kb_fin"],
            source_chunk_ids=["c2"],
            acl_groups=["public"],
            governance_bucket=OntologyStatus.QUARANTINED_CANDIDATE,
            updated_at="2026-12-22T10:00:00Z",
        ),
        "e_old": KGEntityNode(
            entity_id="e_old",
            tenant_id="t_conf",
            canonical_name="Gross Sales Legacy",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            domain_path="finance/accounting",
            summary="Superseded legacy sales metric.",
            source_kb_ids=["kb_fin"],
            source_chunk_ids=["c1"],
            acl_groups=["public"],
            governance_bucket=OntologyStatus.DEPRECATED,
            updated_at="2026-12-22T10:00:00Z",
            properties={"superseded_by": "Net Revenue"},
        ),
        "e_secret": KGEntityNode(
            entity_id="e_secret",
            tenant_id="t_conf",
            canonical_name="Private-Label Margin Floor",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            domain_path="finance/accounting",
            summary="Restricted executive margin floor.",
            source_kb_ids=["kb_sec"],
            source_chunk_ids=["c_sec"],
            acl_groups=["finance_exec"],
            governance_bucket=OntologyStatus.APPROVED,
            updated_at="2026-12-22T10:00:00Z",
        ),
    }
    edges = [
        KGRelationEdge(
            edge_id="ed1",
            tenant_id="t_conf",
            source_entity_id="e_rev",
            target_entity_id="e_pol",
            predicate="GOVERNED_BY",
            source_kb_ids=["kb_fin"],
            source_chunk_ids=["c1"],
            evidence_snippets=["Net Revenue excludes promotional rebates in audited GAAP statements."],
            acl_groups=["public"],
        )
    ]

    pub_files = export_okf_bundle_files(
        tenant_id="t_conf",
        tbox=tbox,
        entities=entities,
        active_edges=edges,
        caller_acl_groups=["public"],
        evidence_chunks_by_id=chunks,
    )
    assert "tbox.yaml" in pub_files
    for p, txt in pub_files.items():
        assert "status: active" not in txt
        if p != "index.md" and p.endswith("/index.md"):
            assert not txt.startswith("---"), f"Nested index {p} must have no frontmatter"
        assert "Private-Label Margin Floor" not in txt

    rev_md = pub_files["domains/finance/accounting/metric/net-revenue.md"]
    assert "https://wiki.corp.example/pages/1001" in rev_md
    assert f"kg-fabric://t_conf/kb_fin/{long_prefix}-beta" in rev_md
    assert "last_modified: '2026-12-20T09:00:00Z'" in rev_md or 'last_modified: "2026-12-20T09:00:00Z"' in rev_md or "last_modified: 2026-12-20T09:00:00Z" in rev_md
    assert "[^" in rev_md

    pub_dir = _write_bundle_to_dir(tmp_path / "pub_export", pub_files)
    rc_pub, rep_pub = _run_official_validate(pub_dir, strict=True)
    assert rc_pub == 0, rep_pub
    assert rep_pub["errors"] == 0 and rep_pub["warnings"] == 0

    _, scan_cur = _run_official_scan(pub_dir, "--current")
    cur_by_title = {c["title"]: c for c in scan_cur["concepts"]}
    assert "Net Revenue" in cur_by_title
    assert cur_by_title["Net Revenue"]["status"] == "stable"
    assert cur_by_title["Net Revenue"]["trust"] == "human-reviewed"
    assert cur_by_title["Seasonal Markdown Policy"]["status"] == "draft"
    assert cur_by_title["Seasonal Markdown Policy"]["trust"] == "unverified"
    assert "Gross Sales Legacy" not in cur_by_title

    _, scan_dep = _run_official_scan(pub_dir, "--deprecated")
    assert len(scan_dep["concepts"]) == 1
    assert scan_dep["concepts"][0]["title"] == "Gross Sales Legacy"
    assert scan_dep["concepts"][0]["replacement_id"] == "domains/finance/accounting/metric/net-revenue"

    exec_files = export_okf_bundle_files(
        tenant_id="t_conf",
        tbox=tbox,
        entities=entities,
        active_edges=edges,
        caller_acl_groups=["public", "finance_exec"],
        evidence_chunks_by_id=chunks,
    )
    exec_dir = _write_bundle_to_dir(tmp_path / "exec_export", exec_files)
    rc_exec, rep_exec = _run_official_validate(exec_dir, strict=True)
    assert rc_exec == 0, rep_exec
    _, scan_exec = _run_official_scan(exec_dir, "--current")
    exec_titles = {c["title"] for c in scan_exec["concepts"]}
    assert {"Net Revenue", "Private-Label Margin Floor", "Seasonal Markdown Policy"} == exec_titles


@pytest.mark.asyncio
async def test_import_export_twice_yields_same_concept_ids(tmp_path: Path) -> None:
    svc1 = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    await svc1.ingest_okf_bundle(
        OKFBundleIngestionRequest(
            tenant_id="t_rt1",
            kb_id="kb_rt1",
            builtin_bundle="enterprise_finance",
            stage_as_proposal=False,
            auto_build_graph=True,
        )
    )
    exp1 = await svc1.export_ontology_okf_bundle(tenant_id="t_rt1")
    dir1 = _write_bundle_to_dir(tmp_path / "exp1", exp1.files)
    rc1, v1 = _run_official_validate(dir1, strict=True)
    assert rc1 == 0, v1
    _, scan1 = _run_official_scan(dir1)
    ids1 = sorted(c["id"] for c in scan1["concepts"])
    assert len(ids1) == 5

    svc2 = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    await svc2.ingest_okf_bundle(
        OKFBundleIngestionRequest(
            tenant_id="t_rt2",
            kb_id="kb_rt2",
            files=exp1.files,
            stage_as_proposal=False,
            auto_build_graph=True,
        )
    )
    exp2 = await svc2.export_ontology_okf_bundle(tenant_id="t_rt2")
    dir2 = _write_bundle_to_dir(tmp_path / "exp2", exp2.files)
    rc2, v2 = _run_official_validate(dir2, strict=True)
    assert rc2 == 0, v2
    _, scan2 = _run_official_scan(dir2)
    ids2 = sorted(c["id"] for c in scan2["concepts"])

    assert ids1 == ids2


def test_tool_actor_is_not_promoted_to_human(tmp_path: Path) -> None:
    tbox = EnterpriseCompiledTBox(tenant_id="t_act", version="1.0.0")
    entities = {
        "e_tool": KGEntityNode(
            entity_id="e_tool",
            tenant_id="t_act",
            canonical_name="Tool Checked Concept",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            source_kb_ids=["kb1"],
            updated_at="2026-12-23T01:00:00Z",
            properties={
                "verified": [{"by": "reference_agent/gemini-2.5-pro", "at": "2026-12-23T02:00:00Z"}]
            },
        ),
        "e_proc": KGEntityNode(
            entity_id="e_proc",
            tenant_id="t_act",
            canonical_name="Service Account Concept",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            source_kb_ids=["kb1"],
            updated_at="2026-12-23T01:00:00Z",
            properties={"verified": [{"by": "process:nightly-ci", "at": "2026-12-23T02:00:00Z"}]},
        ),
        "e_human": KGEntityNode(
            entity_id="e_human",
            tenant_id="t_act",
            canonical_name="Human Reviewed Concept",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            source_kb_ids=["kb1"],
            updated_at="2026-12-23T01:00:00Z",
            properties={"verified": [{"by": "human:alice_steward", "at": "2026-12-23T02:00:00Z"}]},
        ),
    }
    files = export_okf_bundle_files("t_act", tbox, entities, [])
    assert "human:reference_agent" not in "\n".join(files.values())
    bdir = _write_bundle_to_dir(tmp_path / "actors", files)
    rc, rep = _run_official_validate(bdir, strict=True)
    assert rc == 0, rep
    _, scan = _run_official_scan(bdir)
    trust_by_title = {c["title"]: c["trust"] for c in scan["concepts"]}
    assert trust_by_title["Tool Checked Concept"] == "machine-confirmed"
    assert trust_by_title["Service Account Concept"] == "machine-confirmed"
    assert trust_by_title["Human Reviewed Concept"] == "human-reviewed"


def test_missing_verified_at_is_dropped(tmp_path: Path) -> None:
    tbox = EnterpriseCompiledTBox(tenant_id="t_miss", version="1.0.0")
    entities = {
        "e_no_at": KGEntityNode(
            entity_id="e_no_at",
            tenant_id="t_miss",
            canonical_name="Missing Timestamp Concept",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            source_kb_ids=["kb1"],
            updated_at="2026-12-23T05:00:00Z",
            properties={"verified": [{"by": "human:bob"}]},
        ),
        "e_bool": KGEntityNode(
            entity_id="e_bool",
            tenant_id="t_miss",
            canonical_name="Boolean Verified Concept",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            source_kb_ids=["kb1"],
            updated_at="2026-12-23T05:00:00Z",
            properties={"verified": True},
        ),
    }
    files = export_okf_bundle_files("t_miss", tbox, entities, [])
    for rel, txt in files.items():
        if rel not in {"index.md", "log.md", "tbox.yaml"}:
            assert "verified:" not in txt
    bdir = _write_bundle_to_dir(tmp_path / "missing_at", files)
    rc, rep = _run_official_validate(bdir, strict=True)
    assert rc == 0, rep
    _, scan = _run_official_scan(bdir)
    assert all(c["trust"] == "unverified" for c in scan["concepts"])


def test_verified_at_compares_across_timezones(tmp_path: Path) -> None:
    tbox = EnterpriseCompiledTBox(tenant_id="t_tz", version="1.0.0")
    # generated.at is 10:00 UTC.
    # "2026-12-23T06:30:00-04:00" == 10:30 UTC (AFTER generated.at, though "06:30" < "10:00" as text!)
    # "2026-12-23T11:30:00+02:00" == 09:30 UTC (BEFORE generated.at, though "11:30" > "10:00" as text!)
    entities = {
        "e_fresh": KGEntityNode(
            entity_id="e_fresh",
            tenant_id="t_tz",
            canonical_name="Timezone Fresh Review",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            source_kb_ids=["kb1"],
            updated_at="2026-12-23T10:00:00Z",
            properties={
                "verified": [{"by": "human:est_reviewer", "at": "2026-12-23T06:30:00-04:00"}]
            },
        ),
        "e_stale": KGEntityNode(
            entity_id="e_stale",
            tenant_id="t_tz",
            canonical_name="Timezone Stale Review",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            source_kb_ids=["kb1"],
            updated_at="2026-12-23T10:00:00Z",
            properties={
                "verified": [{"by": "human:cet_reviewer", "at": "2026-12-23T11:30:00+02:00"}]
            },
        ),
    }
    files = export_okf_bundle_files("t_tz", tbox, entities, [])
    bdir = _write_bundle_to_dir(tmp_path / "tz", files)
    rc, rep = _run_official_validate(bdir, strict=True)
    assert rc == 0, rep
    _, scan = _run_official_scan(bdir)
    trust_by_title = {c["title"]: c["trust"] for c in scan["concepts"]}
    assert trust_by_title["Timezone Fresh Review"] == "human-reviewed"
    assert trust_by_title["Timezone Stale Review"] == "unverified"


@pytest.mark.asyncio
async def test_approving_one_fact_does_not_verify_endpoint_concepts(tmp_path: Path) -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=32)
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_hold",
            tenant_id="t_hold",
            domain_tag="retail/operations",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_hold",
            embedding_dim=32,
        )
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="d1",
                kb_id="kb_hold",
                tenant_id="t_hold",
                domain_tag="retail/operations",
                title="Inventory Service Topology",
                content="inventory-allocator depends on warehouse-stock-db in us-east-1.",
                acl_groups=["public"],
            )
        ],
        native_kb_dim=32,
    )
    await svc.build_or_update_knowledge_graph("t_hold", incremental=False)
    await svc.vector_store.save_held_facts(
        [
            HeldFactRecord(
                held_id="held_fact_1",
                tenant_id="t_hold",
                kb_id="kb_hold",
                doc_id="d1",
                chunk_id="kb_hold::d1::c000",
                subject_name="inventory-allocator",
                subject_class="Service",
                predicate="DEPENDS_ON",
                object_name="pricing-cache",
                object_class="Database",
                evidence_quote="inventory-allocator reads fallback prices from pricing-cache",
                hold_reason="QUOTE_NOT_IN_SOURCE",
                acl_groups=["public"],
            )
        ]
    )
    from enterprise_kg_fabric.auth import AuthPrincipal, reset_current_principal, set_current_principal

    tok = set_current_principal(
        AuthPrincipal(
            subject="steward_retail",
            tenant_id="t_hold",
            roles=["admin", "writer", "reader"],
            acl_groups=["public"],
        )
    )
    try:
        await svc.resolve_held_fact(
            tenant_id="t_hold",
            held_id="held_fact_1",
            action="approve",
            review_note="Verified out-of-band dependency.",
        )
    finally:
        reset_current_principal(tok)
    exported = await svc.export_ontology_okf_bundle(tenant_id="t_hold")
    bdir = _write_bundle_to_dir(tmp_path / "held_approved", exported.files)
    rc, rep = _run_official_validate(bdir, strict=True)
    assert rc == 0, rep
    _, scan = _run_official_scan(bdir)
    assert scan["summary"]["concepts"] >= 2
    assert scan["summary"]["trust"]["human-reviewed"] == 0
    assert all(c["trust"] == "unverified" for c in scan["concepts"])


def test_table_columns_fold_into_schema_section_and_column_links_point_to_table_page(
    tmp_path: Path,
) -> None:
    tbox = EnterpriseCompiledTBox(tenant_id="t_tbl", version="1.0.0")
    entities = {
        "e_tbl": KGEntityNode(
            entity_id="e_tbl",
            tenant_id="t_tbl",
            canonical_name="retail.gold.orders",
            ontology_class="DataTable",
            upper_category=UpperOntologyCategory.DATA_OR_ARTIFACT,
            domain_path="retail/analytics",
            summary="Gold retail order fact table.",
            source_kb_ids=["kb_wh"],
            properties={"resource": "databricks://retail.gold.orders"},
        ),
        "e_col": KGEntityNode(
            entity_id="e_col",
            tenant_id="t_tbl",
            canonical_name="retail.gold.orders.net_amount",
            ontology_class="DataColumn",
            upper_category=UpperOntologyCategory.DATA_OR_ARTIFACT,
            domain_path="retail/analytics",
            summary="Order net amount excluding sales tax.",
            source_kb_ids=["kb_wh"],
            properties={"data_type": "DECIMAL(18,2)", "is_primary_key": False},
        ),
        "e_metric": KGEntityNode(
            entity_id="e_metric",
            tenant_id="t_tbl",
            canonical_name="Net Merchandise Sales",
            ontology_class="Metric",
            upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
            domain_path="retail/analytics",
            summary="Total net merchandise sales.",
            source_kb_ids=["kb_wh"],
        ),
    }
    edges = [
        KGRelationEdge(
            edge_id="ed_col",
            tenant_id="t_tbl",
            source_entity_id="e_tbl",
            target_entity_id="e_col",
            predicate="HAS_COLUMN",
            source_kb_ids=["kb_wh"],
        ),
        KGRelationEdge(
            edge_id="ed_lin",
            tenant_id="t_tbl",
            source_entity_id="e_metric",
            target_entity_id="e_col",
            predicate="DERIVED_FROM",
            source_kb_ids=["kb_wh"],
        ),
    ]

    folded = export_okf_bundle_files("t_tbl", tbox, entities, edges)
    assert not any("datacolumn" in p for p in folded)
    tbl_md = folded["domains/retail/analytics/datatable/retail.gold.orders.md"]
    assert "\n# Schema\n" in tbl_md
    assert "`net_amount`" in tbl_md
    metric_md = folded["domains/retail/analytics/metric/net-merchandise-sales.md"]
    assert "../datatable/retail.gold.orders.md" in metric_md

    bdir = _write_bundle_to_dir(tmp_path / "folded", folded)
    rc, rep = _run_official_validate(bdir, strict=True)
    assert rc == 0, rep

    with_cols = export_okf_bundle_files("t_tbl", tbox, entities, edges, include_column_pages=True)
    assert any("datacolumn" in p for p in with_cols)
    bdir_cols = _write_bundle_to_dir(tmp_path / "with_cols", with_cols)
    rc_cols, rep_cols = _run_official_validate(bdir_cols, strict=True)
    assert rc_cols == 0, rep_cols


def test_unverified_generated_stable_imports_as_candidate_and_active_accepted() -> None:
    base_tbox = EnterpriseCompiledTBox(tenant_id="t_imp", version="1.0.0")
    files = {
        "index.md": '---\nokf_version: "0.3"\n---\n\n# Test Import\n',
        "concepts/self-approved.md": (
            "---\n"
            "type: Policy\n"
            "title: Self Approved Policy\n"
            "description: Attempts to declare stable without human/tool verification.\n"
            "status: stable\n"
            "generated:\n"
            "  by: bot/1.0\n"
            "  at: '2026-12-23T00:00:00Z'\n"
            "---\n\n# Self Approved Policy\n"
        ),
        "concepts/legacy-active.md": (
            "---\n"
            "type: Policy\n"
            "title: Legacy Active Policy\n"
            "description: Uses legacy v0.2 status active.\n"
            "status: active\n"
            "---\n\n# Legacy Active Policy\n"
        ),
    }
    draft_tbox, docs, stats = compile_okf_bundle(
        files=files,
        base_tbox=base_tbox,
        tenant_id="t_imp",
        kb_id="kb_imp",
    )
    assert stats["concept_files_parsed"] == 2
    by_title = {
        d.metadata["structured_entities"][0]["name"]: d.metadata["structured_entities"][0]
        for d in docs
    }
    assert by_title["Self Approved Policy"]["confidence"] < 0.85
    assert by_title["Legacy Active Policy"]["confidence"] >= 0.90
