from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from enterprise_kg_fabric.api import create_kg_fabric_app
from enterprise_kg_fabric.auth import AuthConfig, AuthMode, create_hs256_jwt
from enterprise_kg_fabric.concept_models import (
    ConceptClaim,
    ConceptConflict,
    ConceptRecord,
    ConceptSection,
    ConceptSource,
)
from enterprise_kg_fabric.models import (
    KGEntityNode,
    KGRelationEdge,
    OntologyStatus,
    UpperOntologyCategory,
)
from enterprise_kg_fabric.page_scorer import PageKind
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

_VENDOR_DIR = Path(__file__).resolve().parent / "vendor" / "okf"


def _load_vendor(name: str) -> Any:
    script_path = _VENDOR_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_okf_rev_vendor_{name}", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


_OKF_VALIDATE = _load_vendor("validate")
_OKF_SCAN = _load_vendor("scan")


def _write_bundle_and_run_okf_tools(
    root: Path, files: dict[str, str]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")

    v_buf = io.StringIO()
    with contextlib.redirect_stdout(v_buf):
        v_rc = _OKF_VALIDATE.main([str(root), "--strict", "--json"])
    v_json = json.loads(v_buf.getvalue())
    assert v_rc == 0, v_json
    assert v_json["errors"] == 0, v_json["findings"]
    assert v_json["warnings"] == 0, v_json["findings"]

    s_buf = io.StringIO()
    with contextlib.redirect_stdout(s_buf):
        s_rc = _OKF_SCAN.main([str(root), "--json"])
    assert s_rc == 0
    s_json = json.loads(s_buf.getvalue())
    return v_json, s_json["concepts"]


@pytest.mark.asyncio
async def test_steward_roles_hidden_source_refusal_dual_domain_conflict_and_okf_export_isolation(
    tmp_path: Path,
) -> None:
    secret = "steward-review-jwt-secret-key-at-least-32-bytes"
    svc = EnterpriseKGOntologyService(domain_pack="retail")
    app = create_kg_fabric_app(
        service=svc,
        auth_config=AuthConfig(mode=AuthMode.JWT, jwt_secret=secret),
    )
    exp = int(time.time()) + 3600

    # Seed two conflicting concepts across `retail/merchandising` (visible to `retail` group)
    # and `finance/risk` (restricted to `risk_only` group), plus a 3rd concept with a hidden source!
    c_retail = ConceptRecord(
        concept_id="retail/merchandising/metric/net-settled-sales",
        tenant_id="t_rev",
        domain_path="retail/merchandising",
        kind=PageKind.METRIC,
        title="Net Settled Sales",
        description="Net Settled Sales includes vendor promotional rebates.",
        sections=[
            ConceptSection(
                heading="Definition",
                claims=[
                    ConceptClaim(
                        text="Net Settled Sales includes vendor promotional rebates.",
                        source_id="src1_ret001",
                        quote="Net Settled Sales includes vendor promotional rebates.",
                    )
                ],
            )
        ],
        sources=[
            ConceptSource(
                source_id="src1_ret001",
                kb_id="kb_retail",
                page_id="p_ret_1",
                url="https://wiki.example/retail/p_ret_1",
                title="Retail Sales KPI Spec",
                version="1",
                content_sha256="sha_r1",
                acl_groups=["retail"],
            )
        ],
        acl_groups=["retail"],
        status="draft",
        generated_by="enterprise-kg-ontology-fabric/0.3.0",
        generated_at="2026-12-23T01:00:00Z",
        conflict_ids=["conf_nss_01"],
    )

    c_risk = ConceptRecord(
        concept_id="finance/risk/metric/net-settled-sales",
        tenant_id="t_rev",
        domain_path="finance/risk",
        kind=PageKind.METRIC,
        title="Net Settled Sales",
        aliases=["SecretRiskExposureMetric"],
        description="Net Settled Sales excludes vendor promotional rebates under risk haircuts.",
        sections=[
            ConceptSection(
                heading="Definition",
                claims=[
                    ConceptClaim(
                        text="Net Settled Sales excludes vendor promotional rebates under risk haircuts.",
                        source_id="src1_rsk001",
                        quote="Net Settled Sales excludes vendor promotional rebates under risk haircuts.",
                    )
                ],
            )
        ],
        sources=[
            ConceptSource(
                source_id="src1_rsk001",
                kb_id="kb_risk",
                page_id="p_risk_1",
                url="https://wiki.example/risk/p_risk_1",
                title="Restricted Risk Haircut Policy",
                version="1",
                content_sha256="sha_rk1",
                acl_groups=["risk_only"],
            )
        ],
        acl_groups=["risk_only"],
        status="draft",
        generated_by="enterprise-kg-ontology-fabric/0.3.0",
        generated_at="2026-12-23T01:00:00Z",
        conflict_ids=["conf_nss_01"],
    )

    # Concept in `retail/merchandising` that cites ONE hidden `audit_vault` source:
    # a `retail`-only steward MUST be refused (403) without learning `audit_vault` or `src2_secret` exists!
    c_partial_hidden = ConceptRecord(
        concept_id="retail/merchandising/policy/rebate-clawback",
        tenant_id="t_rev",
        domain_path="retail/merchandising",
        kind=PageKind.POLICY,
        title="Rebate Clawback Policy",
        description="Clawback threshold for supplier volume shortfalls.",
        sections=[
            ConceptSection(
                heading="Rules",
                claims=[
                    ConceptClaim(
                        text="Clawbacks trigger when quarterly supplier shipments miss commitment by 10%.",
                        source_id="src1_pubret",
                        quote="Clawbacks trigger when quarterly supplier shipments miss commitment by 10%.",
                    )
                ],
            )
        ],
        sources=[
            ConceptSource(
                source_id="src1_pubret",
                kb_id="kb_retail",
                page_id="p_cb_1",
                url="https://wiki.example/retail/p_cb_1",
                title="Clawback Overview",
                acl_groups=["retail"],
            ),
            ConceptSource(
                source_id="src2_secret_vault",
                kb_id="kb_audit_vault",
                page_id="p_cb_secret",
                url="https://wiki.example/vault/p_cb_secret",
                title="Confidential Audit Vault Addendum",
                acl_groups=["audit_vault"],
            ),
        ],
        acl_groups=["retail"],
        status="draft",
        generated_by="enterprise-kg-ontology-fabric/0.3.0",
        generated_at="2026-12-23T01:00:00Z",
    )

    conflict = ConceptConflict(
        conflict_id="conf_nss_01",
        tenant_id="t_rev",
        concept_ids=[c_retail.concept_id, c_risk.concept_id],
        summary="Retail includes vendor promotional rebates while Finance Risk excludes them.",
        quotes={
            c_retail.concept_id: "Net Settled Sales includes vendor promotional rebates.",
            c_risk.concept_id: "Net Settled Sales excludes vendor promotional rebates under risk haircuts.",
        },
        status="open",
    )

    await svc.vector_store.save_concepts([c_retail, c_risk, c_partial_hidden])
    await svc.vector_store.save_concept_conflicts([conflict])

    # Also insert a graph entity sharing `Net Settled Sales` in `retail/merchandising` + a graph edge
    # to `OrderLedger` so OKF export replaces the entity stub while keeping its graph link!
    e_metric = KGEntityNode(
        entity_id="ent_nss",
        tenant_id="t_rev",
        canonical_name="Net Settled Sales",
        ontology_class="RetailMetric",
        upper_category=UpperOntologyCategory.METRIC_OR_FINANCIAL,
        domain_path="retail/merchandising",
        acl_groups=["retail"],
        governance_bucket=OntologyStatus.APPROVED,
    )
    e_ledger = KGEntityNode(
        entity_id="ent_inv_ledger",
        tenant_id="t_rev",
        canonical_name="InventoryLedgerCore",
        ontology_class="InventoryLedger",
        upper_category=UpperOntologyCategory.DATA_OR_ARTIFACT,
        domain_path="retail/merchandising",
        acl_groups=["retail"],
        governance_bucket=OntologyStatus.APPROVED,
    )
    edge = KGRelationEdge(
        edge_id="edge_nss_1",
        tenant_id="t_rev",
        source_entity_id="ent_nss",
        target_entity_id="ent_inv_ledger",
        predicate="DERIVED_FROM_LEDGER",
        acl_groups=["retail"],
        governance_bucket=OntologyStatus.APPROVED,
    )
    tbox = await svc.load_or_get_tbox("t_rev")
    for s_cls in svc.domain_pack.seeded_classes:
        tbox.classes[s_cls.class_name] = s_cls
    await svc.governance.save_and_publish_tbox(tbox)
    await svc.graph_store.upsert_entities_and_bitemporal_edges("t_rev", [e_metric, e_ledger], [edge])

    def _tok(sub: str, roles: list[str], acls: list[str], steward_domains: list[str] | None = None, **extra: Any) -> dict[str, str]:
        payload: dict[str, Any] = {
            "sub": sub,
            "tenant_id": "t_rev",
            "roles": roles,
            "acl_groups": acls,
            "exp": exp,
            **extra,
        }
        if steward_domains is not None:
            payload["steward_domains"] = steward_domains
        return {"Authorization": f"Bearer {create_hs256_jwt(payload, secret)}"}

    hdr_admin_only = _tok("platform_boss", ["admin", "writer", "reader"], ["public", "retail", "risk_only"], ["retail", "finance"])
    hdr_steward_no_doms = _tok("empty_steward", ["steward", "reader"], ["public", "retail"], [])
    hdr_service_acct = _tok("svc-auto-approver", ["steward", "reader"], ["public", "retail"], ["retail"], is_service_account=True)
    hdr_retail_steward = _tok("alice_retail", ["steward", "reader"], ["public", "retail"], ["retail/merchandising"])
    hdr_risk_steward = _tok("bob_risk", ["steward", "reader"], ["public", "risk_only"], ["finance/risk"])
    hdr_dual_reader = _tok("exec_auditor", ["reader"], ["public", "retail", "risk_only"])

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Admin without "steward" role -> 403!
        r_adm = await client.post(
            f"/v1/concepts/{c_retail.concept_id}/review",
            headers=hdr_admin_only,
            json={"tenant_id": "t_rev", "action": "approve", "note": "admin override attempt"},
        )
        assert r_adm.status_code == 403

        # 2. Steward with empty steward_domains -> 403!
        r_nodom = await client.post(
            f"/v1/concepts/{c_retail.concept_id}/review",
            headers=hdr_steward_no_doms,
            json={"tenant_id": "t_rev", "action": "approve"},
        )
        assert r_nodom.status_code == 403

        # 3. Service account with steward role -> 403!
        r_sa = await client.post(
            f"/v1/concepts/{c_retail.concept_id}/review",
            headers=hdr_service_acct,
            json={"tenant_id": "t_rev", "action": "approve"},
        )
        assert r_sa.status_code == 403

        # 4. Retail steward refused on Finance Risk concept -> 403!
        r_cross = await client.post(
            f"/v1/concepts/{c_risk.concept_id}/review",
            headers=hdr_retail_steward,
            json={"tenant_id": "t_rev", "action": "approve"},
        )
        assert r_cross.status_code == 403

        # 5. Retail steward refused on concept with a hidden `audit_vault` source -> 403 WITHOUT leaking hidden source!
        r_hidden = await client.post(
            f"/v1/concepts/{c_partial_hidden.concept_id}/review",
            headers=hdr_retail_steward,
            json={"tenant_id": "t_rev", "action": "approve"},
        )
        assert r_hidden.status_code == 403
        assert "audit_vault" not in r_hidden.text
        assert "src2_secret_vault" not in r_hidden.text
        assert "Confidential Audit Vault" not in r_hidden.text

        # 6. Retail steward approves Retail concept -> 200, stable, `human:alice_retail`, recorded in audit trail!
        r_ok = await client.post(
            f"/v1/concepts/{c_retail.concept_id}/review",
            headers=hdr_retail_steward,
            json={"tenant_id": "t_rev", "action": "approve", "note": "Verified Q4 merchandising metric"},
        )
        assert r_ok.status_code == 200, r_ok.text
        approved_body = r_ok.json()
        assert approved_body["status"] == "stable"
        assert approved_body["verified"][-1]["by"] == "human:alice_retail"

        r_audit = await client.get("/v1/ontology/audit?tenant_id=t_rev", headers=hdr_retail_steward)
        assert r_audit.status_code == 200
        assert any(
            e["action"] == "CONCEPT_APPROVE"
            and e["actor"] == "human:alice_retail"
            and "domain=retail/merchandising" in e["reason"]
            and "Verified Q4 merchandising metric" in e["reason"]
            for e in r_audit.json()
        )

        # 7. Retail-only caller sees ZERO conflicts on GET /v1/concept-conflicts (cannot see risk side!)
        r_confs_ret = await client.get("/v1/concept-conflicts?tenant_id=t_rev", headers=hdr_retail_steward)
        assert r_confs_ret.status_code == 200 and r_confs_ret.json() == []

        # Dual-visibility reader DOES see the conflict
        r_confs_dual = await client.get("/v1/concept-conflicts?tenant_id=t_rev", headers=hdr_dual_reader)
        assert r_confs_dual.status_code == 200 and len(r_confs_dual.json()) == 1

        # 8. Cross-domain conflict resolution: stays `open` after ONLY Retail steward agrees!
        r_res1 = await client.post(
            f"/v1/concept-conflicts/{conflict.conflict_id}/resolve",
            headers=hdr_retail_steward,
            json={"tenant_id": "t_rev", "action": "resolve", "note": "Retail side agreed"},
        )
        assert r_res1.status_code == 200
        assert r_res1.json()["status"] == "open"
        assert r_res1.json()["agreed_domains"] == ["retail/merchandising"]

        # Export BEFORE second steward resolves:
        # (a) Retail-only caller export: passes OKF v0.3 strict validator, scan shows `human-reviewed`,
        #     keeps graph link to `InventoryLedgerCore`, and has ZERO trace of restricted `finance/risk`!
        r_exp_ret = await client.get("/v1/ontology/export.okf.json?tenant_id=t_rev", headers=hdr_retail_steward)
        assert r_exp_ret.status_code == 200
        ret_files: dict[str, str] = r_exp_ret.json()["files"]
        _, ret_scan = _write_bundle_and_run_okf_tools(tmp_path / "bundle_retail_only", ret_files)

        nss_scan = next(item for item in ret_scan if item["title"] == "Net Settled Sales")
        assert nss_scan["trust"] == "human-reviewed"
        assert nss_scan["status"] == "stable"

        nss_md = ret_files["domains/retail/merchandising/metric/net-settled-sales.md"]
        assert "InventoryLedgerCore" in nss_md  # graph edge preserved as link on replaced concept page!
        full_export_blob = "\n".join(list(ret_files.keys()) + list(ret_files.values()))
        assert "finance/risk" not in full_export_blob
        assert "SecretRiskExposureMetric" not in full_export_blob
        assert "Restricted Risk Haircut" not in full_export_blob
        assert "Known differences" not in full_export_blob

        # (b) Dual-visibility caller export: sees BOTH concepts and `# Known differences`!
        r_exp_dual = await client.get("/v1/ontology/export.okf.json?tenant_id=t_rev", headers=hdr_dual_reader)
        assert r_exp_dual.status_code == 200
        dual_files: dict[str, str] = r_exp_dual.json()["files"]
        _write_bundle_and_run_okf_tools(tmp_path / "bundle_dual", dual_files)
        assert "# Known differences" in dual_files["domains/retail/merchandising/metric/net-settled-sales.md"]

        # 9. Editing after approval drops the trust tier in `scan.py` to `unverified` until re-approved!
        r_edit = await client.post(
            f"/v1/concepts/{c_retail.concept_id}/review",
            headers=hdr_retail_steward,
            json={
                "tenant_id": "t_rev",
                "action": "edit",
                "note": "Clarified seasonal rebate accrual timing",
                "edited_sections": [
                    {
                        "heading": "Definition",
                        "ordered": False,
                        "claims": [
                            {
                                "text": "Net Settled Sales includes accrued seasonal vendor promotional rebates.",
                                "source_id": "src1_ret001",
                                "quote": "Net Settled Sales includes vendor promotional rebates.",
                            }
                        ],
                    }
                ],
            },
        )
        assert r_edit.status_code == 200
        assert r_edit.json()["status"] == "draft"

        r_exp_after_edit = await client.get(
            "/v1/ontology/export.okf.json?tenant_id=t_rev", headers=hdr_retail_steward
        )
        _, edit_scan = _write_bundle_and_run_okf_tools(
            tmp_path / "bundle_after_edit", r_exp_after_edit.json()["files"]
        )
        edited_item = next(item for item in edit_scan if item["title"] == "Net Settled Sales")
        assert edited_item["trust"] == "unverified"
        assert edited_item["verified_before_change"] is True

        # 10. Now Risk steward ALSO agrees -> conflict transitions to `resolved`!
        r_res2 = await client.post(
            f"/v1/concept-conflicts/{conflict.conflict_id}/resolve",
            headers=hdr_risk_steward,
            json={"tenant_id": "t_rev", "action": "resolve", "note": "Risk side agreed on dual naming"},
        )
        assert r_res2.status_code == 200
        assert r_res2.json()["status"] == "resolved"
        assert sorted(r_res2.json()["agreed_domains"]) == ["finance/risk", "retail/merchandising"]
