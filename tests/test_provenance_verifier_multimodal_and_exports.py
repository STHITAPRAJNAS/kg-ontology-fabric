from __future__ import annotations

import io
import json
from pathlib import Path
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import zipfile

import pytest

from enterprise_kg_fabric import (
    AuthConfig,
    AuthMode,
    EnterpriseCompiledTBox,
    EnterpriseKGOntologyService,
    KBSourceType,
    MultimodalDocumentIngestor,
    OntologyClassDef,
    OntologyRelationDef,
    RawDocumentInput,
    StructuredLLMExtractorAdapter,
    UpperOntologyCategory,
    VectorKBRegistration,
    create_hs256_jwt,
    create_kg_fabric_app,
)
from enterprise_kg_fabric.cli import main as cli_main
from enterprise_kg_fabric.llm_extractor import (
    _LLMStructuredExtractionPayload,
    _LLMStructuredTriple,
)
from _asgi_helpers import _asgi_request


@pytest.mark.asyncio
async def test_quote_verifier_exact_offsets_held_quarantine_and_abac_steward_resolution() -> None:
    secret = "verifier-adversarial-jwt-secret-key-32b-min!"
    auth_cfg = AuthConfig(mode=AuthMode.JWT, jwt_secret=secret)

    # Mock live LLM extractor returning:
    #  1) Valid verbatim quote + grounded endpoints -> ACCEPTED with exact doc char/line offsets
    #  2) Fabricated quote not in source -> QUARANTINED (`QUOTE_NOT_IN_SOURCE`)
    #  3) Verbatim quote, but hallucinated object not in quote/doc -> QUARANTINED (`OBJECT_NOT_IN_SOURCE`)
    doc_body = (
        "# Settlement Architecture\n\n"
        "Line three introduces context.\n"
        "Microservice payment-router-01 depends on aurora-ledger-01 for synchronous clearing.\n"
        "Vault key rotation follows quarterly schedule."
    )
    verbatim_sentence = (
        "Microservice payment-router-01 depends on aurora-ledger-01 for synchronous clearing."
    )

    class _FakeLLMExtractor(StructuredLLMExtractorAdapter):
        def _call_ollama_structured(
            self, chunk: object, tbox: EnterpriseCompiledTBox
        ) -> _LLMStructuredExtractionPayload:
            self.llm_usage["calls"] += 1
            return _LLMStructuredExtractionPayload(
                triples=[
                    _LLMStructuredTriple(
                        subject="payment-router-01",
                        subject_class="CloudService",
                        predicate="DEPENDS_ON",
                        object="aurora-ledger-01",
                        object_class="DatabaseCluster",
                        evidence_quote=verbatim_sentence,
                        confidence=0.97,
                    ),
                    _LLMStructuredTriple(
                        subject="payment-router-01",
                        subject_class="CloudService",
                        predicate="DEPENDS_ON",
                        object="phantom-db-99",
                        object_class="DatabaseCluster",
                        evidence_quote="payment-router-01 replicates to phantom-db-99 every night.",
                        confidence=0.81,
                    ),
                    _LLMStructuredTriple(
                        subject="payment-router-01",
                        subject_class="CloudService",
                        predicate="DEPENDS_ON",
                        object="unmentioned-cache-07",
                        object_class="DatabaseCluster",
                        evidence_quote=verbatim_sentence,
                        confidence=0.75,
                    ),
                ]
            )

    fake_llm = _FakeLLMExtractor(provider="ollama", model_name="qwen3:8b", use_live_llm=True)
    svc = EnterpriseKGOntologyService(
        llm_extractor=fake_llm,
        canonical_embedding_dim=32,
        use_live_llm=True,
    )
    app = create_kg_fabric_app(service=svc, auth_config=auth_cfg)

    exp_ts = int(time.time()) + 3600
    admin_tok = create_hs256_jwt(
        {
            "sub": "treasury-admin",
            "tenant_id": "t_ver",
            "roles": ["admin", "writer", "reader"],
            "acl_groups": ["public", "treasury"],
            "exp": exp_ts,
        },
        secret,
    )
    public_tok = create_hs256_jwt(
        {
            "sub": "public-reader",
            "tenant_id": "t_ver",
            "roles": ["reader"],
            "acl_groups": ["public"],
            "exp": exp_ts,
        },
        secret,
    )

    await svc.seed_ontology(
        tenant_id="t_ver",
        classes=[
            OntologyClassDef(
                class_name="CloudService", upper_category=UpperOntologyCategory.SYSTEM_OR_ASSET
            ),
            OntologyClassDef(
                class_name="DatabaseCluster", upper_category=UpperOntologyCategory.DATA_OR_ARTIFACT
            ),
        ],
        relations=[
            OntologyRelationDef(
                predicate="DEPENDS_ON",
                domain_classes=["CloudService"],
                range_classes=["DatabaseCluster"],
            )
        ],
    )
    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_ver_pub",
            tenant_id="t_ver",
            domain_tag="finance/clearing",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_ver_pub",
            embedding_dim=32,
        )
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="doc_clearing",
                kb_id="kb_ver_pub",
                tenant_id="t_ver",
                domain_tag="finance/clearing",
                title="Clearing Spec",
                content=doc_body,
                acl_groups=["treasury"],
            )
        ],
        native_kb_dim=32,
    )

    st_b, rep = await _asgi_request(
        app,
        "POST",
        "/v1/graph/build",
        headers={"Authorization": f"Bearer {admin_tok}"},
        json_body={"tenant_id": "t_ver", "incremental": False, "verifier_mode": "exact"},
    )
    assert st_b == 200, rep
    assert rep["verifier_mode"] == "exact"
    assert rep["verified_facts_accepted"] == 1
    assert rep["held_facts_quarantined"] == 2
    assert rep["active_edges_upserted"] == 1

    # Verify exact document character & 1-based line coordinates slice back to verbatim_sentence!
    edges = await svc.graph_store.get_all_edges("t_ver", active_only=True)
    assert len(edges) == 1
    loc = edges[0].qualifiers.get("source_locator")
    assert isinstance(loc, dict)
    assert doc_body[loc["char_start"] : loc["char_end"]] == verbatim_sentence
    assert loc["line_start"] == 4 and loc["line_end"] == 4

    # ABAC isolation: public reader MUST NOT see treasury-restricted held facts!
    st_pub, held_pub = await _asgi_request(
        app,
        "GET",
        "/v1/graph/held-facts?tenant_id=t_ver",
        headers={"Authorization": f"Bearer {public_tok}"},
    )
    assert st_pub == 200 and held_pub == []

    # Treasury admin sees both held facts with exact machine-readable hold_reasons
    st_adm, held_adm = await _asgi_request(
        app,
        "GET",
        "/v1/graph/held-facts?tenant_id=t_ver",
        headers={"Authorization": f"Bearer {admin_tok}"},
    )
    assert st_adm == 200 and len(held_adm) == 2
    reasons = {h["hold_reason"] for h in held_adm}
    assert reasons == {"QUOTE_NOT_IN_SOURCE", "OBJECT_NOT_IN_SOURCE"}

    # Steward approves one held fact -> promoted into graph; rejects the other -> marked REJECTED
    to_approve = next(h for h in held_adm if h["hold_reason"] == "QUOTE_NOT_IN_SOURCE")
    to_reject = next(h for h in held_adm if h["hold_reason"] == "OBJECT_NOT_IN_SOURCE")

    st_res1, approved_rec = await _asgi_request(
        app,
        "POST",
        f"/v1/graph/held-facts/{to_approve['held_id']}/resolve",
        headers={"Authorization": f"Bearer {admin_tok}"},
        json_body={
            "tenant_id": "t_ver",
            "action": "approve",
            "review_note": "Confirmed out-of-band DR replication rule",
        },
    )
    assert st_res1 == 200 and approved_rec["status"] == "APPROVED"

    st_res2, rejected_rec = await _asgi_request(
        app,
        "POST",
        f"/v1/graph/held-facts/{to_reject['held_id']}/resolve",
        headers={"Authorization": f"Bearer {admin_tok}"},
        json_body={"tenant_id": "t_ver", "action": "reject", "review_note": "Hallucination"},
    )
    assert st_res2 == 200 and rejected_rec["status"] == "REJECTED"

    edges_after = await svc.graph_store.get_all_edges("t_ver", active_only=True)
    assert len(edges_after) == 2


@pytest.mark.asyncio
async def test_zero_model_code_ast_general_csv_and_vtt_transcript_parsers(tmp_path: Path) -> None:
    # Configure `use_live_llm=True` with a trap caller that raises if ANY LLM call is attempted
    # on zero-model Code AST or CSV files!
    class _TrapIfCalledLLM(StructuredLLMExtractorAdapter):
        def _call_ollama_structured(self, *args: object, **kwargs: object) -> SimpleNamespace:
            raise AssertionError("Zero-model AST/CSV files must NEVER invoke live LLM!")

    trap_llm = _TrapIfCalledLLM(provider="ollama", model_name="qwen3:8b", use_live_llm=True)
    svc = EnterpriseKGOntologyService(
        llm_extractor=trap_llm,
        canonical_embedding_dim=32,
        use_live_llm=True,
    )

    py_file = tmp_path / "clearing_engine.py"
    py_file.write_text(
        "import decimal\n"
        "from payments.core import BaseEngine\n\n"
        "def normalize_iban(raw: str) -> str:\n"
        "    return raw.strip().upper()\n\n"
        "class SwiftClearingEngine(BaseEngine):\n"
        "    def settle_transfer(self, iban: str) -> str:\n"
        "        clean = normalize_iban(iban)\n"
        "        return clean\n",
        encoding="utf-8",
    )

    csv_file = tmp_path / "clinical_trials.csv"
    csv_file.write_text(
        "trial_id,drug_name,phase,sponsor_id\n"
        "NCT-0991,Pembrolizumab,Phase-III,ORG-MERCK\n"
        "NCT-0992,Nivolumab,Phase-II,ORG-BMS\n",
        encoding="utf-8",
    )

    vtt_file = tmp_path / "incident_bridge.vtt"
    vtt_file.write_text(
        "WEBVTT\n\n"
        "00:01:05.250 --> 00:01:11.800\n"
        "<v Alice_SRE>Failover of payment-router-01 to eu-central-1 completed.</v>\n\n"
        "00:02:15.000 --> 00:02:20.500\n"
        "[Bob_SecOps]: Confirmed PCI-DSS-4.0 audit log continuity.\n",
        encoding="utf-8",
    )

    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_zm",
            tenant_id="t_zm",
            domain_tag="engineering",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_zm",
            embedding_dim=32,
        )
    )
    doc_py = MultimodalDocumentIngestor.parse_file_to_raw_document(
        py_file, doc_id="doc_py", kb_id="kb_zm", tenant_id="t_zm", domain_tag="engineering"
    )
    doc_csv = MultimodalDocumentIngestor.parse_file_to_raw_document(
        csv_file, doc_id="doc_csv", kb_id="kb_zm", tenant_id="t_zm", domain_tag="engineering"
    )
    await svc.ingest_raw_documents([doc_py, doc_csv], native_kb_dim=32)

    rep = await svc.build_or_update_knowledge_graph(
        tenant_id="t_zm", incremental=False, verifier_mode="exact"
    )
    assert trap_llm.llm_usage["calls"] == 0
    assert rep.held_facts_quarantined == 0
    assert rep.verified_facts_accepted >= 11

    edges = await svc.graph_store.get_all_edges("t_zm", active_only=True)
    preds = {e.predicate for e in edges}
    assert {
        "IMPORTS_MODULE",
        "DEFINES_CLASS",
        "INHERITS_FROM",
        "DEFINES_METHOD",
        "DEFINES_FUNCTION",
        "CALLS_FUNCTION",
        "HAS_DRUG_NAME",
        "HAS_PHASE",
        "REFERENCES_SPONSOR",
    }.issubset(preds)

    # Verify exact AST symbol_path & line numbers AND CSV cell_ref coordinates (`R2C4`)
    locs = [
        e.qualifiers.get("source_locator", {})
        for e in edges
        if e.qualifiers.get("source_locator")
    ]
    assert any(
        loc_d.get("symbol_path") == "clearing_engine:SwiftClearingEngine"
        and loc_d.get("line_start") == 7
        for loc_d in locs
    )
    assert any(
        loc_d.get("cell_ref") == "R2C4" and loc_d.get("row_index") == 2 for loc_d in locs
    )

    # Verify WebVTT media timestamps (`65250..71800` ms and `135000..140500` ms)
    doc_vtt = MultimodalDocumentIngestor.parse_file_to_raw_document(
        vtt_file, doc_id="doc_vtt", kb_id="kb_zm", tenant_id="t_zm", domain_tag="engineering"
    )
    assert doc_vtt.metadata["media_t_start_ms"] == 65_250
    assert doc_vtt.metadata["media_t_end_ms"] == 140_500
    spk_triples = doc_vtt.metadata["structured_triples"]
    assert len(spk_triples) == 2
    assert spk_triples[0]["source_locator"]["media_t_start_ms"] == 65_250


@pytest.mark.asyncio
async def test_universal_graph_exports_abac_and_stateless_cli_extract(tmp_path: Path) -> None:
    secret = "export-formats-jwt-secret-key-minimum-32b!"
    auth_cfg = AuthConfig(mode=AuthMode.JWT, jwt_secret=secret)
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=32, use_live_llm=False)
    app = create_kg_fabric_app(service=svc, auth_config=auth_cfg)

    exp_ts2 = int(time.time()) + 3600
    admin_tok = create_hs256_jwt(
        {
            "sub": "admin",
            "tenant_id": "t_exp",
            "roles": ["admin", "writer", "reader"],
            "acl_groups": ["public", "secops"],
            "exp": exp_ts2,
        },
        secret,
    )
    public_tok = create_hs256_jwt(
        {
            "sub": "pub",
            "tenant_id": "t_exp",
            "roles": ["reader"],
            "acl_groups": ["public"],
            "exp": exp_ts2,
        },
        secret,
    )

    await svc.register_vector_kb(
        VectorKBRegistration(
            kb_id="kb_exp",
            tenant_id="t_exp",
            domain_tag="sre",
            source_type=KBSourceType.MANAGED_RAW_DOC_KB,
            table_name="pgvec_exp",
            embedding_dim=32,
        )
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="d_pub",
                kb_id="kb_exp",
                tenant_id="t_exp",
                domain_tag="sre",
                title="Public Topology",
                content="payment-router-01 depends on aurora-ledger-01 in eu-central-1.",
                acl_groups=["public"],
            ),
            RawDocumentInput(
                doc_id="d_sec",
                kb_id="kb_exp",
                tenant_id="t_exp",
                domain_tag="sre",
                title="Restricted SecOps Bulletin",
                content="CVE-2026-9911 affects vault-enclave-09.",
                acl_groups=["secops"],
            ),
        ],
        native_kb_dim=32,
    )
    await svc.build_or_update_knowledge_graph(tenant_id="t_exp", incremental=False)

    # 1. Public reader export must exclude `vault-enclave-09` and `CVE-2026-9911` across every format!
    for fmt in ("property_graph", "jsonld", "turtle", "graphml", "mermaid"):
        st, raw_out = await _asgi_request(
            app,
            "GET",
            f"/v1/graph/export?tenant_id=t_exp&format={fmt}",
            headers={"Authorization": f"Bearer {public_tok}"},
            raw_response=True,
        )
        assert st == 200
        text_out = raw_out.decode("utf-8") if isinstance(raw_out, bytes) else str(raw_out)
        assert "payment-router-01" in text_out
        assert "vault-enclave-09" not in text_out
        assert "CVE-2026-9911" not in text_out
        if fmt == "jsonld":
            parsed_ld = json.loads(text_out)
            assert "@context" in parsed_ld and "@graph" in parsed_ld
        elif fmt == "graphml":
            root = ET.fromstring(text_out)
            assert root.tag.endswith("graphml")
        elif fmt == "mermaid":
            assert text_out.startswith("flowchart LR")

    # 2. Admin `neo4j_csv` zip export contains valid `nodes.csv` + `relationships.csv` including restricted nodes
    st_zip, zip_bytes = await _asgi_request(
        app,
        "GET",
        "/v1/graph/export?tenant_id=t_exp&format=neo4j_csv",
        headers={"Authorization": f"Bearer {admin_tok}"},
        raw_response=True,
    )
    assert st_zip == 200
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert set(zf.namelist()) == {"nodes.csv", "relationships.csv"}
        nodes_txt = zf.read("nodes.csv").decode("utf-8")
        assert "entity_id:ID" in nodes_txt and "vault-enclave-09" in nodes_txt

    # 3. Stateless `kg-fabric extract` CLI works offline on a directory of mixed files (.py + .csv)
    cli_in_dir = tmp_path / "cli_sample"
    cli_in_dir.mkdir()
    (cli_in_dir / "billing.py").write_text(
        "class InvoiceProcessor:\n    def charge_card(self) -> bool:\n        return True\n",
        encoding="utf-8",
    )
    (cli_in_dir / "deps.csv").write_text(
        "service,database,region\nbilling-api,aurora-billing-01,us-east-1\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "extracted_graph.json"
    rc = cli_main(
        [
            "extract",
            str(cli_in_dir),
            "--offline",
            "--verifier",
            "exact",
            "--format",
            "property_graph",
            "--domain",
            "finance/billing",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    cli_payload = json.loads(out_json.read_text(encoding="utf-8"))
    node_labels = {n["label"] for n in cli_payload["nodes"]}
    assert {"InvoiceProcessor", "billing-api", "aurora-billing-01"}.issubset(node_labels)
