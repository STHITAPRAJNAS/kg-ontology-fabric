"""
The payments ontology files with a real local model: do builds leave the files alone, are facts on a
subclass kept, and does a new class arrive as a draft file? Needs Ollama; uses no database.

    python examples/run_ontology_files_live.py --model qwen3:8b
"""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

os.environ["KG_FABRIC_ONTOLOGY_SOURCE"] = "files"

from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter  # noqa: E402
from enterprise_kg_fabric.models import RawDocumentInput  # noqa: E402
from enterprise_kg_fabric.okf_bundles import OKFBundleIngestionRequest  # noqa: E402
from enterprise_kg_fabric.ontology_files import check_ontology_files  # noqa: E402
from enterprise_kg_fabric.service import EnterpriseKGOntologyService  # noqa: E402

ROOT = Path(__file__).parent / "ontology_payments"
T = "live"
PAGES = {
    "wires": {
        "Wire W-1001 investigation": "Wire W-1001 was initiated by Acme Corporation on March 3. Wire W-1001 was created by Sam Lee, who works in payment operations. Wire W-1001 was approved by Ann Cho, who works in treasury. The beneficiary bank asked for the purpose of the payment, and the desk answered the same day. No further action is needed.",
        "Wire W-1002 investigation": "Wire W-1002 was initiated by Globex Ltd on March 4. Wire W-1002 was created by Raj Patel, who works in payment operations. Wire W-1002 was approved by Raj Patel as well. The control team opened a finding, because one person may not do both steps. The finding stays open until the control team has reviewed the access rights.",
        "Wire W-1003 investigation": "Wire W-1003 was initiated by Initech LLC on March 5. Wire W-1003 was created by Mia Wong, who works in payment operations. Wire W-1003 was approved by Ann Cho, who works in treasury. The amount was corrected once before release. The customer confirmed the new amount by phone, and the call was recorded.",
    },
    "returns": {
        "Return codes explained": "A return code states why a payment came back. Return code R01 means insufficient funds. Return code R02 means the account is closed. Every returned payment carries exactly one return code. The return desk uses the return code to decide whether a second attempt is allowed and which letter goes to the customer.",
        "Return code R03": "Return code R03 means that no account was found. When a payment comes back with return code R03, the return desk checks the account number with the account holder. Return code R29 means that the corporate customer did not authorize the payment. The return desk sends both return codes to the fraud team each evening.",
        "Handling returned payments": "When a payment is returned, the return desk looks up the return code first. Return code R01 allows a second attempt within 180 days. Return code R02 does not allow one. The return desk records the return code, the date and the decision in the case, and closes the case when the customer has been told.",
    },
}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:8b")
    a = ap.parse_args()
    files = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in ROOT.rglob("*.md")}
    llm = StructuredLLMExtractorAdapter(provider="ollama", model_name=a.model, use_live_llm=True)
    svc = EnterpriseKGOntologyService(
        canonical_embedding_dim=64, llm_extractor=llm, use_live_llm=True, llm_concurrency=1
    )
    await svc.ingest_okf_bundle(OKFBundleIngestionRequest(tenant_id=T, kb_id="onto", bundle_id="onto", files=files, stage_as_proposal=False))
    before = await svc.load_or_get_tbox(T)
    ours = {k: v.model_dump(exclude={"source_kb_ids", "support_chunk_count"}) for k, v in before.classes.items() if v.defined_in}
    await svc.ingest_raw_documents(
        [RawDocumentInput(doc_id=t, kb_id=kb, tenant_id=T, domain_tag="payments", title=t, content=f"# {t}\n\n{x}") for kb, pages in PAGES.items() for t, x in pages.items()]
    )
    rep = await svc.build_or_update_knowledge_graph(tenant_id=T)
    tbox = await svc.load_or_get_tbox(T)
    same = ours == {k: tbox.classes[k].model_dump(exclude={"source_kb_ids", "support_chunk_count"}) for k in ours}
    print("pages picked:", rep.pages_selected, "of", rep.pages_total, "| LLM calls:", rep.llm_calls_by_stage)
    print("file definitions unchanged:", same)
    print("found by the build:", {k: v.status.value for k, v in tbox.classes.items() if not v.defined_in and k not in before.classes})
    print("relations found:", {k: v.status.value for k, v in tbox.relations.items() if not v.defined_in and k not in before.relations})
    print("held facts:", [(h.subject_name, h.predicate, h.object_name, h.hold_reason) if hasattr(h, "subject_name") else h for h in await svc.list_held_facts(tenant_id=T)][:12])
    print("report:", {k: v for k, v in rep.model_dump().items() if isinstance(v, (int, str)) and v})
    ents = await svc.graph_store.get_all_entities(T)
    print("facts:")
    for e in await svc.graph_store.get_all_edges(T, active_only=True):
        s, o = ents[e.source_entity_id], ents[e.target_entity_id]
        print(f"  {s.canonical_name} [{s.ontology_class}] {e.predicate} {o.canonical_name} [{o.ontology_class}]")
    print("SHACL:", [f.message for f in (await svc.audit_kg_quality(T)).findings if "SHACL" in f.message])
    out = await svc.propose_ontology_files(T, files)
    print("proposed files:", sorted(out["files"]), "| notes:", out["notes"])
    print("problems in them:", check_ontology_files({**files, **out["files"]}))
    for p in sorted(out["files"])[:2]:
        print("-----", p, "\n" + out["files"][p])
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
