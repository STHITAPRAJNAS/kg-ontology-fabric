"""The ontology is written as OKF files, one per class or relation, and compiled into the schema."""
from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import OWL, RDF, RDFS, SH, SKOS, Graph, Literal

from enterprise_kg_fabric.cli import main as cli
from enterprise_kg_fabric.models import (
    EnterpriseCompiledTBox,
    KGEntityNode,
    KGRelationEdge,
    OntologyClassDef,
    OntologyConceptReviewRequest,
    OntologyRelationDef,
    OntologyStatus,
    UpperOntologyCategory,
)
from enterprise_kg_fabric.okf_bundles import OKFBundleIngestionRequest, validate_okf_v03_bundle
from enterprise_kg_fabric.ontology_files import check_ontology_files, propose_ontology_files
from enterprise_kg_fabric.ontology_governance import (
    CreateOntologyProposalRequest,
    MergeOntologyProposalRequest,
    OntologyProposalEdits,
)
from enterprise_kg_fabric.ontology_inducer import ENT_NS, OWLSHACLCompiler
from enterprise_kg_fabric.service import EnterpriseKGOntologyService

T = "t"
ROOT = Path(__file__).parents[1] / "examples" / "ontology_payments"
FILES = {str(p.relative_to(ROOT).as_posix()): p.read_text(encoding="utf-8") for p in ROOT.rglob("*.md")}
PI = "ontology/classes/payment_instruction.md"


def _edit(path: str, old: str, new: str, files: dict[str, str] = FILES) -> dict[str, str]:
    assert old in files[path]
    return {**files, path: files[path].replace(old, new)}


async def _send(svc: EnterpriseKGOntologyService, files: dict[str, str], **kw):
    kw = {"stage_as_proposal": False, "bundle_id": "onto", **kw}
    return await svc.ingest_okf_bundle(OKFBundleIngestionRequest(tenant_id=T, kb_id="onto", files=files, **kw))


def _svc() -> EnterpriseKGOntologyService:
    return EnterpriseKGOntologyService(canonical_embedding_dim=64)


def test_the_retail_example_is_valid(capsys: pytest.CaptureFixture[str]) -> None:
    """docs/explained_simply.md shows a part of it."""
    assert cli(["check-ontology", str(ROOT.parent / "ontology_retail")]) == 0, capsys.readouterr().out


# ---- compile ----------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_class_file_becomes_a_class_and_not_an_item_in_the_graph() -> None:
    svc = _svc()
    await _send(svc, FILES)
    tbox = await svc.load_or_get_tbox(T)
    pi = tbox.classes["PaymentInstruction"]
    assert pi.parent_class == "FinancialEvent" and pi.status == OntologyStatus.APPROVED
    assert pi.description == "A directive to transfer funds between two accounts."
    assert pi.disjoint_with == ["SettlementRecord"] and pi.policies == ["Nacha Compliance"]
    assert tbox.resolve_class("payment order") == "PaymentInstruction"
    assert pi.required_properties == ["currency"]
    by = {r.predicate: r for r in pi.relation_rules}
    assert (by["INITIATED_BY"].min_count, by["INITIATED_BY"].max_count) == (1, 1)
    assert by["APPROVED_BY"].differs_from == "CREATED_BY"
    rel = tbox.relations["INITIATED_BY"]
    assert (rel.domain_classes, rel.range_classes, rel.inverse_predicate) == (["PaymentInstruction"], ["AccountHolder"], "INITIATES")
    assert tbox.classes["Wire"].parent_class == "PaymentInstruction", "a path relative to the file works too"
    assert "OntologyClass" not in tbox.classes and "OntologyRelation" not in tbox.relations
    names = {e.canonical_name for e in (await svc.graph_store.get_all_entities(T)).values()}
    assert names == {"Nacha Compliance"}, "only the policy is a thing; classes are schema"


@pytest.mark.asyncio
async def test_the_text_of_a_class_file_can_still_be_found() -> None:
    svc = _svc()
    await _send(svc, FILES)
    chunks = await svc.vector_store.fetch_kb_chunks("onto", tenant_id=T)
    assert any("represents final clearing" in c.text for c in chunks)


@pytest.mark.asyncio
async def test_the_short_key_names_work_for_ontology_files() -> None:
    svc = _svc()
    await _send(svc, {k: v.replace("x-kgfabric-", "").replace("type: Ontology Class", "type: ontology_class") for k, v in FILES.items()})
    tbox = await svc.load_or_get_tbox(T)
    assert tbox.classes["PaymentInstruction"].parent_class == "FinancialEvent"


@pytest.mark.asyncio
async def test_a_bundle_with_only_an_ontology_folder_keeps_its_links() -> None:
    svc = _svc()
    await _send(svc, {k: v for k, v in FILES.items() if k != "index.md"})
    assert (await svc.load_or_get_tbox(T)).classes["PaymentInstruction"].parent_class == "FinancialEvent"


@pytest.mark.asyncio
async def test_a_draft_or_machine_written_file_is_not_live() -> None:
    svc = _svc()
    draft = _edit("ontology/classes/employee.md", "status: stable", "status: draft")
    machine = _edit(
        "ontology/classes/wire.md",
        "verified:\n  - by: human:jane.doe\n    at: 2026-12-01T15:00:00Z",
        "generated: {by: kg-fabric/0.3.0, at: 2026-12-02T00:00:00Z}",
        draft,
    )
    machine["ontology/classes/wire.md"] = machine["ontology/classes/wire.md"].replace("status: stable", "status: draft")
    await _send(svc, machine)
    classes = (await svc.load_or_get_tbox(T)).classes
    assert classes["Employee"].status == classes["Wire"].status == OntologyStatus.QUARANTINED_CANDIDATE


@pytest.mark.asyncio
async def test_a_proposal_carries_every_rule_through_review_and_merge() -> None:
    svc = _svc()
    await _send(svc, FILES)
    changed = _edit(PI, "    max: 1\n", "    max: 2\n")
    r = await _send(svc, changed, stage_as_proposal=True)
    diff = await svc.get_ontology_proposal_diff(T, r.proposal_id)
    assert "PaymentInstruction" in diff.modified_classes and diff.total_changes == 1
    assert (await svc.load_or_get_tbox(T)).classes["PaymentInstruction"].relation_rules[0].max_count == 1
    await svc.merge_ontology_proposal(r.proposal_id, MergeOntologyProposalRequest(tenant_id=T))
    assert (await svc.load_or_get_tbox(T)).classes["PaymentInstruction"].relation_rules[0].max_count == 2


@pytest.mark.asyncio
async def test_a_removed_class_file_is_reported_and_retired_only_on_request() -> None:
    svc = _svc()
    await _send(svc, FILES)
    fewer = {k: v for k, v in FILES.items() if not k.endswith("wire.md")}
    r = await _send(svc, fewer)
    assert "ontology/classes/wire.md" in r.files_not_in_bundle
    assert (await svc.load_or_get_tbox(T)).classes["Wire"].status == OntologyStatus.APPROVED
    await _send(svc, fewer, remove_missing=True)
    assert (await svc.load_or_get_tbox(T)).classes["Wire"].status == OntologyStatus.DEPRECATED
    await _send(svc, FILES)
    assert (await svc.load_or_get_tbox(T)).classes["Wire"].status == OntologyStatus.APPROVED


@pytest.mark.asyncio
async def test_a_bundle_with_a_broken_ontology_is_refused_whole() -> None:
    svc = _svc()
    with pytest.raises(ValueError, match="financial_event"):
        await _send(svc, {k: v for k, v in FILES.items() if not k.endswith("financial_event.md")})
    assert "PaymentInstruction" not in (await svc.load_or_get_tbox(T)).classes


@pytest.mark.asyncio
async def test_two_bundles_cannot_define_the_same_class() -> None:
    svc = _svc()
    await _send(svc, FILES)
    with pytest.raises(ValueError, match="onto"):
        await _send(svc, FILES, bundle_id="other")


# ---- strict check -------------------------------------------------------------


def test_the_example_ontology_is_clean_and_valid_okf() -> None:
    assert check_ontology_files(FILES) == []
    assert validate_okf_v03_bundle(FILES)["errors"] == []


@pytest.mark.parametrize(
    ("path", "old", "new", "says"),
    [
        (PI, "x-kgfabric-parent: /ontology/classes/financial_event.md", "x-kgfabric-parent: /ontology/classes/nope.md", "nope.md"),
        (PI, "target: /ontology/classes/employee.md", "target: /ontology/classes/ghost.md", "ghost.md"),
        (PI, "x-kgfabric-policies: [/ontology/policies/nacha_compliance.md]", "x-kgfabric-policies: [/ontology/policies/gone.md]", "gone.md"),
        ("ontology/classes/financial_event.md", "status: stable", "status: stable\nx-kgfabric-parent: wire.md", "loop"),
        ("ontology/classes/employee.md", "title: Employee", "title: Wire", "Wire"),
        ("ontology/classes/employee.md", "status: stable", "status: stable\nx-kgfabric-synonyms: [payment-order]", "already means"),
        (PI, "    min: 1\n", "    min: 3\n", "min"),
        (PI, "    max: 1\n", "    max: many\n", "max"),
        (PI, 'pattern: "^[A-Z]{3}$"', 'pattern: "^[A-Z"', "pattern"),
        (PI, "x-kgfabric-parent:", "x-kgfabric-parnet:", "x-kgfabric-parnet"),
        (PI, "differs-from: created_by", "differs-from: written_by", "WRITTEN_BY"),
        (PI, "[/ontology/classes/settlement_record.md]", "[/ontology/classes/financial_event.md]", "disjoint"),
        ("ontology/relations/initiated_by.md", "[/ontology/classes/account_holder.md]", "[/ontology/classes/employee.md]", "INITIATED_BY"),
        (PI, "description: A directive to transfer funds between two accounts.\n", "", "description"),
        (PI, "verified:\n  - by: human:jane.doe\n    at: 2026-12-01T15:00:00Z", "verified: 2026-12-01", "verified"),
        ("ontology/classes/wire.md", "  - by: human:jane.doe\n    at: 2026-12-01T15:00:00Z", "  - by: human:jane.doe\n    at: 2026-12-01T15:00:00Z\ngenerated: {by: kg-fabric/0.3.0, at: 2026-12-05T00:00:00Z}", "person"),
    ],
)
def test_the_check_names_each_kind_of_mistake(path: str, old: str, new: str, says: str) -> None:
    problems = check_ontology_files(_edit(path, old, new))
    assert any(says in p for p in problems), problems
    assert all(p.split(":")[0].endswith(".md") for p in problems), "every problem starts with its file"


def test_a_subclass_may_use_its_parents_relation() -> None:
    f = _edit("ontology/classes/wire.md", "x-kgfabric-parent: payment_instruction.md\n", "x-kgfabric-parent: payment_instruction.md\nx-kgfabric-relations:\n  - {predicate: initiated_by, target: account_holder.md}\n")
    assert check_ontology_files(f) == []


def test_the_check_command_fails_the_build_and_can_write_turtle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ttl = tmp_path / "o.ttl"
    assert cli(["check-ontology", str(ROOT), "--turtle", str(ttl)]) == 0
    assert (ENT_NS.PaymentInstruction, RDF.type, OWL.Class) in Graph().parse(ttl)
    for k, v in _edit(PI, "parent: /ontology/classes/financial_event.md", "parent: nope.md").items():
        (tmp_path / "bad" / k).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "bad" / k).write_text(v, encoding="utf-8")
    assert cli(["check-ontology", str(tmp_path / "bad")]) == 1
    assert "nope.md" in capsys.readouterr().out
    (tmp_path / "empty").mkdir()
    assert cli(["check-ontology", str(tmp_path / "empty")]) == 1, "a wrong folder must not pass"


# ---- OWL, SHACL, SKOS -----------------------------------------------------------


async def _tbox() -> EnterpriseCompiledTBox:
    svc = _svc()
    await _send(svc, FILES)
    return await svc.load_or_get_tbox(T)


@pytest.mark.asyncio
async def test_the_export_has_labels_for_synonyms_and_logic_for_disjoint_classes() -> None:
    g = Graph().parse(data=OWLSHACLCompiler.export_turtle(await _tbox()), format="turtle")
    pi = ENT_NS.PaymentInstruction
    assert (pi, SKOS.altLabel, Literal("Payment Order")) in g
    assert not list(g.triples((None, OWL.equivalentClass, None))), "a synonym is a word, not a second class"
    assert (pi, OWL.disjointWith, ENT_NS.SettlementRecord) in g and (pi, RDFS.subClassOf, ENT_NS.FinancialEvent) in g
    assert (ENT_NS.INITIATED_BY, OWL.inverseOf, ENT_NS.INITIATES) in g
    assert {int(o) for o in g.objects(None, SH.maxCount)} == {1}


def _ent(i: str, cls: str, **props: object) -> KGEntityNode:
    return KGEntityNode(entity_id=i, tenant_id=T, canonical_name=i, ontology_class=cls, upper_category=UpperOntologyCategory.ACTOR_OR_ORG, properties=props)


def _edge(s: str, p: str, o: str) -> KGRelationEdge:
    return KGRelationEdge(edge_id=f"{s}{p}{o}", tenant_id=T, source_entity_id=s, predicate=p, target_entity_id=o)


GOOD = ([("w1", "Wire", {"currency": "USD"}), ("acme", "AccountHolder", {}), ("sam", "Employee", {}), ("ann", "Employee", {})],
        [("w1", "INITIATED_BY", "acme"), ("w1", "CREATED_BY", "sam"), ("w1", "APPROVED_BY", "ann")])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("props", "edges", "ok"),
    [
        ({"currency": "USD"}, GOOD[1], True),
        ({"currency": "usd"}, GOOD[1], False),
        ({}, GOOD[1], False),
        ({"currency": "USD"}, GOOD[1][1:], False),
        ({"currency": "USD"}, [*GOOD[1], ("w1", "INITIATED_BY", "beta")], False),
        ({"currency": "USD"}, [("w1", "INITIATED_BY", "ann"), *GOOD[1][1:]], False),
        ({"currency": "USD"}, [*GOOD[1][:2], ("w1", "APPROVED_BY", "sam")], False),
    ],
    ids=["good", "bad format", "missing field", "no initiator", "two initiators", "wrong class", "maker approves"],
)
async def test_the_rules_hold_for_a_subclass_too(props: dict, edges: list, ok: bool) -> None:
    ents = [_ent("w1", "Wire", **props), _ent("beta", "AccountHolder"), *(_ent(i, c, **p) for i, c, p in GOOD[0][1:])]
    conforms, text = OWLSHACLCompiler.validate_abox_with_shacl(await _tbox(), ents, [_edge(*e) for e in edges])
    assert conforms is ok, text


@pytest.mark.asyncio
async def test_a_partial_build_does_not_report_missing_facts() -> None:
    tbox = await _tbox()
    assert OWLSHACLCompiler.validate_abox_with_shacl(tbox, [_ent("w1", "Wire")], [], complete=False)[0]
    assert not OWLSHACLCompiler.validate_abox_with_shacl(tbox, [_ent("w1", "Wire", currency="usd")], [], complete=False)[0]


def test_a_check_that_could_not_run_is_not_a_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    import pyshacl

    def boom(*a: object, **k: object) -> None:
        raise RuntimeError("no memory")

    monkeypatch.setattr(pyshacl, "validate", boom)
    ok, text = OWLSHACLCompiler.validate_abox_with_shacl(EnterpriseCompiledTBox(tenant_id=T), [], [])
    assert not ok and "no memory" in text


# ---- the files stay the source of truth ------------------------------------------


def _found(tbox: EnterpriseCompiledTBox) -> EnterpriseCompiledTBox:
    """What a build would produce: its own idea of a known class, a new class and a new relation."""
    new = tbox.model_copy(deep=True)
    cat = new.classes["Wire"].upper_category
    new.classes["PaymentInstruction"] = OntologyClassDef(class_name="PaymentInstruction", upper_category=cat, description="guessed", synonyms=["Pay Msg"])
    new.classes["ReturnCode"] = OntologyClassDef(class_name="ReturnCode", upper_category=cat, description="Why a payment came back.", synonyms=["Reason Code"], source_kb_ids=["wiki"], support_chunk_count=4)
    new.relations["RETURNED_WITH"] = OntologyRelationDef(predicate="RETURNED_WITH", domain_classes=["Wire"], range_classes=["ReturnCode"], description="The code on a returned wire.")
    return new


@pytest.mark.asyncio
async def test_a_build_cannot_rewrite_a_class_that_a_file_defines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KG_FABRIC_ONTOLOGY_SOURCE", raising=False)
    svc = _svc()
    await _send(svc, FILES)
    prior = await svc.load_or_get_tbox(T)
    new = _found(prior)
    svc.governance._carry_over_prior_tbox(new, prior)
    assert new.classes["PaymentInstruction"].model_dump() == prior.classes["PaymentInstruction"].model_dump()
    assert new.classes["ReturnCode"].status == OntologyStatus.APPROVED


@pytest.mark.asyncio
async def test_with_files_as_the_source_a_new_class_waits_for_review(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_ONTOLOGY_SOURCE", "files")
    svc = _svc()
    await _send(svc, FILES)
    prior = await svc.load_or_get_tbox(T)
    new = _found(prior)
    svc.governance._carry_over_prior_tbox(new, prior)
    assert new.classes["ReturnCode"].status == new.relations["RETURNED_WITH"].status == OntologyStatus.QUARANTINED_CANDIDATE
    again = new.model_copy(deep=True)
    again.classes["ReturnCode"].status = OntologyStatus.APPROVED
    svc.governance._carry_over_prior_tbox(again, new)
    assert again.classes["ReturnCode"].status == OntologyStatus.QUARANTINED_CANDIDATE, "more evidence is not approval"


def test_an_unknown_source_setting_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from enterprise_kg_fabric.ontology_files import files_are_the_source

    monkeypatch.setenv("KG_FABRIC_ONTOLOGY_SOURCE", "git")
    with pytest.raises(ValueError, match="KG_FABRIC_ONTOLOGY_SOURCE"):
        files_are_the_source()


@pytest.mark.asyncio
async def test_a_file_class_cannot_be_changed_around_the_file() -> None:
    svc = _svc()
    await _send(svc, FILES)
    with pytest.raises(ValueError, match="payment_instruction.md"):
        await svc.review_ontology_concept(OntologyConceptReviewRequest(tenant_id=T, concept_kind="CLASS", concept_name="PaymentInstruction", action="reject"))
    with pytest.raises(ValueError, match="payment_instruction.md"):
        await svc.create_ontology_proposal(CreateOntologyProposalRequest(tenant_id=T, title="x", edits=OntologyProposalEdits(deprecate_classes=["PaymentInstruction"])))


# ---- proposed files ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_new_classes_become_draft_files_that_a_steward_can_approve() -> None:
    svc = _svc()
    await _send(svc, FILES)
    found = _found(await svc.load_or_get_tbox(T))
    found.classes["PaymentInstruction"] = (await svc.load_or_get_tbox(T)).classes["PaymentInstruction"].model_copy(update={"synonyms": ["Payment Order", "Pay Msg"]})
    new, notes = propose_ontology_files(found, FILES)
    assert set(new) == {"ontology/classes/return_code.md", "ontology/classes/policy.md", "ontology/relations/returned_with.md"}, "'Policy' is used by a file but never defined"
    text = new["ontology/classes/return_code.md"]
    assert "status: draft" in text and "generated:" in text and "Reason Code" in text and "wiki" in text
    assert any("Pay Msg" in n and "payment_instruction.md" in n for n in notes)
    both = {**FILES, **new}
    assert check_ontology_files(both) == [] and validate_okf_v03_bundle(both)["errors"] == []
    assert propose_ontology_files(found, both)[0] == {}, "a proposed file is not proposed twice"
    await _send(svc, both)
    assert (await svc.load_or_get_tbox(T)).classes["ReturnCode"].status == OntologyStatus.QUARANTINED_CANDIDATE
    ok = {p: t.replace("status: draft", "status: stable\nverified:\n  - {by: 'human:jane.doe', at: '2099-01-01T00:00:00Z'}") for p, t in new.items()}
    await _send(svc, {**FILES, **ok})
    live = await svc.load_or_get_tbox(T)
    assert live.classes["ReturnCode"].status == live.relations["RETURNED_WITH"].status == OntologyStatus.APPROVED


@pytest.mark.asyncio
async def test_the_service_proposes_files_without_changing_anything() -> None:
    svc = _svc()
    await _send(svc, FILES)
    live = _found(await svc.load_or_get_tbox(T))
    await svc.governance.save_and_publish_tbox(live)
    before = (await svc.load_or_get_tbox(T)).model_dump()
    out = await svc.propose_ontology_files(T, FILES)
    assert "ontology/classes/return_code.md" in out["files"]
    assert (await svc.load_or_get_tbox(T)).model_dump() == before


# ---- found in review ----------------------------------------------------------------


def test_a_file_cannot_promise_restricted_access_that_the_schema_does_not_have() -> None:
    problems = check_ontology_files(_edit(PI, "status: stable", "status: stable\nacl_groups: [risk-only]"))
    assert any("acl_groups" in p for p in problems), problems


@pytest.mark.asyncio
@pytest.mark.parametrize("staged", [False, True])
async def test_a_synonym_removed_from_a_file_stops_working(staged: bool) -> None:
    svc = _svc()
    await _send(svc, FILES)
    r = await _send(svc, _edit(PI, "x-kgfabric-synonyms: [Payment Order]\n", ""), stage_as_proposal=staged)
    if staged:
        await svc.merge_ontology_proposal(r.proposal_id, MergeOntologyProposalRequest(tenant_id=T))
    tbox = await svc.load_or_get_tbox(T)
    assert tbox.resolve_class("Payment Order") == "PaymentOrder" and tbox.resolve_class("payment instruction") == "PaymentInstruction"


@pytest.mark.asyncio
async def test_a_renamed_class_says_which_name_is_gone() -> None:
    svc = _svc()
    await _send(svc, FILES)
    r = await _send(svc, _edit("ontology/classes/employee.md", "status: stable", "status: stable\nx-kgfabric-class: StaffMember"))
    assert r.files_not_in_bundle == ["ontology/classes/employee.md (was Employee)"]


@pytest.mark.asyncio
async def test_a_subclass_fits_the_relation_of_its_parent_when_a_fact_is_turned() -> None:
    from enterprise_kg_fabric.llm_extractor import _classes_when_turned

    assert _classes_when_turned(await _tbox(), "INITIATED_BY", "AccountHolder", "Wire") == ("Wire", "AccountHolder")


@pytest.mark.asyncio
async def test_the_strict_gate_accepts_a_subclass_and_still_refuses_a_stranger() -> None:
    from enterprise_kg_fabric.models import VectorChunkRecord
    from enterprise_kg_fabric.provenance_verifier import QuoteProvenanceVerifier

    text = "Wire W1 was initiated by Acme."
    chunk = VectorChunkRecord(chunk_id="c", kb_id="k", tenant_id=T, doc_id="d", text=text)
    v = QuoteProvenanceVerifier(enforce_tbox_domain_range=True)
    kw = dict(chunk=chunk, subject_name="W1", predicate="INITIATED_BY", object_name="Acme", object_class="AccountHolder", evidence_quote=text, tbox=await _tbox(), allow_dynamic_emergent=False)
    assert v.verify_triple(subject_class="Wire", **kw).verified
    assert v.verify_triple(subject_class="Employee", **kw).hold_reason.startswith("DOMAIN_CLASS_MISMATCH")


@pytest.mark.asyncio
async def test_a_document_cannot_widen_a_relation_that_a_file_defines() -> None:
    svc = _svc()
    doc = "---\ntype: System\ntitle: Batch Job\nrelations:\n  - {type: initiated_by, target: /ontology/policies/nacha_compliance.md}\n---\n\n# Batch Job\n"
    await _send(svc, {**FILES, "docs/batch.md": doc})
    assert (await svc.load_or_get_tbox(T)).relations["INITIATED_BY"].domain_classes == ["PaymentInstruction"]


@pytest.mark.asyncio
async def test_the_quality_report_says_which_rule_is_broken() -> None:
    svc = _svc()
    await _send(svc, FILES)
    cat = UpperOntologyCategory.ACTOR_OR_ORG
    await svc.graph_store.upsert_entities_and_bitemporal_edges(
        tenant_id=T,
        entities=[KGEntityNode(entity_id="w9", tenant_id=T, canonical_name="Secret Wire", ontology_class="Wire", upper_category=cat, properties={"currency": "USD"})],
        edges=[],
    )
    found = [f.message for f in (await svc.audit_kg_quality(T)).findings if "SHACL" in f.message]
    assert found and "INITIATED_BY (1)" in found[0] and "Secret Wire" not in found[0]


@pytest.mark.asyncio
async def test_the_rest_api_checks_and_proposes() -> None:
    import httpx

    from enterprise_kg_fabric.api import create_kg_fabric_app

    svc = _svc()
    await _send(svc, FILES)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_kg_fabric_app(service=svc)), base_url="http://t") as c:
        bad = _edit(PI, "parent: /ontology/classes/financial_event.md", "parent: nope.md")
        r = await c.post("/v1/ontology/files/check", json={"files": bad})
        assert r.status_code == 200 and r.json()["ok"] is False and "nope.md" in r.json()["problems"][0]
        assert (await c.post("/v1/okf/ingest", json={"tenant_id": T, "files": bad, "bundle_id": "onto"})).status_code == 400
        r = await c.post("/v1/ontology/files/propose", json={"tenant_id": T, "files": FILES})
        assert r.status_code == 200 and "ontology/classes/policy.md" in r.json()["files"]


@pytest.mark.asyncio
async def test_a_machine_cannot_approve_a_file_that_a_machine_wrote() -> None:
    wire = "ontology/classes/wire.md"
    f = _edit(wire, "  - by: human:jane.doe\n    at: 2026-12-01T15:00:00Z", "  - by: reviewer-bot/2\n    at: 2026-12-06T00:00:00Z\ngenerated: {by: kg-fabric/0.3.0, at: 2026-12-05T00:00:00Z}")
    assert any("no person" in p for p in check_ontology_files(f))


@pytest.mark.asyncio
async def test_the_rules_of_a_draft_class_do_not_fail_live_data() -> None:
    svc = _svc()
    await _send(svc, _edit(PI, "status: stable", "status: draft"))
    ok, text = OWLSHACLCompiler.validate_abox_with_shacl(await svc.load_or_get_tbox(T), [_ent("w1", "Wire", currency="usd")], [])
    assert ok, text


@pytest.mark.asyncio
async def test_definition_files_are_not_evidence_for_new_classes() -> None:
    svc = _svc()
    await _send(svc, _edit("ontology/classes/employee.md", "# Employee\n", "# Employee\n\nThis ontology was developed by Acme Corporation for the knowledge graph.\n"))
    known = set((await svc.load_or_get_tbox(T)).classes)
    tbox, _ = await svc.induce_and_align_ontology(tenant_id=T)
    assert set(tbox.classes) == known


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["initiatedBy", "InitiatedBy", "INITIATEDBY", "initiated by", "INITIATED_BY", "requested by", "requestedBy"])
async def test_a_model_may_spell_a_relation_its_own_way(spelling: str) -> None:
    assert (await _tbox()).resolve_predicate(spelling) == "INITIATED_BY"


@pytest.mark.asyncio
@pytest.mark.parametrize("spelling", ["InitiatedBy", "INITIATEDBY"])
async def test_a_build_does_not_add_a_second_spelling_of_a_known_relation(spelling: str) -> None:
    from enterprise_kg_fabric.models import normalize_ontology_predicate
    from enterprise_kg_fabric.ontology_inducer import _same_predicate

    known = (await _tbox()).relations
    assert _same_predicate(normalize_ontology_predicate(spelling), known) == "INITIATED_BY"
    assert _same_predicate("INITIATED_FOR", known) == "INITIATED_FOR"
