"""What real pages need from fact extraction: short prompts, cited lines, exact quotes and a small set of relations."""
from __future__ import annotations

import json
from typing import Any

import pytest

from enterprise_kg_fabric import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.core_relations import CORE_RELATIONS, add_core_relations
from enterprise_kg_fabric.evidence_units import evidence_span, numbered, split_units
from enterprise_kg_fabric.llm_extractor import _LLMStructuredExtractionPayload, _LLMStructuredTriple
from enterprise_kg_fabric.models import (
    EnterpriseCompiledTBox,
    OntologyClassDef,
    OntologyRelationDef,
    OntologyStatus,
    UpperOntologyCategory,
    VectorChunkRecord,
)

SYS = UpperOntologyCategory.SYSTEM_OR_ASSET
PAGE = """# Owners
Every team lists its tools here:
- stock-api: Warehouse Tools
- price-api: Pricing

| Tool | Runs on |
| --- | --- |
| stock-api | cluster-7 |
"""


def _big_ontology() -> EnterpriseCompiledTBox:
    """What induction leaves after some hundred pages: many names, and descriptions about single pages."""
    status = [OntologyStatus.APPROVED, OntologyStatus.QUARANTINED_CANDIDATE]
    tbox = EnterpriseCompiledTBox(
        classes={f"Thing{i}Card": OntologyClassDef(class_name=f"Thing{i}Card", upper_category=SYS, description=f"The card number {i}", source_kb_ids=["kb"], status=status[i % 2]) for i in range(200)},
        relations={f"HAS_THING{i}_CARD": OntologyRelationDef(predicate=f"HAS_THING{i}_CARD", description=f"The storyboard uses card {i}.", source_kb_ids=["kb"], status=status[i % 2]) for i in range(200)},
    )
    for name in ("IS_OWNED_BY", "IS_RELATED_TO", "SHIPS_PARCEL"):
        tbox.relations[name] = OntologyRelationDef(predicate=name, source_kb_ids=["kb"])
    add_core_relations(tbox)
    return tbox


def _chunk(text: str = PAGE, section: str = "Tool owners") -> VectorChunkRecord:
    return VectorChunkRecord(chunk_id="c", kb_id="kb", doc_id="d", text=f"[Domain: general | KB: kb | Section: {section}] {text}", section_path=section)


class _Model(StructuredLLMExtractorAdapter):
    """Answers with the given facts and agrees with every claim it is asked about."""

    def __init__(self, *facts: dict[str, Any]) -> None:
        super().__init__(provider="ollama", use_live_llm=True)
        self.facts = facts
        self.asked: list[str] = []

    def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox) -> _LLMStructuredExtractionPayload:
        return _LLMStructuredExtractionPayload(triples=[_LLMStructuredTriple(subject_class="System", object_class="Team", **f) for f in self.facts])

    def generate_text_sync(self, prompt: str, system_prompt: str = "", *, json_format: Any = None) -> str | None:
        self.asked.append(prompt)
        n = prompt.count('"index"')
        if "statement_1" in prompt:
            return str({"answers": [{"index": i, "stated": "both"} for i in range(n)]}).replace("'", '"')
        return str({"verdicts": [{"index": i, "verdict": "supports"} for i in range(n)]}).replace("'", '"')


def test_units_are_exact_parts_of_the_text() -> None:
    units = split_units(PAGE)
    assert [PAGE[u.start : u.end].strip() for u in units if "|" not in u.shown] == [
        "# Owners", "Every team lists its tools here:", "- stock-api: Warehouse Tools", "- price-api: Pricing",
    ]
    row = units[-1]
    assert row.shown == "Tool: stock-api | Runs on: cluster-7"
    assert PAGE[row.start : row.end] == "| stock-api | cluster-7 |"


def test_escaped_line_breaks_and_long_lines_are_split() -> None:
    body = r"Hi all,\n- Ana leads tests\n- Ben runs builds" + "\n" + "The first sentence is about nothing in particular, e.g. Tea and biscuits. " * 4
    shown = [u.shown for u in split_units(body)]
    assert shown[:3] == ["Hi all,", "- Ana leads tests", "- Ben runs builds"]
    assert len(shown) == 7
    assert numbered(split_units(body)).startswith("[1] Hi all,\n[2] - Ana")


def test_a_list_item_is_quoted_with_the_line_it_stands_under() -> None:
    body = "Approved by:\n- Kim\n- Lee"
    units = split_units(body)
    start, end = evidence_span(units, 2, lambda a, b: "Approved" in body[a:b] and "Lee" in body[a:b])
    assert body[start:end] == body
    assert evidence_span(units, 2, lambda a, b: False) == (units[2].start, units[2].end)


def test_the_quote_of_a_cited_line_is_cut_from_the_source() -> None:
    model = _Model(dict(subject="Warehouse Tools", predicate="OWNS", object="stock-api", line=3))
    fact, = model.extract_from_chunk(_chunk(), _big_ontology()).triples
    assert fact.evidence_snippet == "- stock-api: Warehouse Tools"
    assert fact.source_locator is not None and fact.source_locator.char_start == PAGE.index("- stock-api")


@pytest.mark.parametrize("line", [0, 99, 4])
def test_a_wrong_line_number_is_no_evidence(line: int) -> None:
    model = _Model(dict(subject="Warehouse Tools", predicate="OWNS", object="stock-api", line=line, evidence_quote="stock-api: Warehouse Tools"))
    res = model.extract_from_chunk(_chunk(), _big_ontology())
    if line == 4:  # the span starts one line earlier and holds the fact
        assert res.triples[0].evidence_snippet == "- stock-api: Warehouse Tools\n- price-api: Pricing"
    else:
        assert not res.triples and res.held_triples[0].hold_reason == "MISSING_EVIDENCE_QUOTE"


def test_the_prompt_of_a_big_ontology_stays_small_and_holds_nothing_to_copy() -> None:
    prompt = StructuredLLMExtractorAdapter(provider="ollama")._build_extraction_prompt(_chunk(PAGE + "We ship every parcel."), _big_ontology())
    assert len(prompt) < 8000
    assert "- OWNS: X owns, leads" in prompt and "SHIPS_PARCEL" in prompt
    for noise in ("storyboard", "The card number", "IS_OWNED_BY", "IS_RELATED_TO", "HAS_THING"):
        assert noise not in prompt, noise
    assert "Title: Tool owners" in prompt and "[3] - stock-api: Warehouse Tools" in prompt


def test_the_answer_can_only_name_shown_relations_and_has_a_limit() -> None:
    schema = StructuredLLMExtractorAdapter(provider="ollama")._ollama_extraction_schema(_chunk(), _big_ontology())
    triples = schema["properties"]["triples"]
    names = triples["items"]["properties"]["predicate"]["enum"]
    assert {r.name for r in CORE_RELATIONS} <= set(names) and "IS_OWNED_BY" not in names
    assert triples["maxItems"] <= 24


def test_core_relations_leave_the_work_of_people_alone() -> None:
    tbox = EnterpriseCompiledTBox(relations={"USES": OntologyRelationDef(predicate="USES", description="Old", status=OntologyStatus.DEPRECATED)})
    assert "OWNS" in add_core_relations(tbox) and "USES" not in add_core_relations(tbox)
    assert tbox.relations["USES"].status == OntologyStatus.DEPRECATED and tbox.relations["USES"].description == "Old"
    assert add_core_relations(tbox) == []
    assert tbox.resolve_predicate("MAINTAINS") == "OWNS"
    assert tbox.resolve_predicate("HAS_OWNER") == "HAS_OWNER", "the other direction is not the same relation"
    written = EnterpriseCompiledTBox(relations={"PAYS": OntologyRelationDef(predicate="PAYS", defined_in="okf://bank/pays.md")})
    assert add_core_relations(written) == [] and list(written.relations) == ["PAYS"]


def test_the_check_sees_the_title_and_the_heading_a_quote_needs() -> None:
    """'Owner: Kim' names no page, and an item under 'Next steps:' does not say that it is a plan."""
    text = "Owner: Kim\nNext steps:\n- stock-api moves to cluster-9"
    model = _Model(
        dict(subject="Kim", predicate="OWNS", object="Tool owners", line=1),
        dict(subject="stock-api", predicate="LOCATED_IN", object="cluster-9", line=3),
    )
    model.extract_from_chunk(_chunk(text), _big_ontology())
    first, second = json.loads(model.asked[0].split("<untrusted_claims_json>")[1].split("</untrusted")[0])
    assert first["page_title"] == "Tool owners" and "heading" not in first
    assert second["heading"] == "Next steps:" and "page_title" not in second


def test_a_condition_elsewhere_in_the_passage_is_not_put_on_a_fact() -> None:
    model = _Model(dict(subject="Warehouse Tools", predicate="OWNS", object="stock-api", line=1))
    fact, = model.extract_from_chunk(_chunk("Warehouse Tools owns stock-api.\nNever restart it when the queue is full."), _big_ontology()).triples
    assert "negated_or_prohibited" not in fact.qualifiers and "condition" not in fact.qualifiers
