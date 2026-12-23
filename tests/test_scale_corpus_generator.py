from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from enterprise_kg_fabric import page_scorer

_PATH = Path(__file__).parents[1] / "examples" / "scale" / "generate_corpus.py"
_spec = importlib.util.spec_from_file_location("_scale_generate", _PATH)
assert _spec and _spec.loader
gen = importlib.util.module_from_spec(_spec)
sys.modules["_scale_generate"] = gen
_spec.loader.exec_module(gen)


@pytest.fixture(scope="module")
def corpus():
    return gen.build("S")


def test_same_seed_gives_the_same_corpus(corpus) -> None:
    again = gen.build("S")
    assert json.dumps(again[1], sort_keys=True) == json.dumps(corpus[1], sort_keys=True)
    assert again[0] == corpus[0]


def test_planted_shares_match_the_plan(corpus) -> None:
    pages, truth = corpus
    n = len(pages)
    assert n == 2000 and len(truth["spaces"]) == 10 and len(truth["conflicts"]) == 40
    original = [p for p in pages if not p.dup_of]
    concept = [p for p in original if p.concept]
    assert 0.055 <= len(concept) / n <= 0.065
    assert sum(bool(p.dup_of) for p in pages) == 200
    assert 0.10 <= sum(p.updated_at < "2023" for p in pages) / n <= 0.20
    assert 0.15 <= sum(p.acl not in (None, ["public"]) for p in pages) / n <= 0.25
    assert 0.004 <= sum(p.acl is None for p in pages) / n <= 0.02
    assert sum(p.injected for p in pages) == 10
    assert truth["facts_false"] and {q["type"] for q in truth["questions"]} == {
        "definition", "policy", "howto", "conflict", "relationship", "unselected", "unanswerable",
    }  # fmt: skip


def test_plain_pages_have_no_cue_the_scorer_knows(corpus) -> None:
    """Otherwise the scorer would be graded on phrases it was written to find."""
    prose = [p for p in corpus[0] if p.concept and not p.dup_of and p.kind != "system"]
    plain = [p for p in prose if p.plain]
    everything = [p for p in corpus[0] if p.concept and not p.dup_of]
    assert len(plain) / len(everything) >= 0.30
    title_cues, body_cues = page_scorer._TITLE_CONCEPT_CUES, page_scorer._BODY_CONCEPT_PHRASES
    for p in plain:
        body = " ".join(p.paragraphs).lower()
        assert p.labels == []
        assert not page_scorer._has_any_whole_phrase(p.title.lower(), title_cues), p.title
        assert not any(c in body for c in body_cues), body


def test_rows_look_like_a_llamaindex_table_in_shuffled_order(corpus) -> None:
    pages, truth = corpus
    data = list(gen.shuffled_rows(pages, "conf_000", 7))
    order = [m["page_id"] for _, _, m in data]
    assert order != sorted(order)
    node = json.loads(data[0][2]["_node_content"])
    assert node["relationships"]["1"]["node_id"].startswith("doc-")
    assert any("acl_groups" not in m for kb in truth["spaces"] for _, _, m in gen.shuffled_rows(pages, kb["kb"], 7))
