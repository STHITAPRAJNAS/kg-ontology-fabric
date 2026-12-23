from __future__ import annotations

import json
from types import SimpleNamespace

from enterprise_kg_fabric.concept_matcher import match_concepts
from enterprise_kg_fabric.concept_models import build_concept_id
from enterprise_kg_fabric.llm_budget import LLMBudget
from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import VectorChunkRecord
from enterprise_kg_fabric.page_assembler import PageRecord
from enterprise_kg_fabric.page_scorer import PageKind, PageScore
from enterprise_kg_fabric.vector_clustering import SemanticFeatureHashEmbeddingProvider


class _ConceptMatchFakeLLM(StructuredLLMExtractorAdapter):
    def __init__(self, verdict: str = "variant") -> None:
        super().__init__(provider="ollama", model_name="fake-qwen", use_live_llm=True)
        self.verdict = verdict
        self.batch_calls = 0

    def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: object) -> SimpleNamespace:
        return SimpleNamespace(entities=[], triples=[])

    def generate_text_sync(
        self, prompt: str, system_prompt: str = "", *, json_format: object = None
    ) -> str | None:
        _ = (system_prompt, json_format)
        if "<untrusted_concept_pairs_json>" in prompt:
            self.batch_calls += 1
            start = prompt.index("<untrusted_concept_pairs_json>") + len("<untrusted_concept_pairs_json>")
            end = prompt.index("</untrusted_concept_pairs_json>")
            items = json.loads(prompt[start:end].strip())
            return json.dumps(
                {
                    "decisions": [
                        {"pair_index": it["pair_index"], "verdict": self.verdict}
                        for it in items
                    ]
                }
            )
        return '{"has_conflict": false, "summary": "", "quote_a": "", "quote_b": ""}'


def _mk_page(
    *,
    kb_id: str,
    page_id: str,
    domain_path: str,
    title: str,
    acl_groups: list[str],
) -> PageRecord:
    return PageRecord(
        tenant_id="t_cm",
        kb_id=kb_id,
        page_id=page_id,
        doc_id=page_id,
        domain_path=domain_path,
        title=title,
        url=f"https://wiki.example/{kb_id}/{page_id}",
        space=kb_id.upper(),
        version="1",
        labels=["approved"],
        ancestors=[],
        status="current",
        author="steward",
        chunk_ids=[f"{page_id}_c0"],
        content_sha256=f"sha_{page_id}",
        acl_groups=acl_groups,
        order_reliable=True,
    )


def _mk_score(kb_id: str, page_id: str, kind: PageKind, score: float = 0.85) -> PageScore:
    return PageScore(
        page_id=page_id,
        kb_id=kb_id,
        kind=kind,
        score=score,
        signals={"demand": 0.7, "authority": 1.0},
        missing=[],
        duplicate_of=None,
        reasons=["test"],
    )


def test_retail_vs_finance_net_revenue_and_settled_volume_pairs_produce_two_concepts_and_open_conflict() -> None:
    embedder = SemanticFeatureHashEmbeddingProvider(default_dim=128)
    fake_llm = _ConceptMatchFakeLLM(verdict="variant")

    # 1. Retail Merchandising vs Corporate Finance conflict on Net Revenue
    ret_p = _mk_page(
        kb_id="kb_retail_merch",
        page_id="p_ret_rev",
        domain_path="retail/merchandising",
        title="Net Revenue",
        acl_groups=["public"],
    )
    fin_p = _mk_page(
        kb_id="kb_corp_fin",
        page_id="p_fin_rev",
        domain_path="finance/accounting",
        title="Net Revenue",
        acl_groups=["public"],
    )
    ret_texts = {
        "p_ret_rev": "# Metric\nNet Revenue includes promotional rebates and co-op vendor allowances.",
        "p_fin_rev": "# Metric\nNet Revenue excludes promotional rebates under GAAP ASC 606 reporting.",
    }
    groups_rf, conflicts_rf = match_concepts(
        [ret_p, fin_p],
        [_mk_score("kb_retail_merch", "p_ret_rev", PageKind.METRIC), _mk_score("kb_corp_fin", "p_fin_rev", PageKind.METRIC)],
        ret_texts,
        embedding_provider=embedder,
        llm_extractor=fake_llm,
        budget=LLMBudget(max_calls=10, stage_shares={"CONCEPT_MATCH": 1.0}),
    )
    assert {g.concept_id for g in groups_rf} == {
        "retail/merchandising/metric/net-revenue",
        "finance/accounting/metric/net-revenue",
    }
    assert len(conflicts_rf) == 1
    assert conflicts_rf[0].status == "open"
    assert "includes promotional rebates" in conflicts_rf[0].quotes["retail/merchandising/metric/net-revenue"]
    assert "excludes promotional rebates" in conflicts_rf[0].quotes["finance/accounting/metric/net-revenue"]

    # 2. Plan fixture: Settled Volume across finance/payments and finance/risk
    pay_p = _mk_page(
        kb_id="kb_pay",
        page_id="p_sv_pay",
        domain_path="finance/payments",
        title="Settled Volume",
        acl_groups=["public"],
    )
    risk_p = _mk_page(
        kb_id="kb_risk",
        page_id="p_sv_risk",
        domain_path="finance/risk",
        title="Settled Volume",
        acl_groups=["public"],
    )
    sv_texts = {
        "p_sv_pay": "Settled Volume is the total value of cleared transactions and excludes reversals.",
        "p_sv_risk": "Settled Volume tracks gross settlement exposure and includes reversals.",
    }
    groups_sv, conflicts_sv = match_concepts(
        [pay_p, risk_p],
        [_mk_score("kb_pay", "p_sv_pay", PageKind.METRIC), _mk_score("kb_risk", "p_sv_risk", PageKind.METRIC)],
        sv_texts,
        embedding_provider=embedder,
        llm_extractor=fake_llm,
        budget=LLMBudget(max_calls=10, stage_shares={"CONCEPT_MATCH": 1.0}),
    )
    assert {g.concept_id for g in groups_sv} == {
        "finance/payments/metric/settled-volume",
        "finance/risk/metric/settled-volume",
    }
    assert len(conflicts_sv) == 1
    conf = conflicts_sv[0]
    assert conf.status == "open"
    assert "excludes reversals" in conf.quotes["finance/payments/metric/settled-volume"]
    assert "includes reversals" in conf.quotes["finance/risk/metric/settled-volume"]


def test_disjoint_acls_split_groups_instead_of_merging_and_concept_id_stays_fixed() -> None:
    embedder = SemanticFeatureHashEmbeddingProvider(default_dim=128)
    same_llm = _ConceptMatchFakeLLM(verdict="same")

    p1 = _mk_page(
        kb_id="kb_ret_1",
        page_id="p_ret_1",
        domain_path="retail/inventory",
        title="Shrinkage Allowance Policy",
        acl_groups=["retail_ops"],
    )
    p2 = _mk_page(
        kb_id="kb_ret_2",
        page_id="p_ret_2",
        domain_path="retail/inventory",
        title="Shrinkage Allowance",
        acl_groups=["finance_audit"],
    )
    p3 = _mk_page(
        kb_id="kb_ret_3",
        page_id="p_ret_3",
        domain_path="retail/inventory",
        title="Shrinkage Allowance Standard",
        acl_groups=["retail_ops", "store_mgrs"],
    )
    texts = {
        "p_ret_1": "Inventory shrinkage allowance is capped at 1.2% of quarterly store receipts.",
        "p_ret_2": "Inventory shrinkage allowance is capped at 1.2% of quarterly store receipts.",
        "p_ret_3": "Updated wording: seasonal store inventory shrinkage allowance stays 1.2%.",
    }
    scores = [
        _mk_score("kb_ret_1", "p_ret_1", PageKind.POLICY, 0.90),
        _mk_score("kb_ret_2", "p_ret_2", PageKind.POLICY, 0.85),
        _mk_score("kb_ret_3", "p_ret_3", PageKind.POLICY, 0.80),
    ]

    groups, _ = match_concepts(
        [p1, p2, p3],
        scores,
        texts,
        embedding_provider=embedder,
        llm_extractor=same_llm,
        budget=LLMBudget(max_calls=10, stage_shares={"CONCEPT_MATCH": 1.0}),
    )

    # p1 (["retail_ops"]) and p3 (["retail_ops", "store_mgrs"]) intersect to ["retail_ops"] -> merged!
    # p2 (["finance_audit"]) has empty intersection with ["retail_ops"] -> split into its own group!
    assert len(groups) == 2
    by_acl = {tuple(g.acl_groups): g for g in groups}
    assert ("retail_ops",) in by_acl
    assert ("finance_audit",) in by_acl
    assert sorted(by_acl[("retail_ops",)].page_ids) == ["p_ret_1", "p_ret_3"]
    assert by_acl[("finance_audit",)].page_ids == ["p_ret_2"]

    # Concept ID stays fixed across title suffixes and wording changes
    assert build_concept_id("retail/inventory", PageKind.POLICY, "Shrinkage Allowance Policy") == (
        "retail/inventory/policy/shrinkage-allowance"
    )
    assert build_concept_id("retail/inventory", PageKind.POLICY, "Shrinkage Allowance Standard") == (
        "retail/inventory/policy/shrinkage-allowance"
    )
