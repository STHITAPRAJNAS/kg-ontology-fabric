from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

from enterprise_kg_fabric.domain_packs import (
    FINANCE_DOMAIN_PACK,
    PAYMENTS_DOMAIN_PACK,
    RETAIL_DOMAIN_PACK,
    resolve_domain_pack,
)
from enterprise_kg_fabric.llm_budget import LLMBudget
from enterprise_kg_fabric.llm_extractor import StructuredLLMExtractorAdapter
from enterprise_kg_fabric.models import (
    OntologyStatus,
    UpperOntologyCategory,
    VectorChunkRecord,
)
from enterprise_kg_fabric.ontology_inducer import AutomatedOntologyInducer, OWLSHACLCompiler
from enterprise_kg_fabric.page_assembler import PageRecord
from enterprise_kg_fabric.page_clusterer import cluster_pages
from enterprise_kg_fabric.vector_clustering import SemanticFeatureHashEmbeddingProvider


class _AdversarialStarterPackLLM(StructuredLLMExtractorAdapter):
    """
    Fake LLM attempting to rename/merge seeded starter classes while also proposing a legitimate
    additive domain class across 2 KBs.
    """

    def __init__(self) -> None:
        super().__init__(provider="ollama", model_name="fake-qwen", use_live_llm=True)

    def _call_ollama_structured(self, chunk: VectorChunkRecord, tbox: object) -> SimpleNamespace:
        return SimpleNamespace(entities=[], triples=[])

    def generate_text_sync(
        self, prompt: str, system_prompt: str = "", *, json_format: object = None
    ) -> str | None:
        _ = (system_prompt, json_format)
        if "<untrusted_class_pairs_json>" in prompt:
            start = prompt.index("<untrusted_class_pairs_json>") + len("<untrusted_class_pairs_json>")
            end = prompt.index("</untrusted_class_pairs_json>")
            pairs = json.loads(prompt[start:end].strip())
            # Adversarially claim every pair is "same" to test that seeded classes never get renamed or collapsed!
            return json.dumps(
                {"decisions": [{"pair_index": p["pair_index"], "verdict": "same"} for p in pairs]}
            )

        page_ids = re.findall(r'<untrusted_page\s+id="([^"]+)"', prompt)
        return json.dumps(
            {
                "classes": [
                    {
                        "name": "SeasonalPlanogram",
                        "upper_category": "p:DataOrArtifact",
                        "description": "Additive store fixture shelf layout planogram.",
                        "synonyms": [],
                        "evidence_page_ids": page_ids,
                    },
                    {
                        "name": "StorefrontAliasAttempt",
                        "upper_category": "p:SystemOrAsset",
                        "description": "Physical retail storefront or store fulfillment node.",
                        "synonyms": ["StoreLocation"],
                        "evidence_page_ids": page_ids,
                    },
                ],
                "relations": [],
            }
        )


@pytest.mark.parametrize("pack_name", ["retail", "finance", "payments"])
def test_starter_packs_resolve_with_approved_classes_and_verified_or_empty_external_refs(
    pack_name: str,
) -> None:
    pack = resolve_domain_pack(pack_name)
    assert pack.name == pack_name
    assert len(pack.seeded_classes) >= 18

    allowed_verified_prefixes = (
        "https://spec.edmcouncil.org/fibo/ontology/",
        "urn:iso:std:iso:20022:tech:xsd:",
        "https://schema.org/",
    )
    for cdef in pack.seeded_classes:
        assert cdef.status == OntologyStatus.APPROVED
        if cdef.external_ref:
            assert cdef.external_ref.startswith(allowed_verified_prefixes), (
                f"Unverified external_ref on {cdef.class_name}: {cdef.external_ref}"
            )


def test_payments_pack_has_exact_seeded_classes_and_upper_categories() -> None:
    expected = {
        "Payment": UpperOntologyCategory.PROCESS_OR_EVENT,
        "PaymentInstruction": UpperOntologyCategory.PROCESS_OR_EVENT,
        "Clearing": UpperOntologyCategory.PROCESS_OR_EVENT,
        "Settlement": UpperOntologyCategory.PROCESS_OR_EVENT,
        "Refund": UpperOntologyCategory.PROCESS_OR_EVENT,
        "Reversal": UpperOntologyCategory.PROCESS_OR_EVENT,
        "Chargeback": UpperOntologyCategory.PROCESS_OR_EVENT,
        "Dispute": UpperOntologyCategory.PROCESS_OR_EVENT,
        "Party": UpperOntologyCategory.ACTOR_OR_ORG,
        "FinancialInstitution": UpperOntologyCategory.ACTOR_OR_ORG,
        "Merchant": UpperOntologyCategory.ACTOR_OR_ORG,
        "Account": UpperOntologyCategory.SYSTEM_OR_ASSET,
        "PaymentScheme": UpperOntologyCategory.SYSTEM_OR_ASSET,
        "PaymentSystem": UpperOntologyCategory.SYSTEM_OR_ASSET,
        "Mandate": UpperOntologyCategory.POLICY_OR_STANDARD,
        "PaymentPolicy": UpperOntologyCategory.POLICY_OR_STANDARD,
        "PaymentMessage": UpperOntologyCategory.DATA_OR_ARTIFACT,
        "PaymentMetric": UpperOntologyCategory.METRIC_OR_FINANCIAL,
    }
    by_name = {c.class_name: c for c in PAYMENTS_DOMAIN_PACK.seeded_classes}
    assert set(expected.keys()) <= set(by_name.keys())
    for cname, ucat in expected.items():
        assert by_name[cname].upper_category == ucat
        assert by_name[cname].status == OntologyStatus.APPROVED


def test_retail_and_finance_starter_packs_allow_llm_additions_without_renaming_or_removing_seeded_classes() -> None:
    embedder = SemanticFeatureHashEmbeddingProvider(default_dim=256)
    adv_llm = _AdversarialStarterPackLLM()

    for pack in (RETAIL_DOMAIN_PACK, FINANCE_DOMAIN_PACK, PAYMENTS_DOMAIN_PACK):
        inducer = AutomatedOntologyInducer(
            embedding_provider=embedder,
            min_kb_support_for_approval=2,
            min_chunk_support_for_approval=2,
            domain_pack=pack,
            llm_extractor=adv_llm,
        )
        pages = [
            PageRecord(
                tenant_id="t_pack",
                kb_id=f"kb_{idx}",
                page_id=f"p_{idx}",
                doc_id=f"p_{idx}",
                domain_path=pack.name,
                title=f"Domain Spec {idx}",
                url="",
                space=f"SP_{idx}",
                version="1",
                labels=["approved"],
                ancestors=[],
                status="current",
                author="steward",
                chunk_ids=[f"c_{idx}"],
                content_sha256=f"sha_{idx}",
                acl_groups=["public"],
                order_reliable=True,
            )
            for idx in range(2)
        ]
        texts = {p.page_id: "Enterprise domain specification with additive seasonal planograms." for p in pages}
        vecs = [embedder.embed_text(texts[p.page_id]) for p in pages]
        clusters = cluster_pages(pages, vecs, target_size=4)
        tbox, _ = inducer.induce_from_clusters(
            clusters,
            pages,
            LLMBudget(max_calls=20, stage_shares={"ONTOLOGY": 1.0}),
            texts=texts,
        )

        # Every seeded class remains present with its exact canonical name, upper category, and APPROVED status
        for seeded in pack.seeded_classes:
            assert seeded.class_name in tbox.classes
            compiled = tbox.classes[seeded.class_name]
            assert compiled.status == OntologyStatus.APPROVED
            assert compiled.upper_category == seeded.upper_category
            assert compiled.external_ref == seeded.external_ref

        # Legitimate additive class backed by 2 KBs IS added and approved
        assert "SeasonalPlanogram" in tbox.classes
        assert tbox.classes["SeasonalPlanogram"].status == OntologyStatus.APPROVED

        # Turtle OWL/SHACL export serializes external_ref cleanly via rdfs:seeAlso
        from rdflib import RDFS, Graph, URIRef

        from enterprise_kg_fabric.ontology_inducer import ENT_NS

        ttl = OWLSHACLCompiler.export_turtle(tbox)
        parsed_g = Graph().parse(data=ttl, format="turtle")
        for seeded in pack.seeded_classes:
            if seeded.external_ref:
                assert (
                    ENT_NS[seeded.class_name],
                    RDFS.seeAlso,
                    URIRef(seeded.external_ref),
                ) in parsed_g
