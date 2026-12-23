from __future__ import annotations

import pytest

from llm_fakes import direction_answers

from enterprise_kg_fabric import (
    EnterpriseCompiledTBox,
    EnterpriseKGOntologyService,
    ExtractionUnavailableError,
    KBSourceType,
    RawDocumentInput,
    StructuredLLMExtractorAdapter,
    VectorChunkRecord,
    VectorKBRegistration,
)
from enterprise_kg_fabric.adapters.pgvector_store import InMemoryPgVectorStoreEmulator
from enterprise_kg_fabric.llm_extractor import (
    _LLMStructuredExtractionPayload,
    _LLMStructuredTriple,
)


def test_llm_error_raises_when_live() -> None:
    class _BrokenOllama(StructuredLLMExtractorAdapter):
        def _call_ollama_structured(
            self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox
        ) -> _LLMStructuredExtractionPayload:
            raise ConnectionError("Ollama daemon unreachable")

    llm = _BrokenOllama(provider="ollama", model_name="qwen3:8b", use_live_llm=True)
    chk = VectorChunkRecord(
        chunk_id="c1",
        kb_id="kb1",
        doc_id="d1",
        text="Microservice inventory-api-01 depends on aurora-retail-01.",
    )
    with pytest.raises(ExtractionUnavailableError, match="Ollama daemon unreachable"):
        llm.extract_from_chunk(chk, EnterpriseCompiledTBox())


def test_open_circuit_raises_when_live() -> None:
    llm = StructuredLLMExtractorAdapter(
        provider="ollama", model_name="qwen3:8b", use_live_llm=True
    )
    for _ in range(5):
        llm.circuit_breaker.record_failure()
    assert llm.circuit_breaker.state == "OPEN"

    chk = VectorChunkRecord(
        chunk_id="c1",
        kb_id="kb1",
        doc_id="d1",
        text="Microservice inventory-api-01 depends on aurora-retail-01.",
    )
    with pytest.raises(ExtractionUnavailableError, match="OPEN"):
        llm.extract_from_chunk(chk, EnterpriseCompiledTBox())


@pytest.mark.asyncio
async def test_failed_chunk_goes_to_dlq_and_is_retried() -> None:
    class _FlakyOnceLLM(StructuredLLMExtractorAdapter):
        def __init__(self) -> None:
            super().__init__(provider="ollama", model_name="qwen3:8b", use_live_llm=True)
            self.fail_doc_id: str | None = "doc_2"

        def _call_ollama_structured(
            self, chunk: VectorChunkRecord, tbox: EnterpriseCompiledTBox
        ) -> _LLMStructuredExtractionPayload:
            if self.fail_doc_id and chunk.doc_id == self.fail_doc_id:
                raise TimeoutError("Temporary GPU timeout")
            return _LLMStructuredExtractionPayload(
                triples=[
                    _LLMStructuredTriple(
                        subject=f"svc-{chunk.doc_id}",
                        subject_class="CloudService",
                        predicate="DEPENDS_ON",
                        object="aurora-core-01",
                        object_class="DatabaseCluster",
                        evidence_quote=chunk.text.strip(),
                        confidence=0.95,
                    )
                ]
            )

        def generate_text_sync(
            self, prompt: str, system_prompt: str = "", **kwargs: object
        ) -> str | None:
            return direction_answers(prompt) or '{"verdicts": [{"index": 0, "verdict": "supports"}]}'

    flaky = _FlakyOnceLLM()
    svc = EnterpriseKGOntologyService(
        llm_extractor=flaky,
        use_live_llm=True,
        canonical_embedding_dim=32,
    )
    await svc.ingest_raw_documents(
        [
            RawDocumentInput(
                doc_id="doc_1",
                kb_id="kb_dlq",
                tenant_id="t_dlq",
                domain_tag="retail",
                title="Doc 1",
                content="Microservice svc-doc_1 depends on aurora-core-01.",
            ),
            RawDocumentInput(
                doc_id="doc_2",
                kb_id="kb_dlq",
                tenant_id="t_dlq",
                domain_tag="retail",
                title="Doc 2",
                content="Microservice svc-doc_2 depends on aurora-core-01.",
            ),
            RawDocumentInput(
                doc_id="doc_3",
                kb_id="kb_dlq",
                tenant_id="t_dlq",
                domain_tag="retail",
                title="Doc 3",
                content="Microservice svc-doc_3 depends on aurora-core-01.",
            ),
        ],
        native_kb_dim=32,
    )

    rep1 = await svc.build_or_update_knowledge_graph(tenant_id="t_dlq", incremental=True)
    assert rep1.delta_chunks_attempted == 3
    assert rep1.delta_chunks_extracted == 2
    dlq = await svc.list_dlq_records_async("t_dlq")
    assert len(dlq) == 1
    assert "Temporary GPU timeout" in dlq[0].error_message

    # Recover provider: next incremental build retries ONLY the failed un-watermarked chunk!
    flaky.fail_doc_id = None
    rep2 = await svc.build_or_update_knowledge_graph(tenant_id="t_dlq", incremental=True)
    assert rep2.delta_chunks_attempted == 1
    assert rep2.delta_chunks_extracted == 1


def test_offline_mode_still_uses_rules() -> None:
    llm = StructuredLLMExtractorAdapter(
        provider="ollama", model_name="qwen3:8b", use_live_llm=False
    )
    chk = VectorChunkRecord(
        chunk_id="c_off",
        kb_id="kb_off",
        doc_id="d_off",
        text="Microservice catalog-api-01 depends on postgres-retail-01.",
    )
    res = llm.extract_from_chunk(chk, EnterpriseCompiledTBox())
    assert any(t.predicate == "DEPENDS_ON" for t in res.triples)


@pytest.mark.asyncio
async def test_one_broken_kb_is_reported() -> None:
    svc = EnterpriseKGOntologyService(canonical_embedding_dim=16)
    assert isinstance(svc.vector_store, InMemoryPgVectorStoreEmulator)

    svc.vector_store.seed_legacy_source_rows(
        "legacy_kb_a_table",
        [],
        raise_on_read=PermissionError("role denied SELECT on legacy_kb_a_table"),
    )
    svc.vector_store.seed_legacy_source_rows(
        "legacy_kb_b_table",
        [
            {
                "chunk_id": "b1",
                "doc_id": "page_b1",
                "content": "Gross margin policy for retail merchandising.",
                "metadata": {"acl_groups": ["retail"]},
                "embedding": [0.25] * 16,
            }
        ],
    )

    await svc.register_vector_kbs_batch(
        [
            VectorKBRegistration(
                kb_id="kb_broken_a",
                tenant_id="t_sync",
                domain_tag="finance",
                source_type=KBSourceType.EXISTING_PGVECTOR_KB,
                table_name="legacy_kb_a_table",
                embedding_dim=16,
            ),
            VectorKBRegistration(
                kb_id="kb_healthy_b",
                tenant_id="t_sync",
                domain_tag="retail",
                source_type=KBSourceType.EXISTING_PGVECTOR_KB,
                table_name="legacy_kb_b_table",
                embedding_dim=16,
            ),
        ]
    )

    rep = await svc.hydrate_from_registered_legacy_kbs("t_sync")
    assert rep.hydrated == 1
    assert "kb_broken_a" in rep.failed_kbs
    assert "PermissionError" in rep.failed_kbs["kb_broken_a"]

    bld = await svc.build_or_update_knowledge_graph(tenant_id="t_sync", incremental=True)
    assert "kb_broken_a" in bld.hydration_failures


def test_a_chosen_embedding_model_that_fails_is_an_error(monkeypatch) -> None:
    import pytest

    from enterprise_kg_fabric.vector_clustering import create_embedding_provider_from_env

    for name in ("sentence_transformers", "openai", "bedrock", "gemini"):
        monkeypatch.setenv("KG_FABRIC_EMBEDDING_PROVIDER", name)
        monkeypatch.setenv("KG_FABRIC_EMBEDDING_MODEL", "no/such-model")
        monkeypatch.setenv("OPENAI_API_KEY", "")
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        with pytest.raises(Exception):
            create_embedding_provider_from_env(64).embed_batch(["text"])
