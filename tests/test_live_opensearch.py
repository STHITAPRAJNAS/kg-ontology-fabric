"""
Existing OpenSearch indexes, read where they are. Skipped unless KG_FABRIC_TEST_OPENSEARCH_URL points at a throwaway
server (and KG_FABRIC_TEST_PG_ADMIN_DSN too). Each test makes its own indexes and deletes them.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

import pytest

from enterprise_kg_fabric.adapters.opensearch_source import OpenSearchSource
from enterprise_kg_fabric.models import ChunkSearchRequest, KBSourceType, VectorKBColumnMapping, VectorKBRegistration
from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.vector_clustering import SemanticFeatureHashEmbeddingProvider

URL = os.getenv("KG_FABRIC_TEST_OPENSEARCH_URL", "")
live = pytest.mark.skipif(not (URL and os.getenv("KG_FABRIC_TEST_PG_ADMIN_DSN")), reason="KG_FABRIC_TEST_OPENSEARCH_URL is not set")


def _kb(index: str, **more: Any) -> VectorKBRegistration:
    fields = {"kb_id": "os", "tenant_id": "t1", "domain_tag": "x", "postgres_dsn_alias": "search1", "table_name": index, "embedding_dim": 64, "embedding_model_id": "hash"}
    return VectorKBRegistration(source_type=KBSourceType.EXISTING_OPENSEARCH_KB, **{**fields, **more})


def test_only_allowed_indexes_can_be_registered() -> None:
    src = OpenSearchSource({"search1": "https://reader:secret-word@search:9200"}, ["search1/team-*"])
    src.check(_kb("team-wiki"))
    for index, alias in (("payroll", "search1"), ("team-*", "search1"), ("team-a,payroll", "search1"), (".opendistro_security", "search1"), ("_all", "search1"), ("team-wiki", "search2"), ("team-a/_doc", "search1"), ("Team-a", "search1")):
        with pytest.raises(PermissionError) as e:
            src.check(_kb(index, postgres_dsn_alias=alias))
        assert "secret-word" not in str(e.value)
    with pytest.raises(PermissionError):
        OpenSearchSource({"search1": "https://search:9200"}, []).check(_kb("team-wiki"))
    assert _kb("team-wiki").column_mapping.id_column == "_id"
    assert _kb("team-wiki", column_mapping=VectorKBColumnMapping(id_column="key")).column_mapping.id_column == "key"


@live
@pytest.mark.asyncio
@pytest.mark.parametrize("space", ["cosinesimil", "l2"])
async def test_an_index_is_searched_in_place_under_its_permissions(space: str) -> None:
    from opensearchpy import AsyncOpenSearch
    from test_live_postgres import _Db

    emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
    index = f"team-{uuid.uuid4().hex[:8]}"
    client = AsyncOpenSearch(URL)
    method = {"name": "hnsw", "engine": "faiss" if space == "l2" else "lucene", "space_type": space}
    await client.indices.create(index=index, body={
        "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}},
        "mappings": {"properties": {
            "body": {"type": "text"}, "vector": {"type": "knn_vector", "dimension": 64, "method": method}, "changed": {"type": "date"},
            "meta": {"properties": {"acl_groups": {"type": "keyword"}, "page_id": {"type": "keyword"}}},
        }},
    })  # fmt: skip

    async def put(key: str, text: str, readers: list[str] | None, changed: str, vector: bool = True) -> None:
        doc: dict[str, Any] = {"body": text, "changed": changed, "meta": {"page_id": f"page-{key}", "title": f"Title {key}"}}
        if readers is not None:
            doc["meta"]["acl_groups"] = readers
        if vector:
            doc["vector"] = emb.embed_text(text)
        await client.index(index=index, id=key, body=doc, refresh="true")

    try:
        for i in range(30):
            await put(f"n{i}", f"Payment router note number {i}.", ["staff"], "2026-12-01T00:00:00Z")
        await put("board", "Payment router note for the board: we sell the router ZX4417.", ["board"], "2026-12-01T00:00:00Z")
        await put("lost", "Payment router note without readers.", None, "2026-12-01T00:00:00Z")
        await put("words", "Invoice number ZX9001 was paid twice.", ["staff"], "2026-12-01T00:00:00Z", vector=False)
        async with _Db() as db:
            store = await db.app_store()
            store.opensearch = OpenSearchSource({"search1": URL}, [f"search1/{index}"])
            svc = EnterpriseKGOntologyService(vector_store=store, embedding_provider=emb, canonical_embedding_dim=64)
            mapping = VectorKBColumnMapping(text_column="body", embedding_column="vector", metadata_column="meta", doc_id_column="", updated_at_column="changed")
            await svc.register_vector_kb(_kb(index, embedding_dim=32, column_mapping=mapping))
            wrong = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")
            assert "64" in wrong.failed_kbs["os"] and "32" in wrong.failed_kbs["os"]
            await svc.register_vector_kb(_kb(index, column_mapping=mapping))

            async def sync() -> Any:
                rep = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")
                assert not rep.failed_kbs, rep
                return rep

            async def find(question: str, *groups: str, top_k: int = 5) -> list[Any]:
                return await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query=question, caller_acl_groups=list(groups), top_k=top_k))

            rep = await sync()
            assert rep.hydrated == 32 and rep.skipped_missing_acl == {"os": 1}
            adm = await db.admin()
            assert await adm.fetchval("SELECT count(*) FROM unified_rag_chunks WHERE text <> '' OR canonical_embedding IS NOT NULL") == 0, "only pointers"

            hits = await find("Payment router note number 7", "staff")
            assert hits[0].text == "Payment router note number 7." and hits[0].metadata["page_id"] == "page-n7"
            every = {h.metadata["page_id"] for h in await find("payment router note", "staff", top_k=50)}
            assert "page-board" not in every and "page-lost" not in every and len(every) == 30, "the page without a vector has none of these words"
            assert [h.metadata["page_id"] for h in await find("payment router note", "board", top_k=3)] == ["page-board"], "a reader of one page among many hidden ones finds it"
            assert (await find("Who paid ZX9001?", "staff"))[0].metadata["page_id"] == "page-words", "found by its words, it has no vector"

            built = await svc.rebuild_chunk_clusters("t1", target_cluster_size=8)
            assert built.chunks_clustered == 31
            assert (await find("Who paid ZX9001?", "staff"))[0].metadata["page_id"] == "page-words"

            await put("n7", "Payment router note number 7, new text.", ["staff"], "2026-12-02T00:00:00Z")
            await put("n8", "Payment router note number 8.", ["board"], "2026-12-02T00:00:00Z")
            await put("new", "Payment router note number 99.", ["staff"], "2026-12-02T00:00:00Z")
            await client.delete(index=index, id="n9", refresh="true")
            await sync()
            every = {h.metadata["page_id"]: h.text for h in await find("payment router note", "staff", top_k=50)}
            assert "page-n8" not in every and "page-n9" not in every and "page-new" in every and "new text" in every["page-n7"]

            # an index that is gone, or a server that does not answer, removes nothing
            before = await adm.fetchval("SELECT count(*) FROM unified_rag_chunks")
            await store.opensearch.close()
            store.opensearch = OpenSearchSource({"search1": "http://127.0.0.1:9"}, [f"search1/{index}"])
            assert set((await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")).failed_kbs) == {"os"}
            assert await find("payment router note", "staff") == []
            await store.opensearch.close()
            store.opensearch = OpenSearchSource({"search1": URL}, ["search1/another"])
            assert "KG_FABRIC_ALLOWED_OPENSEARCH_INDEXES" in (await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")).failed_kbs["os"]
            assert await adm.fetchval("SELECT count(*) FROM unified_rag_chunks") == before
            await adm.close()
    finally:
        await client.indices.delete(index=index)
        await client.close()
