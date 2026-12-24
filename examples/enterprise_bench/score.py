"""
How many of the right documents does each way of searching find? No LLM is used.

    python examples/enterprise_bench/score.py --bench erb --ways hybrid,context,bm25

`recall@5` counts the documents behind the first 5 passages, as the published study does
(arXiv 2607.26497). `recall@10 documents` counts the first 10 different documents.
`bm25` and `llamaindex` are controls outside this service, over the same passages: the bm25s package,
and LlamaIndex on PostgreSQL (needs llama-index-vector-stores-postgres).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

T = "bench"


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ms = sorted(r["ms"] for r in rows)
    out = {
        "recall@5": round(100 * statistics.mean(r["r5"] for r in rows), 1), "recall@10 documents": round(100 * statistics.mean(r["r10"] for r in rows), 1),
        "p50_ms": round(ms[len(ms) // 2]), "p95_ms": round(ms[int(len(ms) * 0.95)]),
    }
    kinds = sorted({r["type"] for r in rows})
    out["by_type_r5"] = {k: round(100 * statistics.mean(r["r5"] for r in rows if r["type"] == k), 1) for k in kinds}
    return out


async def llamaindex(svc: Any) -> Any:
    """
    LlamaIndex as its guides set it up on PostgreSQL: vector and text search in PGVectorStore, merged
    by QueryFusionRetriever. It gets the same passages and vectors, without permissions.
    """
    import asyncpg
    from llama_index.core import VectorStoreIndex
    from llama_index.core.base.embeddings.base import BaseEmbedding
    from llama_index.core.llms.mock import MockLLM
    from llama_index.core.retrievers import QueryFusionRetriever
    from llama_index.core.schema import TextNode
    from llama_index.vector_stores.postgres import PGVectorStore

    st = svc.vector_store
    dim = st.canonical_dim

    class Same(BaseEmbedding):
        def _get_query_embedding(self, query: str) -> list[float]:
            return st.embedding_provider.embed_text(query, dim=dim)

        async def _aget_query_embedding(self, query: str) -> list[float]:
            return self._get_query_embedding(query)

        def _get_text_embedding(self, text: str) -> list[float]:
            return self._get_query_embedding(text)

    u = urlsplit(st.dsn)
    store = PGVectorStore.from_params(
        host=u.hostname, port=str(u.port), user=u.username, password=u.password, database=u.path[1:], table_name="li", embed_dim=dim,
        hybrid_search=True, text_search_config="english", hnsw_kwargs={"hnsw_m": 16, "hnsw_ef_construction": 64, "hnsw_ef_search": 100, "hnsw_dist_method": "vector_cosine_ops"},
    )
    conn = await asyncpg.connect(st.dsn)
    if not await conn.fetchval("SELECT to_regclass('data_li')"):
        store.add([TextNode(id_="seed", text="seed", embedding=[1.0] + [0.0] * (dim - 1))])  # makes its table
        await conn.execute("DELETE FROM data_li")
        # Filling the table first and building its own index afterwards gives the same index, faster
        index_sql = await conn.fetch("SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'data_li' AND indexdef ILIKE '%hnsw%'")
        for r in index_sql:
            await conn.execute(f'DROP INDEX "{r["indexname"]}"')
        await conn.execute(
            "INSERT INTO data_li (text, metadata_, node_id, embedding) SELECT text, json_build_object('page_id', metadata->>'page_id'), "
            "chunk_id, canonical_embedding FROM unified_rag_chunks WHERE tenant_id = $1", T, timeout=None,
        )
        for r in index_sql:
            await conn.execute(r["indexdef"], timeout=None)
        await conn.execute("ANALYZE data_li", timeout=None)
    await conn.close()
    index = VectorStoreIndex.from_vector_store(store, embed_model=Same())
    both = QueryFusionRetriever(
        [index.as_retriever(similarity_top_k=40), index.as_retriever(vector_store_query_mode="sparse", similarity_top_k=40, sparse_top_k=40)],
        llm=MockLLM(), num_queries=1, mode="reciprocal_rerank", similarity_top_k=40, use_async=False,
    )

    async def run(q: str) -> list[str]:
        return [n.node.metadata["page_id"] for n in both.retrieve(q)]

    return run


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--ways", default="hybrid,context,bm25")
    ap.add_argument("--every", type=int, default=1, help="only every n-th question")
    ap.add_argument("--out", type=Path, default=Path("bench_score.json"))
    a = ap.parse_args()
    from enterprise_kg_fabric.models import ChunkSearchRequest
    from enterprise_kg_fabric.service import EnterpriseKGOntologyService
    from enterprise_kg_fabric.services.context_service import ContextRequest

    qs = [json.loads(x) for x in (a.bench / "questions.jsonl").open(encoding="utf-8")]
    qs = [q for q in qs if q["expected_doc_ids"]][:: a.every]
    svc = EnterpriseKGOntologyService.from_env()

    async def hybrid(q: str) -> list[str]:
        return [h.metadata.get("page_id") or h.doc_id for h in await svc.search_vector_chunks(ChunkSearchRequest(tenant_id=T, query=q, top_k=40))]

    async def context(q: str) -> list[str]:
        p = await svc.get_context(ContextRequest(tenant_id=T, query=q, max_tokens=6000, depth="wide"))
        return [s.page_id for i in p.items for s in i.sources]

    ways: dict[str, Any] = {"hybrid": hybrid, "context": context}
    report: dict[str, Any] = {}
    if "bm25" in a.ways:
        import bm25s
        import Stemmer

        async with svc.vector_store._scoped_conn(T) as c:  # type: ignore[attr-defined]
            await c.execute("SET LOCAL statement_timeout = 0")
            rows = await c.fetch("SELECT metadata->>'page_id' AS p, text FROM unified_rag_chunks WHERE tenant_id = $1", T)
        stem = Stemmer.Stemmer("english")
        page = [r["p"] for r in rows]
        index = bm25s.BM25()
        index.index(bm25s.tokenize([r["text"] for r in rows], stopwords="en", stemmer=stem, show_progress=False), show_progress=False)
        report["passages"] = len(rows)
        del rows

        async def bm25(q: str) -> list[str]:
            hits, _ = index.retrieve(bm25s.tokenize(q, stopwords="en", stemmer=stem, show_progress=False), k=min(40, len(page)), show_progress=False)
            return [page[i] for i in hits[0]]

        ways["bm25"] = bm25
    if "llamaindex" in a.ways:
        ways["llamaindex"] = await llamaindex(svc)
    await hybrid("warm up")
    for name in a.ways.split(","):
        out = []
        for q in qs:
            t0 = time.perf_counter()
            pages = await ways[name](q["question"])
            ms = (time.perf_counter() - t0) * 1000
            gold = set(q["expected_doc_ids"])
            ten = list(dict.fromkeys(pages))[:10]
            out.append({"id": q["question_id"], "type": q["question_type"], "ms": ms, "r5": len(gold & set(pages[:5])) / len(gold), "r10": len(gold & set(ten)) / len(gold)})
        report[name] = {**summary(out), "rows": out}
        print(name, {k: v for k, v in report[name].items() if k != "rows"}, flush=True)
        a.out.write_text(json.dumps(report), encoding="utf-8")
    await svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
