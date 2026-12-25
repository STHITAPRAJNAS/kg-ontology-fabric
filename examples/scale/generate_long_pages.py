"""
Pages as long as real ones (about 5 KB in four passages), to measure the memory of a build.

    python examples/scale/generate_long_pages.py --dsn postgresql://.../sc_pages --tenant big --pages 200000

The words mean nothing, but the rest is like a real wiki: 40 knowledge bases with spaces, labels, views, old
pages, permissions, meeting notes, tables that need no LLM, one page in ten a copy with a few or many words
changed, and one in fifty made from a template. The same seed always gives the same pages.
Use a database made for the test: the vector and text indexes are dropped, because nothing here searches.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
from collections.abc import Iterator

import numpy as np

KBS = 40
WORDS_PER_PAGE = 750
PASSAGES = 4
TOPICS = ["Settlement", "Payout", "Refund", "Ledger", "Dispute", "Wallet", "Mandate", "Reserve", "Voucher", "Invoice"]
FORMS = ["Policy", "Runbook", "Definition", "Overview", "Notes", "Plan", "Service", "Weekly sync", "Checklist", "Report"]
PHRASES = ["is defined as", "must not", "depends on", "includes", "refers to", "is calculated as"]


def pages(n: int, seed: int) -> Iterator[dict]:
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    vocabulary = np.array([f"{a}{b}{c}" for a in "bdfgklmnprst" for b in "aeiou" for c in ("n", "r", "st", "lo", "mi", "ta", "de", "ku", "sha", "vo", "rin", "pex")] * 14)
    vocabulary = np.array([f"{w}{'aeiou'[i % 5]}{'nrstl'[i // 5 % 5]}{i // 720 or ''}" for i, w in enumerate(vocabulary)])
    popular = 1 / np.arange(1, len(vocabulary) + 1) ** 0.8
    popular /= popular.sum()

    def prose() -> list[str]:
        return list(vocabulary[nrng.choice(len(vocabulary), size=int(nrng.integers(WORDS_PER_PAGE // 2, WORDS_PER_PAGE * 3 // 2)), p=popular)])

    templates = [prose() for _ in range(5)]
    earlier: list[dict] = []  # some pages that later ones copy
    for i in range(n):
        kind = rng.random()
        if kind < 0.10 and earlier:
            source = rng.choice(earlier)
            words, title = list(source["words"]), source["title"]
            for _ in range(rng.choice([0, 1, 3, 8, 12, 20])):
                words[rng.randrange(len(words))] = str(rng.choice(vocabulary))
            if rng.random() < 0.1:
                words.append(rng.choice(["not", "17", "must"]))
            acl = source["acl"] if rng.random() < 0.8 else ["grp_other"]
        else:
            title = f"{rng.choice(TOPICS)} {rng.choice(TOPICS)} {rng.choice(vocabulary)} {rng.choice(FORMS)}"
            words = list(rng.choice(templates)) if kind < 0.12 else prose()
            if kind < 0.12:
                words[rng.randrange(len(words))] = str(rng.choice(vocabulary))
            if rng.random() < 0.3:
                words.insert(rng.randrange(len(words)), rng.choice(PHRASES))
            acl = ["public"] if rng.random() < 0.8 else [f"grp_{rng.randrange(10)}"]
        page = {
            "id": f"p{seed}_{i:07d}", "kb": rng.randrange(KBS), "title": title, "words": words, "acl": acl,
            "space": f"space-{rng.randrange(300)}", "labels": rng.sample(["policy", "metric", "draft", "team", "2025", "runbook"], rng.randrange(3)),
            "author": f"user{rng.randrange(2000)}", "version": str(rng.randrange(1, 30)), "views": rng.randrange(2000), "links": rng.randrange(60),
            "updated_at": f"{rng.randrange(2020, 2027)}-0{rng.randrange(1, 10)}-1{rng.randrange(10)}T09:00:00Z", "table": rng.random() < 0.01,
        }  # fmt: skip
        if i % 20 == 0:
            earlier.append(page)
            if len(earlier) > 2000:
                earlier[rng.randrange(2000)] = earlier.pop()
        yield page


def rows(page: dict, tenant: str, dim: int) -> list[tuple]:
    kb = f"{tenant}_{page['kb']:02d}"
    size = -(-len(page["words"]) // PASSAGES)
    parts = [page["words"][i : i + size] for i in range(0, len(page["words"]), size)]
    out = []
    for i, part in enumerate(parts):
        text = ("## " + page["title"] + "\n" if i == 0 else "") + " ".join(part)
        meta = {
            "page_id": page["id"], "chunk_index": i, "title": page["title"], "space": page["space"], "labels": page["labels"], "author": page["author"],
            "version": page["version"], "view_count": page["views"], "inbound_links": page["links"], "updated_at": page["updated_at"],
            "status": "current", "url": f"https://wiki.invalid/{kb}/{page['id']}", "acl_groups": page["acl"],
            **({"zero_model_parsed": True} if page["table"] else {}),
        }  # fmt: skip
        vector = "[" + ",".join(["0.1"] * dim) + "]"
        out.append(
            (f"{tenant}::{kb}::{page['id']}_{i}", kb, tenant, "finance", page["id"], text, hashlib.sha256(text.encode()).hexdigest(), vector, json.dumps(page["acl"]), json.dumps(meta))
        )
    return out


async def load(dsn: str, tenant: str, n: int, seed: int, dim: int) -> None:
    import asyncpg

    from enterprise_kg_fabric.adapters.pgvector_store import PostgresPgVectorStoreAdapter
    from enterprise_kg_fabric.models import KBSourceType, VectorKBRegistration
    from enterprise_kg_fabric.vector_clustering import SemanticFeatureHashEmbeddingProvider

    store = PostgresPgVectorStoreAdapter(dsn=dsn, embedding_provider=SemanticFeatureHashEmbeddingProvider(default_dim=dim), canonical_dim=dim)
    for i in range(KBS):
        await store.register_kb(
            VectorKBRegistration(kb_id=f"{tenant}_{i:02d}", tenant_id=tenant, domain_tag="finance", source_type=KBSourceType.MANAGED_RAW_DOC_KB, table_name="x", embedding_dim=dim)
        )
    await store.close()
    conn = await asyncpg.connect(dsn)
    for name in ("hnsw", "bm25", "tsv", "acl_gin"):
        await conn.execute(f"DROP INDEX IF EXISTS idx_unified_chunks_{name}")
    await conn.execute("CREATE TEMP TABLE incoming (chunk_id text, kb_id text, tenant_id text, domain_tag text, doc_id text, text text, sha text, vec text, acl text, meta text)")

    async def flush(batch: list[tuple]) -> None:
        await conn.copy_records_to_table("incoming", records=batch)
        await conn.execute(
            "INSERT INTO unified_rag_chunks (chunk_id, kb_id, tenant_id, domain_tag, doc_id, text, content_sha256, canonical_embedding, acl_groups, metadata) "
            "SELECT chunk_id, kb_id, tenant_id, domain_tag, doc_id, text, sha, vec::vector, acl::jsonb, meta::jsonb FROM incoming"
        )
        await conn.execute("TRUNCATE incoming")

    batch: list[tuple] = []
    for i, page in enumerate(pages(n, seed), start=1):
        batch.extend(rows(page, tenant, dim))
        if len(batch) >= 4000:
            await flush(batch)
            batch = []
        if i % 20000 == 0:
            print(f"{i} pages", flush=True)
    await flush(batch)
    await conn.execute("ANALYZE unified_rag_chunks")
    print(await conn.fetchval("SELECT count(*) FROM unified_rag_chunks WHERE tenant_id = $1", tenant), "passages")
    await conn.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dsn", required=True)
    ap.add_argument("--tenant", default="big")
    ap.add_argument("--pages", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dim", type=int, default=64)
    a = ap.parse_args()
    asyncio.run(load(a.dsn, a.tenant, a.pages, a.seed, a.dim))
