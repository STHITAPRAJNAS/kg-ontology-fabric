"""
Real PostgreSQL + pgvector checks. Skipped unless KG_FABRIC_TEST_PG_ADMIN_DSN points at a throwaway
server: each test creates its own database and drops it afterwards.
"""
from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import pytest

from enterprise_kg_fabric.adapters.pgvector_store import PostgresPgVectorStoreAdapter
from enterprise_kg_fabric.models import VectorChunkRecord
from enterprise_kg_fabric.service import EnterpriseKGOntologyService
from enterprise_kg_fabric.vector_clustering import SemanticFeatureHashEmbeddingProvider

ADMIN_DSN = os.getenv("KG_FABRIC_TEST_PG_ADMIN_DSN", "")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="KG_FABRIC_TEST_PG_ADMIN_DSN is not set")
ROLE = "kg_test_app"
FIXTURES = Path(__file__).parent / "fixtures"


def _dsn(db: str, user: str | None = None, password: str = "") -> str:
    p = urlsplit(ADMIN_DSN)
    host = f"{p.hostname}:{p.port or 5432}"
    cred = f"{user}:{password}@" if user else (f"{p.netloc.rsplit('@', 1)[0]}@" if "@" in p.netloc else "")
    return urlunsplit((p.scheme, f"{cred}{host}", f"/{db}", "", ""))


class _Db:
    def __init__(self) -> None:
        self.name = f"kgf_test_{uuid.uuid4().hex[:10]}"
        self.stores: list[PostgresPgVectorStoreAdapter] = []

    async def __aenter__(self) -> _Db:
        import asyncpg

        conn = await asyncpg.connect(ADMIN_DSN)
        await conn.execute(f'CREATE DATABASE "{self.name}"')
        await conn.close()
        return self

    async def __aexit__(self, *_: object) -> None:
        import asyncpg

        for st in self.stores:
            await st.close()
        conn = await asyncpg.connect(ADMIN_DSN)
        await conn.execute(f'DROP DATABASE "{self.name}" WITH (FORCE)')
        await conn.close()

    async def admin(self):
        import asyncpg

        return await asyncpg.connect(_dsn(self.name))

    async def app_store(self, **kw: object) -> PostgresPgVectorStoreAdapter:
        """Migrates as admin, then connects as a role that cannot bypass row-level security."""
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
        adm = PostgresPgVectorStoreAdapter(dsn=_dsn(self.name), embedding_provider=emb, canonical_dim=64)
        await adm.migrate_schema_and_rls(app_role_name=ROLE, app_role_password="throwaway")
        await adm.close()
        st = PostgresPgVectorStoreAdapter(
            dsn=_dsn(self.name, ROLE, "throwaway"), embedding_provider=emb, canonical_dim=64,
            auto_init_schema=False, **kw,
        )  # fmt: skip
        self.stores.append(st)
        return st


def _concept(tenant: str, slug: str, acl: list[str], text: str, status: str = "stable"):
    from enterprise_kg_fabric.concept_models import ConceptClaim, ConceptRecord, ConceptSection, ConceptSource
    from enterprise_kg_fabric.page_scorer import PageKind

    return ConceptRecord(
        concept_id=f"finance/payments/metric/{slug}", tenant_id=tenant, domain_path="finance/payments",
        kind=PageKind.METRIC, title=slug.replace("-", " ").title(), description=text, status=status,
        sections=[ConceptSection(heading="Definition", claims=[ConceptClaim(text=text, source_id="s1", quote=text)])],
        sources=[ConceptSource(source_id="s1", kb_id="k", page_id=slug, acl_groups=acl)], acl_groups=acl,
    )  # fmt: skip


@pytest.mark.asyncio
async def test_row_level_security_isolates_tenants_even_without_a_where_clause() -> None:
    async with _Db() as db:
        store = await db.app_store()
        await store.save_concepts([_concept("t1", "settled-volume", ["public"], "Settled volume is net.")])
        await store.save_concepts([_concept("t2", "secret-volume", ["public"], "Secret volume is gross.")])
        async with store._scoped_conn("t1") as conn:
            assert not await conn.fetchval("SELECT rolbypassrls OR rolsuper FROM pg_roles WHERE rolname = current_user")
            assert {r["tenant_id"] for r in await conn.fetch("SELECT tenant_id FROM kg_concepts")} == {"t1"}
        pool = await store._get_pool()
        async with pool.acquire() as conn:  # no tenant set: nothing is readable
            assert await conn.fetchval("SELECT count(*) FROM kg_concepts") == 0
            assert await conn.fetchval("SELECT count(*) FROM kg_concept_conflicts") == 0


@pytest.mark.asyncio
async def test_concept_search_sql_applies_permissions_status_and_domain() -> None:
    async with _Db() as db:
        store = await db.app_store()
        svc = EnterpriseKGOntologyService(vector_store=store, canonical_embedding_dim=64)
        await store.save_concepts(
            [
                _concept("t1", "settled-volume", ["public"], "Settled volume excludes reversals."),
                _concept("t1", "falcon-volume", ["exec"], "Falcon volume is confidential."),
                _concept("t1", "draft-volume", ["public"], "Draft volume is not reviewed.", "draft"),
            ]
        )
        cards = await svc.concepts.search_concepts("t1", "What is settled volume?", caller_acl_groups=["public"])
        assert cards[0].concept_id.endswith("settled-volume")
        assert {c.concept_id.rsplit("/", 1)[1] for c in cards} == {"settled-volume"}
        cards = await svc.concepts.search_concepts("t1", "falcon volume", caller_acl_groups=["exec"])
        assert cards[0].concept_id.endswith("falcon-volume")
        assert not await svc.concepts.search_concepts("t1", "settled volume", caller_acl_groups=["public"], domain_filter=["retail"])


@pytest.mark.asyncio
async def test_upgrade_from_the_last_release_keeps_data_and_can_run_twice() -> None:
    async with _Db() as db:
        adm = await db.admin()
        await adm.execute((FIXTURES / "schema_v0_2.sql").read_text(encoding="utf-8"))
        await adm.execute(
            "INSERT INTO unified_rag_chunks (chunk_id, kb_id, tenant_id, domain_tag, doc_id, text, content_sha256, canonical_embedding) "
            "VALUES ('c1','k','t1','finance','d1','kept text','h',array_fill(0.1, ARRAY[64])::vector)"
        )
        await adm.close()
        store = await db.app_store()
        await db.app_store()
        async with store._scoped_conn("t1") as conn:
            assert await conn.fetchval("SELECT text FROM unified_rag_chunks WHERE chunk_id = 'c1'") == "kept text"
        await store.save_concepts([_concept("t1", "settled-volume", ["public"], "Settled volume is net.")])
        assert len(await store.list_concepts("t1", caller_acl_groups=["public"])) == 1


@pytest.mark.asyncio
async def test_deleting_a_restricted_source_does_not_leak_from_postgres() -> None:
    import test_concept_safety as cs

    async with _Db() as db:
        store = await db.app_store()
        svc = EnterpriseKGOntologyService(vector_store=store, canonical_embedding_dim=64)
        await store.save_concepts([cs._concept()])
        await svc.concepts.reconcile_concept_sources_and_acls("t", {("k", "p2"): cs._page("p2", ["public"])})
        assert await svc.get_concept("t", cs.CID, caller_acl_groups=["public"]) is None
        async with store._scoped_conn("t") as conn:
            row = await conn.fetchrow("SELECT * FROM kg_concepts")
        assert "Falcon" not in str(dict(row))  # also covers search_text, tsv and concept_json


@pytest.mark.asyncio
async def test_query_misses_roundtrip_group_by_caller_and_follow_deletes() -> None:
    from enterprise_kg_fabric.models import QueryMissRecord

    async with _Db() as db:
        store = await db.app_store()
        for i, who in enumerate(["a", "a", "b"]):
            await store.record_query_miss(
                QueryMissRecord(miss_id=str(i), tenant_id="t1", question="q", caller_hash=who, chunk_keys=["kb::c1"])
            )
        await store.record_query_miss(
            QueryMissRecord(miss_id="9", tenant_id="t2", question="other tenant", caller_hash="z", chunk_keys=["kb::c1"])
        )
        assert await store.list_miss_callers("t1") == {("kb", "c1"): {"a", "b"}}
        assert len(await store.list_query_misses("t1")) == 3
        assert await store.prune_query_misses("t1", max_age_days=1) == 0
        assert await store.prune_query_misses("t1", max_age_days=0) == 3
        assert len(await store.list_query_misses("t2")) == 1
        await store.purge_tenant("t2")
        assert await store.list_query_misses("t2") == []


@pytest.mark.asyncio
async def test_concept_first_flow_on_postgres() -> None:
    from enterprise_kg_fabric.concept_models import ConceptConflict
    from enterprise_kg_fabric.models import GraphRAGQueryRequest

    async with _Db() as db:
        store = await db.app_store()
        svc = EnterpriseKGOntologyService(vector_store=store, canonical_embedding_dim=64)
        a = _concept("t1", "settled-volume", ["pay"], "Settled volume excludes reversals.")
        b = _concept("t1", "settled-volume", ["risk"], "Settled volume includes reversals.").model_copy(
            update={"concept_id": "finance/risk/metric/settled-volume", "domain_path": "finance/risk"}
        )
        await store.save_concepts([a, b])
        await store.save_concept_conflicts(
            [ConceptConflict(conflict_id="cf", tenant_id="t1", concept_ids=[a.concept_id, b.concept_id], summary="s", quotes={a.concept_id: "x", b.concept_id: "y"})]
        )
        for acls, n_concepts, n_conflicts in ((["pay", "risk"], 2, 1), (["pay"], 1, 0), (["hr"], 0, 0)):
            r = await svc.query_graph_rag(
                GraphRAGQueryRequest(tenant_id="t1", query="What is settled volume?", caller_acl_groups=acls)
            )
            assert (len(r.concepts), len(r.conflicts)) == (n_concepts, n_conflicts)


@pytest.mark.asyncio
async def test_search_reads_a_llamaindex_table_and_hidden_rows_do_not_crowd_out_visible_ones() -> None:
    """A stock LlamaIndex table has no document column, which used to make it silently unsearchable."""
    import json

    from enterprise_kg_fabric.models import (
        ChunkSearchRequest,
        KBSourceType,
        VectorKBColumnMapping,
        VectorKBRegistration,
    )

    async with _Db() as db:
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
        adm = await db.admin()
        await adm.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await adm.execute(
            "CREATE TABLE data_wiki (id BIGSERIAL PRIMARY KEY, text VARCHAR NOT NULL, metadata_ JSONB, node_id VARCHAR, embedding vector(64))"
        )
        rows = [(f"Chargeback window memo {i}, restricted.", ["risk"], f"r{i}") for i in range(30)]
        rows.append(("The chargeback window note that everyone may read says forty days.", ["public"], "open"))
        for text, acl, pid in rows:
            meta = {"page_id": pid, "title": f"T {pid}", "acl_groups": acl, "ref_doc_id": f"doc-{pid}"}
            vec = "[" + ",".join(f"{x:.6f}" for x in emb.embed_text(text)) + "]"
            await adm.execute("INSERT INTO data_wiki (text, metadata_, node_id, embedding) VALUES ($1, $2::jsonb, $3, $4::vector)", text, json.dumps(meta), f"n-{pid}", vec)
        await adm.execute("CREATE INDEX ON data_wiki USING hnsw (embedding vector_cosine_ops)")
        await adm.close()
        store = await db.app_store(allowed_legacy_tables=["public.data_wiki"])
        svc = EnterpriseKGOntologyService(vector_store=store, embedding_provider=emb, canonical_embedding_dim=64)
        await svc.register_vector_kb(
            VectorKBRegistration(kb_id="wiki", tenant_id="t1", domain_tag="finance", source_type=KBSourceType.EXISTING_PGVECTOR_KB, table_name="data_wiki", embedding_dim=64, embedding_model_id="hash", column_mapping=VectorKBColumnMapping(layout="llamaindex"))
        )
        await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")
        hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query="chargeback window memo", caller_acl_groups=["public"], top_k=3))
        assert [h.metadata["page_id"] for h in hits] == ["open"]
        assert "forty days" in hits[0].text and hits[0].doc_id == "doc-open"
        hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query="chargeback window memo", caller_acl_groups=["risk"], top_k=3))
        assert len(hits) == 3
        assert store.source_search_failures_total == 0
        adm = await db.admin()
        await adm.execute("DROP TABLE data_wiki")
        await adm.close()
        assert await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query="chargeback")) == []
        assert store.source_search_failures_total == 1
        # A table that cannot work is left alone for a while: one in a batch made the healthy ones run twice, for each question
        asked, connect = [], store._scoped_alias_conn
        store._scoped_alias_conn = lambda *a: asked.append(a) or connect(*a)
        assert await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query="chargeback")) == []
        assert store.source_search_failures_total == 2 and not asked
        await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")  # a sync gives it another chance
        assert await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query="chargeback")) == []
        assert store.source_search_failures_total == 3 and asked


@pytest.mark.asyncio
async def test_the_vector_index_is_used_under_row_level_security() -> None:
    """The planner takes the policy for a strict filter, expected few rows, and read the whole table: 289 ms instead of 39."""
    async with _Db() as db:
        store = await db.app_store()
        await store._get_pool()
        adm = await db.admin()
        await adm.execute(
            "INSERT INTO unified_rag_chunks (chunk_id, tenant_id, kb_id, doc_id, text, domain_tag, acl_groups, content_sha256, canonical_embedding) "
            "SELECT 'c' || i, 't1', 'kb' || i % 4, 'd' || i, repeat(md5(i::text) || ' ', 40), 'x', '[\"public\"]', "
            "md5(i::text), (SELECT array_agg(sin(i * j)) FROM generate_series(1, 64) j)::vector FROM generate_series(1, 9000) i"
        )
        await adm.execute("ANALYZE unified_rag_chunks")
        await adm.close()
        vec = "[" + ",".join("0.1" for _ in range(64)) + "]"
        async with store._scoped_conn("t1") as c:
            assert not await c.fetchval("SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname = current_user")
            await store._widen_vector_scan(c, 160)
            assert not await store._take_vector_index(c, ["nobody"], 160), "a tenant with next to nothing is read in full"
            assert await store._take_vector_index(c, ["t1", "__shared__"], 160)
            plan = "\n".join(r[0] for r in await c.fetch(
                "EXPLAIN SELECT chunk_id, text, metadata FROM unified_rag_chunks WHERE tenant_id = ANY($1::text[]) AND (acl_groups ? 'public' OR acl_groups ?| $2::text[]) "
                "AND canonical_embedding IS NOT NULL ORDER BY canonical_embedding <=> $3::vector LIMIT 160", ["t1", "__shared__"], ["public"], vec,
            ))
        assert "hnsw" in plan, plan


@pytest.mark.asyncio
async def test_a_sync_names_big_source_tables_without_an_index() -> None:
    """Such a table is read in full for every question that goes there. Nobody noticed until many people asked."""
    from enterprise_kg_fabric.models import KBSourceType, VectorKBColumnMapping, VectorKBRegistration

    async with _Db() as db:
        adm = await db.admin()
        await adm.execute("CREATE EXTENSION IF NOT EXISTS vector")
        for name, rows in (("big", 1200), ("small", 20), ("good", 1200)):
            await adm.execute(f"CREATE TABLE {name} (cid TEXT, content TEXT, embedding vector(64), metadata JSONB, doc_id TEXT)")
            await adm.execute(
                f"INSERT INTO {name} SELECT '{name}' || i, 'Note ' || i, array_fill((i % 7 + 1)::real, ARRAY[64])::vector, '{{\"acl_groups\": [\"public\"]}}', 'd' || i FROM generate_series(1, {rows}) i"
            )
        await adm.execute("CREATE INDEX ON good USING hnsw (embedding vector_cosine_ops)")
        await adm.execute("CREATE INDEX ON good (cid)")
        await adm.close()
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
        store = await db.app_store(allowed_legacy_tables=["public.*"])
        svc = EnterpriseKGOntologyService(vector_store=store, embedding_provider=emb, canonical_embedding_dim=64)
        for name in ("big", "small", "good"):
            await svc.register_vector_kb(
                VectorKBRegistration(
                    kb_id=name, tenant_id="t1", domain_tag="x", source_type=KBSourceType.EXISTING_PGVECTOR_KB, table_name=name, embedding_dim=64, embedding_model_id="hash",
                    column_mapping=VectorKBColumnMapping(id_column="cid"),
                )
            )
        report = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")
        assert set(report.slow_sources) == {"big"} and not report.failed_kbs
        assert "embedding" in report.slow_sources["big"] and "cid" in report.slow_sources["big"] and "1200" in report.slow_sources["big"]


@pytest.mark.asyncio
async def test_a_vector_table_in_another_database_needs_a_login_that_can_only_read() -> None:
    """What docs/enterprise_setup_explained.md promises to the team that owns the table."""
    import json

    import asyncpg

    from enterprise_kg_fabric.models import ChunkSearchRequest, KBSourceType, VectorKBColumnMapping, VectorKBRegistration

    async with _Db() as own, _Db() as theirs:
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
        reader = f"reader_{own.name[-10:]}"
        adm = await theirs.admin()
        await adm.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await adm.execute("CREATE SCHEMA support")
        await adm.execute("CREATE TABLE support.faq_chunks (id TEXT PRIMARY KEY, content TEXT, embedding vector(64), metadata JSONB, doc_id TEXT)")
        for i, (text, acl) in enumerate((("Unused headphones can be returned within thirty days.", ["public"]), ("Returned headphones cost us nine percent of the margin.", ["finance"]))):
            vec = "[" + ",".join(f"{x:.6f}" for x in emb.embed_text(text)) + "]"
            await adm.execute("INSERT INTO support.faq_chunks VALUES ($1, $2, $3::vector, $4::jsonb, $5)", f"c{i}", text, vec, json.dumps({"acl_groups": acl}), f"d{i}")
        await adm.execute(f"CREATE ROLE {reader} LOGIN PASSWORD 'throwaway' NOSUPERUSER")
        await adm.execute(f"GRANT USAGE ON SCHEMA support TO {reader}")
        await adm.execute(f"GRANT SELECT ON support.faq_chunks TO {reader}")
        try:
            conn = await asyncpg.connect(_dsn(theirs.name, reader, "throwaway"))
            with pytest.raises(asyncpg.InsufficientPrivilegeError):
                await conn.execute("DELETE FROM support.faq_chunks")
            await conn.close()
            store = await own.app_store(allowed_legacy_tables=["support.*"], dsn_aliases={"service_db": _dsn(theirs.name, reader, "throwaway")})
            svc = EnterpriseKGOntologyService(vector_store=store, embedding_provider=emb, canonical_embedding_dim=64)
            await svc.register_vector_kb(
                VectorKBRegistration(
                    kb_id="faq", tenant_id="t1", domain_tag="service", source_type=KBSourceType.EXISTING_PGVECTOR_KB, postgres_dsn_alias="service_db",
                    schema_name="support", table_name="faq_chunks", embedding_dim=64, embedding_model_id="hash",
                    column_mapping=VectorKBColumnMapping(id_column="id"),
                )
            )
            await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")
            await svc.rebuild_chunk_clusters("t1")
            hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query="Can headphones be returned?", caller_acl_groups=["public"], top_k=5))
            assert [h.doc_id for h in hits] == ["d0"] and "thirty days" in hits[0].text
            assert store.source_search_failures_total == 0
            mine = await own.admin()
            assert await mine.fetchval("SELECT count(*) FROM unified_rag_chunks") == 2
            assert await mine.fetchval("SELECT count(*) FROM unified_rag_chunks WHERE text <> ''") == 0, "only pointers"
            await mine.close()
        finally:
            for st in own.stores:
                await st.close()
            await adm.execute(f"DROP OWNED BY {reader}")
            await adm.execute(f"DROP ROLE {reader}")
            await adm.close()


@pytest.mark.asyncio
async def test_words_of_the_question_count_in_a_source_table_that_has_vectors_only() -> None:
    """The nearest passages are read from the table, scored by the words of the question, and forgotten again."""
    import json

    from enterprise_kg_fabric.models import ChunkSearchRequest, KBSourceType, VectorKBColumnMapping, VectorKBRegistration

    async with _Db() as db:
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
        query = "Why did job ZX4417 fail?"
        near = emb.embed_text(query)
        adm = await db.admin()
        await adm.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await adm.execute("CREATE TABLE data_wiki (id BIGSERIAL PRIMARY KEY, text VARCHAR NOT NULL, metadata_ JSONB, node_id VARCHAR, embedding vector(64))")
        texts = [f"Some job did fail, report {i}." for i in range(20)]
        texts[15] = "Report of ZX4417: the disk was full."
        texts[16] = "Report of ZX4417 for the board only: we lost the contract."
        for i, text in enumerate(texts):  # the higher the number, the farther from the question
            vec = [x + 0.01 * i * (1 if k % 2 else -1) for k, x in enumerate(near)]
            meta = {"page_id": f"p{i}", "title": "", "acl_groups": ["board"] if i == 16 else ["public"], "ref_doc_id": f"d{i}"}
            await adm.execute(
                "INSERT INTO data_wiki (text, metadata_, node_id, embedding) VALUES ($1, $2::jsonb, $3, $4::vector)",
                text, json.dumps(meta), f"n{i}", "[" + ",".join(f"{x:.6f}" for x in vec) + "]",
            )
        await adm.close()
        store = await db.app_store(allowed_legacy_tables=["public.data_wiki"])
        svc = EnterpriseKGOntologyService(vector_store=store, embedding_provider=emb, canonical_embedding_dim=64)
        await svc.register_vector_kb(
            VectorKBRegistration(kb_id="wiki", tenant_id="t1", domain_tag="finance", source_type=KBSourceType.EXISTING_PGVECTOR_KB, table_name="data_wiki", embedding_dim=64, embedding_model_id="hash", column_mapping=VectorKBColumnMapping(layout="llamaindex"))
        )
        await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")

        async def pages(acls: list[str], top_k: int = 3) -> list[str]:
            hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query=query, caller_acl_groups=acls, top_k=top_k))
            return [h.metadata["page_id"] for h in hits]

        assert "p15" in await pages(["public"]) and "p16" not in await pages(["public"])
        await svc.rebuild_chunk_clusters("t1")  # with word statistics the rare word weighs more than "job" and "fail"
        assert {"p15", "p16"} <= set(await pages(["public", "board"], top_k=6))
        assert await store.list_kb_profiles("t2") == [] and {tuple(p.acl_groups) for p in await store.list_kb_profiles("t1")} == {("public",), ("board",)}
        adm = await db.admin()
        assert await adm.fetchval("SELECT count(*) FROM unified_rag_chunks WHERE text <> ''") == 0, "no text of the table is kept"
        await adm.close()
        store.source_keyword_pool = 0
        assert "p15" not in await pages(["public"])
        # the only two pages this group may see are far behind the hits whose rights are read first
        adm = await db.admin()
        await adm.execute("UPDATE unified_rag_chunks SET acl_groups = '[\"board\"]' WHERE metadata->>'page_id' NOT IN ('p17', 'p19')")
        await adm.close()
        assert await pages(["public"], top_k=2) == ["p17", "p19"]


@pytest.mark.asyncio
async def test_a_table_with_vectors_of_another_size_is_refused_and_cannot_stop_the_others() -> None:
    """One wrong registration used to end every question of the tenant with an error."""
    from enterprise_kg_fabric.models import ChunkSearchRequest, KBSourceType, VectorKBRegistration

    async with _Db() as db:
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
        adm = await db.admin()
        await adm.execute("CREATE EXTENSION IF NOT EXISTS vector")
        for table, dim in (("good", 64), ("wrong", 32)):
            await adm.execute(f"CREATE TABLE {table} (chunk_id TEXT PRIMARY KEY, content TEXT, metadata JSONB, embedding vector({dim}), doc_id TEXT)")
            for i in range(12):
                text = f"Payment router note {i} of {table}."
                vec = "[" + ",".join(f"{x:.6f}" for x in emb.embed_text(text, dim)) + "]"
                await adm.execute(f"INSERT INTO {table} VALUES ($1, $2, '{{\"acl_groups\": [\"public\"]}}', $3::vector)", f"{table}{i}", text, vec)
        await adm.execute("INSERT INTO good VALUES ('empty', NULL, '{\"acl_groups\": [\"public\"]}', NULL)")
        await adm.close()
        store = await db.app_store(allowed_legacy_tables=["public.good", "public.wrong"])
        svc = EnterpriseKGOntologyService(vector_store=store, embedding_provider=emb, canonical_embedding_dim=64)
        for table in ("good", "wrong"):
            await svc.register_vector_kb(
                VectorKBRegistration(kb_id=table, tenant_id="t1", domain_tag="x", source_type=KBSourceType.EXISTING_PGVECTOR_KB, table_name=table, embedding_dim=64, embedding_model_id="hash")
            )
        rep = await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")
        assert set(rep.failed_kbs) == {"wrong"} and "32" in rep.failed_kbs["wrong"] and "64" in rep.failed_kbs["wrong"], rep
        adm = await db.admin()
        assert await adm.fetchval("SELECT count(*) FROM unified_rag_chunks") == 12, "a row without text is no passage"
        await adm.close()

        # topic groups of such a table, stored by an older version, are left out
        await svc.rebuild_chunk_clusters("t1", target_cluster_size=5)
        clusters, _ = await svc.query._load_chunk_clusters("t1")
        old = clusters[0].model_copy(update={"kb_id": "wrong", "cluster_id": "old", "centroid": clusters[0].centroid[:32], "embedding_dim": 32})
        svc.query._prime_cluster_cache("t1", [*clusters, old])
        svc.fanout_max_kbs = 1
        svc.query.model_router.embed_query_for_model = lambda text, model_id, dim: emb.embed_text(text)  # type: ignore[method-assign]
        hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query="payment router", caller_acl_groups=["public"], top_k=3))
        assert {h.kb_id for h in hits} == {"good"}
        assert {c["kb_id"] for c in await svc.search_chunk_clusters("t1", "payment router")} == {"good"}


@pytest.mark.asyncio
@pytest.mark.parametrize("with_time", [True, False])
async def test_new_readers_of_a_row_count_at_the_next_sync(with_time: bool) -> None:
    """A team that restricts a row changes no text. The sync used to skip such a row, and everybody kept seeing it."""
    from enterprise_kg_fabric.models import ChunkSearchRequest, KBSourceType, VectorKBColumnMapping, VectorKBRegistration

    async with _Db() as db:
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
        adm = await db.admin()
        await adm.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await adm.execute("CREATE TABLE notes (chunk_id TEXT PRIMARY KEY, content TEXT, metadata JSONB, embedding vector(64), doc_id TEXT, updated_at TIMESTAMPTZ DEFAULT clock_timestamp())")
        for i in range(8):
            text = f"Payment router note number {i}."
            vec = "[" + ",".join(f"{x:.6f}" for x in emb.embed_text(text)) + "]"
            await adm.execute("INSERT INTO notes VALUES ($1, $2, '{\"acl_groups\": [\"staff\"]}', $3::vector, $1)", f"n{i}", text, vec)
        store = await db.app_store(allowed_legacy_tables=["public.notes"])
        svc = EnterpriseKGOntologyService(vector_store=store, embedding_provider=emb, canonical_embedding_dim=64)
        mapping = VectorKBColumnMapping(updated_at_column="updated_at" if with_time else "")
        await svc.register_vector_kb(
            VectorKBRegistration(kb_id="notes", tenant_id="t1", domain_tag="x", source_type=KBSourceType.EXISTING_PGVECTOR_KB, table_name="notes", embedding_dim=64, embedding_model_id="hash", column_mapping=mapping)
        )

        async def sync(*changes: tuple[str, str]) -> dict[str, list[str]]:
            for row, meta in changes:
                await adm.execute("UPDATE notes SET metadata = $2::jsonb, updated_at = clock_timestamp() WHERE chunk_id = $1", row, meta)
            await svc.hydrate_from_registered_legacy_kbs(tenant_id="t1")
            seen = {}
            for group in ("staff", "finance"):
                hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query="payment router note", caller_acl_groups=[group], top_k=20))
                seen[group] = sorted(h.chunk_id.rsplit("::", 1)[1] for h in hits)
            return seen

        every = [f"n{i}" for i in range(8)]
        assert await sync() == {"staff": every, "finance": []}
        await svc.rebuild_chunk_clusters("t1", target_cluster_size=5)

        assert await sync(("n3", '{"acl_groups": ["finance"]}')) == {"staff": [n for n in every if n != "n3"], "finance": ["n3"]}
        assert all("n3" not in str(c) or c["acl_groups"] != ["staff"] for c in await svc.search_chunk_clusters("t1", "payment router note", caller_acl_groups=["staff"]))

        got = await sync(("n4", '{"title": "readers were removed"}'))
        assert "n4" not in got["staff"] + got["finance"], "a row that lost its readers is shown to nobody"
        assert "n4" in (await sync(("n4", '{"acl_groups": ["staff"]}')))["staff"]

        # a permission set through the API stays, also when the text changes, until the source changes its readers
        await svc.sync_acl_grants("t1", [{"kb_id": "notes", "chunk_ids": ["t1::notes::n5"], "acl_groups": ["finance"]}])
        assert "n5" not in (await sync())["staff"]
        await adm.execute("UPDATE notes SET content = 'Payment router note number 5, new edition.', updated_at = clock_timestamp() WHERE chunk_id = 'n5'")
        assert "n5" not in (await sync())["staff"]
        assert "n5" in (await sync(("n5", '{"acl_groups": ["staff", "finance"]}')))["staff"]

        # rows stored by an older version do not know the readers at the source: nothing is opened by surprise
        await svc.sync_acl_grants("t1", [{"kb_id": "notes", "chunk_ids": ["t1::notes::n6"], "acl_groups": ["finance"]}])
        await adm.execute("UPDATE unified_rag_chunks SET metadata = metadata - 'source_acl'")
        got = await sync(*[(n, '{"acl_groups": ["staff"]}') for n in ("n6", "n7")])
        assert "n6" not in got["staff"] and "n7" in got["staff"]
        await adm.close()


@pytest.mark.asyncio
async def test_pointers_do_not_slow_down_the_search_in_the_own_passages() -> None:
    """Rows that only point at a team's table are the most by far. A question must not read through all of them."""
    from enterprise_kg_fabric import RawDocumentInput
    from enterprise_kg_fabric.models import ChunkSearchRequest

    async with _Db() as db:
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
        store = await db.app_store()
        svc = EnterpriseKGOntologyService(vector_store=store, embedding_provider=emb, canonical_embedding_dim=64)
        await svc.ingest_raw_documents([RawDocumentInput(doc_id=f"d{i}", kb_id="own", tenant_id="t1", domain_tag="x", title="", content=f"Return policy number {i} for unused products.") for i in range(30)])
        adm = await db.admin()
        await adm.execute(
            "INSERT INTO unified_rag_chunks (chunk_id, kb_id, tenant_id, domain_tag, doc_id, text, content_sha256, metadata) "
            "SELECT 'p' || g, 'bought', 't1', 'x', 'd' || g, '', md5(g::text), '{\"storage\": \"reference\"}' FROM generate_series(1, 60000) g"
        )
        await adm.execute("VACUUM ANALYZE unified_rag_chunks")
        seen: list[tuple[str, tuple]] = []
        scoped = store._scoped_conn

        class Spy:
            def __init__(self, conn: Any) -> None:
                self._conn = conn

            def __getattr__(self, name: str) -> Any:
                return getattr(self._conn, name)

            async def fetch(self, sql: str, *args: Any) -> Any:
                if "dense AS (" in sql:
                    plan = await self._conn.fetch(f"EXPLAIN (ANALYZE, BUFFERS) {sql}", *args)
                    seen.append(("\n".join(r[0] for r in plan), args))
                return await self._conn.fetch(sql, *args)

        @asynccontextmanager
        async def spying(tenant_id: str) -> Any:
            async with scoped(tenant_id) as conn:
                yield Spy(conn)

        store._scoped_conn = spying  # type: ignore[method-assign]
        hits = await svc.search_vector_chunks(ChunkSearchRequest(tenant_id="t1", query="return policy number 7", caller_acl_groups=["public"], top_k=5))
        assert len(hits) == 5 and "number 7" in hits[0].text
        assert len(seen) == 1, "the search runs once"
        assert "Seq Scan on unified_rag_chunks" not in seen[0][0], seen[0][0]
        await adm.close()


@pytest.mark.asyncio
async def test_concept_reviews_are_kept_per_tenant() -> None:
    from enterprise_kg_fabric.models import OntologyAuditEntry

    async with _Db() as db:
        store = await db.app_store()
        for tenant in ("t1", "t2"):
            await store.append_concept_audit(
                OntologyAuditEntry(entry_id="e1", tenant_id=tenant, action="CONCEPT_APPROVE", concept_kind="OKF_CONCEPT", concept_name=f"c-{tenant}")
            )
        assert [e.concept_name for e in await store.list_concept_audit("t1")] == ["c-t1"]


@pytest.mark.asyncio
async def test_ontology_rules_survive_postgres_and_a_staged_change() -> None:
    from enterprise_kg_fabric.okf_bundles import OKFBundleIngestionRequest
    from enterprise_kg_fabric.ontology_governance import MergeOntologyProposalRequest

    root = Path(__file__).parents[1] / "examples" / "ontology_payments"
    files = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in root.rglob("*.md")}
    pi = "ontology/classes/payment_instruction.md"
    async with _Db() as db:

        async def service() -> EnterpriseKGOntologyService:
            return EnterpriseKGOntologyService(vector_store=await db.app_store(), canonical_embedding_dim=64)

        def request(f: dict[str, str], staged: bool) -> OKFBundleIngestionRequest:
            return OKFBundleIngestionRequest(tenant_id="t", kb_id="onto", bundle_id="onto", files=f, stage_as_proposal=staged)

        await (await service()).ingest_okf_bundle(request(files, False))
        before = (await (await service()).load_or_get_tbox("t")).classes["PaymentInstruction"]
        assert before.relation_rules[0].max_count == 1 and before.disjoint_with == ["SettlementRecord"]
        staged = await (await service()).ingest_okf_bundle(request({**files, pi: files[pi].replace("max: 1", "max: 2")}, True))
        svc = await service()
        assert (await svc.load_or_get_tbox("t")).classes["PaymentInstruction"].relation_rules[0].max_count == 1
        await svc.merge_ontology_proposal(staged.proposal_id, MergeOntologyProposalRequest(tenant_id="t"))
        after = (await (await service()).load_or_get_tbox("t")).classes["PaymentInstruction"]
        assert after.relation_rules[0].max_count == 2 and after.defined_in == f"okf://onto/{pi}"


@pytest.mark.asyncio
async def test_workers_share_the_job_queue_in_postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two workers with their own connections, eight tenants, and one tenant with three jobs."""
    import asyncio

    monkeypatch.setenv("KG_FABRIC_JOB_WORKER", "external")
    async with _Db() as db:
        web = EnterpriseKGOntologyService(vector_store=await db.app_store(), canonical_embedding_dim=64)
        subs = [web.submit_async_build_job(f"t{i}", if_busy="queue") for i in range(8)]
        subs += [web.submit_async_build_job("t0", if_busy="queue", kb_ids=[k]) for k in ("x", "y")]
        jobs = await asyncio.gather(*subs)
        racing = await asyncio.gather(*(web.submit_async_build_job("solo") for _ in range(5)), return_exceptions=True)
        assert sum(isinstance(r, RuntimeError) for r in racing) == 4

        running: dict[str, int] = {}
        ran: list[str] = []

        def worker() -> EnterpriseKGOntologyService:
            svc = EnterpriseKGOntologyService(vector_store=stores.pop(), graph_store=web.graph_store, canonical_embedding_dim=64, job_heartbeat_interval_sec=0.2)

            async def build(**kw: object):
                t = str(kw["tenant_id"])
                running[t] = running.get(t, 0) + 1
                assert running[t] == 1, "two jobs of one tenant at the same time"
                await asyncio.sleep(0.05)
                running[t] -= 1
                ran.append(t)
                from tests.test_jobs import _report

                return _report(tenant_id=t)

            svc.ingestion._invoke_build = build  # type: ignore[method-assign]
            return svc

        stores = [await db.app_store(), await db.app_store()]
        w1, w2 = worker(), worker()
        n = await asyncio.gather(w1.ingestion.jobs.work(once=True, parallel=2), w2.ingestion.jobs.work(once=True, parallel=2))
        while (more := await w1.ingestion.jobs.work(once=True)):
            n = [*n, more]
        assert sum(n) == len(ran) == 11 and min(n[:2]) > 0
        assert {(await web.get_sync_job_async(j.job_id)).status.value for j in jobs} == {"COMPLETED"}


@pytest.mark.asyncio
async def test_a_lost_job_and_the_old_index_in_postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KG_FABRIC_JOB_WORKER", "external")
    async with _Db() as db:
        store = await db.app_store()
        admin = await db.admin()
        # A database from before the queue allowed one waiting or running job per tenant
        await admin.execute("DROP INDEX uq_kg_sync_jobs_running_tenant")
        await admin.execute("CREATE UNIQUE INDEX uq_kg_sync_jobs_active_tenant ON kg_sync_jobs (tenant_id) WHERE status IN ('QUEUED','RUNNING')")
        store = await db.app_store()
        svc = EnterpriseKGOntologyService(vector_store=store, canonical_embedding_dim=64)
        job = await svc.submit_async_build_job("t", if_busy="queue")
        await svc.submit_async_build_job("t", if_busy="queue", scope="okf")
        first = await store.claim_sync_job("dead", ["build"])
        assert first.job_id == job.job_id and await store.claim_sync_job("other", ["build"]) is None
        await admin.execute("UPDATE kg_sync_jobs SET heartbeat_at = NOW() - INTERVAL '1 hour', job_json = jsonb_set(job_json, '{heartbeat_at}', '\"2020-01-01T00:00:00+00:00\"') WHERE job_id = $1", job.job_id)
        back = await store.recover_lost_sync_jobs(45)
        assert [j.job_id for j in back] == [job.job_id] and back[0].status.value == "QUEUED"
        second = await store.claim_sync_job("new", ["build"], job_id=job.job_id)
        assert second.attempts == 2 and not await store.finish_sync_job(first, 1) and await store.beat_sync_job(second)
        await admin.close()


@pytest.mark.asyncio
async def test_a_confluence_source_on_postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx
    from test_content_sources import T, Cloud, _acl, _cfg, _search, _texts

    for k, v in {"URL": "https://acme.atlassian.net", "USER": "bot@acme.com", "TOKEN": "s3cret"}.items():
        monkeypatch.setenv(f"KG_FABRIC_CONN_{k}", v)
    async with _Db() as db:
        st = await db.app_store()
        w = Cloud()
        w.page("1", "<p>open page</p>")
        w.page("2", "<p>limited page</p>")
        w.page("3", "<p>page that goes away</p>")
        w.limits["2"] = ("VIEW_RESTRICTED", [("read", "user", "ann")])
        s = EnterpriseKGOntologyService(vector_store=st, canonical_embedding_dim=64)
        s.sources.transport = httpx.MockTransport(w)
        await s.sources.register(_cfg())
        await s.sources.sync(T, "wiki")
        assert await _search(s, ["group:staff"]) == {"1", "3"} and await _search(s, ["user:ann"]) == {"2"}
        # A new process knows what the last one read
        s = EnterpriseKGOntologyService(vector_store=st, canonical_embedding_dim=64)
        s.sources.transport = httpx.MockTransport(w)
        w.calls.clear()
        del w.pages["3"]
        w.limits["1"] = ("VIEW_RESTRICTED", [("read", "user", "bob")])
        rep = await s.sources.sync(T, "wiki")
        assert (rep["updated"], rep["removed"], rep["permissions_changed"]) == (0, 1, 1)
        assert "/wiki/api/v2/pages/2" not in w.calls and "goes away" not in await _texts(s)
        assert await _search(s, ["group:staff"]) == set() and await _search(s, ["user:bob"]) == {"1"}
        async with st._scoped_conn("other") as conn:
            for table in ("kg_content_sources", "kg_source_items"):
                assert await conn.fetchval(f"SELECT count(*) FROM {table}") == 0
        # Registering again keeps what is known
        await s.sources.register(_cfg(sync_every_minutes=30))
        assert (await s.sources.sync(T, "wiki"))["added"] == 0
        await s.purge_tenant(T)
        assert await st.list_content_sources(T) == [] and await st.load_source_items(T, "wiki") == {} and await _acl(s) == {}


@pytest.mark.asyncio
async def test_keyword_search_ranks_by_rare_words_like_bm25() -> None:
    from enterprise_kg_fabric.adapters.pgvector_store import _plan_lexemes
    from enterprise_kg_fabric.models import RawDocumentInput

    async with _Db() as db:
        st = await db.app_store()
        s = EnterpriseKGOntologyService(vector_store=st, canonical_embedding_dim=64)
        docs = [f"The payment service team wrote payment service notes, payment service rules and payment service plans number {n}." for n in range(300)]
        docs += ["Error zq7 appears in one short line about the service.", "The payment team."]
        await s.ingest_raw_documents(
            [RawDocumentInput(doc_id=f"d{i}", kb_id="kb", tenant_id="a", title="t", content=t, acl_groups=["group:x"] if i == 301 else ["public"]) for i, t in enumerate(docs)]
        )
        hits = await st.hybrid_search_chunks("a", "payment service team error zq7", [0.0] * 64, top_k=302)
        # First in the keyword ranking (1.2 / 61): one rare word beats four common ones that repeat
        assert next(h for h in hits if h.doc_id == "d300").rrf_score >= round(1.2 / 61, 5)
        assert not [h for h in await st.hybrid_search_chunks("a", "the of and", [0.1] * 64, top_k=5) if "pg_tsvector_bm25" in h.retrieval_channels]
        assert "d301" not in {h.doc_id for h in await st.hybrid_search_chunks("a", "payment team", [0.1] * 64, top_k=300, caller_acl_groups=["group:y"])}
        for odd in ("it's 100% \\ 'quoted' | (a & b) !", "🙂", "a:b:*"):
            await st.hybrid_search_chunks("a", odd, [0.1] * 64)
        async with st._scoped_conn("b") as conn:
            assert await conn.fetchval("SELECT count(*) FROM kg_lexeme_stats") == 0
        await s.purge_tenant("a")
        async with st._scoped_conn("a") as conn:
            assert await conn.fetchval("SELECT count(*) FROM kg_lexeme_stats") == 0
    plan = _plan_lexemes([("common", 900_000), ("usual", 200_000), ("rare", 40)], 1_000_000, 80.0, 30_000)
    assert plan.candidates == "'rare'" and [t for t, _ in plan.terms] == ["'rare'", "'usual'", "'common'"]
    assert "&" in _plan_lexemes([("common", 900_000), ("usual", 200_000)], 1_000_000, 80.0, 30_000).candidates
    assert _plan_lexemes([], 10, 1.0, 5).candidates == ""


async def test_a_large_batch_is_written_in_parallel_and_the_index_can_wait() -> None:
    async with _Db() as db:
        emb = SemanticFeatureHashEmbeddingProvider(default_dim=64)
        st = PostgresPgVectorStoreAdapter(dsn=_dsn(db.name), embedding_provider=emb, canonical_dim=64)
        db.stores.append(st)
        await st.migrate_schema_and_rls()
        await st.suspend_vector_index()

        def chunk(d: int, i: int, text: str) -> VectorChunkRecord:
            v = [float(d % 7 + 1), float(i + 1)] + [0.0] * 62
            return VectorChunkRecord(
                chunk_id=f"c{d}_{i}", kb_id="kb", tenant_id="t", domain_tag="X", doc_id=f"d{d}", text=text,
                native_embedding=v, canonical_embedding=v, content_sha256=f"{d}{i}{text}", acl_groups=["public"],
            )  # fmt: skip

        assert await st.upsert_kb_chunks("kb", [chunk(d, i, "first") for d in range(150) for i in range(3)]) == 450
        assert await st.upsert_kb_chunks("kb", [chunk(d, i, "second") for d in range(150) for i in range(3)]) == 450
        await st.build_vector_index()
        conn = await db.admin()
        try:
            assert await conn.fetchval("SELECT count(*) FROM unified_rag_chunks WHERE text = 'second'") == 450
            assert await conn.fetchval("SELECT to_regclass('idx_unified_chunks_hnsw')") is not None
        finally:
            await conn.close()
        with pytest.raises(RuntimeError, match="already holds"):
            await st.suspend_vector_index()


async def test_concepts_of_an_okf_bundle_on_postgres() -> None:
    from enterprise_kg_fabric.okf_bundles import OKFBundleIngestionRequest

    files = {
        "index.md": '---\nokf_version: "0.3"\n---\n# Team\n',
        "gross.md": "---\ntype: Metric\ntitle: Gross Takings\nstatus: deprecated\nsuperseded_by: net.md\n---\nGross takings count every sale.\n",
        "net.md": "---\ntype: Metric\ntitle: Net Settled Sales\nverified:\n  by: human:ana\n  at: 2026-12-02T00:00:00Z\n---\nNet settled sales leave out refunds.\n",
    }
    async with _Db() as db:
        s = EnterpriseKGOntologyService(vector_store=await db.app_store(), canonical_embedding_dim=64)
        await s.ingest_okf_bundle(OKFBundleIngestionRequest(tenant_id="t", kb_id="b", bundle_id="b", files=files, stage_as_proposal=False))
        card = (await s.search_concepts("t", "What are Gross Takings?"))[0]
        assert (card.title, card.trust) == ("Net Settled Sales", "human-reviewed")
        await s.delete_document("t", "b", next(c for c in await s.list_concepts("t") if c.title == "Net Settled Sales").sources[0].page_id)
        assert not await s.search_concepts("t", "Net Settled Sales")


@pytest.mark.asyncio
async def test_a_filter_that_few_passages_pass_does_not_empty_the_vector_search() -> None:
    """The vector index gives the nearest passages first and filters after. 3,000 others must not hide mine."""
    import random

    from enterprise_kg_fabric.models import VectorChunkRecord

    rng = random.Random(5)
    q = [1.0] + [0.0] * 63

    def row(i: int, near: float, acl: str, dom: str, tenant: str = "t") -> VectorChunkRecord:
        v = [near] + [rng.gauss(0, 0.05) for _ in range(63)]
        return VectorChunkRecord(
            chunk_id=f"{tenant}::k::{dom}{acl}{i}", kb_id="k", tenant_id=tenant, domain_tag=dom, doc_id=f"{dom}{acl}{i}", text=f"passage {i}",
            native_embedding=v, canonical_embedding=v, content_sha256=str(i), acl_groups=[acl], metadata={"acl_groups": [acl]},
        )

    async with _Db() as db:
        store = await db.app_store()
        await store.upsert_kb_chunks("k", [row(i, 1.0, "staff", "docs") for i in range(3000)])
        await store.upsert_kb_chunks("k", [row(i, 0.2, "hr", "docs") for i in range(30)])
        await store.upsert_kb_chunks("k", [row(i, 0.2, "staff", "data_catalog") for i in range(30)])
        await store.upsert_kb_chunks("k", [row(i, 0.2, "staff", "docs", "small") for i in range(30)])
        adm = await db.admin()
        await adm.execute("ANALYZE unified_rag_chunks")
        await adm.execute(f'ALTER DATABASE "{db.name}" SET enable_sort = off')  # the plan that a large table gets
        await adm.close()
        await store.close()
        store = await db.app_store()
        for tenant, kw in (("t", {"caller_acl_groups": ["hr"]}), ("t", {"domain_filter": ["data_catalog"]}), ("small", {})):
            hits = await store.hybrid_search_chunks(tenant_id=tenant, query_text="zebra", query_embedding=q, top_k=10, include_shared=False, **kw)
            assert len(hits) == 10, (tenant, kw, len(hits))


@pytest.mark.asyncio
async def test_the_passages_of_a_document_come_back_in_reading_order() -> None:
    from enterprise_kg_fabric.models import VectorChunkRecord

    def row(tenant: str, doc: str, i: int) -> VectorChunkRecord:
        return VectorChunkRecord(
            chunk_id=f"{tenant}::k::{doc}::{i}", kb_id="k", tenant_id=tenant, domain_tag="d", doc_id=doc, text=f"{doc} {i}",
            native_embedding=[0.1] * 64, canonical_embedding=[0.1] * 64, content_sha256=f"{doc}{i}", metadata={"chunk_index": i, "acl_groups": ["public"]},
        )

    async with _Db() as db:
        store = await db.app_store()
        await store.upsert_kb_chunks("k", [row("t", d, i) for d in ("a", "b") for i in range(12)])
        await store.upsert_kb_chunks("k", [row("other", "a", i) for i in range(3)])
        assert await store.fetch_document_chunk_ids("t", "t::k::a::4") == [f"t::k::a::{i}" for i in range(12)]
        assert await store.fetch_document_chunk_ids("t", "t::k::a::9", limit=4) == [f"t::k::a::{i}" for i in (7, 8, 9, 10)]
        assert await store.fetch_document_chunk_ids("t", "other::k::a::1") == []


@pytest.mark.asyncio
async def test_keywords_are_ranked_by_the_bm25_index_where_the_server_has_it() -> None:
    from enterprise_kg_fabric.models import RawDocumentInput

    async with _Db() as db:
        st = await db.app_store()
        async with st._scoped_conn("a") as conn:
            if not await st._has_bm25_index(conn):
                pytest.skip("this PostgreSQL has no pg_textsearch; deploy/postgres/Dockerfile has")
        s = EnterpriseKGOntologyService(vector_store=st, canonical_embedding_dim=64)
        docs = [f"zebra zebra zebra rules number {n}" for n in range(400)] + ["One zebra near the end of a long page about holidays in the summer months"] * 1
        await s.ingest_raw_documents(
            [RawDocumentInput(doc_id=f"d{i}", kb_id="kb", tenant_id="a", title="t", content=t, acl_groups=["hr"] if i == 400 else ["staff"]) for i, t in enumerate(docs)]
        )
        mine = await st.hybrid_search_chunks("a", "zebra", [0.0] * 64, top_k=5, caller_acl_groups=["hr"])
        assert [h.doc_id for h in mine] == ["d400"] and "pg_tsvector_bm25" in mine[0].retrieval_channels
        assert not await st.hybrid_search_chunks("b", "zebra", [0.0] * 64, top_k=5)
        async with st._scoped_conn("a") as conn:
            assert await conn.fetchval("SELECT count(*) FROM kg_lexeme_stats") == 0  # our own statistics are not needed


@pytest.mark.asyncio
async def test_pages_without_an_own_page_id_or_vector_are_found_too() -> None:
    """Uploaded documents are pages under their doc_id, and rows that only point at another table hold no vector."""
    from enterprise_kg_fabric.models import RawDocumentInput

    async with _Db() as db:
        st = await db.app_store()
        s = EnterpriseKGOntologyService(vector_store=st, canonical_embedding_dim=64)
        await s.ingest_raw_documents(
            [RawDocumentInput(doc_id=d, kb_id="k", tenant_id="a", title=d, content=f"{d} is released after 45 days", acl_groups=[g]) for d, g in (("policy", "public"), ("secret", "hr"))]
        )
        pages = [("k", "secret"), ("k", "policy")]
        assert [c.doc_id for c in await st.best_passage_of_pages("a", pages, [0.1] * 64, caller_acl_groups=["staff"])] == ["policy"]
        async with st._scoped_conn("a") as conn:
            await conn.execute("UPDATE unified_rag_chunks SET canonical_embedding = NULL, metadata = metadata || '{\"ref_doc_id\": \"r1\"}' WHERE doc_id = 'policy'")
        assert [c.doc_id for c in await st.best_passage_of_pages("a", [("k", "r1")], [0.1] * 64)] == ["policy"]
        assert await st.readable_kb_ids("a", ["staff"]) == {"k"} and await st.readable_kb_ids("b", ["staff"]) == set()


@pytest.mark.asyncio
async def test_keyword_weights_know_the_words_of_the_shared_tenant() -> None:
    from enterprise_kg_fabric.models import VectorChunkRecord

    async with _Db() as db:
        st = await db.app_store()
        rows = [
            VectorChunkRecord(chunk_id=f"s{i}", kb_id="glossary", tenant_id="__shared__", domain_tag="d", doc_id=f"s{i}", text="refund rules" + (" chargeback" if i == 0 else ""), canonical_embedding=[0.1] * 64, native_embedding=[0.1] * 64, content_sha256=str(i), metadata={"acl_groups": ["public"]})
            for i in range(50)
        ]
        await st.upsert_kb_chunks("glossary", rows)
        plan = await st._lexical_plan("a", "refund chargeback", include_shared=True)
        weight = {w.strip("'"): idf for w, idf in plan.terms}
        assert weight["chargeback"] > 2 * weight["refund"], weight
        async with st._scoped_conn("*") as conn:
            first = await conn.fetchval("SELECT max(updated_at) FROM kg_search_stats")
        await st._lexical_plan("a", "refund", include_shared=True)
        async with st._scoped_conn("*") as conn:
            assert await conn.fetchval("SELECT max(updated_at) FROM kg_search_stats") == first, "not counted again for every question"


@pytest.mark.asyncio
async def test_servers_that_start_together_do_not_block_each_other() -> None:
    import asyncio

    async with _Db() as db:
        for _ in range(3):  # on an empty database, and on one that is set up
            stores = [
                PostgresPgVectorStoreAdapter(dsn=_dsn(db.name), embedding_provider=SemanticFeatureHashEmbeddingProvider(default_dim=64), canonical_dim=64)
                for _ in range(4)
            ]
            db.stores += stores
            found = await asyncio.gather(*(st.list_registered_kbs(tenant_id="t") for st in stores for _ in range(3)))
            assert found == [[]] * 12
