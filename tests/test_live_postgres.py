"""
Real PostgreSQL + pgvector checks. Skipped unless KG_FABRIC_TEST_PG_ADMIN_DSN points at a throwaway
server: each test creates its own database and drops it afterwards.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest

from enterprise_kg_fabric.adapters.pgvector_store import PostgresPgVectorStoreAdapter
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
