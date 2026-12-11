"""
End-to-End Live Usability & Security Evaluation on Docker PostgreSQL 16 (`NOBYPASSRLS`) +
Neo4j 5 + Local Ollama (`qwen3:8b` LLM + `nomic-embed-text` 768-d Neural Embeddings).

Exercises all 8 enterprise workflows end-to-end with zero mocks:
  1. Cross-tenant Shared KB (`shared_across_tenants=True` / `tenant_id='__shared__'`) + raw SQL
     `kg_app_user` (`NOBYPASSRLS`) verification that tenants can SELECT shared rows while
     INSERT / UPDATE / DELETE on `'__shared__'` and cross-tenant reads are blocked by PostgreSQL RLS.
  2. Multi-subdomain OKF starter bundle (`enterprise_finance`: `finance`, `finance/billing`,
     `finance/treasury` with `SovereignCounterparty` `extends: Customer`) + raw prose domain KBs.
  3. Live `qwen3:8b` ontology induction onto a draft proposal + live `qwen3:8b` natural-language
     steward review comment revision (`revision_mode == 'live_llm'`) + 3-way proposal merge.
  4. Live `qwen3:8b` grammar-constrained JSON KG extraction + `nomic-embed-text` entity resolution
     + Neo4j `domain_path` and `properties_json` persistence verification.
  5. Live `qwen3:8b` topic cluster summarization (`rebuild_chunk_clusters(summarize_with_llm=True)`)
     + unified `/v1/discover` across domain & shared KBs.
  6. Live `qwen3:8b` 4-path Hybrid GraphRAG (`synthesize_with_llm=True`), hierarchical
     `domain_filter` (`['finance']` vs `['finance/treasury']`), and ABAC zero-leakage checks.
  7. Live `qwen3:8b` LLM-as-a-Judge KG Quality Scorecard (`llm_judge:ollama:qwen3:8b`).
  8. Bidirectional `KB -> OKF` scoped subdomain `.zip` export (`include_evidence_passages=True`)
     and lossless round-trip re-import into a clean tenant (`0` unresolved links).
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import secrets
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import asyncpg

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from enterprise_kg_fabric import (  # noqa: E402
    SHARED_TENANT_ID,
    AuthPrincipal,
    ChunkSearchRequest,
    CommentOntologyProposalRequest,
    CreateOntologyProposalRequest,
    EnterpriseKGOntologyService,
    EntitySearchRequest,
    GraphRAGQueryRequest,
    MergeOntologyProposalRequest,
    Neo4jOpenCypherGraphAdapter,
    OKFBundleIngestionRequest,
    OllamaEmbeddingProvider,
    PostgresPgVectorStoreAdapter,
    RawDocumentInput,
    StructuredLLMExtractorAdapter,
    reset_current_principal,
    set_current_principal,
)

PG_HOST_PORT_DB = (
    f"{os.getenv('PGHOST', '127.0.0.1')}:{os.getenv('PGPORT', '5434')}/"
    f"{os.getenv('PGDATABASE', 'enterprise_kg_fabric')}"
)
ADMIN_DSN = (
    f"postgresql://{os.getenv('KG_FABRIC_PG_USER', 'kg_admin')}:"
    f"{os.getenv('KG_FABRIC_PG_PASS', 'local_dev_only')}@{PG_HOST_PORT_DB}"
)
APP_ROLE = "kg_app_user"
APP_PASS = os.getenv("KG_FABRIC_APP_ROLE_PASSWORD") or f"rls_{secrets.token_hex(8)}"
APP_DSN = f"postgresql://{APP_ROLE}:{APP_PASS}@{PG_HOST_PORT_DB}"

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7688")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASS = os.getenv("KG_FABRIC_NEO4J_PASS", "local_dev_only")

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_LLM = os.getenv("KG_FABRIC_LLM_MODEL", "qwen3:8b")
OLLAMA_EMB = os.getenv("KG_FABRIC_EMBEDDING_MODEL", "nomic-embed-text")
CANONICAL_DIM = 256

RUN_ID = uuid.uuid4().hex[:6]
T_A = f"t_qwen_a_{RUN_ID}"
T_B = f"t_qwen_b_{RUN_ID}"
T_RT = f"t_qwen_rt_{RUN_ID}"
SHARED_KB_ID = f"kb_shared_reg_{RUN_ID}"
OKF_FIN_KB_ID = f"kb_okf_fin_{RUN_ID}"
RAW_BILL_KB_ID = f"kb_raw_bill_{RUN_ID}"
RAW_TREAS_KB_ID = f"kb_raw_treas_{RUN_ID}"
RT_BILL_KB_ID = f"kb_rt_bill_{RUN_ID}"

results: list[tuple[str, bool, str]] = []
timings_ms: dict[str, float] = {}


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    status = "PASS" if ok else "FAIL"
    suffix = f" — {detail}" if detail else ""
    print(f"  [{status}] {name}{suffix}")
    if not ok:
        raise SystemExit(f"FAILED CHECK: {name}{suffix}")


async def as_principal(principal: AuthPrincipal, coro_fn: Any) -> Any:
    tok = set_current_principal(principal)
    try:
        return await coro_fn()
    finally:
        reset_current_principal(tok)


async def main() -> None:
    t_suite_start = time.perf_counter()
    print(
        f"=== Live Usability Suite (run={RUN_ID}) ===\n"
        f"  Postgres : {PG_HOST_PORT_DB} as {APP_ROLE} (NOBYPASSRLS)\n"
        f"  Neo4j    : {NEO4J_URI}\n"
        f"  Ollama   : {OLLAMA_URL} | LLM={OLLAMA_LLM} | Embed={OLLAMA_EMB}"
    )

    emb = OllamaEmbeddingProvider(
        default_dim=CANONICAL_DIM,
        model_name=OLLAMA_EMB,
        base_url=OLLAMA_URL,
        fallback_on_error=False,
    )
    llm = StructuredLLMExtractorAdapter(
        provider="ollama",
        model_name=OLLAMA_LLM,
        use_live_llm=True,
        ollama_base_url=OLLAMA_URL,
        ollama_timeout_sec=180.0,
    )

    # Migrate schema & RLS policies as admin, then run service strictly as `kg_app_user` (NOBYPASSRLS)
    admin_store = PostgresPgVectorStoreAdapter(
        dsn=ADMIN_DSN, embedding_provider=emb, canonical_dim=CANONICAL_DIM
    )
    await admin_store.migrate_schema_and_rls(app_role_name=APP_ROLE, app_role_password=APP_PASS)
    await admin_store.close()

    neo = Neo4jOpenCypherGraphAdapter(uri=NEO4J_URI, username=NEO4J_USER, password=NEO4J_PASS)
    app_store = PostgresPgVectorStoreAdapter(
        dsn=APP_DSN, embedding_provider=emb, canonical_dim=CANONICAL_DIM, auto_init_schema=False
    )
    svc = EnterpriseKGOntologyService(
        vector_store=app_store,
        graph_store=neo,
        embedding_provider=emb,
        llm_extractor=llm,
        canonical_embedding_dim=CANONICAL_DIM,
        use_live_llm=True,
        llm_concurrency=2,
        min_kb_support_for_approval=1,
        min_chunk_support_for_approval=1,
        domain_pack="unified",
    )

    plat_admin = AuthPrincipal(
        subject="platform_admin",
        tenant_id="*",
        roles={"admin", "writer", "reader"},
        acl_groups=["public", "treasury", "secops"],
        is_admin=True,
    )
    ta_admin = AuthPrincipal(
        subject="ta_steward",
        tenant_id=T_A,
        roles={"admin", "writer", "reader"},
        acl_groups=["public", "treasury"],
        is_admin=True,
    )
    ta_public = AuthPrincipal(
        subject="ta_billing_analyst",
        tenant_id=T_A,
        roles={"reader", "writer"},
        acl_groups=["public"],
    )
    ta_treasury = AuthPrincipal(
        subject="ta_treasury_lead",
        tenant_id=T_A,
        roles={"reader", "writer"},
        acl_groups=["public", "treasury"],
    )
    tb_secops = AuthPrincipal(
        subject="tb_secops_lead",
        tenant_id=T_B,
        roles={"admin", "writer", "reader"},
        acl_groups=["public", "secops"],
        is_admin=True,
    )

    try:
        # Clean up any leftover temporary shared KBs from prior interrupted benchmark runs
        for stale_kb in await as_principal(
            plat_admin, lambda: svc.vector_store.list_registered_kbs(tenant_id=SHARED_TENANT_ID)
        ):
            if stale_kb.kb_id.startswith("kb_shared_reg_"):
                await as_principal(
                    plat_admin, lambda kid=stale_kb.kb_id: svc.unregister_kb(SHARED_TENANT_ID, kid)
                )

        # ------------------------------------------------------------------
        # Stage 1: Cross-Tenant Shared KB + PostgreSQL `NOBYPASSRLS` Audit
        # ------------------------------------------------------------------
        print("\n[Stage 1] Publishing Cross-Tenant Shared Regulatory KB & Auditing Postgres RLS...")
        t0 = time.perf_counter()
        shared_chunks = await as_principal(
            plat_admin,
            lambda: svc.ingest_raw_documents(
                [
                    RawDocumentInput(
                        doc_id=f"shared_pci_{RUN_ID}",
                        kb_id=SHARED_KB_ID,
                        shared_across_tenants=True,
                        domain_tag="compliance/pci",
                        title="Corporate PCI-DSS-4.0 & Euroclear Clearing Standard",
                        acl_groups=["public"],
                        content=(
                            "ComplianceStandard PCI-DSS-4.0 mandates hardware security module (HSM) "
                            "key rotation every 90 days and synchronous audit logging on all EUR "
                            "commercial settlement accounts including euroclear-main-account."
                        ),
                    ),
                    RawDocumentInput(
                        doc_id=f"shared_embargo_{RUN_ID}",
                        kb_id=SHARED_KB_ID,
                        shared_across_tenants=True,
                        domain_tag="compliance/secops",
                        title="Embargoed Zero-Day Directive CVE-2026-9911",
                        acl_groups=["secops"],
                        content=(
                            "SecurityAdvisory CVE-2026-9911 affects legacy TLS terminators and "
                            "requires immediate deployment of control WAF-ZERO-9911."
                        ),
                    ),
                ],
                native_kb_dim=768,
            ),
        )
        await as_principal(
            plat_admin, lambda: svc.induce_and_align_ontology(tenant_id=SHARED_TENANT_ID)
        )
        shared_build = await as_principal(
            plat_admin,
            lambda: svc.build_or_update_knowledge_graph(
                tenant_id=SHARED_TENANT_ID, incremental=True, refresh_communities=False
            ),
        )
        timings_ms["stage1_shared_kb_ingest_and_build"] = round((time.perf_counter() - t0) * 1000, 1)
        check(
            "Shared KB ingested & extracted with qwen3:8b + nomic-embed-text",
            len(shared_chunks) >= 2 and shared_build.delta_chunks_extracted >= 2,
            f"chunks={len(shared_chunks)}, entities={shared_build.canonical_entities_after_er}, {timings_ms['stage1_shared_kb_ingest_and_build']}ms",
        )

        # Verify tenant-bound admin CANNOT register or modify shared KBs
        blocked_ta_shared = False
        try:
            await as_principal(
                ta_admin,
                lambda: svc.ingest_raw_documents(
                    [
                        RawDocumentInput(
                            doc_id="hijack_shared",
                            kb_id=SHARED_KB_ID,
                            shared_across_tenants=True,
                            title="Hijack",
                            content="Unauthorized write attempt.",
                        )
                    ]
                ),
            )
        except Exception as exc:
            blocked_ta_shared = "403" in str(exc) or "Platform admin" in str(exc) or "Tenant isolation" in str(exc)
        check("Service layer blocks tenant admin from writing to __shared__", blocked_ta_shared)

        # Direct PostgreSQL kernel RLS check as `kg_app_user` (NOBYPASSRLS)
        conn = await asyncpg.connect(APP_DSN)
        try:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.current_tenant_id', $1, true)", "")
                unscoped_cnt = await conn.fetchval(
                    "SELECT count(*) FROM unified_rag_chunks WHERE kb_id = $1", SHARED_KB_ID
                )
            check("RLS fail-closed when app.current_tenant_id is empty", unscoped_cnt == 0)

            async with conn.transaction():
                await conn.execute("SELECT set_config('app.current_tenant_id', $1, true)", T_A)
                shared_read_cnt = await conn.fetchval(
                    "SELECT count(*) FROM unified_rag_chunks WHERE kb_id = $1", SHARED_KB_ID
                )
                upd_res = await conn.execute(
                    "UPDATE unified_rag_chunks SET text = 'tampered' WHERE kb_id = $1",
                    SHARED_KB_ID,
                )
                del_res = await conn.execute(
                    "DELETE FROM unified_rag_chunks WHERE kb_id = $1", SHARED_KB_ID
                )
            check(
                "RLS allows tenant SELECT on __shared__ while blocking UPDATE & DELETE",
                shared_read_cnt >= 2 and upd_res.endswith(" 0") and del_res.endswith(" 0"),
                f"selected={shared_read_cnt}, update='{upd_res}', delete='{del_res}'",
            )

            rls_insert_blocked = False
            try:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.current_tenant_id', $1, true)", T_A)
                    await conn.execute(
                        "INSERT INTO kb_federation_registry ("
                        "kb_id, tenant_id, domain_tag, source_type, postgres_dsn_alias, "
                        "schema_name, table_name, embedding_dim, embedding_model_id, "
                        "column_mapping, owner_team, security_classification"
                        ") VALUES ('evil_rls_kb', '__shared__', 'gen', 'MANAGED_RAW_DOC_KB', "
                        "'primary', 'public', 't', 256, 'm', '{}'::jsonb, 'o', 'INTERNAL')"
                    )
            except asyncpg.exceptions.InsufficientPrivilegeError:
                rls_insert_blocked = True
            check("RLS blocks raw SQL INSERT into __shared__ from tenant session", rls_insert_blocked)
        finally:
            await conn.close()

        # ------------------------------------------------------------------
        # Stage 2: Domain/Subdomain OKF Proposal + Raw Prose Domain KBs
        # ------------------------------------------------------------------
        print("\n[Stage 2] Staging Multi-Subdomain `enterprise_finance` OKF Bundle & Raw Domain KBs...")
        t0 = time.perf_counter()
        okf_prop_rep = await as_principal(
            ta_admin,
            lambda: svc.ingest_okf_bundle(
                OKFBundleIngestionRequest(
                    tenant_id=T_A,
                    kb_id=OKF_FIN_KB_ID,
                    builtin_bundle="enterprise_finance",
                    stage_as_proposal=True,
                    default_acl_groups=["public", "treasury"],
                )
            ),
        )
        check(
            "Hierarchical `enterprise_finance` OKF staged as proposal",
            okf_prop_rep.staged_as_proposal
            and okf_prop_rep.domain_paths_discovered == ["finance", "finance/billing", "finance/treasury"]
            and okf_prop_rep.subclass_relations_induced == 1
            and not okf_prop_rep.unresolved_links,
            f"domains={okf_prop_rep.domain_paths_discovered}, proposal={okf_prop_rep.proposal_id}",
        )

        # Ingest raw unstructured prose KBs across `finance/billing` (public) and `finance/treasury` (restricted)
        raw_chunks = await as_principal(
            ta_admin,
            lambda: svc.ingest_raw_documents(
                [
                    RawDocumentInput(
                        doc_id="billing_ops_guide",
                        kb_id=RAW_BILL_KB_ID,
                        tenant_id=T_A,
                        domain_tag="finance/billing",
                        title="Commercial Billing Settlement Pipeline",
                        acl_groups=["public"],
                        content=(
                            "PaymentWorker stripe-settlement-worker processes CommercialInvoice "
                            "inv-2026-8840 for Customer acme-emea-corp and settles cleared EUR "
                            "funds into SettlementAccount euroclear-main-account under PCI-DSS-4.0."
                        ),
                    ),
                    RawDocumentInput(
                        doc_id="treasury_repo_playbook",
                        kb_id=RAW_TREAS_KB_ID,
                        tenant_id=T_A,
                        domain_tag="finance/treasury",
                        title="Confidential Intraday Repo & Collateral Vault Runbook",
                        acl_groups=["treasury"],
                        content=(
                            "SovereignCounterparty nordic-sovereign-fund pledges G10 government "
                            "collateral into CustodyVault collateral-vault-alpha-09 to draw intraday "
                            "EUR liquidity from LiquidityFacility ecb-intraday-repo-line."
                        ),
                    ),
                ],
                native_kb_dim=768,
            ),
        )
        timings_ms["stage2_okf_and_raw_kb_ingest"] = round((time.perf_counter() - t0) * 1000, 1)
        check(
            "Raw prose KBs embedded via live Ollama nomic-embed-text",
            len(raw_chunks) >= 2,
            f"chunks={len(raw_chunks)}, {timings_ms['stage2_okf_and_raw_kb_ingest']}ms",
        )

        # ------------------------------------------------------------------
        # Stage 3: Live `qwen3:8b` Ontology Induction + Steward Comment Revision + Merge
        # ------------------------------------------------------------------
        print("\n[Stage 3] Running Live `qwen3:8b` Ontology Induction & Steward Review Comment Revision...")
        t0 = time.perf_counter()
        induced_prop = await as_principal(
            ta_admin,
            lambda: svc.create_ontology_proposal(
                CreateOntologyProposalRequest(
                    tenant_id=T_A,
                    title="Auto-induced ontology from raw billing & treasury prose KBs",
                    induce_from_kbs=True,
                    kb_ids=[RAW_BILL_KB_ID, RAW_TREAS_KB_ID],
                )
            ),
        )
        timings_ms["stage3a_qwen_ontology_induction"] = round((time.perf_counter() - t0) * 1000, 1)
        induced_cls_names = sorted(induced_prop.draft_tbox.classes.keys())
        check(
            "Live qwen3:8b induced draft ontology classes onto isolated proposal branch",
            len(induced_cls_names) >= 2 and not (await svc.load_or_get_tbox(T_A)).classes,
            f"draft_classes={induced_cls_names[:8]}, {timings_ms['stage3a_qwen_ontology_induction']}ms",
        )

        # Merge the OKF proposal first, then test live `qwen3:8b` natural-language steward comment revision on a class!
        assert okf_prop_rep.proposal_id is not None
        t0 = time.perf_counter()
        cmt_res = await as_principal(
            ta_admin,
            lambda: svc.comment_on_ontology_proposal(
                okf_prop_rep.proposal_id or "",
                CommentOntologyProposalRequest(
                    tenant_id=T_A,
                    target_concept="SovereignCounterparty",
                    comment=(
                        "Update SovereignCounterparty to add synonym CentralBankCounterparty "
                        "and keep status APPROVED."
                    ),
                    auto_apply_comment=True,
                ),
            ),
        )
        timings_ms["stage3b_qwen_steward_comment_revision"] = round((time.perf_counter() - t0) * 1000, 1)
        rev_cmt = cmt_res["comment"]
        updated_prop = await as_principal(
            ta_admin, lambda: svc.get_ontology_proposal(T_A, okf_prop_rep.proposal_id or "")
        )
        assert updated_prop is not None
        sov_syns = updated_prop.draft_tbox.classes["SovereignCounterparty"].synonyms
        check(
            "Live qwen3:8b revised draft TBox from natural-language steward comment",
            rev_cmt["revision_mode"] == "live_llm" and "CentralBankCounterparty" in sov_syns,
            f"mode={rev_cmt['revision_mode']}, synonyms={sov_syns}, {timings_ms['stage3b_qwen_steward_comment_revision']}ms",
        )

        # Merge both proposals cleanly (3-way rebase!), then build KG once in Stage 4 against merged TBox
        m1 = await as_principal(
            ta_admin,
            lambda: svc.merge_ontology_proposal(
                okf_prop_rep.proposal_id or "",
                MergeOntologyProposalRequest(tenant_id=T_A, auto_build_graph=False),
            ),
        )
        m2 = await as_principal(
            ta_admin,
            lambda: svc.merge_ontology_proposal(
                induced_prop.proposal_id,
                MergeOntologyProposalRequest(tenant_id=T_A, auto_build_graph=False),
            ),
        )
        live_tbox = await svc.load_or_get_tbox(T_A)
        check(
            "3-way merge of OKF proposal + LLM-induced proposal succeeded",
            m1["status"] == "MERGED"
            and m2["status"] == "MERGED"
            and live_tbox.classes["SovereignCounterparty"].parent_class == "Customer"
            and "CentralBankCounterparty" in live_tbox.classes["SovereignCounterparty"].synonyms,
            f"tbox_version={live_tbox.version}, classes={len(live_tbox.classes)}, relations={len(live_tbox.relations)}",
        )

        # ------------------------------------------------------------------
        # Stage 4: Live `qwen3:8b` KG Extraction + Neo4j `domain_path` & `properties`
        # ------------------------------------------------------------------
        print("\n[Stage 4] Extracting KG with Live `qwen3:8b` & Verifying Neo4j Persistence...")
        t0 = time.perf_counter()
        kg_rep = await as_principal(
            ta_admin,
            lambda: svc.build_or_update_knowledge_graph(
                tenant_id=T_A, incremental=True, validate_shacl=True
            ),
        )
        timings_ms["stage4_qwen_kg_build"] = round((time.perf_counter() - t0) * 1000, 1)
        neo_entities = await neo.get_all_entities(T_A)
        nordic_ent = next(
            (e for e in neo_entities.values() if e.canonical_name == "nordic-sovereign-fund"), None
        )
        check(
            "Neo4j persisted domain_path & custom OKF properties across round-trip",
            nordic_ent is not None
            and nordic_ent.domain_path == "finance/treasury"
            and nordic_ent.properties.get("sovereign_rating") == "AAA"
            and nordic_ent.properties.get("legal_country") == "NO",
            (
                f"entities={len(neo_entities)}, edges={kg_rep.active_edges_upserted}, "
                f"shacl={kg_rep.shacl_conformance_passed}, "
                f"nordic={nordic_ent.properties if nordic_ent else None}, "
                f"{timings_ms['stage4_qwen_kg_build']}ms"
            ),
        )

        # ------------------------------------------------------------------
        # Stage 5: Live `qwen3:8b` Topic Cluster Summarization & `/v1/discover`
        # ------------------------------------------------------------------
        print("\n[Stage 5] Building Neural Topic Clusters with Live `qwen3:8b` Summaries & Running Discovery...")
        t0 = time.perf_counter()
        cl_rep = await as_principal(
            ta_admin,
            lambda: svc.rebuild_chunk_clusters(
                tenant_id=T_A, target_cluster_size=2, summarize_with_llm=True
            ),
        )
        disc_pub = await as_principal(
            ta_public,
            lambda: svc.discover_knowledge(
                T_A, "euroclear settlement account PCI-DSS-4.0 HSM rotation", top_k=6
            ),
        )
        timings_ms["stage5_clusters_and_discover"] = round((time.perf_counter() - t0) * 1000, 1)
        disc_kbs = {k["kb_id"] for k in disc_pub["knowledge_bases"]}
        check(
            "Topic clusters summarized by qwen3:8b & `/v1/discover` spans tenant + shared KBs",
            cl_rep.clusters_built >= 2
            and cl_rep.llm_summary_calls >= 2
            and SHARED_KB_ID in disc_kbs,
            f"clusters={cl_rep.clusters_built}, llm_summaries={cl_rep.llm_summary_calls}, kbs={sorted(disc_kbs)}, {timings_ms['stage5_clusters_and_discover']}ms",
        )

        # ------------------------------------------------------------------
        # Stage 6: Live `qwen3:8b` Hybrid GraphRAG + Domain Prefix Filter + ABAC/Tenant Isolation
        # ------------------------------------------------------------------
        print("\n[Stage 6] Testing Live `qwen3:8b` 4-Path Hybrid GraphRAG, Domain Hierarchy & ABAC...")
        t0 = time.perf_counter()
        rag_pub = await as_principal(
            ta_public,
            lambda: svc.query_graph_rag(
                GraphRAGQueryRequest(
                    tenant_id=T_A,
                    query=(
                        "How are invoices for acme-emea-corp settled into euroclear-main-account "
                        "and what PCI-DSS-4.0 requirement applies?"
                    ),
                    synthesize_with_llm=True,
                )
            ),
        )
        timings_ms["stage6a_qwen_graphrag_public"] = round((time.perf_counter() - t0) * 1000, 1)
        ans_pub_low = rag_pub.synthesized_answer.lower()
        check(
            "Public GraphRAG synthesizes across tenant billing + __shared__ compliance KB with zero treasury/secops leakage",
            ("euroclear" in ans_pub_low or "acme" in ans_pub_low)
            and "90" in ans_pub_low
            and "collateral-vault-alpha-09" not in ans_pub_low
            and "waf-zero-9911" not in ans_pub_low,
            f"kbs={rag_pub.provenance_kbs_contributing}, latency={timings_ms['stage6a_qwen_graphrag_public']}ms",
        )

        # Verify hierarchical `domain_filter`: `finance` matches `finance`, `finance/billing`, `finance/treasury`,
        # while `finance/treasury` restricts strictly to treasury!
        ents_fin_prefix = await as_principal(
            ta_treasury,
            lambda: svc.search_kg_entities(
                EntitySearchRequest(tenant_id=T_A, query="e", domain_filter=["finance"], top_k=30)
            ),
        )
        ents_sub_only = await as_principal(
            ta_treasury,
            lambda: svc.search_kg_entities(
                EntitySearchRequest(
                    tenant_id=T_A, query="e", domain_filter=["finance/treasury"], top_k=30
                )
            ),
        )
        chunks_sub_only = await as_principal(
            ta_treasury,
            lambda: svc.search_vector_chunks(
                ChunkSearchRequest(
                    tenant_id=T_A,
                    query="collateral vault repo liquidity",
                    domain_filter=["finance/treasury"],
                    top_k=10,
                )
            ),
        )
        check(
            "Hierarchical domain_filter=['finance'] vs ['finance/treasury'] works on Postgres & Neo4j",
            {"finance", "finance/billing", "finance/treasury"} <= {e.domain_path for e in ents_fin_prefix}
            and bool(ents_sub_only)
            and all(e.domain_path == "finance/treasury" for e in ents_sub_only)
            and bool(chunks_sub_only)
            and all(c.domain_tag == "finance/treasury" for c in chunks_sub_only),
            f"finance_all={len(ents_fin_prefix)}, treasury_only={len(ents_sub_only)}",
        )

        # Verify `T_B` (with `secops` ACL) sees `__shared__` secops advisory, ZERO `T_A` data!
        rag_tb = await as_principal(
            tb_secops,
            lambda: svc.query_graph_rag(
                GraphRAGQueryRequest(
                    tenant_id=T_B,
                    query="CVE-2026-9911 WAF-ZERO-9911 nordic-sovereign-fund acme-emea-corp",
                    synthesize_with_llm=False,
                )
            ),
        )
        check(
            "Tenant B reads __shared__ secops KB while seeing ZERO Tenant A entities/passages",
            "WAF-ZERO-9911" in rag_tb.synthesized_answer
            and "nordic-sovereign-fund" not in rag_tb.synthesized_answer
            and "acme-emea-corp" not in rag_tb.synthesized_answer,
        )

        # ------------------------------------------------------------------
        # Stage 7: Live `qwen3:8b` LLM-as-a-Judge Quality Scorecard
        # ------------------------------------------------------------------
        print("\n[Stage 7] Running KG Quality Scorecard with Live `qwen3:8b` Faithfulness Judge...")
        t0 = time.perf_counter()
        q_report = await as_principal(
            ta_admin,
            lambda: svc.audit_kg_quality(
                tenant_id=T_A, sample_size_faithfulness=6, use_llm_judge=True
            ),
        )
        timings_ms["stage7_qwen_quality_judge"] = round((time.perf_counter() - t0) * 1000, 1)
        check(
            "Quality auditor executed live qwen3:8b LLM-as-a-Judge faithfulness scoring",
            q_report.extraction_er_metrics.faithfulness_judge_mode == f"llm_judge:ollama:{OLLAMA_LLM}"
            and q_report.overall_score >= 70.0,
            f"score={q_report.overall_score} ({q_report.grade}), faithfulness={q_report.extraction_er_metrics.sampled_triple_faithfulness_score}, mode={q_report.extraction_er_metrics.faithfulness_judge_mode}, {timings_ms['stage7_qwen_quality_judge']}ms",
        )

        # ------------------------------------------------------------------
        # Stage 8: Scoped `KB -> OKF` Export (`include_evidence_passages=True`) -> Clean Round-Trip
        # ------------------------------------------------------------------
        print("\n[Stage 8] Exporting Scoped `finance/billing` Subdomain OKF Bundle & Re-Importing...")
        t0 = time.perf_counter()
        exp_billing = await as_principal(
            ta_public,
            lambda: svc.export_ontology_okf_bundle(
                tenant_id=T_A,
                domain_prefix="finance/billing",
                include_evidence_passages=True,
            ),
        )
        exp_zip = await as_principal(
            ta_public,
            lambda: svc.export_ontology_okf_zip(
                tenant_id=T_A,
                domain_prefix="finance/billing",
                include_evidence_passages=True,
            ),
        )
        exp_joined = "\n".join(exp_billing.files.values())
        check(
            "Scoped `KB -> OKF` export includes nested `domains/finance/billing/index.md` & evidence passages with zero treasury leak",
            "domains/finance/billing/index.md" in exp_billing.files
            and "## Source Evidence Passages" in exp_joined
            and "acme-emea-corp" in exp_joined
            and "collateral-vault-alpha-09" not in exp_joined,
            f"files={exp_billing.file_count}, domain_paths={exp_billing.domain_paths}",
        )

        rt_rep = await as_principal(
            plat_admin,
            lambda: svc.ingest_okf_bundle(
                OKFBundleIngestionRequest(
                    tenant_id=T_RT,
                    kb_id=RT_BILL_KB_ID,
                    zip_base64=base64.b64encode(exp_zip).decode("ascii"),
                    stage_as_proposal=False,
                )
            ),
        )
        timings_ms["stage8_kb_to_okf_roundtrip"] = round((time.perf_counter() - t0) * 1000, 1)
        rt_ents = await neo.get_all_entities(T_RT)
        check(
            "Exported `finance/billing` OKF `.zip` round-trips cleanly into fresh tenant with 0 unresolved links",
            not rt_rep.unresolved_links
            and "finance/billing" in rt_rep.domain_paths_discovered
            and any(e.canonical_name == "acme-emea-corp" and e.domain_path == "finance/billing" for e in rt_ents.values()),
            f"concepts={rt_rep.concept_files_parsed}, rels={rt_rep.relationships_resolved}, {timings_ms['stage8_kb_to_okf_roundtrip']}ms",
        )

        total_sec = round(time.perf_counter() - t_suite_start, 2)
        summary = {
            "checks_passed": f"{len(results)}/{len(results)}",
            "total_seconds": total_sec,
            "ollama_llm_model": OLLAMA_LLM,
            "ollama_embedding_model": OLLAMA_EMB,
            "llm_usage": dict(llm.llm_usage),
            "quality_score": q_report.overall_score,
            "quality_grade": q_report.grade,
            "faithfulness_score": q_report.extraction_er_metrics.sampled_triple_faithfulness_score,
            "timings_ms": timings_ms,
        }
        print("\n=== ALL LIVE USABILITY CHECKS PASSED ===")
        print(json.dumps(summary, indent=2))

    finally:
        # Clean up test tenants and temporary shared KB
        try:
            await as_principal(plat_admin, lambda: svc.unregister_kb(SHARED_TENANT_ID, SHARED_KB_ID))
        except Exception:
            pass
        for tid in (T_A, T_B, T_RT):
            try:
                await as_principal(plat_admin, lambda tid=tid: svc.purge_tenant(tid))
            except Exception:
                pass
        await svc.close()


if __name__ == "__main__":
    asyncio.run(main())
